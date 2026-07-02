"""Train the hand-written GPT (Phase 1).

Reads a YAML config, trains a byte-level model on a text file, periodically
prints loss + a generated sample, and checkpoints to ckpt/latest.pt (and
ckpt/best.pt on best val loss). The checkpoint stores the model state_dict and
the full GPTConfig so export.py / reference.py can rebuild the exact model.

Usage:
    python train/train.py --config configs/tiny.yaml
    python train/train.py --config configs/tiny.yaml --max-iters 200 --data data/sample.txt
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SLM, SLMConfig          # noqa: E402
from tokenizer import get_tokenizer       # noqa: E402


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_data(cfg: dict, tokenizer):
    """Return (train, val) each as a dict.

    Plain LM mode: {"ids": uint16 array} - random windows, all positions
    supervised. SFT mode (cfg['sft']=True): pre-packed token/mask arrays from
    prepare_pii.py; loss is masked to the redacted-target region.
    """
    if cfg.get("sft"):
        pre = cfg.get("data_prefix", "data/pii")
        tr = {"ids": np.load(f"{pre}_train.tokens.npy"),
              "mask": np.load(f"{pre}_train.mask.npy")}
        va = {"ids": np.load(f"{pre}_val.tokens.npy"),
              "mask": np.load(f"{pre}_val.mask.npy")}
        return tr, va
    with open(cfg["data"], "r", encoding="utf-8") as f:
        text = f.read()
    ids = np.array(tokenizer.encode(text), dtype=np.uint16)
    n_val = max(1, int(len(ids) * cfg["val_split"]))
    return {"ids": ids[:-n_val]}, {"ids": ids[-n_val:]}


def get_batch(data: dict, block_size: int, batch_size: int, device: str,
              sft: bool):
    arr = data["ids"]
    ix = torch.randint(len(arr) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(arr[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(arr[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if sft:
        # ignore_index=-1 on prompt tokens: keep the label only where the
        # predicted token (y, i.e. position i+1) is in the supervised region.
        m = data["mask"]
        ym = torch.stack([torch.from_numpy(m[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
        y = torch.where(ym > 0, y, torch.full_like(y, -1))
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, device):
    model.eval()
    sft = bool(cfg.get("sft"))
    out = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(cfg["eval_iters"])
        for k in range(cfg["eval_iters"]):
            x, y = get_batch(data, cfg["block_size"], cfg["batch_size"], device, sft)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(it: int, cfg: dict) -> float:
    if not cfg.get("lr_decay", True):
        return cfg["learning_rate"]
    warmup = cfg["warmup_iters"]
    if it < warmup:
        return cfg["learning_rate"] * (it + 1) / (warmup + 1)
    if it > cfg["max_iters"]:
        return cfg["min_lr"]
    ratio = (it - warmup) / max(1, cfg["max_iters"] - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return cfg["min_lr"] + coeff * (cfg["learning_rate"] - cfg["min_lr"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default=None, help="override config data path")
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.data is not None:
        cfg["data"] = args.data
    if args.max_iters is not None:
        cfg["max_iters"] = args.max_iters
    if args.device is not None:
        cfg["device"] = args.device
    if args.out_dir is not None:
        cfg["out_dir"] = args.out_dir

    device = cfg.get("device", "cpu")
    # Laptop-friendly: cap threads (default 6 of the 16) so the machine stays
    # responsive and cool; the P-cores do the work, everything else stays free.
    torch.set_num_threads(int(cfg.get("threads", 6)))
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    tokenizer = get_tokenizer(cfg.get("tokenizer", "byte"))
    train_data, val_data = build_data(cfg, tokenizer)
    print(f"data: {len(train_data['ids']):,} train tokens, "
          f"{len(val_data['ids']):,} val tokens (vocab={tokenizer.vocab_size}"
          f"{', SFT masked' if cfg.get('sft') else ''})")

    model_cfg = SLMConfig(
        vocab_size=tokenizer.vocab_size,
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        n_embd=cfg["n_embd"],
        block_size=cfg["block_size"],
        ffn_hidden=cfg.get("ffn_hidden", 0),
        dropout=cfg.get("dropout", 0.0),
        rms_eps=cfg.get("rms_eps", 1e-5),
        rope_theta=cfg.get("rope_theta", 10000.0),
    )
    model = SLM(model_cfg).to(device)
    print(f"model: {model.num_params():,} params "
          f"({model.num_params(non_embedding=True):,} non-embedding)")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        betas=(cfg.get("beta1", 0.9), cfg.get("beta2", 0.95)),
        weight_decay=cfg.get("weight_decay", 0.1),
    )

    os.makedirs(cfg["out_dir"], exist_ok=True)
    best_val = float("inf")
    t0 = time.time()
    model.train()

    for it in range(cfg["max_iters"] + 1):
        lr = get_lr(it, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if it % cfg["eval_interval"] == 0 or it == cfg["max_iters"]:
            losses = estimate_loss(model, train_data, val_data, cfg, device)
            dt = time.time() - t0
            print(f"iter {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| lr {lr:.2e} | {dt:.1f}s")
            ckpt = {
                "model": model.state_dict(),
                "config": vars(model_cfg),
                "tokenizer": cfg.get("tokenizer", "byte"),
                "iter": it,
                "val_loss": losses["val"],
            }
            torch.save(ckpt, os.path.join(cfg["out_dir"], "latest.pt"))
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(ckpt, os.path.join(cfg["out_dir"], "best.pt"))

        if cfg.get("sample_interval") and it > 0 and it % cfg["sample_interval"] == 0:
            if cfg.get("sft"):
                # feed a PII example prompt: <|input|> text <|redact|>
                demo = ("My name is Priya Sharma, call me at (415) 555-0182 "
                        "or email priya.sharma@gmail.com.")
                ids = ([tokenizer.special["<|input|>"]]
                       + tokenizer.encode(demo)
                       + [tokenizer.special["<|redact|>"]])
                ctx = torch.tensor([ids], dtype=torch.long, device=device)
                out = model.generate(ctx, cfg.get("sample_tokens", 80),
                                     temperature=0.0,
                                     stop_id=tokenizer.special.get("<|endoftext|>"))
                gen = out[0].tolist()[len(ids):]
                print("  redact:", repr(tokenizer.decode(gen)))
            else:
                ctx = torch.tensor([tokenizer.encode("Once upon a time")],
                                   dtype=torch.long, device=device)
                out = model.generate(ctx, cfg.get("sample_tokens", 200),
                                     temperature=0.8, top_k=40)
                print("  sample:", repr(tokenizer.decode(out[0].tolist())))

        if it == cfg["max_iters"]:
            break

        x, y = get_batch(train_data, cfg["block_size"], cfg["batch_size"], device,
                         bool(cfg.get("sft")))
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.get("grad_clip", 0):
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()

        if it % cfg["log_interval"] == 0:
            print(f"  step {it:5d} | loss {loss.item():.4f} | lr {lr:.2e}")

    print(f"done. best val loss {best_val:.4f}. checkpoints in {cfg['out_dir']}/")


if __name__ == "__main__":
    main()
