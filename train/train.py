"""Train the hand-written GPT (Phase 1).

Reads a YAML config, trains a byte-level model on a text file, periodically
prints loss + a generated sample, and checkpoints to ckpt/latest.pt (and
ckpt/best.pt on best val loss). The checkpoint stores the model state_dict and
the full GPTConfig so export.py / reference.py can rebuild the exact model.

Usage:
    python train/train.py --config configs/tiny.yaml
    python train/train.py --config configs/tiny.yaml --max-iters 200 --data data/sample.txt

Cluster features (train/runtime.py, docs/CLUSTER.md):
  --resume auto     resume from <out_dir>/latest.pt if it holds optimizer state
  --precision auto  fp16 autocast + GradScaler on sm_70+, fp32 otherwise
  --micro-batch 0   probe the largest micro-batch that fits (CUDA), accumulate
                    gradients up to batch_size
  SIGUSR1/SIGTERM   save latest.pt after the current step, exit 99 (requeue)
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
from runtime import (PREEMPT_EXIT, Preempt, RunLog, pick_precision,  # noqa: E402
                     probe_micro_batch, rng_state, save_atomic, set_rng_state)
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
    ap.add_argument("--data-prefix", default=None, help="override SFT data prefix")
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--resume", choices=["auto", "never"], default="auto")
    ap.add_argument("--precision", choices=["auto", "fp32", "fp16"], default="auto")
    ap.add_argument("--micro-batch", type=int, default=0,
                    help="0 = probe on CUDA, full batch on CPU")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for key, val in (("data", args.data), ("data_prefix", args.data_prefix),
                     ("max_iters", args.max_iters), ("device", args.device),
                     ("out_dir", args.out_dir), ("threads", args.threads)):
        if val is not None:
            cfg[key] = val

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

    precision, why = pick_precision(device, args.precision)
    use_amp = precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    sft = bool(cfg.get("sft"))
    B, T = cfg["batch_size"], cfg["block_size"]

    def fwd_bwd(n: int, scale: float = 1.0) -> torch.Tensor:
        x, y = get_batch(train_data, T, n, device, sft)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, y)
        scaler.scale(loss * scale).backward()
        return loss

    if args.micro_batch > 0:
        micro = min(args.micro_batch, B)
    else:
        def probe(n):
            fwd_bwd(n)
            model.zero_grad(set_to_none=True)
        micro = probe_micro_batch(probe, B, device)
        torch.manual_seed(cfg["seed"])          # probing consumed RNG
    accum = math.ceil(B / micro)
    print(f"precision: {precision} ({why}); micro-batch {micro} x {accum} "
          f"accumulation steps = effective batch {micro * accum}")

    os.makedirs(cfg["out_dir"], exist_ok=True)
    latest = os.path.join(cfg["out_dir"], "latest.pt")
    best_val = float("inf")
    start_it, skip_eval_at = 0, -1
    prior_run = None
    if args.resume == "auto" and os.path.exists(latest):
        ck = torch.load(latest, map_location=device, weights_only=False)
        if "optimizer" in ck:
            model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            if ck.get("scaler") and scaler.is_enabled():   # fp32 runs save an empty state
                scaler.load_state_dict(ck["scaler"])
            set_rng_state(ck["rng"])
            start_it, best_val = ck["next_iter"], ck["best_val"]
            skip_eval_at = start_it if ck.get("eval_done") else -1
            prior_run = ck.get("run")
            print(f"resumed from {latest} at iter {start_it} (best val {best_val:.4f})")
        else:
            print(f"{latest} has no optimizer state (old format): starting fresh")

    run = RunLog(cfg["out_dir"], device, precision, why, micro, prior_run)
    preempt = Preempt()

    def resume_ckpt(next_iter: int, eval_done: bool, val_loss=None) -> dict:
        return {
            "model": model.state_dict(), "config": vars(model_cfg),
            "tokenizer": cfg.get("tokenizer", "byte"),
            "iter": next_iter, "val_loss": val_loss,
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "rng": rng_state(), "next_iter": next_iter, "eval_done": eval_done,
            "best_val": best_val, "run": run.state(),
        }

    t0 = time.time()
    model.train()

    for it in range(start_it, cfg["max_iters"] + 1):
        lr = get_lr(it, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        if (it % cfg["eval_interval"] == 0 or it == cfg["max_iters"]) and it != skip_eval_at:
            losses = estimate_loss(model, train_data, val_data, cfg, device)
            dt = time.time() - t0
            print(f"iter {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| lr {lr:.2e} | {dt:.1f}s", flush=True)
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_atomic({"model": model.state_dict(), "config": vars(model_cfg),
                             "tokenizer": cfg.get("tokenizer", "byte"),
                             "iter": it, "val_loss": losses["val"]},
                            os.path.join(cfg["out_dir"], "best.pt"))
            save_atomic(resume_ckpt(it, True, losses["val"]), latest)
            run.write({"iter": it, "best_val": best_val})

        if cfg.get("sample_interval") and it > 0 and it % cfg["sample_interval"] == 0 \
                and it != skip_eval_at:
            if sft:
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

        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for k in range(accum):
            n = micro if k < accum - 1 else B - micro * (accum - 1)
            loss_sum += fwd_bwd(n, n / B).item() * n / B
        if cfg.get("grad_clip", 0):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(optimizer)
        scaler.update()

        if it % cfg["log_interval"] == 0:
            print(f"  step {it:5d} | loss {loss_sum:.4f} | lr {lr:.2e}", flush=True)

        if preempt.check(it):
            save_atomic(resume_ckpt(it + 1, False), latest)
            run.write({"iter": it + 1, "best_val": best_val, "preempted": True})
            print(f"preempted after iter {it}: saved {latest}, exit {PREEMPT_EXIT}",
                  flush=True)
            sys.exit(PREEMPT_EXIT)

    run.write({"iter": cfg["max_iters"], "best_val": best_val, "done": True})
    print(f"done. best val loss {best_val:.4f}. checkpoints in {cfg['out_dir']}/")


if __name__ == "__main__":
    main()
