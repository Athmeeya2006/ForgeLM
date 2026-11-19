"""Pretrained comparison baseline: fine-tune a public encoder (default
distilbert-base-cased, Apache 2.0) for the same BIO tagging task, on the same
training data as the from-scratch encoder. It is a comparison row in the
results table (and a candidate distillation teacher); it never ships in the
engine and the firewall never imports it.

Labels come from the same character spans and the same rule as
train/tagging.py (bio_labels), using the HF fast tokenizer's offsets. Inference
uses the same windowing and decode (tagging.windowed_probs / tagging.decode),
so spans are produced exactly like the engine's.

    python train/train_hf_baseline.py --model distilbert-base-cased --out-dir runs/hf_distilbert

Model weights come from the Hugging Face hub (compute nodes on Ada have
internet; cached in $HF_HOME); the resolved commit hash is logged.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_tagging import nem_items, syn_items                    # noqa: E402
from runtime import (PREEMPT_EXIT, Preempt, RunLog, pick_precision,  # noqa: E402
                     save_atomic)
from tagging import N_LABELS, bio_labels, label_names               # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAD = -100
REVISIONS: dict = {}   # model -> hub commit; None = main, and the resolved
                       # commit is recorded in run_info.json and results/SPLITS.md


def char_spans_to_byte_offsets(text, offsets):
    """HF offsets are str indices; bio_labels wants byte offsets."""
    c2b, pos = [], 0
    for ch in text:
        c2b.append(pos)
        pos += len(ch.encode("utf-8"))
    c2b.append(pos)
    return [c2b[a] for a, _ in offsets], [c2b[b] for _, b in offsets]


def encode_docs(tok, items, block):
    """-> list of (input_ids, labels) windows of <= block wordpieces."""
    out = []
    for text, spans in items:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        bs, be = char_spans_to_byte_offsets(text, offs)
        lab = bio_labels(text, spans, bs, be)
        inner = block - 2
        s = 0
        while True:
            w_ids = [tok.cls_token_id] + ids[s:s + inner] + [tok.sep_token_id]
            w_lab = [PAD] + lab[s:s + inner] + [PAD]
            out.append((w_ids, w_lab))
            if s + inner >= len(ids):
                break
            s += inner - 64
    return out


def batches(data, tokens_per_step, rng):
    order = rng.permutation(len(data))
    # length-sort within chunks of 4096 for less padding
    for c in range(0, len(order), 4096):
        chunk = sorted(order[c:c + 4096], key=lambda i: len(data[i][0]))
        b = []
        for i in chunk:
            L = max([len(data[j][0]) for j in b] + [len(data[i][0])])
            if b and L * (len(b) + 1) > tokens_per_step:
                yield b
                b = []
            b.append(i)
        if b:
            yield b


def collate(data, idx, device, pad_id):
    L = max(len(data[i][0]) for i in idx)
    x = torch.full((len(idx), L), pad_id, dtype=torch.long)
    y = torch.full((len(idx), L), PAD, dtype=torch.long)
    m = torch.zeros((len(idx), L), dtype=torch.long)
    for r, i in enumerate(idx):
        a, b = data[i]
        x[r, :len(a)] = torch.tensor(a)
        y[r, :len(b)] = torch.tensor(b)
        m[r, :len(a)] = 1
    return x.to(device), y.to(device), m.to(device)


@torch.no_grad()
def token_f1(model, data, device, pad_id, use_amp, max_n=1500):
    model.eval()
    tp = fp = fn = 0
    for k in range(0, min(len(data), max_n), 32):
        x, y, m = collate(data, list(range(k, min(k + 32, len(data), max_n))), device, pad_id)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pred = model(input_ids=x, attention_mask=m).logits.argmax(-1)
        keep = y != PAD
        pt = torch.where(pred > 0, (pred - 1) // 2, -1)[keep]
        gt = torch.where(y > 0, (y - 1) // 2, -1)[keep]
        tp += int(((pt == gt) & (gt >= 0)).sum())
        fp += int(((pt >= 0) & (pt != gt)).sum())
        fn += int(((gt >= 0) & (pt != gt)).sum())
    model.train()
    p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return 2 * p * r / max(1e-9, p + r)


def main():
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-cased")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sources", default="syn,nem")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--tokens-per-step", type=int, default=16384)
    ap.add_argument("--max-docs", type=int, default=0, help="smoke runs")
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--nemotron", default="data/external/nemotron_pii/train-00000-of-00001.parquet")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if os.path.exists(os.path.join(args.out_dir, "DONE")):
        print("already finished (DONE)")
        return
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rev = REVISIONS.get(args.model)
    tok = AutoTokenizer.from_pretrained(args.model, revision=rev)
    names = label_names()
    model = AutoModelForTokenClassification.from_pretrained(
        args.model, revision=rev, num_labels=N_LABELS,
        id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)}).to(device)

    import yaml
    lm = yaml.safe_load(open(os.path.join(ROOT, "train", "label_map.yaml")))
    import collections
    dropped = collections.Counter()

    def items(split):
        srcs = args.sources.split(",")
        out = []
        if "syn" in srcs:
            out += list(syn_items(f"data/pii_{split}.jsonl"))
        if "nem" in srcs:
            out += list(nem_items(args.nemotron, lm["nemotron_pii"], split == "val", dropped))
        if args.max_docs:
            out = out[: args.max_docs]
        return out

    t0 = time.time()
    train = encode_docs(tok, items("train"), args.block)
    val = encode_docs(tok, items("val"), args.block)
    print(f"encoded {len(train):,} train / {len(val):,} val windows in {time.time() - t0:.0f}s")

    precision, why = pick_precision(device, args.precision)
    use_amp = precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n_tok = sum(len(a) for a, _ in train)
    total = max(1, int(args.epochs * n_tok / args.tokens_per_step))
    run = RunLog(args.out_dir, device, precision, why, 0)
    run.info.update({"model": args.model,
                     "revision": getattr(model.config, "_commit_hash", None) or rev,
                     "params": sum(p.numel() for p in model.parameters())})
    preempt = Preempt()
    rng = np.random.default_rng(args.seed)
    step, best = 0, -1.0
    curve = open(os.path.join(args.out_dir, "curve.jsonl"), "a")
    model.train()
    while step < total:
        for idx in batches(train, args.tokens_per_step, rng):
            lr = args.lr * min(1.0, (step + 1) / 300) * 0.5 * (1 + math.cos(math.pi * step / total))
            for g in opt.param_groups:
                g["lr"] = lr
            x, y, m = collate(train, idx, device, tok.pad_token_id)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=x, attention_mask=m).logits
            loss = torch.nn.functional.cross_entropy(logits.float().view(-1, N_LABELS),
                                                     y.view(-1), ignore_index=PAD)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 200 == 0:
                print(f"  step {step}/{total} loss {loss.item():.4f} lr {lr:.2e}", flush=True)
            if step % 1000 == 0 or step >= total:
                f1 = token_f1(model, val, device, tok.pad_token_id, use_amp)
                curve.write(json.dumps({"step": step, "val_token_f1": f1}) + "\n")
                curve.flush()
                print(f"step {step} val token f1 {f1:.4f}", flush=True)
                if f1 > best:
                    best = f1
                    # float16 copy of the weights: shared storage is small
                    model.save_pretrained(os.path.join(args.out_dir, "best"),
                                          state_dict={k: v.half() for k, v in model.state_dict().items()})
                    tok.save_pretrained(os.path.join(args.out_dir, "best"))
                run.write({"step": step, "best_val_token_f1": best})
            if preempt.check(step) or step >= total:
                break
        if preempt.requested:
            # short run: no optimizer checkpoint (shared storage is small);
            # a requeue restarts this baseline from the pretrained weights
            print(f"preempted at step {step}; exit {PREEMPT_EXIT}")
            sys.exit(PREEMPT_EXIT)
    run.write({"step": step, "best_val_token_f1": best, "done": True})
    open(os.path.join(args.out_dir, "DONE"), "w").write(f"best_val_token_f1 {best:.6f}\n")
    print(f"done. best val token f1 {best:.4f}")


if __name__ == "__main__":
    main()
