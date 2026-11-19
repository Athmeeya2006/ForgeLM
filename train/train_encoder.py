"""Train the PII tagging encoder (train/encoder.py) on data/tag/*.npz.

    python train/train_encoder.py --config configs/enc_7m.yaml --out-dir runs/enc_7m
    python train/train_encoder.py --config configs/enc_7m.yaml --sources syn ...  # ablation

Batches: each step draws a source (by --weights), then a length bucket within
it (by token mass), then enough sequences from that bucket to fill
`tokens_per_step` (padding included). A step's batch is a pure function of
(seed, step), so a resumed run sees exactly the batches it would have seen.

Validation every eval_interval steps on every *_val split: token loss, and
token-level entity F1 (a token counts as correct when its predicted entity
type, ignoring B/I, equals the gold type; O tokens are negatives). The
checkpoint with the best mean entity F1 across val splits is best.pt. The
curve goes to <out>/curve.jsonl.

Cluster features (train/runtime.py): resume from <out>/latest.pt, precision
auto, measured micro-batch, SIGUSR1 -> checkpoint and exit 99.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoder import Encoder, EncoderConfig                       # noqa: E402
from runtime import (PREEMPT_EXIT, Preempt, RunLog, pick_precision,  # noqa: E402
                     probe_micro_batch, rng_state, save_atomic, set_rng_state)
from tagging import N_LABELS, TYPES                              # noqa: E402

PAD = -100


class Split:
    def __init__(self, path: str, block: int):
        z = np.load(path)
        self.ids, self.labels, self.lens = z["ids"], z["labels"], z["lens"]
        self.lens = np.minimum(self.lens, block)
        self.off = np.concatenate([[0], np.cumsum(z["lens"])[:-1]]).astype(np.int64)
        edges = np.arange(0, block + 32, 32)
        self.bucket = np.digitize(self.lens, edges[1:-1], right=True)
        self.buckets = [np.nonzero(self.bucket == b)[0] for b in range(len(edges) - 1)]
        self.bucket_max = [int(self.lens[ix].max()) if len(ix) else 0 for ix in self.buckets]
        mass = np.array([self.lens[ix].sum() for ix in self.buckets], dtype=np.float64)
        self.mass = mass / mass.sum()
        self.n_tokens = int(self.lens.sum())

    def batch(self, idx, device):
        L = int(self.lens[idx].max())
        x = np.zeros((len(idx), L), dtype=np.int64)
        y = np.full((len(idx), L), PAD, dtype=np.int64)
        for r, i in enumerate(idx):
            o, n = self.off[i], self.lens[i]
            x[r, :n] = self.ids[o:o + n]
            y[r, :n] = self.labels[o:o + n]
        x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        return x, y, y != PAD


def draw(splits, weights, seed, step, tokens_per_step):
    rng = np.random.default_rng([seed, step])
    names = list(splits)
    s = splits[names[rng.choice(len(names), p=weights)]]
    b = int(rng.choice(len(s.buckets), p=s.mass))
    n = max(1, tokens_per_step // max(1, s.bucket_max[b]))
    idx = rng.choice(s.buckets[b], size=n, replace=len(s.buckets[b]) < n)
    return s, idx


@torch.no_grad()
def evaluate(model, split, device, use_amp, max_seqs=1500, bs=32):
    model.eval()
    order = np.argsort(split.lens)[: max_seqs] if len(split.lens) <= max_seqs else \
        np.sort(np.random.default_rng(0).choice(len(split.lens), max_seqs, replace=False))
    tot_loss, tot_tok = 0.0, 0
    tp = fp = fn = 0
    for k in range(0, len(order), bs):
        x, y, m = split.batch(order[k:k + bs], device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits, _ = model(x, m)
        logits = logits.float()
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, N_LABELS), y.view(-1), ignore_index=PAD, reduction="sum")
        tot_loss += loss.item()
        tot_tok += int(m.sum())
        pred = logits.argmax(-1)
        pt = torch.where(pred > 0, (pred - 1) // 2, -1)[m]
        gt = torch.where(y > 0, (y - 1) // 2, -1)[m]
        tp += int(((pt == gt) & (gt >= 0)).sum())
        fp += int(((pt >= 0) & (pt != gt)).sum())
        fn += int(((gt >= 0) & (pt != gt)).sum())
    model.train()
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return {"loss": tot_loss / max(1, tot_tok), "p": p, "r": r,
            "f1": 2 * p * r / max(1e-9, p + r)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", default="data/tag")
    ap.add_argument("--sources", default=None, help="comma list, e.g. syn or syn,nem")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--resume", choices=["auto", "never"], default="auto")
    ap.add_argument("--precision", choices=["auto", "fp32", "fp16"], default="auto")
    ap.add_argument("--micro-batch", type=int, default=0)
    ap.add_argument("--init-from", default=None,
                    help="start from these weights (continued training of a finished run); "
                         "the optimizer and schedule start fresh")
    ap.add_argument("--ckpt-dir", default=None,
                    help="where latest.pt (optimizer state) lives; default --out-dir. On the "
                         "cluster this is node-local scratch, because shared storage is small")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.sources:
        cfg["sources"] = args.sources.split(",")
    if args.max_steps:
        cfg["max_steps"] = args.max_steps
    device = args.device or cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(args.threads or int(cfg.get("threads", 6)))
    seed = int(cfg.get("seed", 1337))
    torch.manual_seed(seed)

    mcfg = EncoderConfig(**cfg["model"])
    block = mcfg.block_size
    train = {s: Split(os.path.join(args.data_dir, f"{s}_train.npz"), block) for s in cfg["sources"]}
    vals = {s: Split(os.path.join(args.data_dir, f"{s}_val.npz"), block)
            for s in cfg.get("val_sources", ["syn", "nem"])
            if os.path.exists(os.path.join(args.data_dir, f"{s}_val.npz"))}
    w = np.array([cfg.get("weights", {}).get(s, 1.0) for s in train], dtype=np.float64)
    w /= w.sum()
    print(f"train: {', '.join(f'{k} {v.n_tokens:,} tok' for k, v in train.items())}; "
          f"weights {dict(zip(train, np.round(w, 3)))}; val: {list(vals)}")

    model = Encoder(mcfg).to(device)
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.float() for k, v in ck0["model"].items()})
        print(f"initialised from {args.init_from} (step {ck0.get('step')})")
    print(f"model: {model.num_params():,} params {asdict(mcfg)}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95),
                            weight_decay=cfg.get("weight_decay", 0.1))
    precision, why = pick_precision(device, args.precision)
    use_amp = precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    T_step, max_steps = int(cfg["tokens_per_step"]), int(cfg["max_steps"])

    def fwd_bwd(x, y, m, denom):
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits, _ = model(x, m)
        loss = torch.nn.functional.cross_entropy(
            logits.float().view(-1, N_LABELS), y.view(-1), ignore_index=PAD, reduction="sum")
        scaler.scale(loss / denom).backward()
        return loss.item()

    any_split = next(iter(train.values()))
    if args.micro_batch > 0:
        micro = args.micro_batch
    else:
        def probe(n):
            idx = np.argsort(any_split.lens)[-n:]
            x, y, m = any_split.batch(idx, device)
            if x.shape[1] < block:   # probe at the full block length
                pad = block - x.shape[1]
                x = torch.nn.functional.pad(x, (0, pad))
                y = torch.nn.functional.pad(y, (0, pad), value=PAD)
                m = torch.nn.functional.pad(m, (0, pad), value=False)
                m[:, 0] = True
            fwd_bwd(x, y, m, 1.0)
            model.zero_grad(set_to_none=True)
        micro = probe_micro_batch(probe, max(1, T_step // block), device)
    micro_tokens = micro * block   # rows per chunk = micro_tokens // batch length
    print(f"precision: {precision} ({why}); micro-batch {micro} rows at block {block}")

    os.makedirs(args.out_dir, exist_ok=True)
    done_flag = os.path.join(args.out_dir, "DONE")
    if os.path.exists(done_flag):
        print(f"{args.out_dir} already finished (DONE); nothing to do")
        return
    ckpt_dir = args.ckpt_dir or args.out_dir
    os.makedirs(ckpt_dir, exist_ok=True)
    latest = os.path.join(ckpt_dir, "latest.pt")
    curve_path = os.path.join(args.out_dir, "curve.jsonl")
    start, best, prior, skip_eval = 0, -1.0, None, -1
    if args.resume == "auto" and os.path.exists(latest):
        ck = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if ck.get("scaler") and scaler.is_enabled():   # fp32 runs save an empty state
            scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        start, best, prior = ck["step"], ck["best"], ck.get("run")
        skip_eval = start if ck.get("eval_done") else -1
        print(f"resumed from {latest} at step {start} (best val f1 {best:.4f})")
    run = RunLog(args.out_dir, device, precision, why, micro, prior)
    run.info.update({"params": model.num_params(), "sources": cfg["sources"],
                     "config": os.path.basename(args.config)})
    preempt = Preempt()

    def save_latest(step, eval_done):
        save_atomic({"model": model.state_dict(), "config": asdict(mcfg),
                     "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                     "rng": rng_state(), "step": step, "best": best, "run": run.state(),
                     "eval_done": eval_done, "train_cfg": cfg}, latest)

    warm = int(cfg.get("warmup_steps", 500))
    lr0, lr_min = cfg["lr"], cfg.get("min_lr", cfg["lr"] / 10)
    t0, tok_seen, loss_acc, n_acc = time.time(), 0, 0.0, 0
    model.train()
    for step in range(start, max_steps + 1):
        if (step % cfg["eval_interval"] == 0 or step == max_steps) and step != skip_eval:
            res = {k: evaluate(model, v, device, use_amp) for k, v in vals.items()}
            score = float(np.mean([r["f1"] for r in res.values()])) if res else 0.0
            rec = {"step": step, "train_loss": loss_acc / max(1, n_acc),
                   "val": res, "val_f1_mean": score, "elapsed_s": round(time.time() - t0, 1)}
            loss_acc, n_acc = 0.0, 0
            with open(curve_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {step:6d} | train {rec['train_loss']:.4f} | " +
                  " | ".join(f"{k} loss {r['loss']:.4f} f1 {r['f1']:.4f}" for k, r in res.items()),
                  flush=True)
            if score > best:
                best = score
                # best.pt stores the weights in float16 (half the size; shared
                # storage is small). load_ckpt casts them back to float32, and
                # the exporter and the parity golden both use those values.
                save_atomic({"model": {k: v.half() for k, v in model.state_dict().items()},
                             "dtype": "float16", "config": asdict(mcfg), "step": step,
                             "val": res, "val_f1_mean": score}, os.path.join(args.out_dir, "best.pt"))
            save_latest(step, True)
            run.write({"step": step, "best_val_f1_mean": best})
        if step == max_steps:
            break

        lr = lr0 * (step + 1) / warm if step < warm else \
            lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * (step - warm) / max(1, max_steps - warm)))
        for g in opt.param_groups:
            g["lr"] = lr
        s, idx = draw(train, w, seed, step, T_step)
        L = int(s.lens[idx].max())
        rows = max(1, micro_tokens // L)
        n_tok = int(s.lens[idx].sum())
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for k in range(0, len(idx), rows):
            x, y, m = s.batch(idx[k:k + rows], device)
            step_loss += fwd_bwd(x, y, m, n_tok)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
        scaler.step(opt)
        scaler.update()
        loss_acc += step_loss / n_tok
        n_acc += 1
        tok_seen += n_tok
        if step % cfg.get("log_interval", 100) == 0:
            el = time.time() - t0
            print(f"  step {step:6d} | loss {step_loss / n_tok:.4f} | lr {lr:.2e} | "
                  f"{tok_seen / max(el, 1e-9):,.0f} tok/s", flush=True)
        if preempt.check(step):
            save_latest(step + 1, False)
            run.write({"step": step + 1, "preempted": True})
            print(f"preempted after step {step}: saved {latest}, exit {PREEMPT_EXIT}", flush=True)
            sys.exit(PREEMPT_EXIT)

    run.write({"step": max_steps, "best_val_f1_mean": best, "done": True,
               "tokens_seen_this_segment": tok_seen})
    # shared storage is small on the cluster: a finished run keeps best.pt and
    # the curve, and drops the optimizer-state checkpoint
    open(done_flag, "w").write(f"best_val_f1_mean {best:.6f}\n")
    if os.path.exists(latest):
        os.remove(latest)
    print(f"done. best val f1 (mean) {best:.4f}")


if __name__ == "__main__":
    main()
