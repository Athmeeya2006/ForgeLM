"""Dump golden logits for the C++ parity test (Phase 2 gate).

Runs the PyTorch model (the source of truth) on a fixed prompt with a fixed
seed, in eval mode, and writes the full logits tensor [T, V] plus a JSON meta
file describing the prompt, the exact token ids, and shapes.

The C++ baseline must feed the same tokens, compute logits [T, V], and match
this within tight tolerance (~1e-3) with identical argmax at the last position.

Usage:
    python train/reference.py --ckpt ckpt/latest.pt \
        --prompt "Once upon a time" --out tests/golden_logits.bin
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, GPTConfig          # noqa: E402
from tokenizer import get_tokenizer       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/latest.pt")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--out", default="tests/golden_logits.bin")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokenizer = get_tokenizer(ckpt.get("tokenizer", "byte"))
    tokens = tokenizer.encode(args.prompt)
    assert len(tokens) <= cfg.block_size, "prompt longer than block_size"
    idx = torch.tensor([tokens], dtype=torch.long)

    with torch.no_grad():
        logits, _ = model(idx)        # [1, T, V]
    logits = logits[0].contiguous().cpu().numpy().astype(np.float32)  # [T, V]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    logits.tofile(args.out)

    # trivially C++-readable companion: int32 n_tokens, then n_tokens int32 ids.
    tokens_path = os.path.join(os.path.dirname(args.out) or ".", "golden_tokens.bin")
    np.array([len(tokens)] + tokens, dtype=np.int32).tofile(tokens_path)

    meta = {
        "prompt": args.prompt,
        "tokens": tokens,
        "T": int(logits.shape[0]),
        "V": int(logits.shape[1]),
        "seed": args.seed,
        "ckpt": os.path.abspath(args.ckpt),
        "dtype": "float32",
        "layout": "row-major [T, V]",
        "argmax_last": int(np.argmax(logits[-1])),
        "config": ckpt["config"],
    }
    # predictable meta name next to the .bin
    meta_path = os.path.join(os.path.dirname(args.out) or ".", "golden_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"wrote {args.out}: logits {logits.shape} float32 "
          f"({logits.nbytes:,} bytes)")
    print(f"wrote {meta_path}")
    print(f"prompt tokens: {tokens}")
    print(f"argmax(last logits) = {meta['argmax_last']} "
          f"({tokenizer.decode([meta['argmax_last']])!r})")
    # show a few last-position logits for a quick eyeball during C++ bring-up
    print("last-row logits[:8] =", logits[-1, :8])


if __name__ == "__main__":
    main()
