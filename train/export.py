"""Export a trained checkpoint to weights/model.bin (WEIGHT_FORMAT v1).

The byte layout here is the contract with the C++ loader. See
docs/WEIGHT_FORMAT.md. If you change the order/format, change the C++ loader and
the doc in the same commit, and bump VERSION.

Usage:
    python train/export.py --ckpt ckpt/latest.pt --out weights/model.bin
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, GPTConfig          # noqa: E402

MAGIC = b"FLM1"
VERSION = 1
HEADER_BYTES = 256


def tensor_order(model: GPT, cfg: GPTConfig):
    """Yield (name, np.float32 contiguous array) in the documented order.

    Mirror of the order in docs/WEIGHT_FORMAT.md. Keep these identical.
    """
    t = model.transformer

    def arr(param):
        return np.ascontiguousarray(param.detach().cpu().numpy().astype(np.float32))

    yield "wte", arr(t.wte.weight)            # [V, C]  (tied with lm_head)
    yield "wpe", arr(t.wpe.weight)            # [T, C]
    for i, block in enumerate(t.h):
        p = f"h.{i}"
        yield f"{p}.ln_1.weight", arr(block.ln_1.weight)
        yield f"{p}.ln_1.bias", arr(block.ln_1.bias)
        yield f"{p}.attn.c_attn.weight", arr(block.attn.c_attn.weight)   # [3C, C]
        yield f"{p}.attn.c_attn.bias", arr(block.attn.c_attn.bias)       # [3C]
        yield f"{p}.attn.c_proj.weight", arr(block.attn.c_proj.weight)   # [C, C]
        yield f"{p}.attn.c_proj.bias", arr(block.attn.c_proj.bias)       # [C]
        yield f"{p}.ln_2.weight", arr(block.ln_2.weight)
        yield f"{p}.ln_2.bias", arr(block.ln_2.bias)
        yield f"{p}.mlp.c_fc.weight", arr(block.mlp.c_fc.weight)         # [H, C]
        yield f"{p}.mlp.c_fc.bias", arr(block.mlp.c_fc.bias)             # [H]
        yield f"{p}.mlp.c_proj.weight", arr(block.mlp.c_proj.weight)     # [C, H]
        yield f"{p}.mlp.c_proj.bias", arr(block.mlp.c_proj.bias)         # [C]
    yield "ln_f.weight", arr(t.ln_f.weight)
    yield "ln_f.bias", arr(t.ln_f.bias)


def expected_float_count(cfg: GPTConfig) -> int:
    C, H, V, L, T = cfg.n_embd, cfg.ffn_hidden, cfg.vocab_size, cfg.n_layer, cfg.block_size
    per_layer = (2 * C) + (3 * C * C) + (3 * C) + (C * C) + C + (2 * C) + (H * C) + H + (C * H) + C
    return V * C + T * C + L * per_layer + 2 * C


def build_header(cfg: GPTConfig) -> bytes:
    head = struct.pack(
        "<4siiiiiiiif",
        MAGIC,
        VERSION,
        cfg.vocab_size,
        cfg.n_layer,
        cfg.n_head,
        cfg.n_embd,
        cfg.block_size,
        cfg.ffn_hidden,
        1,                 # tie_embeddings (always tied)
        float(cfg.ln_eps),
    )
    assert len(head) == 40, f"header core is {len(head)} bytes, expected 40"
    return head + b"\x00" * (HEADER_BYTES - len(head))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/latest.pt")
    ap.add_argument("--out", default="weights/model.bin")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    floats_written = 0
    with open(args.out, "wb") as f:
        f.write(build_header(cfg))
        for name, a in tensor_order(model, cfg):
            f.write(a.tobytes(order="C"))
            floats_written += a.size

    expected = expected_float_count(cfg)
    assert floats_written == expected, (
        f"DRIFT: wrote {floats_written} floats but config implies {expected}. "
        f"Python export and WEIGHT_FORMAT are out of sync."
    )
    size = os.path.getsize(args.out)
    assert size == HEADER_BYTES + 4 * expected, (
        f"file size {size} != {HEADER_BYTES + 4 * expected}"
    )
    print(f"exported {args.out}: {size:,} bytes "
          f"({HEADER_BYTES} header + {floats_written:,} float32 weights)")
    print(f"config: vocab={cfg.vocab_size} L={cfg.n_layer} H={cfg.n_head} "
          f"C={cfg.n_embd} T={cfg.block_size} ffn={cfg.ffn_hidden}")


if __name__ == "__main__":
    main()
