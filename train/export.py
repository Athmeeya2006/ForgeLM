"""Export a trained checkpoint to weights/model.bin (WEIGHT_FORMAT v2).

The byte layout here is the contract with the C++ loader. See
docs/WEIGHT_FORMAT.md. If you change the order/format, change the C++ loader
and the doc in the same commit, and bump VERSION.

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
from model import SLM, SLMConfig          # noqa: E402

MAGIC = b"FLM2"
VERSION = 2
HEADER_BYTES = 256


def tensor_order(model: SLM):
    """Yield (name, np.float32 contiguous array) in the documented v2 order."""
    t = model.transformer

    def arr(param):
        return np.ascontiguousarray(param.detach().cpu().numpy().astype(np.float32))

    yield "wte", arr(t.wte.weight)                                  # [V, C]
    for i, block in enumerate(t.h):
        p = f"h.{i}"
        yield f"{p}.rms_1.weight", arr(block.rms_1.weight)          # [C]
        yield f"{p}.attn.c_attn.weight", arr(block.attn.c_attn.weight)  # [3C, C]
        yield f"{p}.attn.c_proj.weight", arr(block.attn.c_proj.weight)  # [C, C]
        yield f"{p}.rms_2.weight", arr(block.rms_2.weight)          # [C]
        yield f"{p}.mlp.w_gate.weight", arr(block.mlp.w_gate.weight)    # [H, C]
        yield f"{p}.mlp.w_up.weight", arr(block.mlp.w_up.weight)        # [H, C]
        yield f"{p}.mlp.w_down.weight", arr(block.mlp.w_down.weight)    # [C, H]
    yield "rms_f.weight", arr(t.rms_f.weight)                       # [C]


def expected_float_count(cfg: SLMConfig) -> int:
    C, H, V, L = cfg.n_embd, cfg.ffn_hidden, cfg.vocab_size, cfg.n_layer
    per_layer = C + (3 * C * C) + (C * C) + C + (H * C) + (H * C) + (C * H)
    return V * C + L * per_layer + C


def build_header(cfg: SLMConfig) -> bytes:
    head = struct.pack(
        "<4siiiiiiiiff",
        MAGIC,
        VERSION,
        cfg.vocab_size,
        cfg.n_layer,
        cfg.n_head,
        cfg.n_embd,
        cfg.block_size,
        cfg.ffn_hidden,
        1,                       # tie_embeddings (always tied)
        float(cfg.rms_eps),
        float(cfg.rope_theta),
    )
    assert len(head) == 44, f"header core is {len(head)} bytes, expected 44"
    return head + b"\x00" * (HEADER_BYTES - len(head))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/latest.pt")
    ap.add_argument("--out", default="weights/model.bin")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = SLMConfig(**ckpt["config"])
    model = SLM(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    floats_written = 0
    with open(args.out, "wb") as f:
        f.write(build_header(cfg))
        for name, a in tensor_order(model):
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
          f"C={cfg.n_embd} T={cfg.block_size} ffn={cfg.ffn_hidden} "
          f"theta={cfg.rope_theta}")


if __name__ == "__main__":
    main()
