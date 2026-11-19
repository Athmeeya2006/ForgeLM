"""Parity of the C++ encoder (/tag with return_probs) against the PyTorch
reference on a REAL checkpoint, at full model size and on inputs long enough
to need several windows. The fixture test (engine/tests/test_encoder.cpp)
covers a tiny model; this covers the shipped one.

    python tools/encoder_parity_real.py --ckpt runs/enc_7m/best.pt \
        --tokenizer weights/tokenizer.bin --engine-url http://127.0.0.1:8081

Texts: the first --n rows of data/pii_val.jsonl (validation split, never the
test sets) plus a few long concatenations. Exit 1 if any probability differs
by 1e-4 or more, or any byte offset differs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import httpx
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
from encoder import load_ckpt  # noqa: E402
from tokenizer import BPETokenizer  # noqa: E402
import tagging  # noqa: E402

TOL = 1e-4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "weights", "tokenizer.bin"))
    ap.add_argument("--engine-url", default="http://127.0.0.1:8081")
    ap.add_argument("--val", default=os.path.join(ROOT, "data", "pii_val.jsonl"))
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
    model = load_ckpt(args.ckpt).float().eval()
    tok = BPETokenizer.load(args.tokenizer)
    block = model.cfg.block_size

    rows = [json.loads(line)["input"] for line in open(args.val)][: args.n]
    texts = rows + [" ".join(rows[i:i + 12]) for i in range(0, min(len(rows), 36), 12)]
    texts.append(" ".join(rows) * 2)          # several windows

    def logits_fn(w):
        with torch.no_grad():
            return model(torch.tensor([w], dtype=torch.long))[0][0].tolist()

    worst, bad, ntok = 0.0, 0, 0
    with httpx.Client(timeout=120) as c:
        for text in texts:
            ids, st, en = tok.encode_with_offsets(text)
            ref = tagging.windowed_probs(ids, block, logits_fn)
            r = c.post(args.engine_url + "/tag", json={"text": text, "return_probs": True})
            r.raise_for_status()
            d = r.json()
            if d["starts"] != st or d["ends"] != en:
                bad += 1
                print(f"offset mismatch on a {len(text)}-char text")
                continue
            dmax = max(abs(a - b) for pr, pe in zip(ref, d["probs"]) for a, b in zip(pr, pe))
            worst = max(worst, dmax)
            ntok += len(ids)
            if dmax >= TOL:
                bad += 1
                print(f"prob delta {dmax:.3e} on a {len(text)}-char text ({len(ids)} tokens)")
    print(f"encoder parity (real): {len(texts)} texts, {ntok} tokens, "
          f"max |prob delta| {worst:.3e} -> {'PASS' if bad == 0 else 'FAIL'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
