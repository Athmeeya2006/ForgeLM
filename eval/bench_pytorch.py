"""PyTorch eager baseline for the engine benchmarks (Phase 5): the reference
models in train/ on the same inputs, same thread count, same timing method.

    OMP_NUM_THREADS=1 python eval/bench_pytorch.py --decoder weights/model.bin.ckpt.pt \
        --encoder runs/enc_7m/best.pt --tokenizer weights/tokenizer.bin

Decoder: greedy generation of --n tokens after the redaction prompt. The
reference model has no KV cache (train/model.py recomputes the sequence, like
the engine's naive path), so its decode rate is compared with BOTH engine paths
and the table says which is which. Encoder: one forward + softmax over the
same 100 / 500 / 2000-character texts as engine/tools/enc_bench.cpp.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))

BASE = ("Ticket 4417: customer Priya Sharma (priya.sharma@example.com, +91 98765 43210) reports "
        "that order 7781 for a standing desk was delayed. She lives at 14 MG Road, Bengaluru "
        "560001. Please call back before Friday and confirm the new delivery date. ")
PROMPT = "<|input|>Contact Priya Sharma at +91 98765 43210 about invoice 224.<|redact|>"


def text(chars):
    t = ""
    while len(t) < chars:
        t += BASE
    return t[:chars]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder", default=None, help="decoder checkpoint (.pt)")
    ap.add_argument("--encoder", default=None, help="encoder checkpoint (.pt)")
    ap.add_argument("--tokenizer", default="weights/tokenizer.bin")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    from tokenizer import BPETokenizer
    tok = BPETokenizer.load(args.tokenizer)
    out = {"threads": torch.get_num_threads(), "torch": torch.__version__}

    if args.decoder:
        from model import SLM, SLMConfig
        ck = torch.load(args.decoder, map_location="cpu", weights_only=False)
        m = SLM(SLMConfig(**ck["config"]))
        m.load_state_dict(ck["model"])
        m.eval()
        ids = tok.encode_with_specials(PROMPT)
        with torch.no_grad():
            x = torch.tensor([ids])
            t0 = time.perf_counter()
            m(x)
            pre = time.perf_counter() - t0
            seq = list(ids)
            t0 = time.perf_counter()
            for _ in range(args.n):
                if len(seq) >= m.cfg.block_size:
                    break
                lg, _ = m(torch.tensor([seq]))
                seq.append(int(lg[0, -1].argmax()))
            dec = time.perf_counter() - t0
        n_dec = len(seq) - len(ids)
        out["decoder"] = {"params": m.num_params(), "prompt_tokens": len(ids),
                          "prefill_tok_s": len(ids) / pre, "decode_tok_s": n_dec / dec,
                          "decoded": n_dec, "note": "no KV cache (reference recomputes)"}
        print(json.dumps(out["decoder"]), flush=True)

    if args.encoder:
        from encoder import load_ckpt
        m = load_ckpt(args.encoder)
        out["encoder"] = {"params": m.num_params(), "lengths": []}
        for chars in (100, 500, 2000):
            ids = tok.encode(text(chars))[: m.cfg.block_size]
            x = torch.tensor([ids])
            with torch.no_grad():
                for _ in range(3):
                    torch.softmax(m(x)[0], -1)
                ms = []
                for _ in range(args.iters):
                    t0 = time.perf_counter()
                    torch.softmax(m(x)[0], -1)
                    ms.append(1000 * (time.perf_counter() - t0))
            srt = sorted(ms)
            rec = {"chars": chars, "tokens": len(ids), "mean_ms": statistics.fmean(ms),
                   "p50_ms": srt[len(srt) // 2], "p95_ms": srt[int(0.95 * (len(srt) - 1))]}
            out["encoder"]["lengths"].append(rec)
            print(json.dumps(rec), flush=True)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
