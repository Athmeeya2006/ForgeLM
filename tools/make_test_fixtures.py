"""Build the tiny, deterministic C++ test fixtures in engine/tests/fixtures/.

The real weights are not in git, so the engine tests need their own model to
run from a clean clone. This script builds, from fixed seeds and an inline
corpus (no data/ download):

    tokenizer.bin       byte-level BPE (vocab 300) with the three firewall specials
    model.bin           FLM2 decoder, 2 layers, C=32 (about 30k parameters)
    golden_tokens.bin   prompt ids for the parity test
    golden_logits.bin   PyTorch logits [T, V] for those ids (the reference)
    tok_golden.bin      tokenizer round-trip cases (same format as tools/tokenizer_golden.py)
    tok_offsets.bin     per-token byte offsets for the same cases (encode_with_offsets)
    encoder.bin         FLE1 tagging encoder, 2 layers, C=32, block 32 (windowing exercised)
    enc_golden.bin      encoder goldens: first-window logits, windowed probs, decoded spans
    meta.json           config, prompt, sha256 of every file

The outputs are git-tracked (well under 1 MB) so ctest never needs torch.
Rerun after changing the weight format or the tokenizer:

    python tools/make_test_fixtures.py            # rewrite fixtures
    python tools/make_test_fixtures.py --check    # verify fixtures match a fresh build

--check compares the tokenizer and golden ids byte for byte, and the logits to
1e-6 (torch versions may differ in the last float bit).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "tools"))

from export import build_header, expected_float_count, tensor_order  # noqa: E402
from model import SLM, SLMConfig                                     # noqa: E402
from tokenizer import BPETokenizer                                   # noqa: E402
from tokenizer_golden import CASES                                   # noqa: E402
from encoder import Encoder, EncoderConfig, export as export_encoder  # noqa: E402
import tagging                                                       # noqa: E402

OUT = ROOT / "engine" / "tests" / "fixtures"
SPECIALS = ("<|endoftext|>", "<|input|>", "<|redact|>")
SEED = 1337
VOCAB = 300
CFG = dict(n_layer=2, n_head=2, n_embd=32, block_size=256, ffn_hidden=64,
           rope_theta=10000.0, rms_eps=1e-5, dropout=0.0)
PROMPT = "<|input|>Contact Priya Sharma at +91 98765 43210 about invoice 224.<|redact|>"
MIN_MARGIN = 1e-2   # top-1 vs top-2 logit gap required at every position

CORPUS = (
    "Once upon a time, there was a little girl named Lily. She liked to play "
    "in the park with her dog. One day she found a red ball under a tree. "
    "Contact Priya Sharma at +91 98765 43210 or priya.sharma@example.com. "
    "Invoice 224 was paid on 12 March 2024 by John Smith, 42 Baker Street. "
    "Call 555-867-5309 about order 7781. The cat sat on the mat and slept. "
    "Ravi Kumar lives at 14 MG Road, Bengaluru 560001. His PAN is ABCDE1234F. "
) * 8


def build_tokenizer() -> BPETokenizer:
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=VOCAB, specials=SPECIALS)
    return tok


def build_model(vocab_size: int, seed: int) -> SLM:
    torch.manual_seed(seed)
    cfg = SLMConfig(vocab_size=vocab_size, **CFG)
    model = SLM(cfg)
    # Default init (std 0.02) gives near-uniform logits whose argmax can flip on
    # float noise. std 0.08 gives clear margins (logits |x| < 3, parity delta
    # about 1e-6), so the argmax check in the parity test is meaningful.
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1:   # RMSNorm gains
                p.copy_(0.5 + torch.rand(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.08)
    model.eval()
    return model


def write_model(model: SLM, path: Path) -> None:
    n = 0
    with open(path, "wb") as f:
        f.write(build_header(model.cfg))
        for _, a in tensor_order(model):
            f.write(a.tobytes(order="C"))
            n += a.size
    assert n == expected_float_count(model.cfg)


def write_tok_golden(tok: BPETokenizer, path: Path) -> int:
    cases = CASES + [CORPUS[:400], PROMPT.replace("<|", "< |")]
    with open(path, "wb") as f:
        for s in cases:
            raw = s.encode("utf-8")
            ids = tok.encode(s)
            assert tok.decode(ids) == s, f"python round-trip failed: {s!r}"
            f.write(struct.pack("<I", len(raw)) + raw)
            f.write(struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}i", *ids))
    return len(cases)


ENC_CFG = dict(n_layer=2, n_head=2, n_embd=32, block_size=32, ffn_hidden=64)
ENC_TEXT = ("Escalation: Priya Sharma (+91 98765 43210) wrote from priya@example.com "
            "about the café on 14 MG Road, Bengaluru 560001. Call John Smith at "
            "555-867-5309 or mail j.smith@example.org before 12 March 2024. Ünïcode ok.")
ENC_MIN_PROB = 0.5
DECODE_MARGIN = 1e-3


def tok_cases():
    return CASES + [CORPUS[:400], PROMPT.replace("<|", "< |"), ENC_TEXT]


def write_tok_offsets(tok: BPETokenizer, path: Path) -> None:
    """per case: u32 text_len, text, u32 n, i32 starts[n], i32 ends[n]"""
    with open(path, "wb") as f:
        for s in tok_cases():
            raw = s.encode("utf-8")
            ids, st, en = tok.encode_with_offsets(s)
            assert b"".join(raw[a:b] for a, b in zip(st, en)) == raw
            f.write(struct.pack("<I", len(raw)) + raw + struct.pack("<I", len(ids)))
            f.write(struct.pack(f"<{len(ids)}i", *st) + struct.pack(f"<{len(ids)}i", *en))


def decode_margin(probs) -> float:
    """Smallest distance of any decode decision from its tie point."""
    m = 1.0
    K = len(tagging.TYPES)
    for p in probs:
        m = min(m, abs((1.0 - p[0]) - ENC_MIN_PROB))
        v = sorted((p[1 + 2 * k] + p[2 + 2 * k] for k in range(K)), reverse=True)
        m = min(m, v[0] - v[1])
        bt = max(range(K), key=lambda k: p[1 + 2 * k] + p[2 + 2 * k])
        m = min(m, abs(p[1 + 2 * bt] - p[2 + 2 * bt]))
    return m


def build_encoder(tok: BPETokenizer, out: Path) -> dict:
    ids, st, en = tok.encode_with_offsets(ENC_TEXT)
    cfg = EncoderConfig(vocab_size=tok.vocab_size, **ENC_CFG)
    assert len(ids) > 2 * cfg.block_size, "test text must span several windows"
    for seed in range(SEED, SEED + 500):
        torch.manual_seed(seed)
        model = Encoder(cfg)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.dim() == 1 and "head" not in name:
                    p.copy_(0.5 + torch.rand(p.shape, generator=g))
                else:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.3)
            model.head.bias[0] = 2.9   # p(O) near 0.5, so both O and spans occur
        model.eval()

        def logits_fn(w):
            with torch.no_grad():
                return model(torch.tensor([w], dtype=torch.long))[0][0].tolist()
        probs = tagging.windowed_probs(ids, cfg.block_size, logits_fn)
        spans = tagging.decode(ENC_TEXT, probs, st, en, ENC_MIN_PROB)
        margin = decode_margin(probs)
        if margin > DECODE_MARGIN and len(spans) >= 3:
            break
    else:
        raise SystemExit("no encoder seed gives clear decode margins")
    export_encoder(model, str(out / "encoder.bin"))
    first = np.array(logits_fn(ids[:cfg.block_size]), dtype=np.float32)
    raw = ENC_TEXT.encode("utf-8")
    with open(out / "enc_golden.bin", "wb") as f:
        f.write(struct.pack("<I", len(raw)) + raw)
        f.write(struct.pack("<fII", ENC_MIN_PROB, len(ids), cfg.n_labels))
        f.write(struct.pack("<I", first.shape[0]) + first.tobytes())
        f.write(np.array(probs, dtype=np.float32).tobytes())
        f.write(struct.pack("<I", len(spans)))
        for sp in spans:
            f.write(struct.pack("<iiif", sp["start"], sp["end"],
                                tagging.TYPE_INDEX[sp["type"]], sp["score"]))
    return {"seed": seed, "config": asdict(cfg), "params": model.num_params(),
            "n_tokens": len(ids), "n_spans": len(spans),
            "min_decode_margin": round(margin, 6),
            "spans": [{**sp, "text": ENC_TEXT[sp["start"]:sp["end"]],
                       "score": round(sp["score"], 6)} for sp in spans]}


def build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    tok = build_tokenizer()
    tok.save(str(out / "tokenizer.bin"))
    tokens = tok.encode_with_specials(PROMPT)
    # first seed >= SEED whose logits have a clear argmax at every position
    for seed in range(SEED, SEED + 100):
        model = build_model(tok.vocab_size, seed)
        with torch.no_grad():
            logits, _ = model(torch.tensor([tokens], dtype=torch.long))
        logits = logits[0].contiguous().numpy().astype(np.float32)
        top2 = np.sort(logits, axis=-1)[:, -2:]
        margin = float((top2[:, 1] - top2[:, 0]).min())
        if margin > MIN_MARGIN:
            break
    else:
        raise SystemExit("no seed in range gives a clear argmax margin")
    write_model(model, out / "model.bin")
    logits.tofile(out / "golden_logits.bin")
    np.array([len(tokens)] + tokens, dtype=np.int32).tofile(out / "golden_tokens.bin")
    n_cases = write_tok_golden(tok, out / "tok_golden.bin")
    write_tok_offsets(tok, out / "tok_offsets.bin")
    enc_meta = build_encoder(tok, out)

    files = ["tokenizer.bin", "model.bin", "golden_tokens.bin",
             "golden_logits.bin", "tok_golden.bin", "tok_offsets.bin",
             "encoder.bin", "enc_golden.bin"]
    meta = {
        "generator": "tools/make_test_fixtures.py",
        "seed": seed,
        "torch": torch.__version__,
        "config": dict(vocab_size=tok.vocab_size, **CFG),
        "params": sum(p.numel() for p in model.parameters()),
        "prompt": PROMPT,
        "n_prompt_tokens": len(tokens),
        "min_argmax_margin": round(margin, 6),
        "tokenizer_cases": n_cases,
        "encoder": enc_meta,
        "sha256": {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def check() -> int:
    with tempfile.TemporaryDirectory() as d:
        fresh = build(Path(d))
        old = json.loads((OUT / "meta.json").read_text())
        bad = []
        for f in ["tokenizer.bin", "model.bin", "golden_tokens.bin", "tok_golden.bin",
                  "tok_offsets.bin", "encoder.bin"]:
            if fresh["sha256"][f] != old["sha256"][f]:
                bad.append(f)
        a = np.fromfile(Path(d) / "golden_logits.bin", dtype=np.float32)
        b = np.fromfile(OUT / "golden_logits.bin", dtype=np.float32)
        if a.shape != b.shape or float(np.abs(a - b).max()) > 1e-6:
            bad.append("golden_logits.bin")
    if bad:
        print("fixtures differ from a fresh build:", ", ".join(bad))
        return 1
    print("fixtures match a fresh build")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        sys.exit(check())
    meta = build(OUT)
    total = sum((OUT / f).stat().st_size for f in meta["sha256"])
    print(f"wrote {OUT.relative_to(ROOT)}: {meta['params']:,} params, "
          f"{meta['n_prompt_tokens']} prompt tokens, margin {meta['min_argmax_margin']}, "
          f"{total:,} bytes total")


if __name__ == "__main__":
    main()
