"""Generate the tokenizer round-trip golden for the C++ test.

Trains a small BPE tokenizer on data/sample.txt, saves the artifact, then
encodes a battery of edge-case strings plus corpus slices and writes them with
their expected ids to tests/tok_golden.bin:

    per record: u32 text_len, text bytes, u32 n_ids, int32 ids[n_ids]

Run from repo root:  python tools/tokenizer_golden.py
The C++ side (engine/tests/test_tokenizer.cpp) must reproduce every encoding
exactly and round-trip the decode.
"""

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

from tokenizer import BPETokenizer  # noqa: E402

CASES = [
    "Once upon a time, there was a little girl named Lily.",
    "She said, \"Hello! How are you?\" (very loudly).",
    "  leading spaces and   multiple   gaps",
    "newlines\n\nand\n \n mixed \t tabs\r\n",
    "numbers 123 and 3.14 and 1,000,000!",
    "don't; it's Lily's toy - isn't it?",
    "ALLCAPS lowercase MiXeD",
    "unicode: café naïve 日本語 \U0001f389",
    "",
    " ",
    "   ",
    "\n",
    "a",
    " a",
    "word",
]


def main():
    text = (ROOT / "data" / "sample.txt").read_text(encoding="utf-8")
    tok = BPETokenizer()
    tok.train(text, vocab_size=512)
    (ROOT / "tests").mkdir(exist_ok=True)
    tok.save(str(ROOT / "tests" / "tok_test.bin"))

    cases = CASES + [text[:1000], text[5000:7000]]
    with open(ROOT / "tests" / "tok_golden.bin", "wb") as f:
        for s in cases:
            raw = s.encode("utf-8")
            ids = tok.encode(s)
            assert tok.decode(ids) == s, f"python round-trip failed: {s!r}"
            f.write(struct.pack("<I", len(raw)))
            f.write(raw)
            f.write(struct.pack("<I", len(ids)))
            f.write(struct.pack(f"<{len(ids)}i", *ids))
    print(f"wrote {len(cases)} golden cases, vocab {tok.vocab_size} "
          f"({len(tok.merges)} merges)")


if __name__ == "__main__":
    main()
