"""Turn the PII JSONL into a BPE tokenizer + packed training tensors.

Sequence format per example (SFT-style, loss masked to the target half):

    <|input|> input_text <|redact|> target_text <|endoftext|>

We train on next-token prediction but zero the loss on the prompt region
(everything up to and including <|redact|>), so the model only learns to
*produce* the redacted rewrite, not to model the input distribution.

Outputs:
    weights/tokenizer.bin        BPE artifact (FLT1)
    data/pii_train.tokens.npy    int32 token ids, packed with separators
    data/pii_train.mask.npy      uint8 loss mask (1 = supervise this position)
    (same for val)

Usage:
    python train/prepare_pii.py --vocab-size 4096
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenizer import BPETokenizer, ENDOFTEXT   # noqa: E402

INPUT_TOK = "<|input|>"
REDACT_TOK = "<|redact|>"
SPECIALS = (ENDOFTEXT, INPUT_TOK, REDACT_TOK)


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_vocab(rows, vocab_size, sample_chars):
    """Train BPE on a character-capped sample of input+target text."""
    parts, total = [], 0
    for row in rows:
        s = row["input"] + "\n" + row["target"] + "\n"
        parts.append(s)
        total += len(s)
        if total >= sample_chars:
            break
    tok = BPETokenizer()
    tok.train("".join(parts), vocab_size=vocab_size, specials=SPECIALS,
              verbose=True)
    return tok


def encode_split(rows, tok, block_size):
    """Pack examples into flat token + mask arrays, truncating over-long ones."""
    inp_id = tok.special[INPUT_TOK]
    red_id = tok.special[REDACT_TOK]
    eot_id = tok.special[ENDOFTEXT]

    toks, mask = [], []
    n_trunc = 0
    for row in rows:
        a = tok.encode(row["input"])
        b = tok.encode(row["target"])
        seq = [inp_id] + a + [red_id] + b + [eot_id]
        # supervise the target region only: from the token AFTER <|redact|>
        # through <|endoftext|>. (Next-token loss at position i predicts i+1.)
        m = [0] * (1 + len(a) + 1) + [1] * (len(b) + 1)
        assert len(seq) == len(m)
        if len(seq) > block_size:
            n_trunc += 1
            continue
        toks.extend(seq)
        mask.extend(m)
    return (np.array(toks, dtype=np.int32), np.array(mask, dtype=np.uint8),
            n_trunc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/pii_train.jsonl")
    ap.add_argument("--val", default="data/pii_val.jsonl")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--sample-chars", type=int, default=3_000_000)
    ap.add_argument("--tok-out", default="weights/tokenizer.bin")
    args = ap.parse_args()

    train_rows = read_jsonl(args.train)
    val_rows = read_jsonl(args.val)
    print(f"loaded {len(train_rows):,} train / {len(val_rows):,} val examples")

    print(f"training BPE vocab_size={args.vocab_size} ...")
    tok = build_vocab(train_rows, args.vocab_size, args.sample_chars)
    os.makedirs(os.path.dirname(args.tok_out) or ".", exist_ok=True)
    tok.save(args.tok_out)
    print(f"saved {args.tok_out}: vocab {tok.vocab_size}, {len(tok.merges)} merges")

    for name, rows in (("train", train_rows), ("val", val_rows)):
        ids, mask, n_trunc = encode_split(rows, tok, args.block_size)
        np.save(f"data/pii_{name}.tokens.npy", ids)
        np.save(f"data/pii_{name}.mask.npy", mask)
        sup = int(mask.sum())
        print(f"{name}: {len(ids):,} tokens, {sup:,} supervised "
              f"({100*sup/max(1,len(ids)):.1f}%), {n_trunc} truncated")


if __name__ == "__main__":
    main()
