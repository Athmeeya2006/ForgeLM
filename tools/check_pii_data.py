"""Validate the generated PII corpus (Phase 2 gate).

Confirms, exiting nonzero on any violation:
  1. Span offsets are exact against the input string (input[start:start+len]==text).
  2. No held-out PII template family appears in train (train families disjoint
     from val/test PII families).
  3. Entity consistency: within a row, a repeated entity value shares one type,
     every occurrence in the input is covered by a span, and no PII value is
     left verbatim in the target (all occurrences redacted).
  4. At least 15 percent of examples are negatives (no spans).
  5. Every span/target placeholder type is in the known 9-type set.

Usage:
    python tools/check_pii_data.py \
        --train data/pii_train.jsonl --val data/pii_val.jsonl \
        --test data/pii_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys

TYPES = {"NAME", "PHONE", "EMAIL", "ADDRESS", "ACCOUNT", "CARD", "SSN", "DOB", "ID"}
PLACEHOLDER_RE = re.compile(r"\[(NAME|PHONE|EMAIL|ADDRESS|ACCOUNT|CARD|SSN|DOB|ID)\]")


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def count_occurrences(hay: str, needle: str) -> int:
    if not needle:
        return 0
    n, i = 0, 0
    while True:
        j = hay.find(needle, i)
        if j < 0:
            break
        n += 1
        i = j + len(needle)
    return n


def check_split(name, rows, errors):
    n_neg = 0
    for idx, row in enumerate(rows):
        inp, tgt, spans = row["input"], row["target"], row["spans"]
        if not spans:
            n_neg += 1
        # 1. exact offsets + 5. known types
        for sp in spans:
            s, e = sp["start"], sp["start"] + len(sp["text"])
            if inp[s:e] != sp["text"]:
                errors.append(f"{name}[{idx}] span offset mismatch: "
                              f"{inp[s:e]!r} != {sp['text']!r}")
            if sp["type"] not in TYPES:
                errors.append(f"{name}[{idx}] unknown span type {sp['type']!r}")
        # 5. target placeholders are all known types
        for m in PLACEHOLDER_RE.finditer(tgt):
            pass  # regex only matches known types; a stray [FOO] is caught below
        for bad in re.findall(r"\[([A-Z_]+)\]", tgt):
            base = bad.split("_")[0]
            if base not in TYPES:
                errors.append(f"{name}[{idx}] unknown placeholder [{bad}] in target")
        # 3. entity consistency
        by_text = {}
        for sp in spans:
            by_text.setdefault(sp["text"], set()).add(sp["type"])
        for text, types in by_text.items():
            if len(types) > 1:
                errors.append(f"{name}[{idx}] value {text!r} typed as {types}")
            n_span = sum(1 for sp in spans if sp["text"] == text)
            n_in = count_occurrences(inp, text)
            if n_span < n_in:
                errors.append(f"{name}[{idx}] value {text!r} occurs {n_in}x in "
                              f"input but only {n_span} span(s) (unredacted copy)")
            if len(text) >= 3 and text in tgt:
                errors.append(f"{name}[{idx}] PII value {text!r} left verbatim "
                              f"in target")
    neg_frac = n_neg / max(1, len(rows))
    if neg_frac < 0.15:
        errors.append(f"{name}: only {neg_frac:.1%} negatives (< 15%)")
    return neg_frac


def pii_families(rows):
    return {row["family"] for row in rows if not row["family"].startswith("neg:")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/pii_train.jsonl")
    ap.add_argument("--val", default="data/pii_val.jsonl")
    ap.add_argument("--test", default="data/pii_test.jsonl")
    args = ap.parse_args()

    errors = []
    train = read_jsonl(args.train)
    val = read_jsonl(args.val)
    test = read_jsonl(args.test)

    for name, rows in (("train", train), ("val", val), ("test", test)):
        frac = check_split(name, rows, errors)
        print(f"{name}: {len(rows):,} rows, {frac:.1%} negatives")

    # 2. held-out families must not leak into train
    tf, vf, tef = pii_families(train), pii_families(val), pii_families(test)
    leak = tf & (vf | tef)
    if leak:
        errors.append(f"held-out families leaked into train: {leak}")
    print(f"families: {len(tf)} train, {len(vf)} val, {len(tef)} test, "
          f"overlap {len(tf & tef)}")

    if errors:
        print(f"\nFAIL: {len(errors)} violation(s):")
        for e in errors[:40]:
            print("  -", e)
        sys.exit(1)
    print("\nPASS: all data checks green")


if __name__ == "__main__":
    main()
