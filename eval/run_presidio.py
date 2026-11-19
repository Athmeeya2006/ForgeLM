"""Baseline: Microsoft Presidio on the same test set (docs/SPEC.md 11.2).

Same metrics and table format as run_eval.py, so results/presidio.md drops into
the comparison. Presidio is an eval-only dependency:

    pip install presidio-analyzer
    python -m spacy download en_core_web_lg   # or en_core_web_sm

Usage:
    python eval/run_presidio.py --test data/pii_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import metrics

# Presidio entity labels -> our type set
LABEL_MAP = {
    "PERSON": "NAME",
    "PHONE_NUMBER": "PHONE",
    "EMAIL_ADDRESS": "EMAIL",
    "LOCATION": "ADDRESS",
    "CREDIT_CARD": "CARD",
    "US_SSN": "SSN",
    "DATE_TIME": "DOB",
    "US_BANK_NUMBER": "ACCOUNT",
    "IN_AADHAAR": "ID",
    "IN_PAN": "ID",
}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/pii_test.jsonl")
    ap.add_argument("--out", default="results/presidio.md")
    args = ap.parse_args()

    try:
        from presidio_analyzer import AnalyzerEngine
    except Exception as e:
        msg = (f"presidio-analyzer not installed ({e}). "
               "Install: pip install presidio-analyzer && "
               "python -m spacy download en_core_web_sm")
        print(msg)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            f.write(f"# Presidio baseline\n\nNot run: {msg}\n")
        sys.exit(1)

    analyzer = AnalyzerEngine()
    rows = load(args.test)
    ex = []
    for row in rows:
        text = row["input"]
        gold = metrics.gold_entities(row)
        results = analyzer.analyze(text=text, language="en")
        pred = []
        for res in results:
            t = LABEL_MAP.get(res.entity_type)
            if t:
                pred.append((t, res.start, res.end))
        ex.append((gold, pred))

    overlap = metrics.score(ex, "overlap")
    exact = metrics.score(ex, "exact")
    P, R, F = overlap["overall"]
    # negatives (no gold spans): pass-through = Presidio flagged nothing
    negs = [pred for gold, pred in ex if not gold]
    pass_through = (sum(1 for p in negs if not p) / len(negs)) if negs else 1.0
    # machine-readable copy so eval/run_eval.py can put Presidio in the same
    # combined table (docs/SPEC.md 11.4)
    with open(os.path.splitext(args.out)[0] + ".json", "w") as jf:
        json.dump({"test": args.test, "n": len(rows), "overall": [P, R, F],
                   "pass_through": pass_through,
                   "per_type": overlap["per_type"]}, jf, indent=1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write("# Presidio baseline\n\n")
        f.write(f"Test set: `{args.test}` ({len(rows):,} examples).\n\n")
        f.write(f"Overall (overlap): P={P:.3f} R={R:.3f} F1={F:.3f}\n\n")
        f.write(metrics.format_table("Presidio, overlap match", overlap) + "\n\n")
        f.write(metrics.format_table("Presidio, exact match", exact) + "\n")
    print(f"Presidio (overlap): P={P:.3f} R={R:.3f} F1={F:.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
