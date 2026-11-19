"""Evaluate the firewall on the held-out test set (docs/SPEC.md 11.1, 11.4).

Runs the REAL /redact code path (proxy.redactor, imported not re-implemented)
over data/pii_test.jsonl, in two configurations:
  - ForgeLM firewall: SLM + validator, falling back to regex on failure.
  - regex-fallback-only: engine forced off.
Reports span precision/recall/F1 (exact and overlap), per type and overall,
plus negative pass-through and fallback-trigger rate. Writes results/eval.md
(the Presidio column is filled by run_presidio.py, or marked pending).

Usage:
    # start the engine first for the SLM column:
    ./build/server --weights weights/model.bin --tokenizer weights/tokenizer.bin &
    python eval/run_eval.py --test data/pii_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import metrics
from proxy.engine_client import EngineClient
from proxy.redactor import redact_text, resolve_entities


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def pred_entities(text, engine):
    ents, used, _, _ = resolve_entities(text, engine)
    out = []
    for e in ents:
        if isinstance(e, dict):
            out.append((e["type"], e["start"], e["end"]))
        else:
            out.append((e.type, e.start, e.end))
    return out, used


def evaluate(rows, engine):
    ex, n_neg, n_pass, n_fallback = [], 0, 0, 0
    for row in rows:
        text = row["input"]
        gold = metrics.gold_entities(row)
        pred, used = pred_entities(text, engine)
        ex.append((gold, pred))
        if used == "fallback":
            n_fallback += 1
        if not row["spans"]:
            n_neg += 1
            # byte-identical pass-through check via the full redact path
            r = redact_text(text, engine)
            if r["redacted_text"] == text:
                n_pass += 1
    return {
        "overlap": metrics.score(ex, "overlap"),
        "exact": metrics.score(ex, "exact"),
        "n": len(rows), "n_neg": n_neg,
        "pass_through": n_pass / n_neg if n_neg else 1.0,
        "fallback_rate": n_fallback / len(rows) if rows else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/pii_test.jsonl")
    ap.add_argument("--engine-url", default=os.environ.get("ENGINE_URL",
                                                           "http://127.0.0.1:8080"))
    ap.add_argument("--out", default="results/eval.md")
    args = ap.parse_args()

    rows = load(args.test)
    engine = EngineClient(base_url=args.engine_url)
    slm_up = engine.health()
    print(f"test set: {len(rows):,} rows | engine {'UP' if slm_up else 'DOWN'} "
          f"at {args.engine_url}")

    firewall = evaluate(rows, engine if slm_up else None)
    fallback_only = evaluate(rows, None)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    lines = ["# Evaluation results", "",
             f"Test set: `{args.test}` ({len(rows):,} examples, held-out "
             f"template families only). Engine: "
             f"{'SLM up' if slm_up else 'SLM DOWN (firewall == fallback here)'}.",
             ""]
    fo = firewall["overlap"]["overall"]
    lines += [
        "## Headline (overlap match, overall)", "",
        "| system | precision | recall | F1 | neg pass-through | fallback rate |",
        "|--------|-----------|--------|----|------------------|---------------|",
        f"| ForgeLM firewall | {fo[0]:.3f} | {fo[1]:.3f} | {fo[2]:.3f} | "
        f"{firewall['pass_through']:.3f} | {firewall['fallback_rate']:.3f} |",
    ]
    foo = fallback_only["overlap"]["overall"]
    lines.append(f"| regex-fallback-only | {foo[0]:.3f} | {foo[1]:.3f} | "
                 f"{foo[2]:.3f} | {fallback_only['pass_through']:.3f} | 1.000 |")
    pj = os.path.join(os.path.dirname(args.out) or ".", "presidio.json")
    pres = None
    if os.path.exists(pj):
        with open(pj) as f:
            pres = json.load(f)
        if pres.get("test") != args.test:
            pres = None          # computed on a different test file: not comparable
    if pres:
        po = pres["overall"]
        lines.append(f"| Presidio (default recognizers) | {po[0]:.3f} | {po[1]:.3f} | "
                     f"{po[2]:.3f} | {pres['pass_through']:.3f} | n/a |")
    else:
        lines.append("| Presidio | not run on this test file "
                     "(python eval/run_presidio.py) |")
    lines += ["", metrics.format_table("ForgeLM firewall, overlap match",
                                       firewall["overlap"]),
              "", metrics.format_table("ForgeLM firewall, exact match",
                                       firewall["exact"]),
              "", metrics.format_table("regex-fallback-only, overlap match",
                                       fallback_only["overlap"]), ""]
    if pres:
        lines += ["Presidio per-type and exact-match tables: [presidio.md](presidio.md). "
                  "Indian-format breakdown (Aadhaar, Indian phones, PIN-code "
                  "addresses): [indian.md](indian.md). Latency: [latency.md](latency.md).", ""]
    lines += ["## Reproduce", "",
              "```bash",
              "cmake --build build -j",
              "./build/server --weights weights/model.bin "
              "--tokenizer weights/tokenizer.bin --port 8080 &",
              "python eval/run_presidio.py --test data/pii_test.jsonl   # first: feeds the table",
              "python eval/run_eval.py --test data/pii_test.jsonl",
              "python eval/run_indian.py",
              "python eval/run_latency.py",
              "```", ""]
    with open(args.out, "w") as f:
        f.write("\n".join(lines))

    print(f"\nForgeLM firewall (overlap): P={fo[0]:.3f} R={fo[1]:.3f} F1={fo[2]:.3f}")
    print(f"negative pass-through: {firewall['pass_through']:.3f} | "
          f"fallback rate: {firewall['fallback_rate']:.3f}")
    print(f"wrote {args.out}")

    # acceptance gate 1 (overlap): overall P,R >= 0.90 and per-type recall >= 0.85
    gate_ok = fo[0] >= 0.90 and fo[1] >= 0.90
    weak = [t for t in metrics.TYPES
            if firewall["overlap"]["support"][t] > 0
            and firewall["overlap"]["per_type"][t][1] < 0.85]
    print(f"gate 1 overall P>=.90 & R>=.90: {'PASS' if gate_ok else 'FAIL'}")
    if weak:
        print(f"per-type recall < 0.85: {weak}")


if __name__ == "__main__":
    main()
