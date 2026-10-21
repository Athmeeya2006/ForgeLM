"""Independent benchmark: ai4privacy/pii-masking-400k (validation, English).

results/eval.md uses our own held-out generator families, which the patterns
were written for. This script scores ForgeLM, regex-only and Presidio on data
built by someone else (different templates, formats and label scheme), so the
comparison does not depend on our generator. The dataset is US/GB English: it
says nothing about Indian formats (see results/indian.md for those).

Label mapping (gold -> category):
  GIVENNAME, SURNAME                   -> NAME
  TELEPHONENUM                         -> PHONE
  EMAIL                                -> EMAIL
  STREET, BUILDINGNUM, CITY, ZIPCODE   -> ADDRESS
  DATEOFBIRTH                          -> DOB
  SOCIALNUM                            -> SSN
  CREDITCARDNUMBER                     -> CARD
  ACCOUNTNUM                           -> ACCOUNT
  IDCARDNUM, TAXNUM, DRIVERLICENSENUM  -> ID
  PASSWORD                             -> PASSWORD
  USERNAME                             -> (not a target type of either system;
                                          counted only for precision)
Metrics, identical for every system:
  masked recall  - gold span overlapped by ANY predicted span (the value does
                   not leave the machine), per category and overall
  precision      - predicted spans that overlap ANY gold span (incl. USERNAME)

Rows are fetched once from the Hugging Face datasets-server JSON API and
cached in data/external/ (gitignored).

    ENGINE_URL=http://127.0.0.1:8081 python eval/run_external.py --n 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proxy.engine_client import EngineClient  # noqa: E402
from proxy.redactor import redact_text  # noqa: E402

DATASET = "ai4privacy/pii-masking-400k"
API = ("https://datasets-server.huggingface.co/rows?dataset={ds}&config=default"
       "&split=validation&offset={off}&length={n}")
CAT = {"GIVENNAME": "NAME", "SURNAME": "NAME", "TELEPHONENUM": "PHONE",
       "EMAIL": "EMAIL", "STREET": "ADDRESS", "BUILDINGNUM": "ADDRESS",
       "CITY": "ADDRESS", "ZIPCODE": "ADDRESS", "DATEOFBIRTH": "DOB",
       "SOCIALNUM": "SSN", "CREDITCARDNUMBER": "CARD", "ACCOUNTNUM": "ACCOUNT",
       "IDCARDNUM": "ID", "TAXNUM": "ID", "DRIVERLICENSENUM": "ID",
       "PASSWORD": "PASSWORD"}
ORDER = ["NAME", "PHONE", "EMAIL", "ADDRESS", "DOB", "SSN", "CARD", "ACCOUNT",
         "ID", "PASSWORD"]


def fetch(n: int, cache: str) -> list:
    if os.path.exists(cache):
        with open(cache) as f:
            rows = json.load(f)
        if len(rows) >= n:
            return rows[:n]
    rows, off = [], 0
    while len(rows) < n:
        with urllib.request.urlopen(API.format(ds=DATASET, off=off, n=100),
                                    timeout=60) as r:
            page = json.load(r)["rows"]
        if not page:
            break
        rows += [p["row"] for p in page if p["row"]["language"] == "en"]
        off += 100
    rows = rows[:n]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "w") as f:
        json.dump([{k: r[k] for k in ("uid", "locale", "source_text", "privacy_mask")}
                   for r in rows], f)
    return rows


def ov(a, b):
    return a[0] < b[1] and b[0] < a[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="results/external.md")
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rows = fetch(args.n, os.path.join(root, "data", "external",
                                      f"ai4privacy_400k_val_en_{args.n}.json"))

    engine = EngineClient(base_url=os.environ.get("ENGINE_URL", "http://127.0.0.1:8081"))
    up = engine.health()
    systems = {"ForgeLM firewall": lambda t: [(e["start"], e["end"]) for e in
                                              redact_text(t, engine if up else None)["entities"]],
               "regex-only": lambda t: [(e["start"], e["end"]) for e in
                                        redact_text(t, None)["entities"]]}
    try:
        from presidio_analyzer import AnalyzerEngine
        an = AnalyzerEngine()
        systems["Presidio"] = lambda t: [(x.start, x.end) for x in
                                         an.analyze(text=t, language="en")]
    except Exception as e:
        print(f"Presidio not run: {e}")

    rec = {s: {c: [0, 0] for c in ORDER} for s in systems}
    prec = {s: [0, 0] for s in systems}
    secs = {s: 0.0 for s in systems}
    for r in rows:
        text = r["source_text"]
        gold_all = [(m["start"], m["end"]) for m in r["privacy_mask"]]
        for s, fn in systems.items():
            t0 = time.perf_counter()
            pred = fn(text)
            secs[s] += time.perf_counter() - t0
            for p in pred:
                prec[s][1] += 1
                prec[s][0] += any(ov(p, g) for g in gold_all)
            for m in r["privacy_mask"]:
                c = CAT.get(m["label"])
                if not c:
                    continue
                rec[s][c][1] += 1
                rec[s][c][0] += any(ov((m["start"], m["end"]), p) for p in pred)

    names = list(systems)
    lines = ["# Independent benchmark: ai4privacy/pii-masking-400k", "",
             f"{len(rows):,} English validation rows (locales: "
             + ", ".join(sorted({r['locale'] for r in rows})) + "), fetched from the "
             "Hugging Face datasets-server API. Not produced by our generator. "
             f"ForgeLM SLM engine: {'up' if up else 'DOWN (fallback only)'}. "
             "Generated by `eval/run_external.py`.", "",
             "Masked recall per category (gold span overlapped by any redaction):", "",
             "| category | support | " + " | ".join(names) + " |",
             "|---|---|" + "---|" * len(names)]
    tot = {s: [0, 0] for s in names}
    for c in ORDER:
        n = rec[names[0]][c][1]
        if not n:
            continue
        for s in names:
            tot[s][0] += rec[s][c][0]
            tot[s][1] += rec[s][c][1]
        lines.append(f"| {c} | {n} | " + " | ".join(
            f"{rec[s][c][0] / n:.3f}" for s in names) + " |")
    lines.append(f"| **overall recall** | {tot[names[0]][1]} | " + " | ".join(
        f"**{tot[s][0] / tot[s][1]:.3f}**" for s in names) + " |")
    lines.append("| **precision** | | " + " | ".join(
        f"**{prec[s][0] / max(1, prec[s][1]):.3f}**" for s in names) + " |")
    lines += ["", "Mean time per row (ms): " + ", ".join(
        f"{s} {1000 * secs[s] / len(rows):.1f}" for s in names), "",
        "Reproduce: `ENGINE_URL=http://127.0.0.1:8081 python eval/run_external.py`.", ""]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
