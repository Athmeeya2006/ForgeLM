"""Indian-format PII: ForgeLM vs regex-only vs Presidio on the same spans.

The per-type table in results/eval.md mixes Indian and Western formats inside
ID and PHONE. This script isolates the gold spans of the held-out test set that
are Indian BY FORMAT and scores each system on exactly those spans:

  AADHAAR  dddd dddd dddd                        (gold type ID)
  PAN      AAAAA9999A                            (gold type ID)
  IFSC     AAAA0XXXXXX                           (gold type ID)
  PHONE_IN +91 / 0 / bare 10-digit starting 6-9  (gold type PHONE)
  ADDR_PIN address containing a 6-digit PIN      (gold type ADDRESS)

Two recall numbers per category:
  typed   - a predicted span of the CORRECT type overlaps the gold span
            (the same rule as eval/metrics.py "overlap")
  masked  - ANY predicted span overlaps it, whatever its type: the value would
            not leave the machine (the privacy-relevant number)

ForgeLM runs the real redaction path (proxy.redactor.redact_text, imported,
not re-implemented); regex-only is the same call with no engine. Presidio uses
its default recognizers with en_core_web_lg.

    ENGINE_URL=http://127.0.0.1:8081 python eval/run_indian.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proxy.engine_client import EngineClient  # noqa: E402
from proxy.redactor import redact_text  # noqa: E402

PRESIDIO_MAP = {
    "PERSON": "NAME", "PHONE_NUMBER": "PHONE", "EMAIL_ADDRESS": "EMAIL",
    "LOCATION": "ADDRESS", "CREDIT_CARD": "CARD", "US_SSN": "SSN",
    "DATE_TIME": "DOB", "US_BANK_NUMBER": "ACCOUNT", "IN_AADHAAR": "ID",
    "IN_PAN": "ID", "IN_VEHICLE_REGISTRATION": "ID", "IN_VOTER": "ID",
    "IN_PASSPORT": "ID",
}

CATS = ("AADHAAR", "PAN", "IFSC", "PHONE_IN", "ADDR_PIN")


def indian_category(span: dict) -> str | None:
    t, v = span["type"], span["text"].strip()
    if t == "ID":
        if re.fullmatch(r"\d{4}\s\d{4}\s\d{4}", v):
            return "AADHAAR"
        if re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", v):
            return "PAN"
        if re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", v):
            return "IFSC"
    if t == "PHONE":
        d = re.sub(r"\D", "", v)
        if (v.startswith("+91") and len(d) == 12) or \
                (len(d) == 11 and d[0] == "0" and d[1] in "6789") or \
                (len(d) == 10 and d[0] in "6789"):
            return "PHONE_IN"
    if t == "ADDRESS" and re.search(r"(?<!\d)\d{6}(?!\d)", v):
        return "ADDR_PIN"
    return None


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/pii_test.jsonl")
    ap.add_argument("--out", default="results/indian.md")
    args = ap.parse_args()

    rows = [json.loads(x) for x in open(args.test, encoding="utf-8")]
    rows = [r for r in rows if any(indian_category(s) for s in r["spans"])]

    engine = EngineClient(base_url=os.environ.get("ENGINE_URL", "http://127.0.0.1:8081"))
    engine_up = engine.health()
    try:
        from presidio_analyzer import AnalyzerEngine
        analyzer = AnalyzerEngine()
    except Exception as e:      # not installed: say so, never invent numbers
        analyzer = None
        presidio_err = f"{type(e).__name__}: {e}"

    systems = ["ForgeLM firewall", "regex-only"] + (["Presidio"] if analyzer else [])
    stats = {s: {c: [0, 0, 0] for c in CATS} for s in systems}   # typed, masked, total
    secs = {s: 0.0 for s in systems}

    for r in rows:
        text = r["input"]
        preds = {}
        t0 = time.perf_counter()
        out = redact_text(text, engine if engine_up else None)
        secs["ForgeLM firewall"] += time.perf_counter() - t0
        preds["ForgeLM firewall"] = [(e["start"], e["end"], e["type"]) for e in out["entities"]]
        t0 = time.perf_counter()
        out = redact_text(text, None)
        secs["regex-only"] += time.perf_counter() - t0
        preds["regex-only"] = [(e["start"], e["end"], e["type"]) for e in out["entities"]]
        if analyzer:
            t0 = time.perf_counter()
            res = analyzer.analyze(text=text, language="en")
            secs["Presidio"] += time.perf_counter() - t0
            preds["Presidio"] = [(x.start, x.end, PRESIDIO_MAP.get(x.entity_type, x.entity_type))
                                 for x in res]
        for s in r["spans"]:
            cat = indian_category(s)
            if not cat:
                continue
            g = (s["start"], s["start"] + len(s["text"]))
            for sysname in systems:
                st = stats[sysname][cat]
                st[2] += 1
                hits = [p for p in preds[sysname] if overlaps(g, p)]
                st[1] += bool(hits)
                st[0] += any(p[2] == s["type"] for p in hits)

    lines = ["# Indian-format PII: ForgeLM vs regex-only vs Presidio", "",
             f"Test set: `{args.test}`, the {len(rows):,} held-out examples that contain "
             "at least one Indian-format identifier. Generated by `eval/run_indian.py`.",
             f"ForgeLM SLM engine: {'up' if engine_up else 'DOWN (fallback only)'}."
             + ("" if analyzer else f" Presidio: NOT RUN ({presidio_err})."), "",
             "Recall per category, `typed` (correct type overlaps) / `masked` "
             "(any redaction overlaps, i.e. the value does not leave the machine).", "",
             "| category | support | " + " | ".join(systems) + " |",
             "|---|---|" + "---|" * len(systems)]
    tot = {s: [0, 0, 0] for s in systems}
    for c in CATS:
        n = stats[systems[0]][c][2]
        if not n:
            continue
        cells = []
        for s in systems:
            ty, ma, nn = stats[s][c]
            for i, v in enumerate((ty, ma, nn)):
                tot[s][i] += v
            cells.append(f"{ty / nn:.3f} / {ma / nn:.3f}")
        lines.append(f"| {c} | {n} | " + " | ".join(cells) + " |")
    lines.append(f"| **all Indian** | {tot[systems[0]][2]} | " + " | ".join(
        f"**{tot[s][0] / tot[s][2]:.3f} / {tot[s][1] / tot[s][2]:.3f}**" for s in systems) + " |")
    lines += ["", "Mean time per example (ms): " + ", ".join(
        f"{s} {1000 * secs[s] / len(rows):.1f}" for s in systems), "",
        "Reproduce: start forge-engine, then "
        "`ENGINE_URL=http://127.0.0.1:8081 python eval/run_indian.py`.", ""]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
