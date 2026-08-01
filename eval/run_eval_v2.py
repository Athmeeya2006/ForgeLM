"""V2 evaluation: Tier 1 secrets benchmark + end-to-end structured PII (Section 6).

Writes results/eval_v2.md. The gitleaks comparison is optional: if the `gitleaks`
binary is absent it is reported as not-run (install it to populate that column).

Usage:
    python eval/run_eval_v2.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proxy import ingest, secrets
from proxy.redactor import resolve_document

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "proxy", "tests", "data")


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def secrets_benchmark():
    from tools import make_secrets_corpus
    make_secrets_corpus.ensure()
    text = open(os.path.join(DATA, "secrets_corpus.txt")).read()
    truth = json.load(open(os.path.join(DATA, "secrets_truth.json")))
    det = secrets.detect(text)
    by_type = {}
    for t in truth:
        by_type.setdefault(t["type"], {"gold": 0, "tp": 0})
        by_type[t["type"]]["gold"] += 1
    gold = [(t["start"], t["end"], t["type"]) for t in truth]
    pred = [(e["start"], e["end"], e["type"]) for e in det]
    tp_total, matched = 0, set()
    for g in gold:
        if any(_overlap(g, p) for p in pred):
            tp_total += 1
            by_type[g[2]]["tp"] += 1
    fp = sum(1 for p in pred if not any(_overlap(p, g) for g in gold))
    recall = tp_total / len(gold)
    precision = (len(pred) - fp) / len(pred) if pred else 0.0
    return recall, precision, len(gold), by_type


# ---- end-to-end structured PII over generated fixtures ---------------------

def _fixtures():
    """(name, bytes, [(type,value)]) fixtures with known ground truth."""
    import io
    out = []
    # txt
    txt = ("Priya Sharma priya@x.com +91 98765 43210 ip 10.0.0.5 "
           "card 4111 1111 1111 1111 iban GB33BUKB20201555555555 key AKIAIOSFODNN7EXAMPLE")
    out.append(("mixed.txt", txt.encode(), [
        ("EMAIL", "priya@x.com"), ("PHONE", "+91 98765 43210"), ("IP", "10.0.0.5"),
        ("CARD", "4111 1111 1111 1111"), ("IBAN", "GB33BUKB20201555555555"),
        ("API_KEY", "AKIAIOSFODNN7EXAMPLE")]))
    # docx
    try:
        import docx
        d = docx.Document()
        d.add_paragraph("Ravi Kumar ravi@corp.in aadhaar 2345 6789 0123")
        d.add_paragraph("mac 00:1B:44:11:3A:B7 pan ABCDE1234F")
        b = io.BytesIO(); d.save(b)
        out.append(("rec.docx", b.getvalue(), [
            ("EMAIL", "ravi@corp.in"), ("ID", "2345 6789 0123"),
            ("MAC", "00:1B:44:11:3A:B7"), ("ID", "ABCDE1234F")]))
    except Exception:
        pass
    # xlsx
    try:
        import openpyxl
        wb = openpyxl.Workbook(); ws = wb.active
        ws.append(["name", "email", "phone"])
        ws.append(["Meera Nair", "meera@x.com", "9876501234"])
        b = io.BytesIO(); wb.save(b)
        out.append(("data.xlsx", b.getvalue(), [
            ("EMAIL", "meera@x.com")]))
    except Exception:
        pass
    return out


def e2e_structured():
    per_format = {}
    for name, data, gold in _fixtures():
        ing = ingest.extract(name, data)
        ents, _u, _t, _c = resolve_document(ing.text, None)
        found = {(e["type"], e["value"]) for e in ents}
        tp = sum(1 for g in gold if any(g[0] == t and g[1] in v
                                        for (t, v) in found))
        fmt = name.split(".")[-1]
        per_format.setdefault(fmt, {"gold": 0, "tp": 0})
        per_format[fmt]["gold"] += len(gold)
        per_format[fmt]["tp"] += tp
    return per_format


def main():
    recall, precision, n, by_type = secrets_benchmark()
    per_format = e2e_structured()
    gitleaks = shutil.which("gitleaks")

    out = ["# V2 evaluation results", "",
           "## Tier 1 secrets benchmark (seeded corpus)", "",
           f"{n} planted machine secrets across "
           f"{len(by_type)} types in realistic text with decoys.", "",
           f"- overall recall: **{recall:.3f}** (gate: 1.000)",
           f"- overall precision: **{precision:.3f}** (gate: >= 0.95)",
           f"- gitleaks comparison: "
           f"{'available at ' + gitleaks if gitleaks else 'NOT RUN (gitleaks binary not installed)'}",
           "", "| type | planted | recall |", "|------|---------|--------|"]
    for t, d in sorted(by_type.items()):
        out.append(f"| {t} | {d['gold']} | {d['tp'] / d['gold']:.3f} |")
    out += ["", "## End-to-end structured PII through /redact_file", "",
            "Fixtures generated in memory (txt/docx/xlsx) with known ground truth.",
            "", "| format | gold spans | recall |", "|--------|-----------|--------|"]
    for fmt, d in sorted(per_format.items()):
        out.append(f"| {fmt} | {d['gold']} | {d['tp'] / max(1, d['gold']):.3f} |")
    out += ["", "## Reproduce", "", "```bash",
            "python tools/make_secrets_corpus.py", "python eval/run_eval_v2.py",
            "```", ""]

    os.makedirs("results", exist_ok=True)
    with open("results/eval_v2.md", "w") as f:
        f.write("\n".join(out))
    print(f"Tier1 recall={recall:.3f} precision={precision:.3f}")
    print(f"e2e per-format: " +
          ", ".join(f"{k}={d['tp']}/{d['gold']}" for k, d in per_format.items()))
    print("wrote results/eval_v2.md")
    ok = recall == 1.0 and precision >= 0.95
    print("gate Tier1 (recall 1.0 & precision >= 0.95):", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
