"""Span-level scoring shared by the eval scripts (docs/SPEC.md 11).

Gold and predicted entities are lists of (type, start, end). We score under two
regimes: exact (identical start, end, type) and overlap (any character overlap
with the correct type). Reports precision, recall, F1 per type and overall, plus
negative pass-through rate.
"""

from __future__ import annotations

TYPES = ("NAME", "PHONE", "EMAIL", "ADDRESS", "ACCOUNT", "CARD", "SSN", "DOB", "ID")


def _overlap(a, b) -> bool:
    return a[1] < b[2] and b[1] < a[2] and a[0] == b[0]


def _exact(a, b) -> bool:
    return a[0] == b[0] and a[1] == b[1] and a[2] == b[2]


def score(examples, match="overlap") -> dict:
    """examples: list of (gold_entities, pred_entities), each entity (type,start,end).
    Returns per-type and overall precision/recall/F1 counts."""
    eq = _exact if match == "exact" else _overlap
    tp = {t: 0 for t in TYPES}
    fp = {t: 0 for t in TYPES}
    fn = {t: 0 for t in TYPES}

    for gold, pred in examples:
        matched_g = set()
        matched_p = set()
        for pi, p in enumerate(pred):
            for gi, g in enumerate(gold):
                if gi in matched_g:
                    continue
                if eq(p, g):
                    matched_g.add(gi)
                    matched_p.add(pi)
                    tp[p[0]] += 1
                    break
        for pi, p in enumerate(pred):
            if pi not in matched_p:
                fp[p[0]] += 1
        for gi, g in enumerate(gold):
            if gi not in matched_g:
                fn[g[0]] += 1

    def prf(t):
        p = tp[t] / (tp[t] + fp[t]) if (tp[t] + fp[t]) else 0.0
        r = tp[t] / (tp[t] + fn[t]) if (tp[t] + fn[t]) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return p, r, f

    per_type = {t: prf(t) for t in TYPES}
    TP, FP, FN = sum(tp.values()), sum(fp.values()), sum(fn.values())
    P = TP / (TP + FP) if (TP + FP) else 0.0
    R = TP / (TP + FN) if (TP + FN) else 0.0
    F = 2 * P * R / (P + R) if (P + R) else 0.0
    return {"per_type": per_type, "overall": (P, R, F),
            "counts": {"tp": TP, "fp": FP, "fn": FN},
            "support": {t: tp[t] + fn[t] for t in TYPES}}


def gold_entities(row) -> list:
    return [(s["type"], s["start"], s["start"] + len(s["text"]))
            for s in row["spans"]]


def format_table(name, result) -> str:
    lines = [f"### {name}", "",
             "| type | precision | recall | F1 | support |",
             "|------|-----------|--------|----|---------|"]
    for t in TYPES:
        p, r, f = result["per_type"][t]
        sup = result["support"][t]
        lines.append(f"| {t} | {p:.3f} | {r:.3f} | {f:.3f} | {sup} |")
    P, R, F = result["overall"]
    lines.append(f"| **overall** | **{P:.3f}** | **{R:.3f}** | **{F:.3f}** | "
                 f"{sum(result['support'].values())} |")
    return "\n".join(lines)
