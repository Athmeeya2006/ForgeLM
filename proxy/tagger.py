"""Tier 3 via the PII encoder (engine POST /tag): thresholds and filtering.

The engine returns spans [{start, end, type, score}] decoded at `min_prob`
(train/tagging.py documents the rule). Here each span is kept only if its
score clears the per-type threshold. Thresholds live in
configs/tag_thresholds.json, written by eval/tune_thresholds.py from the
VALIDATION splits only (recall first: missing PII is worse than over-masking).
Before tuning, the defaults keep every span the engine decodes at 0.5.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache

from .settings import settings

TYPES = ("NAME", "PHONE", "EMAIL", "ADDRESS", "ACCOUNT", "CARD", "SSN", "DOB", "ID")
DEFAULT = {"min_prob": 0.5, "per_type": {t: 0.0 for t in TYPES}}


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    per = {t: float(cfg.get("per_type", {}).get(t, 0.0)) for t in TYPES}
    return {"min_prob": float(cfg.get("min_prob", 0.5)), "per_type": per}


def thresholds() -> dict:
    path = settings.tag_thresholds
    try:
        return _load(path, os.path.getmtime(path))
    except (OSError, ValueError):
        return DEFAULT


def filter_spans(text: str, spans: list) -> list[dict]:
    """Validate and threshold engine spans -> entity dicts {type,start,end,value}.
    Malformed spans (bad offsets, unknown type) are dropped, never trusted."""
    th = thresholds()["per_type"]
    out = []
    n = len(text)
    for sp in spans:
        try:
            s, e, t, sc = int(sp["start"]), int(sp["end"]), str(sp["type"]), float(sp["score"])
        except (KeyError, TypeError, ValueError):
            continue
        if t not in th or not (0 <= s < e <= n) or sc < th[t]:
            continue
        out.append({"type": t, "start": s, "end": e, "value": text[s:e]})
    out.sort(key=lambda d: (d["start"], -d["end"]))
    kept, last = [], -1
    for d in out:            # engine spans never overlap; be defensive anyway
        if d["start"] >= last:
            kept.append(d)
            last = d["end"]
    return merge_adjacent(text, kept)


_GAP = {"NAME": re.compile(r"\s{1,3}"), "ADDRESS": re.compile(r"[\s,]{1,3}")}


def merge_adjacent(text: str, spans: list[dict]) -> list[dict]:
    """Join same-type spans separated only by a short gap: "Rohan" + "Ansari"
    (the training data labels first and last names separately, so the encoder
    can emit two B tags for one person) -> one NAME, so one person gets one
    stand-in. Addresses also join across ", " (street, city, postcode)."""
    out = []
    for d in spans:
        if out and out[-1]["type"] == d["type"] and d["type"] in _GAP and \
                _GAP[d["type"]].fullmatch(text[out[-1]["end"]:d["start"]]):
            p = out[-1]
            out[-1] = {"type": p["type"], "start": p["start"], "end": d["end"],
                       "value": text[p["start"]:d["end"]]}
        else:
            out.append(d)
    return out
