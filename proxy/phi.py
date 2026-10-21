"""HIPAA Safe Harbor identifiers beyond the core PII set (hipaa profile).

45 CFR 164.514(b)(2) lists 18 identifier classes. Names, addresses, phones,
emails, SSNs, account numbers, IPs, device ids and plates are already covered
by fallback.py / secrets.py. This module adds the rest that have a detectable
surface form:

  MRN          medical record numbers           (keyword-gated)
  HEALTH_PLAN  health plan beneficiary numbers  (keyword-gated + Medicare MBI)
  LICENSE      certificate / license numbers    (keyword-gated: DEA, NPI, ...)
  URL          web URLs
  DATE         dates more specific than a year  (numeric and month-name forms)
  ZIP          5-digit ZIP codes after a state or "ZIP"
  AGE          ages over 89 (Safe Harbor requires aggregating them)

Keyword gating keeps precision high: a bare 8-character code is only an MRN
when the text says so. Spans cover the identifier value, not the keyword, so
the redacted text still reads "MRN: [MRN_1]".
"""

from __future__ import annotations

import re

PHI_TYPES = ("MRN", "HEALTH_PLAN", "LICENSE", "URL", "DATE", "ZIP", "AGE")

_VAL = r"([A-Z0-9][A-Z0-9-]{3,18}[A-Z0-9])"

_MRN = re.compile(
    r"\b(?:MRN|Medical\s+Record(?:\s+(?:Number|No\.?|#))?|Patient\s+ID|"
    r"Chart\s+(?:Number|No\.?|#)|Hospital\s+(?:Number|No\.?|ID))"
    r"\s*[:#]?\s*" + _VAL, re.I)
_PLAN = re.compile(
    r"\b(?:Member\s+ID|Subscriber\s+ID|Policy\s+(?:Number|No\.?|#|ID)|"
    r"Health\s+Plan\s+(?:ID|Number|No\.?)|Beneficiary\s+(?:ID|Number|No\.?)|"
    r"Medicare\s+(?:ID|Number|No\.?)|Medicaid\s+(?:ID|Number|No\.?)|"
    r"Insurance\s+(?:ID|Number|No\.?)|Group\s+(?:Number|No\.?|#)|MBI|"
    r"ABHA(?:\s+(?:ID|Number))?)"
    r"\s*[:#]?\s*" + _VAL, re.I)
# Medicare Beneficiary Identifier: 11 chars, fixed letter/digit positions.
_L = "[AC-HJKMNP-RT-Y]"
_MBI = re.compile(r"\b[1-9]" + _L + "[" + _L[1:-1] + r"0-9]\d" + _L +
                  "[" + _L[1:-1] + r"0-9]\d" + _L + _L + r"\d{2}\b")
_LICENSE = re.compile(
    r"\b(?:DEA|NPI|License|Licence|Certificate|Registration|"
    r"Driver'?s\s+License|DL)\s*(?:Number|No\.?|#|ID)?\s*[:#]?\s*" + _VAL)
_URL = re.compile(r"\bhttps?://[^\s<>\"'()\[\]{}]+|\bwww\.[^\s<>\"'()\[\]{}]+",
                  re.I)
_MONTHS = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
           r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
           r"Nov(?:ember)?|Dec(?:ember)?)")
_DATE = re.compile(
    r"\b" + _MONTHS + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MONTHS + r"\.?(?:,?\s+\d{4})?\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b")
_ZIP = re.compile(r"(?:\b[A-Z]{2}\s+|\bZIP(?:\s+code)?\s*[:#]?\s*)"
                  r"(\d{5}(?:-\d{4})?)\b")
_AGE = re.compile(r"\b(?:age[d]?\s*[:=]?\s*)?(\d{2,3})(?=[\s-]*(?:years?|yrs?|y/?o)"
                  r"(?:[\s-]*old)?\b)|\bage[d]?\s*[:=]?\s*(\d{2,3})\b", re.I)


def _group_spans(regex, text, typ, group=1):
    for m in regex.finditer(text):
        g = group if m.lastindex and m.group(group) is not None else 0
        s, e = m.span(g)
        yield {"type": typ, "start": s, "end": e, "value": text[s:e]}


def detect(text: str, types=None) -> list:
    """PHI entities [{type,start,end,value}] for the requested types (default
    all of PHI_TYPES). Overlaps are resolved by the caller's merge."""
    want = set(types or PHI_TYPES)
    out = []
    if "URL" in want:
        out += [{"type": "URL", "start": m.start(),
                 "end": m.end() - len(m.group(0)) + len(m.group(0).rstrip(".,;:")),
                 "value": m.group(0).rstrip(".,;:")} for m in _URL.finditer(text)]
    if "MRN" in want:
        out += list(_group_spans(_MRN, text, "MRN"))
    if "HEALTH_PLAN" in want:
        out += list(_group_spans(_PLAN, text, "HEALTH_PLAN"))
        out += [{"type": "HEALTH_PLAN", "start": m.start(), "end": m.end(),
                 "value": m.group(0)} for m in _MBI.finditer(text)]
    if "LICENSE" in want:
        out += list(_group_spans(_LICENSE, text, "LICENSE"))
    if "DATE" in want:
        out += [{"type": "DATE", "start": m.start(), "end": m.end(),
                 "value": m.group(0)} for m in _DATE.finditer(text)]
    if "ZIP" in want:
        out += list(_group_spans(_ZIP, text, "ZIP"))
    if "AGE" in want:
        for m in _AGE.finditer(text):
            g = 1 if m.group(1) is not None else 2
            if int(m.group(g)) > 89:
                s, e = m.span(g)
                out.append({"type": "AGE", "start": s, "end": e,
                            "value": text[s:e]})
    out.sort(key=lambda e: (e["start"], -(e["end"] - e["start"])))
    return out
