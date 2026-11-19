"""Deterministic regex PII detector (docs/SPEC.md 9.3).

Used when the SLM output fails validation, or the engine is unreachable or times
out. Emits the same entity structure as validator (list of {type, start, end,
value}) so numbering, mapping, and restore are shared with the SLM path.

Detectors run most-specific first; a match is kept only if it does not overlap
an already-claimed span. This keeps output non-overlapping and ordered.
"""

from __future__ import annotations

import re

# Each detector: (type, compiled_regex, optional validator(match)->bool)


def _luhn_ok(digits: str) -> bool:
    ds = [int(c) for c in digits if c.isdigit()]
    if len(ds) != 16:
        return False
    total, alt = 0, False
    for d in reversed(ds):
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_IFSC = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD = re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b")
_AADHAAR = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")
_ADDR_US = re.compile(
    r"\b\d{1,5}\s+[A-Z][A-Za-z]+\s+"
    r"(?:St|Ave|Rd|Blvd|Ln|Dr|Way|Ct|Pl|Ter)\.?,?\s*"
    r"[A-Z][A-Za-z]+,?\s*[A-Z]{2}\s*\d{5}")
_ADDR_IN = re.compile(r"\b\d{1,4},\s*[A-Za-z0-9 ]+?,\s*[A-Za-z]+\s+\d{6}\b")
# digit lookarounds: a phone never starts or ends inside a longer digit run
# (order ids, timestamps), which previously yielded "[PHONE_1]2"
_PHONE = re.compile(
    r"(?<![\d])(?:(?:\+?91[-\s]?)?0?[6-9]\d{4}[-\s]?\d{5}"          # Indian 10-digit
    r"|(?:\+?1[-\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})(?![\d])")  # US
_DOB = re.compile(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b")
_ACCOUNT = re.compile(r"\b\d{9,12}\b")
# a number explicitly introduced as an account is an account, even when its
# shape (10 digits) would also pass for a phone; runs before PHONE
_ACCOUNT_KW = re.compile(
    r"\b(?:a/c|acct|account)(?:\s+(?:no|num|number|#))?\.?\s*[:#]?\s*"
    r"(\d{9,18})(?!\d)", re.I)
_NAME = re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b")
# Capitalized words that are NOT names but often start sentences or precede one,
# so the best-effort bigram detector does not grab "Contact Priya" etc.
_NAME_STOP = {
    "Contact", "Please", "Dear", "Hi", "Hello", "Hey", "Thanks", "Thank",
    "Regards", "The", "This", "That", "From", "To", "Call", "Email", "Mail",
    "Reach", "Note", "Ship", "Send", "Wire", "Verify", "Update", "Add",
    "Kindly", "Urgent", "Support", "New", "For", "Per", "Our", "Your", "My",
    "We", "It", "As", "On", "In", "At", "Reminder", "Attn", "Subject",
    "Fraud", "Alert", "Patient", "Applicant", "Employee", "Customer",
    "Dr", "Mr", "Mrs", "Ms", "Mx", "Prof", "Pt", "Sir", "Smt", "Shri", "Sri",
    "Later", "Today", "Yesterday", "Tomorrow", "Also", "Then", "When", "If",
    "Order", "Ticket", "Invoice", "Account", "Loan", "Meeting", "January",
    "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "Monday", "Tuesday",
    "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
}


_CAPWORD = re.compile(r"[A-Z][a-z]+")


def _name_matches(text):
    """Yield (start, end, "First Last") for consecutive capitalized-word pairs,
    skipping a leading stop-word (so "Contact Priya Sharma" still yields
    "Priya Sharma", not "Contact Priya")."""
    toks = list(_CAPWORD.finditer(text))
    i = 0
    while i < len(toks) - 1:
        a, b = toks[i], toks[i + 1]
        if a.group(0) in _NAME_STOP:
            i += 1
            continue
        if b.start() == a.end() + 1 and text[a.end()] == " ":
            yield a.start(), b.end(), text[a.start():b.end()]
            i += 2
        else:
            i += 1


# ---- Tier 2 additions (V2 Section 2.2): rigid-format identifiers ----------
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
# IPv6 needs all 8 groups or a "::" compression: a bare "10:00:01" (a log
# timestamp) or "12:30" is never an address
_H = r"[0-9A-Fa-f]{1,4}"
_IPV6 = re.compile(
    r"(?<![\w:])(?:"
    r"(?:" + _H + r":){7}" + _H +
    r"|(?:" + _H + r":){1,7}:(?:" + _H + r"(?::" + _H + r"){0,5})?"
    r"|::(?:" + _H + r"(?::" + _H + r"){0,6})"
    r")(?![\w:])")
_MAC = re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")
_IMEI = re.compile(r"\b\d{15}\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
_SWIFT = re.compile(r"\b[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b")
_UPI = re.compile(r"\b[A-Za-z0-9.\-_]{2,}@(?:oksbi|okhdfcbank|okicici|okaxis|"
                  r"ybl|ibl|axl|paytm|apl|upi|hdfcbank|icici|sbi|axl)\b")
_BTC = re.compile(r"\b(?:[13][a-km-zA-HJ-NP-Z1-9]{25,34}|bc1[a-z0-9]{25,62})\b")
_ETH = re.compile(r"\b0x[0-9a-fA-F]{40}\b")
_GPS = re.compile(r"[-+]?\d{1,3}\.\d{3,},\s*[-+]?\d{1,3}\.\d{3,}")
_PLATE = re.compile(r"\b[A-Z]{2}[ -]?\d{1,2}[ -]?[A-Z]{1,2}[ -]?\d{1,4}\b")
_PASSPORT = re.compile(r"\b[A-PR-WYa-pr-wy][0-9]{7}\b")


def _octets_ok(m) -> bool:
    return all(0 <= int(o) <= 255 for o in m.group(0).split("."))


def _imei_ok(m) -> bool:
    return _luhn_ok_generic(m.group(0))


def _luhn_ok_generic(digits: str) -> bool:
    ds = [int(c) for c in digits if c.isdigit()]
    total, alt = 0, False
    for d in reversed(ds):
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def _iban_ok(m) -> bool:
    s = m.group(0)
    rearranged = s[4:] + s[:4]
    num = "".join(str(int(c, 36)) if c.isalpha() else c for c in rearranged)
    try:
        return int(num) % 97 == 1
    except ValueError:
        return False


def _find_group(regex, text, group=1):
    for m in regex.finditer(text):
        yield m.start(group), m.end(group), m.group(group)


def _find(regex, text, extra=None):
    for m in regex.finditer(text):
        if extra is None or extra(m):
            yield m.start(), m.end(), m.group(0)


def detect(text: str, include_names: bool = True) -> list:
    """Return ordered, non-overlapping entities [{type,start,end,value}].
    With include_names=False, the best-effort NAME pass is skipped (used for the
    Tier 2 structured-only sweep over full document text, names come from the
    per-chunk SLM instead)."""
    claimed = []          # list of (start, end)
    entities = []

    def overlaps(s, e):
        for cs, ce in claimed:
            if s < ce and cs < e:
                return True
        return False

    # (type, iterator of (start,end,value)); most specific first
    passes = [
        ("EMAIL", _find(_EMAIL, text)),
        ("ID", _find(_IFSC, text)),
        ("ID", _find(_PAN, text)),
        ("SSN", _find(_SSN, text)),
        ("CARD", _find(_CARD, text, lambda m: _luhn_ok(m.group(0)))),
        ("ID", _find(_AADHAAR, text)),
        ("IBAN", _find(_IBAN, text, _iban_ok)),
        ("CRYPTO", _find(_ETH, text)),
        ("CRYPTO", _find(_BTC, text)),
        ("UPI", _find(_UPI, text)),
        ("MAC", _find(_MAC, text)),
        ("DEVICE_ID", _find(_IMEI, text, _imei_ok)),
        ("GPS", _find(_GPS, text)),
        ("IP", _find(_IPV4, text, _octets_ok)),
        ("IP", _find(_IPV6, text)),
        ("PASSPORT", _find(_PASSPORT, text)),
        ("ADDRESS", _find(_ADDR_US, text)),
        ("ADDRESS", _find(_ADDR_IN, text)),
        ("ACCOUNT", _find_group(_ACCOUNT_KW, text)),
        ("PHONE", _find(_PHONE, text)),
        ("DOB", _find(_DOB, text)),
        ("PLATE", _find(_PLATE, text)),
        ("ACCOUNT", _find(_ACCOUNT, text)),
    ]
    if include_names:
        passes.append(("NAME", _name_matches(text)))
    for etype, it in passes:
        for s, e, val in it:
            if not overlaps(s, e):
                claimed.append((s, e))
                entities.append({"type": etype, "start": s, "end": e, "value": val})

    entities.sort(key=lambda x: x["start"])
    return entities
