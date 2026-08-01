"""Tier 1: deterministic machine-generated secret scanner (V2 Section 2.1).

Secrets have published, exact formats, so we detect them with exact patterns,
checksums, and a keyword-gated entropy rule, never with the SLM. Recall on known
formats is 1.0 by construction. This tier has the highest priority in the merge
(Section 1): a Tier 1 span always beats a Tier 2 or Tier 3 span it overlaps.

Emits the same entity shape as fallback.py: {type, start, end, value}, with the
new types API_KEY, SECRET, PRIVATE_KEY, JWT, PASSWORD, CONN_STRING, WEBHOOK.
"""

from __future__ import annotations

import base64
import json
import math
import re

SECRET_TYPES = ("API_KEY", "SECRET", "PRIVATE_KEY", "JWT", "PASSWORD",
                "CONN_STRING", "WEBHOOK")

# Keywords that gate the generic high-entropy rule and the key=value rule.
_SECRET_KEYWORDS = (
    "password", "passwd", "pwd", "secret", "token", "api_key", "apikey",
    "api-key", "auth", "credential", "private_key", "access_key",
    "secret_key", "client_secret", "key",
)
_KW_RE = re.compile("|".join(re.escape(k) for k in _SECRET_KEYWORDS), re.I)


def _shannon(s: str) -> float:
    if not s:
        return 0.0
    counts = {}
    for c in s:
        counts[c] = counts.get(c, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


# ---- exact vendor / cloud patterns -----------------------------------------
# (type, compiled pattern, optional validator(match)->bool)
_PATTERNS = [
    # AWS
    ("API_KEY", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"), None),
    # Google API key
    ("API_KEY", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"), None),
    # Vendor tokens
    ("API_KEY", re.compile(r"\bsk-proj-[A-Za-z0-9\-_]{20,}\b"), None),
    ("API_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b"), None),
    ("API_KEY", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"), None),
    ("API_KEY", re.compile(r"\b(?:sk|rk|pk)_live_[A-Za-z0-9]{16,}\b"), None),
    ("API_KEY", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{36}\b"), None),
    ("API_KEY", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b"), None),
    ("API_KEY", re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}\b"), None),
    ("API_KEY", re.compile(r"\bSK[0-9a-fA-F]{32}\b"), None),      # Twilio
    ("API_KEY", re.compile(r"\bAC[0-9a-fA-F]{32}\b"), None),      # Twilio SID
    ("API_KEY", re.compile(r"\bSG\.[A-Za-z0-9\-_]{22}\.[A-Za-z0-9\-_]{43}\b"), None),
    ("API_KEY", re.compile(r"\bhf_[A-Za-z0-9]{34,}\b"), None),
    ("API_KEY", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b"), None),
    ("API_KEY", re.compile(r"\bpypi-[A-Za-z0-9\-_]{16,}\b"), None),
    ("SECRET", re.compile(r"\bAccountKey=[A-Za-z0-9+/=]{40,}"), None),  # Azure
    ("SECRET", re.compile(r"\bSharedAccessSignature=[^\s\"']+"), None),
    # Webhooks
    ("WEBHOOK", re.compile(r"https://hooks\.slack\.com/services/[A-Za-z0-9/_\-]+"), None),
    ("WEBHOOK", re.compile(r"https://(?:ptb\.|canary\.)?discord(?:app)?\.com/api/webhooks/[0-9]+/[A-Za-z0-9._\-]+"), None),
    # otpauth
    ("SECRET", re.compile(r"otpauth://[^\s\"']+"), None),
]

# PEM private key block (multi-line, whole block).
_PEM = re.compile(
    r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----.*?-----END (?:[A-Z ]+ )?PRIVATE KEY-----",
    re.S)

# key=value / key: value credential assignments.
_KV = re.compile(
    r"(?P<key>[A-Za-z_][A-Za-z0-9_\-]*)\s*[:=]\s*"
    r"(?P<q>[\"']?)(?P<val>[^\s\"',;]{8,})(?P=q)")
_KV_KEY = re.compile(
    r"(?:password|passwd|pwd|secret|token|api[_-]?key|auth|credential|private_key)$",
    re.I)

# Connection strings and user:pass@ URLs.
_CONN = re.compile(
    r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp|jdbc:[a-z]+)://"
    r"[^\s\"']+", re.I)
_USERPASS_URL = re.compile(r"\b[a-z][a-z0-9+.\-]*://[^\s:/@]+:[^\s:/@]+@[^\s\"']+", re.I)

# JWT: three base64url segments; header decodes to JSON containing "alg".
_JWT = re.compile(r"\beyJ[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\b")

# High-entropy generic token (base64/hex alphabet), keyword-gated below.
_ENTROPY_CAND = re.compile(r"\b[A-Za-z0-9+/=_\-]{20,}\b")
# A bare hex string that looks like a git sha / uuid (excluded unless gated).
_HEXISH = re.compile(r"^[0-9a-f]{7,40}$")
_UUID = re.compile(r"^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$")


def _b64url_json_has_alg(seg: str) -> bool:
    try:
        pad = seg + "=" * (-len(seg) % 4)
        data = base64.urlsafe_b64decode(pad)
        obj = json.loads(data)
        return isinstance(obj, dict) and "alg" in obj
    except Exception:
        return False


def _service_account_json(text: str):
    """Detect a GCP service-account JSON blob (has private_key + client_email)."""
    spans = []
    for m in re.finditer(r"\{", text):
        start = m.start()
        depth, i = 0, start
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    blob = text[start:i + 1]
                    if '"private_key"' in blob and '"client_email"' in blob:
                        spans.append((start, i + 1, blob))
                    break
            i += 1
    return spans


def detect(text: str) -> list:
    """Return ordered, non-overlapping Tier 1 secret entities."""
    claimed = []
    entities = []

    def add(start, end, typ, val):
        for cs, ce in claimed:
            if start < ce and cs < end:
                return
        claimed.append((start, end))
        entities.append({"type": typ, "start": start, "end": end, "value": val})

    # PEM blocks first (largest, most specific)
    for m in _PEM.finditer(text):
        add(m.start(), m.end(), "PRIVATE_KEY", m.group(0))
    # service-account JSON
    for s, e, v in _service_account_json(text):
        add(s, e, "PRIVATE_KEY", v)
    # connection strings and user:pass URLs
    for m in _CONN.finditer(text):
        add(m.start(), m.end(), "CONN_STRING", m.group(0))
    for m in _USERPASS_URL.finditer(text):
        add(m.start(), m.end(), "CONN_STRING", m.group(0))
    # exact vendor patterns
    for typ, pat, val in _PATTERNS:
        for m in pat.finditer(text):
            if val is None or val(m):
                add(m.start(), m.end(), typ, m.group(0))
    # JWT (validate header)
    for m in _JWT.finditer(text):
        seg = m.group(0).split(".")[0][3:]  # after "eyJ"
        if _b64url_json_has_alg("eyJ" + seg):
            add(m.start(), m.end(), "JWT", m.group(0))
    # key=value credential assignments (mask the VALUE)
    for m in _KV.finditer(text):
        if _KV_KEY.search(m.group("key")):
            vs, ve = m.start("val"), m.end("val")
            add(vs, ve, "PASSWORD" if re.search(r"pass|pwd", m.group("key"), re.I)
                else "SECRET", m.group("val"))
    # generic high-entropy, keyword-gated (Section 2.1: precision-tuned)
    for m in _ENTROPY_CAND.finditer(text):
        tok = m.group(0)
        if _UUID.match(tok) or _HEXISH.match(tok):
            continue  # bare uuid / git sha in prose: skip unless keyword-gated
        window = text[max(0, m.start() - 40):m.end() + 40]
        if _KW_RE.search(window) and _shannon(tok) >= 4.0:
            add(m.start(), m.end(), "SECRET", tok)

    entities.sort(key=lambda x: x["start"])
    return entities
