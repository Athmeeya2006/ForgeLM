"""Audit log: what was redacted, when, under which policy. Never the values.

Compliance teams (DPDP, GDPR Art. 30, HIPAA 164.312(b)) need evidence that
personal data was masked before it left the machine. Each request appends one
JSON line to FIREWALL_AUDIT_LOG (off when unset):

  {"ts": "2026-10-22T10:01:02.123Z", "request_id": "...", "endpoint":
   "/v1/messages", "policy": {"profile": "dpdp", ...}, "engine": "slm",
   "counts": {"NAME": 2, "EMAIL": 1}, "values": [["NAME", "9f2c..."], ...],
   "blocked": [], "latency_ms": 41.3, "upstream_status": 200}

"values" holds keyed HMAC-SHA256 hashes (FIREWALL_HASH_KEY), so an auditor can
answer "was this customer's email ever sent upstream?" by hashing it with the
same key, while the log itself discloses nothing. Writes are line-atomic
(single write call under a lock, O_APPEND) so concurrent requests never
interleave partial lines.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import threading
import uuid

_lock = threading.Lock()


def _path() -> str | None:
    return os.environ.get("FIREWALL_AUDIT_LOG") or None


def enabled() -> bool:
    return _path() is not None


def new_request_id() -> str:
    return uuid.uuid4().hex


def record(endpoint: str, session=None, *, request_id: str | None = None,
           policy: dict | None = None, engine: str | None = None,
           counts: dict | None = None, value_hashes=None,
           blocked=None, latency_ms: float | None = None,
           upstream_status: int | None = None, extra: dict | None = None):
    """Append one audit event. Silently a no-op when auditing is off. An
    unwritable log path raises: losing audit evidence must be loud."""
    path = _path()
    if path is None:
        return
    if session is not None:
        counts = counts if counts is not None else dict(session.counts)
        value_hashes = value_hashes if value_hashes is not None else \
            list(session.value_hashes)
        blocked = blocked if blocked is not None else session.blocked_types
        engine = engine or session.engine_summary
        if policy is None and session.pol is not None:
            policy = session.pol.as_dict()
    event = {
        "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(
            timespec="milliseconds").replace("+00:00", "Z"),
        "request_id": request_id or new_request_id(),
        "endpoint": endpoint,
        "policy": policy,
        "engine": engine,
        "counts": counts or {},
        "values": [list(v) for v in (value_hashes or [])],
        "blocked": sorted(set(blocked or [])),
        "latency_ms": None if latency_ms is None else round(latency_ms, 1),
        "upstream_status": upstream_status,
    }
    if extra:
        event.update(extra)
    line = (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")
    with _lock:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
