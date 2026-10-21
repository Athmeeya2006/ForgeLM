"""One redaction session: many texts, one consistent set of stand-ins.

A chat request has many messages, a log stream has many lines, a browser tab
has many pastes. Within a session the same (type, value) always gets the same
stand-in, so the upstream model sees a consistent world and restore() inverts
everything at once.

Styles:
  placeholder  [NAME_1]                      reversible via the mapping
  pseudonym    "Anita Rao"                   reversible, best answer quality
               (types without a fake keep a placeholder)
  hash         [EMAIL:3fa9c2b1]              keyed hash, stable across sessions
               and processes when FIREWALL_HASH_KEY is set: correlate log lines
               about the same user without ever storing who it is
  block        unicode blocks                irreversible
Tier 1 secrets always get a placeholder whose mapping value is withheld
(None) unless RETURN_SECRET_MAPPING is set.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets as _secrets
import threading
import time
from collections import Counter, OrderedDict

from . import mapping as mapping_mod
from . import policy as policy_mod
from .pseudonym import Pseudonymizer

_TIER1 = set(policy_mod.TIER1_TYPES)
HASH_KEY = os.environ.get("FIREWALL_HASH_KEY", "").encode() or \
    _secrets.token_bytes(32)


class Blocked(Exception):
    """A policy `block` type was found; the request must not be forwarded."""

    def __init__(self, types):
        self.types = sorted(set(types))
        super().__init__("blocked by policy: " + ", ".join(self.types))


def value_hash(value: str, n: int = 8) -> str:
    return hmac.new(HASH_KEY, value.encode("utf-8"),
                    hashlib.sha256).hexdigest()[:n]


class RedactionSession:
    def __init__(self, pol=None, engine=None, style: str | None = None):
        self.pol = pol
        self.engine = engine
        self.style = style or (pol.style if pol is not None else "placeholder")
        self.numberer = mapping_mod.Numberer()
        self.pseudo = Pseudonymizer()
        self.hash_map: dict[str, str] = {}
        self.counts: Counter = Counter()
        self.engines: set = set()
        self.validation_failures = 0
        self.blocked_types: list = []
        self.value_hashes: list = []      # (type, hash) for the audit log
        self.lock = threading.Lock()

    # ---- stand-in allocation -------------------------------------------
    def _secret_token(self, etype, value):
        tok = self.numberer.token(etype, value)
        if not policy_mod.RETURN_SECRET_MAPPING:
            self.numberer.mapping[tok] = None
        return tok

    def token(self, etype: str, value: str) -> str:
        if etype in _TIER1:
            return self._secret_token(etype, value)
        if self.style == "pseudonym":
            f = self.pseudo.get(etype, value)
            if f is not None:
                return f
        elif self.style == "hash":
            tok = f"[{etype}:{value_hash(value)}]"
            self.hash_map[tok] = value
            return tok
        elif self.style == "block":
            return "█" * max(3, len(value))
        return self.numberer.token(etype, value)

    def render(self, text: str, entities) -> tuple[str, list]:
        """Replace `entities` (ordered, non-overlapping, offsets into `text`)
        with stand-ins. Returns (redacted_text, numbered_entities)."""
        if self.style == "pseudonym":
            self.pseudo.add_context(text)
        out, numbered, cursor = [], [], 0
        for e in entities:
            etype, s, en, value = e["type"], e["start"], e["end"], e["value"]
            tok = self.token(etype, value)
            out.append(text[cursor:s])
            out.append(tok)
            cursor = en
            numbered.append({"placeholder": tok, "type": etype,
                             "start": s, "end": en})
            self.counts[etype] += 1
            self.value_hashes.append((etype, value_hash(value, 16)))
            if self.pol is not None and etype in self.pol.block:
                self.blocked_types.append(etype)
        out.append(text[cursor:])
        return "".join(out), numbered

    # ---- detection + render ---------------------------------------------
    def redact(self, text: str) -> str:
        """Detect and replace PII/secrets in `text`; returns redacted text."""
        from .redactor import resolve_any
        if not text:
            return text
        ents, used, _tiers, vfail = resolve_any(text, self.engine, self.pol)
        with self.lock:
            self.engines.add(used)
            if vfail:
                self.validation_failures += 1
            red, _numbered = self.render(text, ents)
        return red

    def redact_detailed(self, text: str) -> dict:
        from .redactor import resolve_any
        ents, used, tiers, vfail = resolve_any(text, self.engine, self.pol)
        with self.lock:
            self.engines.add(used)
            if vfail:
                self.validation_failures += 1
            red, numbered = self.render(text, ents)
        return {"redacted_text": red, "entities": numbered, "engine": used,
                "tiers": tiers, "validation_failed": vfail}

    def check_blocked(self):
        if self.blocked_types:
            raise Blocked(self.blocked_types)

    # ---- results ---------------------------------------------------------
    @property
    def mapping(self) -> dict:
        mp = dict(self.numberer.mapping)
        mp.update(self.pseudo.restore_mapping())
        mp.update(self.hash_map)
        return mp

    @property
    def entities_redacted(self) -> int:
        return sum(self.counts.values())

    @property
    def engine_summary(self) -> str:
        engs = set(self.engines)
        if not engs:
            return "none"
        return engs.pop() if len(engs) == 1 else "mixed"

    def restore(self, text: str) -> str:
        return mapping_mod.restore(text, self.mapping)


class SessionStore:
    """In-memory sessions keyed by a client-chosen id (browser tab, chat
    thread). Never written to disk; idle sessions expire after `ttl_s`, and
    the store is capped so a client cannot exhaust memory."""

    def __init__(self, ttl_s: float = 3600.0, cap: int = 1000):
        self.ttl_s = ttl_s
        self.cap = cap
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, sid: str, factory):
        now = time.monotonic()
        with self._lock:
            for k in [k for k, (t, _) in self._d.items() if now - t > self.ttl_s]:
                del self._d[k]
            hit = self._d.get(sid)
            if hit is not None:
                self._d[sid] = (now, hit[1])
                self._d.move_to_end(sid)
                return hit[1]
            s = factory()
            self._d[sid] = (now, s)
            while len(self._d) > self.cap:
                self._d.popitem(last=False)
            return s

    def peek(self, sid: str):
        """The live session for `sid`, or None (never creates one)."""
        now = time.monotonic()
        with self._lock:
            hit = self._d.get(sid)
            if hit is None or now - hit[0] > self.ttl_s:
                return None
            self._d[sid] = (now, hit[1])
            return hit[1]

    def drop(self, sid: str) -> bool:
        with self._lock:
            return self._d.pop(sid, None) is not None

    def __len__(self):
        return len(self._d)
