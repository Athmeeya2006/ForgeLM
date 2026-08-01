"""Numbered placeholders, redacted text, and restore (CLAUDE.md 9.2).

Given the ordered entities recovered from the original text, assign numbered
placeholders per request (first distinct (type, value) gets index 1 for that
type; identical (type, value) reuse the same index), build the redacted text,
and provide a restore() that is the exact inverse.

Invariant (tested): restore(redacted, mapping) == original, for entities
produced by validator.validate on that original.
"""

from __future__ import annotations

import re


def _fields(e):
    if isinstance(e, dict):
        return e["type"], e["start"], e["end"], e["value"]
    return e.type, e.start, e.end, e.value


class Numberer:
    """Assigns numbered placeholders with state shared across texts.

    Used for a single /redact call (one text) and for /v1/chat/completions where
    the same (type, value) across several messages must reuse one placeholder.
    """

    def __init__(self):
        self._counters: dict[str, int] = {}
        self._seen: dict[tuple, str] = {}     # (type, value) -> placeholder
        self.mapping: dict[str, str] = {}

    def add(self, original: str, entities) -> tuple[str, list]:
        """Number `entities` (offsets into `original`), returning
        (redacted_text, numbered_entities). Updates self.mapping."""
        out, numbered, cursor = [], [], 0
        for e in entities:
            etype, start, end, value = _fields(e)
            key = (etype, value)
            placeholder = self._seen.get(key)
            if placeholder is None:
                self._counters[etype] = self._counters.get(etype, 0) + 1
                placeholder = f"[{etype}_{self._counters[etype]}]"
                self._seen[key] = placeholder
                self.mapping[placeholder] = value
            out.append(original[cursor:start])
            out.append(placeholder)
            cursor = end
            numbered.append({"placeholder": placeholder, "type": etype,
                             "start": start, "end": end})
        out.append(original[cursor:])
        return "".join(out), numbered


def build(original: str, entities) -> tuple[str, list, dict]:
    """Single-text numbering. Return (redacted_text, numbered_entities, mapping).
    Entities must be ordered by start and non-overlapping (validator guarantees).
    """
    n = Numberer()
    redacted, numbered = n.add(original, entities)
    return redacted, numbered, n.mapping


def restore(text: str, mapping: dict) -> str:
    """Replace every mapping key with its value in a single pass.

    Longest keys first so [NAME_12] is not shadowed by [NAME_1]. Unknown
    placeholders in `text` are left untouched.
    """
    # keys mapped to None (e.g. withheld secrets) are left in place, never
    # restored, so a redacted secret can not round-trip back into the text
    live = {k: v for k, v in mapping.items() if isinstance(v, str)}
    if not live:
        return text
    keys = sorted(live.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(k) for k in keys))
    return pattern.sub(lambda m: live[m.group(0)], text)
