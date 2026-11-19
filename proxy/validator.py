"""Validate and align model output against the original text (docs/SPEC.md 9.1).

The SLM is asked to echo the input with PII spans replaced by BARE typed
placeholders (`[NAME]`, `[PHONE]`, ...). We never trust that output blindly: we
re-derive each masked span's exact location in the ORIGINAL text by an anchored
greedy alignment, and reject anything that does not line up perfectly. A
rejected output triggers the regex fallback, so a hallucinating model can never
silently corrupt or drop text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TYPES = ("NAME", "PHONE", "EMAIL", "ADDRESS", "ACCOUNT", "CARD", "SSN", "DOB", "ID")
# Bare placeholder the model emits, e.g. "[NAME]". Capturing so re.split keeps them.
_PLACEHOLDER = re.compile(r"(\[(?:" + "|".join(TYPES) + r")\])")
# Any bracketed all-caps token, used to detect unknown placeholder types.
_ANY_BRACKET = re.compile(r"\[[A-Z][A-Z_]*\]")
_MAX_SPAN = 100


@dataclass
class Entity:
    type: str
    start: int      # offset into the ORIGINAL text
    end: int
    value: str


@dataclass
class ValidationResult:
    ok: bool
    entities: list          # list[Entity] when ok
    reason: str = ""        # why it was rejected


def _type_of(placeholder: str) -> str:
    return placeholder[1:-1]


def validate(original: str, model_output: str) -> ValidationResult:
    """Align model_output to original; return recovered entities or a reason."""
    S, R = original, model_output

    if S and not R:
        return ValidationResult(False, [], "empty model output")

    # Unknown placeholder type anywhere in R (e.g. the model invented [FOO]).
    for m in _ANY_BRACKET.finditer(R):
        if _type_of(m.group(0)) not in TYPES:
            return ValidationResult(False, [], f"unknown placeholder {m.group(0)}")

    parts = _PLACEHOLDER.split(R)   # [L0, P1, L1, P2, ..., Ln]
    literals = parts[0::2]
    placeholders = parts[1::2]
    n = len(placeholders)

    if n == 0:
        # No placeholders: the model claims there was no PII. Accept only if it
        # reproduced the input exactly (otherwise it silently altered text).
        if R == S:
            return ValidationResult(True, [])
        return ValidationResult(False, [], "no placeholders but output != input")

    if not S.startswith(literals[0]):
        return ValidationResult(False, [], "leading literal does not match")

    entities: list[Entity] = []
    c = len(literals[0])
    for i in range(n):
        ptype = _type_of(placeholders[i])
        next_lit = literals[i + 1]
        is_last = (i == n - 1)

        if next_lit == "":
            if not is_last:
                # consecutive placeholders (empty separating literal): ambiguous
                return ValidationResult(False, [], "adjacent placeholders")
            span_start, span_end = c, len(S)
            c = len(S)
        else:
            at = S.find(next_lit, c)
            if at < 0:
                return ValidationResult(False, [], "literal not found in original")
            span_start, span_end = c, at
            c = at + len(next_lit)

        value = S[span_start:span_end]
        if len(value) == 0:
            return ValidationResult(False, [], "empty recovered span")
        if len(value) > _MAX_SPAN:
            return ValidationResult(False, [], "recovered span too long")
        if _ANY_BRACKET.search(value):
            return ValidationResult(False, [], "recovered span contains a placeholder")
        entities.append(Entity(ptype, span_start, span_end, value))

    if c != len(S):
        return ValidationResult(False, [], "alignment did not consume all of original")

    return ValidationResult(True, entities)
