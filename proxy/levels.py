"""Redaction levels: map a level preset (or explicit type list) to the set of
PII types to mask, and render redacted text in a chosen style.

Levels let a user dial how aggressive the firewall is:
  1 Critical   - only unambiguous financial / government identifiers
  2 Standard   - + contact details (email, phone, date of birth)
  3 Aggressive - + names and addresses (everything)
"""

from __future__ import annotations

ALL_TYPES = ("NAME", "PHONE", "EMAIL", "ADDRESS", "ACCOUNT", "CARD", "SSN",
             "DOB", "ID")

LEVELS = {
    1: {"CARD", "SSN", "ID", "ACCOUNT"},
    2: {"CARD", "SSN", "ID", "ACCOUNT", "EMAIL", "PHONE", "DOB"},
    3: set(ALL_TYPES),
}
LEVEL_NAMES = {1: "Critical", 2: "Standard", 3: "Aggressive"}


def resolve_types(level: int | None, types: list | None) -> set:
    """Explicit `types` wins; else the level preset; else everything."""
    if types:
        return {t for t in types if t in ALL_TYPES}
    if level in LEVELS:
        return set(LEVELS[level])
    return set(ALL_TYPES)


def render(original: str, numbered_entities, style: str = "placeholder") -> str:
    """Render redacted text. `numbered_entities` have placeholder/start/end.
      placeholder -> reversible "[NAME_1]"
      block       -> irreversible unicode blocks sized to the original span
    """
    out, cursor = [], 0
    for e in numbered_entities:
        out.append(original[cursor:e["start"]])
        if style == "block":
            out.append("█" * max(3, e["end"] - e["start"]))
        else:
            out.append(e["placeholder"])
        cursor = e["end"]
    out.append(original[cursor:])
    return "".join(out)
