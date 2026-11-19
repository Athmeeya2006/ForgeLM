"""Neutralize special-token literals in user text before it reaches the model.

The redaction prompt is `<|input|>` + text + `<|redact|>`, and the engine turns
any exact special literal (`<|input|>`, `<|redact|>`, `<|endoftext|>`, ...) into
its single special id. Untrusted text containing one of those literals could
therefore change the model's framing (open a second input, end the input early,
or inject an end-of-text). See DECISIONS.md, "Special-token injection".

Fix: before building the prompt, insert a WORD JOINER (U+2060) between the `<`
and the `|` of every `<|name|>` literal. The result no longer matches any
special literal, so the engine encodes it as plain bytes. The model's output is
validated against the neutralized text, and every recovered span is mapped back
to offsets in the ORIGINAL text, so entities, the redacted text and restore are
always computed from the user's exact bytes. Nothing the model sees can leak
into the final output.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

JOINER = "⁠"
# `<|` that starts something shaped like a special literal. Broader than the
# current special set on purpose, so a tokenizer that adds a new special is
# covered without touching this file.
_LITERAL_START = re.compile(r"<\|(?=[A-Za-z0-9_]{1,32}\|>)")


@dataclass
class Neutralized:
    text: str                # what the model sees
    inserts: list[int]       # sorted indices in `text` holding an inserted JOINER

    def to_original(self, offset: int) -> int:
        """Map an offset in the neutralized text to the original text."""
        return offset - bisect.bisect_left(self.inserts, offset)

    @property
    def changed(self) -> bool:
        return bool(self.inserts)


def neutralize(text: str) -> Neutralized:
    out, inserts, cursor = [], [], 0
    for m in _LITERAL_START.finditer(text):
        i = m.start()
        out.append(text[cursor:i + 1])          # up to and including '<'
        inserts.append(i + 1 + len(inserts))    # JOINER position in the output
        out.append(JOINER)
        cursor = i + 1
    out.append(text[cursor:])
    return Neutralized("".join(out), inserts)


def map_entities(original: str, neu: Neutralized, entities: list) -> list:
    """Re-anchor validator entities (offsets into neu.text) onto `original`.
    Entities are validator.Entity objects; a span that maps to empty is
    dropped (it covered only inserted joiners)."""
    if not neu.changed:
        return entities
    out = []
    for e in entities:
        s, t = neu.to_original(e.start), neu.to_original(e.end)
        if t <= s:
            continue
        e.start, e.end, e.value = s, t, original[s:t]
        out.append(e)
    return out
