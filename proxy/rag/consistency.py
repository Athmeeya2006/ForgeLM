"""Cross-text consistency for RAG: one person, one stand-in, everywhere.

Detection runs per text, so on its own "Priya Sharma" (chunk 1), "P. Sharma"
(chunk 2), "Ms Sharma" (the question) and "priya" (chunk 3) would get four
different stand-ins, or a variant the detector missed would leak. Three steps
fix that for one RAG request:

1. propagate(): every detected value (4+ chars) is masked wherever it occurs in
   ANY of the request's texts, and the first and last name of every detected
   multi-word NAME are masked as whole words (case-insensitive) everywhere.
2. canonical_names(): unambiguous name variants map to one canonical full
   name: same tokens in any order or case ("Sharma, Priya"); initial + surname
   ("P. Sharma"); title + surname or surname alone ("Ms Sharma"); first name
   alone ("priya"). A variant that fits two different people stays separate.
3. lenient_restore(): the upstream model may paraphrase a placeholder
   ("NAME_1", "[name 1]", "[NAME-1]"); all of those restore.
"""

from __future__ import annotations

import re

TITLES = {"mr", "mrs", "ms", "miss", "dr", "prof", "shri", "smt", "sir", "madam", "mx"}


def _tokens(name: str) -> list[str]:
    toks = [t for t in re.split(r"[\s,.]+", name.lower()) if t]
    return [t for t in toks if t not in TITLES]


def canonical_names(values: list[str]) -> dict[str, str]:
    """value -> canonical value for NAME values (identity when no match)."""
    full = []
    for v in values:
        t = _tokens(v)
        if len(t) >= 2 and len(t[0]) > 1 and v not in full:
            full.append(v)
    # one canonical per distinct token set
    canon, seen = [], {}
    for v in full:
        key = frozenset(_tokens(v))
        if key not in seen:
            seen[key] = v
            canon.append(v)
    out = {}
    for v in values:
        t = _tokens(v)
        key = frozenset(t)
        if key in seen:
            out[v] = seen[key]
            continue
        cands = []
        for c in canon:
            ct = _tokens(c)
            first, last = ct[0], ct[-1]
            if len(t) == 2 and len(t[0]) == 1 and t[0] == first[0] and t[1] == last:
                cands.append(c)                      # P. Sharma
            elif len(t) == 1 and t[0] in (first, last):
                cands.append(c)                      # Sharma / priya / Ms Sharma
        out[v] = cands[0] if len(cands) == 1 else v
    return out


def propagate(texts: list[str], ents: list[list[dict]]) -> list[list[dict]]:
    """Add entities for every occurrence of an already-detected value (and of
    known people's first/last names) in every text. Existing spans win."""
    known: dict[str, str] = {}
    words: dict[str, str] = {}
    for es in ents:
        for e in es:
            if len(e["value"]) >= 4:
                known.setdefault(e["value"], e["type"])
            if e["type"] == "NAME":
                t = _tokens(e["value"])
                if len(t) >= 2:
                    for w in (t[0], t[-1]):
                        if len(w) >= 3:
                            words.setdefault(w, e["type"])
    out = []
    for text, es in zip(texts, ents):
        spans = [(e["start"], e["end"]) for e in es]
        extra = []

        def free(s, e):
            return not any(s < b and a < e for a, b in spans + [(x["start"], x["end"]) for x in extra])

        for v, typ in sorted(known.items(), key=lambda kv: -len(kv[0])):
            i = text.find(v)
            while i >= 0:
                if free(i, i + len(v)):
                    extra.append({"type": typ, "start": i, "end": i + len(v), "value": v})
                i = text.find(v, i + 1)
        for w, typ in words.items():
            for m in re.finditer(r"(?<![A-Za-z])" + re.escape(w) + r"(?![A-Za-z])", text, re.I):
                if free(m.start(), m.end()):
                    extra.append({"type": typ, "start": m.start(), "end": m.end(),
                                  "value": m.group(0)})
        merged = sorted(list(es) + extra, key=lambda e: e["start"])
        out.append(merged)
    return out


def lenient_restore(text: str, mapping: dict) -> str:
    """Restore exact keys first (longest first), then paraphrased forms of
    [TYPE_N] placeholders."""
    from .. import mapping as mapping_mod
    out = mapping_mod.restore(text, mapping)
    for key, val in mapping.items():
        if val is None:
            continue
        m = re.fullmatch(r"\[([A-Z_]+?)_(\d+)\]", key)
        if not m:
            continue
        typ, n = m.group(1), m.group(2)
        core = re.escape(typ).replace("_", "[ _-]?") + r"[ _-]" + n + r"(?!\d)"
        # bracketed with inner spaces ("[ name 1 ]"), or a bare word ("NAME_1")
        pat = re.compile(r"\[\s*" + core + r"\s*\]|(?<![A-Za-z0-9])" + core, re.I)
        out = pat.sub(lambda _m: val, out)
    return out
