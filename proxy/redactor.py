"""Core redaction pipeline, shared by the HTTP API and the eval harness.

This is the single implementation of the /redact logic (CLAUDE.md 11.1 requires
eval to import it, not re-implement it): call the SLM, validate its output
against the original, and on any failure (invalid output, engine unreachable, or
timeout) fall back to the regex detector. Then number the entities and build the
redacted text and mapping.
"""

from __future__ import annotations

from . import chunker, fallback, levels, mapping, policy as policy_mod, secrets
from .engine_client import EngineClient, EngineError
from .validator import validate

_TIER1 = set(policy_mod.TIER1_TYPES)
_TIER2 = set(policy_mod.TIER2_TYPES)
_TIER3 = set(policy_mod.TIER3_TYPES)


def _entity_type(e):
    return e["type"] if isinstance(e, dict) else e.type


def _to_dict(e) -> dict:
    if isinstance(e, dict):
        return e
    return {"type": e.type, "start": e.start, "end": e.end, "value": e.value}


def _merge(layers) -> list:
    """Merge entity layers by priority (layers[0] highest). On overlap the
    higher-priority span wins; adjacent same-type spans are NOT merged."""
    claimed, out = [], []
    for layer in layers:
        for e in layer:
            e = _to_dict(e)
            s, en = e["start"], e["end"]
            if any(s < ce and cs < en for cs, ce in claimed):
                continue
            claimed.append((s, en))
            out.append(e)
    out.sort(key=lambda e: e["start"])
    return out


def resolve_all(text: str, engine, pol=None):
    """Full layered detection (Tier 1 secrets > Tier 2/3 PII > keyword terms),
    filtered by policy. Returns (entities, engine_used, tiers, vfail, eerr)."""
    tier1 = secrets.detect(text)
    pii, used, vfail, eerr = resolve_entities(text, engine)
    layers = [tier1, [_to_dict(e) for e in pii]]
    if pol is not None and (pol.allows("HEALTH") or pol.allows("CUSTOM")):
        layers.append(policy_mod.detect_terms(text))
    merged = _merge(layers)
    if pol is not None:
        merged = [e for e in merged if e["type"] in pol.types]
    tiers = {
        "secret": sum(1 for e in merged if e["type"] in _TIER1),
        "structured": sum(1 for e in merged if e["type"] in _TIER2),
        "contextual": sum(1 for e in merged if e["type"] in _TIER3),
    }
    return merged, used, tiers, vfail, eerr


def resolve_entities(text: str, engine: EngineClient | None):
    """Get PII entities for `text` via the SLM (validated) or the fallback.

    Returns (entities, engine_used, validation_failed, engine_error). Entities
    are ordered, non-overlapping, with offsets into `text`, NOT yet numbered.
    """
    validation_failed = False
    engine_error = False

    if engine is not None:
        try:
            raw = engine.redact_raw(text)
            res = validate(text, raw)
            if res.ok:
                return res.entities, "slm", False, False
            validation_failed = True
        except EngineError:
            engine_error = True

    return fallback.detect(text), "fallback", validation_failed, engine_error


def _null_secret_mappings(numbered, mp):
    """Fail-closed: unless RETURN_SECRET_MAPPING, Tier 1 secret originals are
    withheld from the mapping (set to None) so they can never round-trip."""
    if policy_mod.RETURN_SECRET_MAPPING:
        return
    for e in numbered:
        if e["type"] in _TIER1:
            mp[e["placeholder"]] = None


def resolve_document(text: str, engine, pol=None):
    """Layered detection for a whole document: Tier 1 secrets and Tier 2
    structured regex run on the FULL text (no boundary misses); Tier 3 (SLM
    contextual names/addresses) runs per chunk with offsets mapped back. Returns
    (entities, engine_used, tiers, chunks)."""
    tier1 = secrets.detect(text)
    structured = fallback.detect(text, include_names=False)
    tier3, engines = [], set()
    chunks = chunker.chunk_text(text)
    for chunk, off in chunks:
        if not chunk.strip():
            continue
        ents, used, _v, _e = resolve_entities(chunk, engine)
        engines.add(used)
        for e in ents:
            d = _to_dict(e)
            if d["type"] in _TIER3:
                tier3.append({"type": d["type"], "start": d["start"] + off,
                              "end": d["end"] + off, "value": d["value"]})
    layers = [tier1, structured, tier3]
    if pol is not None and (pol.allows("HEALTH") or pol.allows("CUSTOM")):
        layers.append(policy_mod.detect_terms(text))
    merged = _merge(layers)
    if pol is not None:
        merged = [e for e in merged if e["type"] in pol.types]
    tiers = {
        "secret": sum(1 for e in merged if e["type"] in _TIER1),
        "structured": sum(1 for e in merged if e["type"] in _TIER2),
        "contextual": sum(1 for e in merged if e["type"] in _TIER3),
    }
    used = ("slm" if not engines else engines.pop() if len(engines) == 1
            else "mixed")
    return merged, used, tiers, len(chunks)


def redact_document(text: str, engine, pol=None, style: str = "placeholder"):
    """Redact a whole (possibly long) document. Returns the redact_text shape
    plus 'chunks' and per-entity offsets into the full text."""
    entities, used, tiers, n_chunks = resolve_document(text, engine, pol)
    redacted, numbered, mp = mapping.build(text, entities)
    _null_secret_mappings(numbered, mp)
    if style != "placeholder":
        redacted = levels.render(text, numbered, style)
    return {"redacted_text": redacted, "entities": numbered, "mapping": mp,
            "engine": used, "tiers": tiers, "chunks": n_chunks}


def redact_text(text: str, engine: EngineClient | None,
                allowed_types=None, style: str = "placeholder", pol=None) -> dict:
    """Redact one text with full layered detection. Returns:
        {redacted_text, entities:[{placeholder,type,start,end}], mapping,
         engine, tiers, validation_failed, engine_error}
    Offsets are into the ORIGINAL text. `pol` (policy.Policy) selects types;
    `allowed_types` is a legacy level filter (intersected with the policy);
    `style` is "placeholder" or "block".
    """
    entities, used, tiers, vfail, eerr = resolve_all(text, engine, pol)
    if allowed_types is not None:
        entities = [e for e in entities if _entity_type(e) in allowed_types]
    redacted, numbered, mp = mapping.build(text, entities)
    _null_secret_mappings(numbered, mp)
    if style != "placeholder":
        redacted = levels.render(text, numbered, style)
    return {
        "redacted_text": redacted,
        "entities": numbered,
        "mapping": mp,
        "engine": used,
        "tiers": tiers,
        "validation_failed": vfail,
        "engine_error": eerr,
    }
