"""Core redaction pipeline, shared by the HTTP API, the CLI and the eval harness.

This is the single implementation of the /redact logic (docs/SPEC.md 11.1 requires
eval to import it, not re-implement it): call the SLM, validate its output
against the original, and on any failure (invalid output, engine unreachable, or
timeout) fall back to the regex detector. Then number the entities and build the
redacted text and mapping.

Detection layers, highest priority first (a higher layer wins an overlap):
  1. Tier 1 secrets (secrets.py)
  2. Tier 2/3 PII: SLM (validated) or regex fallback
  3. HIPAA identifiers (phi.py), when the policy asks for them
  4. quasi-identifiers (quasi.py), when the policy asks for them
  5. health / organisation keyword terms
Then the policy filters types and drops allowlisted values.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

from . import (chunker, fallback, levels, mapping, phi, policy as policy_mod,
               quasi, secrets)
from . import tagger
from .engine_client import EngineClient, EngineError, NoTagger
from .settings import settings
from .specials import map_entities, neutralize
from .validator import validate

_TIER1 = set(policy_mod.TIER1_TYPES)
_TIER2 = set(policy_mod.TIER2_TYPES)
_TIER3 = set(policy_mod.TIER3_TYPES)
_PHI = set(phi.PHI_TYPES)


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
            if en <= s or any(s < ce and cs < en for cs, ce in claimed):
                continue
            claimed.append((s, en))
            out.append(e)
    out.sort(key=lambda e: e["start"])
    return out


_PHI_KEYED = {"MRN", "HEALTH_PLAN", "LICENSE"}


def _policy_layers(text: str, pol) -> tuple[list, list]:
    """Optional layers the policy turns on, as (high, low) priority lists.

    High (beats the PII layer): organisation custom terms (explicit config)
    and keyword-gated PHI ("MRN: A1234567" is an MRN, not a passport number).
    Low (loses to PII): URL/DATE/ZIP/AGE, so a full street address is never
    broken up by its ZIP code; quasi-identifiers; health keywords."""
    if pol is None:
        return [], []
    high, low = [], []
    if pol.custom_terms and pol.allows("CUSTOM"):
        high.append(policy_mod.detect_terms(text, pol.custom_terms, health=False))
    want_phi = pol.types & _PHI
    if want_phi & _PHI_KEYED:
        high.append(phi.detect(text, want_phi & _PHI_KEYED))
    if want_phi - _PHI_KEYED:
        low.append(phi.detect(text, want_phi - _PHI_KEYED))
    if pol.allows("QUASI"):
        low.append(quasi.detect(text))
    if pol.allows("HEALTH"):
        low.append(policy_mod.detect_terms(text, None, health=True))
    return high, low


def _finish(layers, pol) -> tuple[list, dict]:
    merged = _merge(layers)
    if pol is not None:
        merged = [e for e in merged
                  if e["type"] in pol.types and not pol.allowlisted(e["value"])]
    tiers = {
        "secret": sum(1 for e in merged if e["type"] in _TIER1),
        "structured": sum(1 for e in merged if e["type"] in _TIER2 or
                          e["type"] in _PHI),
        "contextual": sum(1 for e in merged if e["type"] in _TIER3 or
                          e["type"] == "QUASI"),
    }
    return merged, tiers


def _needs_slm(pol) -> bool:
    """The SLM's unique job is Tier 3 (names, addresses). A policy that wants
    neither (secrets_only, coding) skips it: faster, and no model guessing
    inside source code."""
    return pol is None or bool(pol.types & _TIER3)


def resolve_all(text: str, engine, pol=None):
    """Full layered detection on a text that fits one SLM call, filtered by
    policy. Returns (entities, engine_used, tiers, vfail, eerr)."""
    tier1 = secrets.detect(text)
    eng = engine if _needs_slm(pol) else None
    pii, used, vfail, eerr = resolve_entities(text, eng)
    if eng is None and engine is not None:
        used = "regex"
    high, low = _policy_layers(text, pol)
    layers = [tier1] + high + [[_to_dict(e) for e in pii]] + low
    merged, tiers = _finish(layers, pol)
    return merged, used, tiers, vfail, eerr


def _tag_entities(text: str, engine: EngineClient) -> list:
    """Tier 3 via the encoder: structured regex (Tier 2) first so it keeps
    priority on overlap, then the encoder's thresholded spans."""
    th = tagger.thresholds()
    spans = tagger.filter_spans(text, engine.tag(text, th["min_prob"]))
    return _merge([fallback.detect(text, include_names=False), spans])


def resolve_entities(text: str, engine: EngineClient | None):
    """Get PII entities for `text` via the model or the regex fallback.

    Tier 3 mode (settings.tier3_mode): "auto"/"tag" use the encoder (POST
    /tag); "generate" (and "auto" when the engine has no encoder) uses the
    generative SLM, whose output is validated before it is trusted.

    Returns (entities, engine_used, validation_failed, engine_error). Entities
    are ordered, non-overlapping, with offsets into `text`, NOT yet numbered.
    """
    validation_failed = False
    engine_error = False
    mode = settings.tier3_mode

    if engine is not None and mode in ("auto", "tag"):
        try:
            return _tag_entities(text, engine), "slm", False, False
        except NoTagger:
            if mode == "tag":
                engine_error = True
                engine = None
        except EngineError:
            engine_error = True
            engine = None

    if engine is not None:
        try:
            # special-token literals in user text must never become special ids
            neu = neutralize(text)
            raw = engine.redact_raw(neu.text)
            res = validate(neu.text, raw)
            if res.ok:
                return map_entities(text, neu, res.entities), "slm", False, False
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
    if _needs_slm(pol):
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
    else:
        engines.add("regex")
    high, low = _policy_layers(text, pol)
    layers = [tier1] + high + [structured, tier3] + low
    merged, tiers = _finish(layers, pol)
    used = ("slm" if not engines else engines.pop() if len(engines) == 1
            else "mixed")
    return merged, used, tiers, len(chunks)


# ---- cached dispatch (chat proxies re-send the whole history every turn) ----

class _LRU:
    def __init__(self, cap: int):
        self.cap = cap
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, k):
        with self._lock:
            v = self._d.get(k)
            if v is None:
                self.misses += 1
                return None
            self._d.move_to_end(k)
            self.hits += 1
            return v

    def put(self, k, v):
        with self._lock:
            self._d[k] = v
            self._d.move_to_end(k)
            while len(self._d) > self.cap:
                self._d.popitem(last=False)

    def clear(self):
        with self._lock:
            self._d.clear()
            self.hits = self.misses = 0


CACHE = _LRU(4096)


def resolve_any(text: str, engine, pol=None):
    """Detection for text of any length: one SLM call when it fits the model
    context, chunked document mode otherwise. Results are cached by content
    hash and policy, so the unchanged history of a long chat costs nothing on
    the next turn. Results produced while the engine was unreachable are not
    cached (they would outlive the outage). Returns (entities, engine_used,
    tiers, validation_failed)."""
    key = (hashlib.sha256(text.encode("utf-8")).digest(),
           pol.cache_key() if pol is not None else None,
           engine is None)
    hit = CACHE.get(key)
    if hit is not None:
        return hit
    if chunker.count_tokens(text) <= chunker.CHUNK_TOKENS:
        ents, used, tiers, vfail, eerr = resolve_all(text, engine, pol)
    else:
        ents, used, tiers, _n = resolve_document(text, engine, pol)
        vfail, eerr = False, False
    if not eerr:
        CACHE.put(key, (ents, used, tiers, vfail))
    return ents, used, tiers, vfail


def redact_document(text: str, engine, pol=None, style: str = "placeholder"):
    """Redact a whole (possibly long) document. Returns the redact_text shape
    plus 'chunks' and per-entity offsets into the full text."""
    entities, used, tiers, n_chunks = resolve_document(text, engine, pol)
    if style in ("pseudonym", "hash"):
        from .session import RedactionSession
        s = RedactionSession(pol, engine, style=style)
        redacted, numbered = s.render(text, entities)
        return {"redacted_text": redacted, "entities": numbered,
                "mapping": s.mapping, "engine": used, "tiers": tiers,
                "chunks": n_chunks}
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
    `style` is "placeholder", "pseudonym", "hash" or "block".
    """
    entities, used, tiers, vfail, eerr = resolve_all(text, engine, pol)
    if allowed_types is not None:
        entities = [e for e in entities if _entity_type(e) in allowed_types]
    if style in ("pseudonym", "hash"):
        from .session import RedactionSession
        s = RedactionSession(pol, engine, style=style)
        redacted, numbered = s.render(text, entities)
        mp = s.mapping
    else:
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
