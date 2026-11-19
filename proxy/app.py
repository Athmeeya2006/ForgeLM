"""ForgeLM privacy firewall: FastAPI app (docs/SPEC.md 10).

Endpoints: /health, /redact, /restore, /v1/chat/completions, /metrics.
All errors use the shape {"error": {"code","message"}}. The latency-critical
token generation lives in the C++ forge-engine; this process owns validation,
numbering, restore, fallback, upstream forwarding, and metrics.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections import defaultdict, deque

import os

import httpx
from fastapi import FastAPI, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from . import audit, ingest, levels, mapping, policy as policy_mod
from .engine_client import EngineClient
from .errors import STATUS as _STATUS, err
from .redactor import CACHE, redact_document, redact_text
from .session import RedactionSession, SessionStore, value_hash
from .settings import settings

__version__ = "1.0.0"

app = FastAPI(title="ForgeLM Privacy Firewall", version=__version__)
engine = None if settings.demo else EngineClient()
sessions = SessionStore(ttl_s=settings.session_ttl_s)


# --------------------------- error helpers ---------------------------------

@app.exception_handler(RequestValidationError)
def _on_validation(_: Request, exc: RequestValidationError):
    return err("invalid_request", "malformed request body")


@app.exception_handler(Exception)
def _on_unhandled(_: Request, exc: Exception):
    # never echo exception text: it can contain the very values being redacted
    return err("internal", f"internal error ({type(exc).__name__})")


# ------------------------------- metrics -----------------------------------

class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.endpoint = defaultdict(int)
        self.engine_used = defaultdict(int)     # slm / fallback
        self.validation_failures = 0
        self.redact_latencies = deque(maxlen=1000)
        self.entities = defaultdict(int)          # type -> count, all surfaces
        self.chat_requests = 0

    def hit(self, endpoint: str):
        with self._lock:
            self.endpoint[endpoint] += 1

    def redact(self, latency_ms: float, engine_used: str, vfail: bool):
        with self._lock:
            self.engine_used[engine_used] += 1
            if vfail:
                self.validation_failures += 1
            self.redact_latencies.append(latency_ms)

    def chat(self, session):
        with self._lock:
            self.chat_requests += 1
            for t, n in session.counts.items():
                self.entities[t] += n
            for e in session.engines:
                self.engine_used[e] += 1
            self.validation_failures += session.validation_failures

    def snapshot(self) -> dict:
        with self._lock:
            lat = sorted(self.redact_latencies)
            def pct(p):
                if not lat:
                    return 0.0
                k = min(len(lat) - 1, int(round(p / 100 * (len(lat) - 1))))
                return round(lat[k], 2)
            return {
                "requests": dict(self.endpoint),
                "engine": dict(self.engine_used),
                "validation_failures": self.validation_failures,
                "redact_latency_ms": {"p50": pct(50), "p95": pct(95),
                                      "count": len(lat)},
                "entities_by_type": dict(self.entities),
                "chat_requests": self.chat_requests,
                "cache": {"hits": CACHE.hits, "misses": CACHE.misses},
            }


metrics = Metrics()


def _too_large(text: str) -> bool:
    return len(text.encode("utf-8")) > settings.max_input_bytes


# ------------------------------- routes ------------------------------------

_UI_PATH = os.path.join(os.path.dirname(__file__), "static", "index.html")


@app.get("/", response_class=HTMLResponse)
def ui():
    metrics.hit("/")
    try:
        with open(_UI_PATH, encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        return HTMLResponse("<h1>ForgeLM Privacy Firewall</h1>"
                            "<p>UI file missing.</p>")


@app.get("/health")
def health():
    metrics.hit("/health")
    up = engine.health() if engine is not None else False
    return {"status": "ok", "engine": "up" if up else "down",
            "model_loaded": up, "version": __version__, "demo": settings.demo,
            "policy": {"profile": policy_mod.DEFAULTS.profile,
                       "style": policy_mod.DEFAULTS.style,
                       "source": policy_mod.DEFAULTS.source},
            "audit": audit.enabled()}


def _counts(entities) -> dict:
    counts = {}
    for e in entities:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
    return counts


def _do_redact(text: str, pol, level=None, types=None, style="placeholder",
               session_id=None) -> dict:
    allowed = levels.resolve_types(level, types) if (level or types) else None
    t0 = time.perf_counter()
    if session_id:
        # one consistent set of stand-ins across calls (a browser tab, a
        # chat thread); the mapping lives only in this process's memory
        if allowed is not None:
            pol = dataclasses.replace(pol, types=pol.types & allowed)
        sess = sessions.get(session_id,
                            lambda: RedactionSession(pol, engine, style=style))
        with sess.lock:
            sess.pol, sess.style = pol, style
        result = sess.redact_detailed(text)
        result["mapping"] = sess.mapping
    else:
        result = redact_text(text, engine, allowed_types=allowed, style=style,
                             pol=pol)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    metrics.redact(latency_ms, result["engine"], result["validation_failed"])
    counts = _counts(result["entities"])
    blocked = sorted({e["type"] for e in result["entities"]
                      if e["type"] in pol.block})
    audit.record("/redact", policy=pol.as_dict(), engine=result["engine"],
                 counts=counts, blocked=blocked, latency_ms=latency_ms,
                 value_hashes=[(e["type"],
                                value_hash(text[e["start"]:e["end"]], 16))
                               for e in result["entities"]])
    out = {
        "redacted_text": result["redacted_text"],
        "entities": result["entities"],
        "mapping": result["mapping"],
        "engine": result["engine"],
        "tiers": result["tiers"],
        "counts": counts,
        "policy_effective": pol.as_dict(),
        "latency_ms": round(latency_ms, 1),
    }
    if blocked:
        out["blocked"] = blocked
    if session_id:
        out["session_id"] = session_id
    return out


@app.post("/redact")
async def redact(request: Request):
    metrics.hit("/redact")
    try:
        body = await request.json()
    except Exception:
        return err("invalid_request", "body must be JSON")
    if not isinstance(body, dict) or not isinstance(body.get("text"), str):
        return err("invalid_request", "field 'text' (string) is required")
    text = body["text"]
    if _too_large(text):
        return err("payload_too_large",
                   f"input exceeds {settings.max_input_bytes // 1024} KB")
    if not text.strip():
        return err("invalid_request", "text is empty")
    sid = body.get("session_id") if not settings.demo else None
    if sid is not None and (not isinstance(sid, str) or not 0 < len(sid) <= 128):
        return err("invalid_request", "session_id must be a string of 1-128 chars")
    try:
        pol = policy_mod.parse(body.get("policy"))
    except policy_mod.PolicyError as e:
        return err("invalid_request", str(e))
    style = body.get("style") or pol.style
    if style not in policy_mod.STYLES:
        return err("invalid_request", f"unknown style {style!r}")
    return await run_in_threadpool(_do_redact, text, pol, body.get("level"),
                                   body.get("types"), style, sid)


@app.delete("/session/{session_id}")
def drop_session(session_id: str):
    """Forget a session's mapping now instead of waiting for the TTL."""
    metrics.hit("/session")
    return {"dropped": sessions.drop(session_id)}


@app.get("/policies")
def policies():
    metrics.hit("/policies")
    return {
        "profiles": {name: sorted(t) for name, t in policy_mod.PROFILES.items()},
        "types": list(policy_mod.ALL_TYPES),
        "tiers": {"secret": list(policy_mod.TIER1_TYPES),
                  "structured": list(policy_mod.TIER2_TYPES),
                  "contextual": list(policy_mod.TIER3_TYPES),
                  "keyword": list(policy_mod.KEYWORD_TYPES),
                  "phi": list(policy_mod.PHI_TYPES),
                  "quasi": list(policy_mod.QUASI_TYPES)},
        "styles": list(policy_mod.STYLES),
        "return_secret_mapping": policy_mod.RETURN_SECRET_MAPPING,
    }


@app.post("/redact_file")
async def redact_file(file: UploadFile, style: str = "placeholder",
                      profile: str = "standard"):
    """Redact an uploaded file (PDF/DOCX/PPTX/XLSX/text/image/zip). The upload
    is processed entirely in memory and never stored on disk. Long documents are
    chunked for the SLM; Tier 1/2 detection runs on the full text."""
    metrics.hit("/redact_file")
    data = await file.read()
    try:
        pol = policy_mod.parse({"profile": profile})
    except policy_mod.PolicyError as e:
        return err("invalid_request", str(e))
    try:
        ing = ingest.extract(file.filename or "", data)
    except ingest.IngestError as e:
        status = _STATUS.get(e.code, 400)
        if e.code == "unsupported_media_type":
            status = 415
        elif e.code == "archive_limits_exceeded":
            status = 400
        return err(e.code, e.message, status)
    del data   # do not keep the raw bytes around
    if not ing.text.strip():
        return err("invalid_request", "no extractable text in file")

    t0 = time.perf_counter()
    result = redact_document(ing.text, engine, pol=pol, style=style)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    metrics.redact(latency_ms, result["engine"], False)

    # tag each entity with page number and body/metadata source
    entities = []
    for e in result["entities"]:
        entities.append({**e, "page": ing.page_at(e["start"]),
                         "source": ing.source_at(e["start"])})
    counts = {}
    for e in entities:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
    return {
        "filename": os.path.basename(file.filename or "document"),
        "detected_type": ing.detected_type,
        "redacted_text": result["redacted_text"],
        "entities": entities,
        "mapping": result["mapping"],
        "counts": counts,
        "tiers": result["tiers"],
        "stats": {**ing.stats, "chunks": result["chunks"],
                  "chars": len(ing.text), "warnings": ing.warnings},
        "policy_effective": pol.as_dict(),
        "latency_ms": round(latency_ms, 1),
    }


@app.post("/restore")
async def restore_endpoint(request: Request):
    metrics.hit("/restore")
    try:
        body = await request.json()
    except Exception:
        return err("invalid_request", "body must be JSON")
    if isinstance(body, dict) and isinstance(body.get("text"), str) and \
            isinstance(body.get("session_id"), str) and "mapping" not in body:
        sess = sessions.peek(body["session_id"])
        if sess is None:
            return err("not_found", "unknown or expired session_id")
        return {"restored_text": sess.restore(body["text"])}
    if not isinstance(body, dict) or not isinstance(body.get("text"), str) \
            or not isinstance(body.get("mapping"), dict):
        return err("invalid_request", "fields 'text' (string) and 'mapping' (object) required")
    mp = body["mapping"]
    for k, v in mp.items():
        if not isinstance(k, str) or not isinstance(v, str):
            return err("invalid_request", "mapping keys and values must be strings")
    return {"restored_text": mapping.restore(body["text"], mp)}


@app.get("/metrics")
def get_metrics():
    metrics.hit("/metrics")
    return metrics.snapshot()




# ------------------------- passthrough + log scrub --------------------------

from . import anthropic_api, compare, openai_api, scrub  # noqa: E402

app.include_router(compare.router)
if not settings.demo:
    # a public demo must not become an open relay for other people's API
    # keys, nor accept files or hold sessions
    app.include_router(openai_api.router)
    app.include_router(anthropic_api.router)
    app.include_router(scrub.router)
    from .rag import api as rag_api  # noqa: E402  (local document index: not in the demo)
    app.include_router(rag_api.router)
    from . import agent_api  # noqa: E402  (local agent page: not in the demo)
    app.include_router(agent_api.router)
else:
    settings.max_input_bytes = min(settings.max_input_bytes, 8 * 1024)
    _DEMO_OFF = {"/redact_file", "/session/{session_id}"}
    app.router.routes = [r for r in app.router.routes
                         if getattr(r, "path", None) not in _DEMO_OFF]
