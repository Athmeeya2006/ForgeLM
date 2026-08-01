"""ForgeLM privacy firewall: FastAPI app (CLAUDE.md 10).

Endpoints: /health, /redact, /restore, /v1/chat/completions, /metrics.
All errors use the shape {"error": {"code","message"}}. The latency-critical
token generation lives in the C++ forge-engine; this process owns validation,
numbering, restore, fallback, upstream forwarding, and metrics.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

import os

import httpx
from fastapi import FastAPI, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from . import ingest, levels, mapping, policy as policy_mod
from .engine_client import EngineClient
from .redactor import redact_document, redact_text, resolve_all
from .settings import settings

app = FastAPI(title="ForgeLM Privacy Firewall")
engine = EngineClient()


# --------------------------- error helpers ---------------------------------

_STATUS = {
    "invalid_request": 400, "payload_too_large": 413,
    "upstream_error": 502, "upstream_timeout": 504, "internal": 500,
}


def err(code: str, message: str, status: int | None = None) -> JSONResponse:
    return JSONResponse(status_code=status or _STATUS.get(code, 400),
                        content={"error": {"code": code, "message": message}})


@app.exception_handler(RequestValidationError)
def _on_validation(_: Request, exc: RequestValidationError):
    return err("invalid_request", "malformed request body")


@app.exception_handler(Exception)
def _on_unhandled(_: Request, exc: Exception):
    return err("internal", f"{type(exc).__name__}: {exc}")


# ------------------------------- metrics -----------------------------------

class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.endpoint = defaultdict(int)
        self.engine_used = defaultdict(int)     # slm / fallback
        self.validation_failures = 0
        self.redact_latencies = deque(maxlen=1000)

    def hit(self, endpoint: str):
        with self._lock:
            self.endpoint[endpoint] += 1

    def redact(self, latency_ms: float, engine_used: str, vfail: bool):
        with self._lock:
            self.engine_used[engine_used] += 1
            if vfail:
                self.validation_failures += 1
            self.redact_latencies.append(latency_ms)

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
    up = engine.health()
    return {"status": "ok", "engine": "up" if up else "down",
            "model_loaded": up}


def _do_redact(text: str, pol, level=None, types=None, style="placeholder") -> dict:
    allowed = levels.resolve_types(level, types) if (level or types) else None
    t0 = time.perf_counter()
    result = redact_text(text, engine, allowed_types=allowed, style=style, pol=pol)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    metrics.redact(latency_ms, result["engine"], result["validation_failed"])
    counts = {}
    for e in result["entities"]:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
    return {
        "redacted_text": result["redacted_text"],
        "entities": result["entities"],
        "mapping": result["mapping"],
        "engine": result["engine"],
        "tiers": result["tiers"],
        "counts": counts,
        "policy_effective": pol.as_dict(),
        "latency_ms": round(latency_ms, 1),
    }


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
        return err("payload_too_large", "input exceeds 32 KB")
    if not text.strip():
        return err("invalid_request", "text is empty")
    try:
        pol = policy_mod.parse(body.get("policy"))
    except policy_mod.PolicyError as e:
        return err("invalid_request", str(e))
    return _do_redact(text, pol, body.get("level"), body.get("types"),
                      body.get("style", "placeholder"))


@app.get("/policies")
def policies():
    metrics.hit("/policies")
    return {
        "profiles": {name: sorted(t) for name, t in policy_mod.PROFILES.items()},
        "types": list(policy_mod.ALL_TYPES),
        "tiers": {"secret": list(policy_mod.TIER1_TYPES),
                  "structured": list(policy_mod.TIER2_TYPES),
                  "contextual": list(policy_mod.TIER3_TYPES),
                  "keyword": list(policy_mod.KEYWORD_TYPES)},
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


# --------------------- OpenAI-compatible passthrough -----------------------

def _redact_messages(messages: list, pol):
    """Redact user/system messages with ONE shared numbering pass and full
    layered detection. String content is redacted; non-extractable structured
    content (images, file parts) is DROPPED, not forwarded (fail closed).
    Returns (new_messages, numberer, n_redacted, engine_summary, warning)."""
    numberer = mapping.Numberer()
    new_messages = []
    engines = set()
    n_redacted = 0
    warning = None

    def redact_str(s):
        nonlocal n_redacted
        ents, used, _tiers, _v, _e = resolve_all(s, engine, pol)
        engines.add(used)
        red, numbered = numberer.add(s, ents)
        # fail closed: withhold secret originals from the shared mapping
        if not policy_mod.RETURN_SECRET_MAPPING:
            for e in numbered:
                if e["type"] in policy_mod.TIER1_TYPES:
                    numberer.mapping[e["placeholder"]] = None
        n_redacted += len(numbered)
        return red

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role not in ("user", "system"):
            new_messages.append(msg)
            continue
        if isinstance(content, str):
            nm = dict(msg)
            nm["content"] = redact_str(content)
            new_messages.append(nm)
        elif isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" \
                        and isinstance(part.get("text"), str):
                    np = dict(part)
                    np["text"] = redact_str(part["text"])
                    parts.append(np)
                else:
                    # image / file / unknown part: cannot extract safely -> drop
                    warning = ("dropped non-text message parts that could not be "
                               "extracted (fail closed)")
            nm = dict(msg)
            nm["content"] = parts
            new_messages.append(nm)
        else:
            new_messages.append(msg)

    engine_summary = ("slm" if not engines else
                      engines.pop() if len(engines) == 1 else "mixed")
    return new_messages, numberer, n_redacted, engine_summary, warning


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    metrics.hit("/v1/chat/completions")
    try:
        body = await request.json()
    except Exception:
        return err("invalid_request", "body must be JSON")
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        return err("invalid_request", "field 'messages' (array) is required")
    try:
        pol = policy_mod.parse(body.get("policy"))
    except policy_mod.PolicyError as e:
        return err("invalid_request", str(e))

    total = sum(len(m.get("content", "")) for m in body["messages"]
                if isinstance(m.get("content"), str))
    if total > settings.max_input_bytes:
        return err("payload_too_large", "messages exceed 32 KB")

    new_messages, numberer, n_red, eng_summary, warning = \
        _redact_messages(body["messages"], pol)
    stream = bool(body.get("stream"))
    fwd_body = dict(body)
    fwd_body["messages"] = new_messages
    fwd_body["stream"] = False   # v1: always non-streaming upstream

    # forward headers: Authorization (incoming or configured key), content-type
    auth = request.headers.get("authorization")
    if settings.upstream_api_key:
        auth = f"Bearer {settings.upstream_api_key}"
    headers = {"content-type": "application/json"}
    if auth:
        headers["authorization"] = auth

    url = settings.upstream_base_url.rstrip("/") + "/v1/chat/completions"
    try:
        r = httpx.post(url, json=fwd_body, headers=headers,
                       timeout=settings.upstream_timeout_s)
    except httpx.TimeoutException:
        return err("upstream_timeout", "upstream timed out")
    except httpx.HTTPError as e:
        return err("upstream_error", f"upstream unreachable: {e}")

    if r.status_code < 200 or r.status_code >= 300:
        return JSONResponse(
            status_code=r.status_code,
            content={"error": {"code": "upstream_error",
                               "message": r.text[:2000]}})

    try:
        data = r.json()
    except Exception:
        return err("upstream_error", "upstream returned non-JSON")

    # restore PII in every choice's message content
    for choice in data.get("choices", []):
        msg = choice.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            msg["content"] = mapping.restore(msg["content"], numberer.mapping)

    data["x_firewall"] = {"engine": eng_summary, "entities_redacted": n_red}
    if warning:
        data["x_firewall_warning"] = warning

    if not stream:
        return JSONResponse(content=data)

    # v1 streaming: emit the restored answer as a single SSE chunk + [DONE]
    def sse():
        import json as _json
        yield f"data: {_json.dumps(data)}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(sse(), media_type="text/event-stream")
