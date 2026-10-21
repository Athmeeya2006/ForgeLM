"""Anthropic Messages API passthrough: POST /v1/messages (+ count_tokens).

Claude Code, the Anthropic SDKs and anything else that honours
ANTHROPIC_BASE_URL can point at the firewall:

    ANTHROPIC_BASE_URL=http://localhost:8080 claude

What is redacted on the way out:
  * `system` (string or text blocks)
  * every message's text blocks, of every role (an assistant turn in the
    history carries restored originals back to us)
  * tool_result blocks (file contents, command output: where .env files,
    customer emails in logs and stack traces end up)
  * tool_use input (leaf by leaf, keys untouched)
  * documents with a plain-text source
What is never touched:
  * thinking / redacted_thinking blocks: they carry a signature over the exact
    bytes, so changing them would make the API reject the conversation. The
    model's thinking is therefore also not restored on the way back.
  * images and base64 documents are replaced by a text marker (fail closed)
    unless FIREWALL_BINARY_PARTS=pass

On the way back, text and tool_use input are restored, including in streams:
text_delta and input_json_delta are run through a StreamRestorer per content
block, so a placeholder split across events is never shown half-done.
Upstream errors (429, 529, ...) are passed through verbatim with their
retry headers so client back-off keeps working.
"""

from __future__ import annotations

import json
import time

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from . import audit, policy as policy_mod
from .errors import anthropic_err
from .session import Blocked, RedactionSession
from .settings import settings
from .stream_restore import StreamRestorer
from .upstream import (SSEParser, forward_headers, policy_for_request,
                       redact_tree, restore_tree, sse, too_large)

router = APIRouter()

_MARKER = "[non-text content removed by privacy firewall]"
_PASS_HEADERS = ("anthropic-version", "anthropic-beta",
                 "anthropic-dangerous-direct-browser-access", "x-api-key",
                 "authorization")
_RETURN_HEADERS = ("retry-after", "request-id", "anthropic-ratelimit-requests-remaining",
                   "anthropic-ratelimit-tokens-remaining", "x-should-retry")
_UNTOUCHED = {"thinking", "redacted_thinking", "server_tool_use",
              "web_search_tool_result", "web_fetch_tool_result",
              "code_execution_tool_result", "mcp_tool_use", "container_upload"}


def _app():
    from . import app as app_mod
    return app_mod


def anthropic_headers(request: Request) -> dict:
    extra = {}
    if settings.anthropic_api_key:
        extra["x-api-key"] = settings.anthropic_api_key
    h = forward_headers(request.headers, _PASS_HEADERS, extra)
    if settings.anthropic_api_key:
        h.pop("authorization", None)
    h.setdefault("anthropic-version", "2023-06-01")
    return h


def _redact_block(block, session: RedactionSession, warn: list):
    if not isinstance(block, dict):
        return block
    t = block.get("type")
    if t in _UNTOUCHED:
        return block
    nb = dict(block)
    if t == "text" and isinstance(block.get("text"), str):
        nb["text"] = session.redact(block["text"])
    elif t == "tool_use":
        if "input" in block:
            nb["input"] = redact_tree(block["input"], session.redact)
    elif t == "tool_result":
        c = block.get("content")
        if isinstance(c, str):
            nb["content"] = session.redact(c)
        elif isinstance(c, list):
            nb["content"] = [_redact_block(b, session, warn) for b in c]
    elif t in ("image", "document"):
        src = block.get("source") or {}
        if t == "document" and src.get("type") == "text" and \
                isinstance(src.get("data"), str):
            nb["source"] = dict(src, data=session.redact(src["data"]))
        elif t == "document" and src.get("type") == "content" and \
                isinstance(src.get("content"), list):
            nb["source"] = dict(src, content=[_redact_block(b, session, warn)
                                              for b in src["content"]])
        elif settings.binary_parts != "pass":
            warn.append("dropped image/binary content (fail closed)")
            return {"type": "text", "text": _MARKER}
        else:
            warn.append("binary content forwarded unredacted")
    elif t == "search_result":
        if isinstance(block.get("content"), list):
            nb["content"] = [_redact_block(b, session, warn)
                             for b in block["content"]]
    elif isinstance(block.get("text"), str):
        nb["text"] = session.redact(block["text"])
    return nb


def redact_request(body: dict, session: RedactionSession) -> tuple[dict, list]:
    warn: list = []
    out = dict(body)
    out.pop("policy", None)
    sysp = body.get("system")
    if isinstance(sysp, str):
        out["system"] = session.redact(sysp)
    elif isinstance(sysp, list):
        out["system"] = [_redact_block(b, session, warn) for b in sysp]
    msgs = []
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            msgs.append(m)
            continue
        nm = dict(m)
        c = m.get("content")
        if isinstance(c, str):
            nm["content"] = session.redact(c)
        elif isinstance(c, list):
            nm["content"] = [_redact_block(b, session, warn) for b in c]
        msgs.append(nm)
    out["messages"] = msgs
    return out, warn


def restore_response(data: dict, mp: dict):
    from . import mapping
    for b in data.get("content") or []:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text" and isinstance(b.get("text"), str):
            b["text"] = mapping.restore(b["text"], mp)
        elif b.get("type") == "tool_use" and "input" in b:
            b["input"] = restore_tree(b["input"], mp)


async def _prepare(request: Request, endpoint: str):
    """Parse, validate and redact. Returns (session, fwd_body, warn, None) or
    (None, None, None, error_response)."""
    A = _app()
    A.metrics.hit(endpoint)
    try:
        body = await request.json()
    except Exception:
        return None, None, None, anthropic_err("invalid_request", "body must be JSON")
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        return None, None, None, anthropic_err(
            "invalid_request", "field 'messages' (array) is required")
    try:
        pol = policy_for_request(body.get("policy"), request.headers)
    except policy_mod.PolicyError as e:
        return None, None, None, anthropic_err("invalid_request", str(e))
    if too_large(body):
        return None, None, None, anthropic_err(
            "payload_too_large", f"request exceeds {settings.max_chat_bytes} bytes")
    session = RedactionSession(pol, A.engine)
    fwd, warn = await run_in_threadpool(redact_request, body, session)
    A.metrics.chat(session)
    return session, fwd, warn, None


def _url(path: str, request: Request) -> str:
    q = request.url.query
    return settings.anthropic_base_url.rstrip("/") + path + (f"?{q}" if q else "")


def _passthrough_error(r: httpx.Response, raw: bytes) -> Response:
    headers = {k: r.headers[k] for k in _RETURN_HEADERS if k in r.headers}
    return Response(content=raw, status_code=r.status_code, headers=headers,
                    media_type=r.headers.get("content-type", "application/json"))


@router.post("/v1/messages/count_tokens")
async def count_tokens(request: Request):
    session, fwd, _warn, bad = await _prepare(request, "/v1/messages/count_tokens")
    if bad is not None:
        return bad
    try:
        async with httpx.AsyncClient(timeout=settings.upstream_timeout_s) as c:
            r = await c.post(_url("/v1/messages/count_tokens", request),
                             json=fwd, headers=anthropic_headers(request))
    except httpx.TimeoutException:
        return anthropic_err("upstream_timeout", "upstream timed out")
    except httpx.HTTPError as e:
        return anthropic_err("upstream_error", f"upstream unreachable: {e}")
    return _passthrough_error(r, r.content)


@router.post("/v1/messages")
async def messages(request: Request):
    t0 = time.perf_counter()
    rid = audit.new_request_id()
    session, fwd, warn, bad = await _prepare(request, "/v1/messages")
    if bad is not None:
        return bad

    def _audit(status):
        audit.record("/v1/messages", session, request_id=rid,
                     latency_ms=(time.perf_counter() - t0) * 1000,
                     upstream_status=status)

    try:
        session.check_blocked()
    except Blocked as b:
        _audit(None)
        return anthropic_err("blocked_by_policy", str(b))

    mp = session.mapping
    fw_headers = {"x-firewall-engine": session.engine_summary,
                  "x-firewall-entities": str(session.entities_redacted)}
    if warn:
        fw_headers["x-firewall-warning"] = warn[0]

    client = httpx.AsyncClient(timeout=settings.upstream_timeout_s)
    try:
        req = client.build_request("POST", _url("/v1/messages", request),
                                   json=fwd, headers=anthropic_headers(request))
        r = await client.send(req, stream=True)
    except httpx.TimeoutException:
        await client.aclose()
        return anthropic_err("upstream_timeout", "upstream timed out")
    except httpx.HTTPError as e:
        await client.aclose()
        return anthropic_err("upstream_error", f"upstream unreachable: {e}")

    ctype = r.headers.get("content-type", "")
    if r.status_code >= 300 or "text/event-stream" not in ctype:
        raw = await r.aread()
        await r.aclose()
        await client.aclose()
        _audit(r.status_code)
        if r.status_code >= 300:
            return _passthrough_error(r, raw)
        try:
            data = json.loads(raw)
        except ValueError:
            return anthropic_err("upstream_error", "upstream returned non-JSON")
        if isinstance(data, dict):
            restore_response(data, mp)
            data["x_firewall"] = {"engine": session.engine_summary,
                                  "entities_redacted": session.entities_redacted}
            if warn:
                data["x_firewall_warning"] = warn[0]
        return JSONResponse(content=data, headers=fw_headers)

    async def relay():
        parser = SSEParser()
        blocks: dict = {}     # content block index -> (kind, StreamRestorer)
        try:
            async for chunk in r.aiter_bytes():
                for name, data in parser.feed(chunk):
                    for out in _relay_event(name, data, blocks, mp):
                        yield out
        finally:
            await r.aclose()
            await client.aclose()
            _audit(r.status_code)

    return StreamingResponse(relay(), media_type="text/event-stream",
                             headers=fw_headers)


def _relay_event(name, data, blocks, mp):
    """Restore one upstream SSE event; may yield 0, 1 or 2 events."""
    try:
        ev = json.loads(data)
    except ValueError:
        yield sse(data, name)
        return
    et = ev.get("type") if isinstance(ev, dict) else None
    if et == "content_block_start":
        cb = ev.get("content_block") or {}
        kind = cb.get("type")
        if kind == "text":
            if isinstance(cb.get("text"), str) and cb["text"]:
                from . import mapping
                cb["text"] = mapping.restore(cb["text"], mp)
            blocks[ev.get("index")] = ("text", StreamRestorer(mp))
        elif kind == "tool_use":
            if isinstance(cb.get("input"), dict) and cb["input"]:
                cb["input"] = restore_tree(cb["input"], mp)
            blocks[ev.get("index")] = ("json", StreamRestorer(mp, json_escape=True))
        yield sse(json.dumps(ev), name)
        return
    if et == "content_block_delta":
        d = ev.get("delta") or {}
        st = blocks.get(ev.get("index"))
        if st is not None and d.get("type") == "text_delta":
            d["text"] = st[1].feed(d.get("text") or "")
            if d["text"]:
                yield sse(json.dumps(ev), name)
            return
        if st is not None and d.get("type") == "input_json_delta":
            d["partial_json"] = st[1].feed(d.get("partial_json") or "")
            if d["partial_json"]:
                yield sse(json.dumps(ev), name)
            return
        yield sse(json.dumps(ev), name)
        return
    if et == "content_block_stop":
        st = blocks.pop(ev.get("index"), None)
        if st is not None and st[1].pending:
            tail = st[1].flush()
            if st[0] == "text":
                delta = {"type": "text_delta", "text": tail}
            else:
                delta = {"type": "input_json_delta", "partial_json": tail}
            yield sse(json.dumps({"type": "content_block_delta",
                                  "index": ev.get("index"), "delta": delta}),
                      "content_block_delta")
        yield sse(json.dumps(ev), name)
        return
    yield sse(json.dumps(ev), name)
