"""OpenAI-compatible passthrough: POST /v1/chat/completions, GET /v1/models.

Point any OpenAI-SDK tool (Continue, Aider, LibreChat, your own app) at
http://localhost:<port>/v1 and every message, of every role, is redacted on the
way out and restored on the way back:

  * all roles are redacted, not only user/system: an assistant turn in the
    history carries the RESTORED originals back to us, and tool results carry
    file contents and command output (where .env files and stack traces live)
  * tool call arguments are JSON: redacted and restored leaf by leaf
  * stream:true streams for real; a placeholder split across chunks is held
    back until it is complete (stream_restore.StreamRestorer)
  * image / audio / file parts are dropped (fail closed) unless
    FIREWALL_BINARY_PARTS=pass
"""

from __future__ import annotations

import json
import time

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from . import audit, policy as policy_mod
from .errors import err
from .session import Blocked, RedactionSession
from .settings import settings
from .stream_restore import StreamRestorer
from .upstream import (SSEParser, forward_headers, policy_for_request,
                       redact_json_string, restore_json_string, too_large)

router = APIRouter()

_REDACTED_PART = "[non-text content removed by privacy firewall]"


def _app():
    from . import app as app_mod
    return app_mod


def redact_messages(messages: list, session: RedactionSession):
    """Redact every message in place-copy. Returns (new_messages, warning)."""
    warning = None
    out = []
    for msg in messages:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        nm = dict(msg)
        content = msg.get("content")
        if isinstance(content, str):
            nm["content"] = session.redact(content)
        elif isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    np = dict(part)
                    np["text"] = session.redact(part["text"])
                    parts.append(np)
                elif settings.binary_parts == "pass":
                    parts.append(part)
                    warning = "non-text message parts forwarded unredacted"
                else:
                    parts.append({"type": "text", "text": _REDACTED_PART})
                    warning = ("dropped non-text message parts that could not "
                               "be extracted (fail closed)")
            nm["content"] = parts
        if isinstance(msg.get("tool_calls"), list):
            calls = []
            for tc in msg["tool_calls"]:
                tc = dict(tc) if isinstance(tc, dict) else tc
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn = dict(fn)
                    fn["arguments"] = redact_json_string(fn["arguments"],
                                                         session.redact)
                    tc["function"] = fn
                calls.append(tc)
            nm["tool_calls"] = calls
        if isinstance(msg.get("function_call"), dict):
            fc = dict(msg["function_call"])
            if isinstance(fc.get("arguments"), str):
                fc["arguments"] = redact_json_string(fc["arguments"],
                                                     session.redact)
            nm["function_call"] = fc
        out.append(nm)
    return out, warning


def restore_message(msg: dict, mp: dict):
    from . import mapping
    if isinstance(msg.get("content"), str):
        msg["content"] = mapping.restore(msg["content"], mp)
    if isinstance(msg.get("refusal"), str):
        msg["refusal"] = mapping.restore(msg["refusal"], mp)
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
            fn["arguments"] = restore_json_string(fn["arguments"], mp)


def _auth_headers(request: Request) -> dict:
    auth = request.headers.get("authorization")
    if settings.upstream_api_key:
        auth = f"Bearer {settings.upstream_api_key}"
    extra = {"authorization": auth} if auth else {}
    return forward_headers(request.headers,
                           ("openai-organization", "openai-project"), extra)


def _upstream_url(path: str) -> str:
    return settings.upstream_base_url.rstrip("/") + path


@router.get("/v1/models")
async def models(request: Request):
    """Model listing passthrough (clients probe it on startup). Requests that
    carry Anthropic headers go to the Anthropic upstream."""
    A = _app()
    A.metrics.hit("/v1/models")
    if request.headers.get("x-api-key") or request.headers.get("anthropic-version"):
        from .anthropic_api import anthropic_headers
        url = settings.anthropic_base_url.rstrip("/") + "/v1/models"
        headers = anthropic_headers(request)
    else:
        url = _upstream_url("/v1/models")
        headers = _auth_headers(request)
    try:
        async with httpx.AsyncClient(timeout=settings.upstream_timeout_s) as c:
            r = await c.get(url, headers=headers, params=dict(request.query_params))
    except httpx.TimeoutException:
        return err("upstream_timeout", "upstream timed out")
    except httpx.HTTPError as e:
        return err("upstream_error", f"upstream unreachable: {e}")
    try:
        return JSONResponse(status_code=r.status_code, content=r.json())
    except ValueError:
        return err("upstream_error", "upstream returned non-JSON", r.status_code
                   if r.status_code >= 400 else 502)


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    A = _app()
    A.metrics.hit("/v1/chat/completions")
    t0 = time.perf_counter()
    rid = audit.new_request_id()
    try:
        body = await request.json()
    except Exception:
        return err("invalid_request", "body must be JSON")
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        return err("invalid_request", "field 'messages' (array) is required")
    try:
        pol = policy_for_request(body.get("policy"), request.headers)
    except policy_mod.PolicyError as e:
        return err("invalid_request", str(e))
    if too_large(body["messages"]):
        return err("payload_too_large",
                   f"messages exceed {settings.max_chat_bytes} bytes")

    session = RedactionSession(pol, A.engine)
    new_messages, warning = await run_in_threadpool(
        redact_messages, body["messages"], session)
    A.metrics.chat(session)
    try:
        session.check_blocked()
    except Blocked as b:
        audit.record("/v1/chat/completions", session, request_id=rid,
                     latency_ms=(time.perf_counter() - t0) * 1000)
        return err("blocked_by_policy", str(b))

    stream = bool(body.get("stream"))
    fwd = {k: v for k, v in body.items() if k != "policy"}
    fwd["messages"] = new_messages
    headers = _auth_headers(request)
    url = _upstream_url("/v1/chat/completions")
    mp = session.mapping
    xf = {"engine": session.engine_summary,
          "entities_redacted": session.entities_redacted}

    client = httpx.AsyncClient(timeout=settings.upstream_timeout_s)
    try:
        req = client.build_request("POST", url, json=fwd, headers=headers)
        r = await client.send(req, stream=True)
    except httpx.TimeoutException:
        await client.aclose()
        return err("upstream_timeout", "upstream timed out")
    except httpx.HTTPError as e:
        await client.aclose()
        return err("upstream_error", f"upstream unreachable: {e}")

    def _audit(status):
        audit.record("/v1/chat/completions", session, request_id=rid,
                     latency_ms=(time.perf_counter() - t0) * 1000,
                     upstream_status=status)

    ctype = r.headers.get("content-type", "")
    if r.status_code < 200 or r.status_code >= 300 or \
            "text/event-stream" not in ctype:
        raw = await r.aread()
        await r.aclose()
        await client.aclose()
        _audit(r.status_code)
        if r.status_code < 200 or r.status_code >= 300:
            return JSONResponse(
                status_code=r.status_code,
                content={"error": {"code": "upstream_error",
                                   "message": raw.decode("utf-8", "replace")[:2000]}})
        try:
            data = json.loads(raw)
        except ValueError:
            return err("upstream_error", "upstream returned non-JSON")
        for choice in data.get("choices", []) if isinstance(data, dict) else []:
            msg = choice.get("message")
            if isinstance(msg, dict):
                restore_message(msg, mp)
        if isinstance(data, dict):
            data["x_firewall"] = xf
            if warning:
                data["x_firewall_warning"] = warning
        if not stream:
            return JSONResponse(content=data)

        # upstream answered with plain JSON although we asked for a stream:
        # emulate one chunk + [DONE]
        def one():
            yield f"data: {json.dumps(data)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(one(), media_type="text/event-stream")

    async def relay():
        parser = SSEParser()
        content_r: dict = {}      # choice index -> StreamRestorer
        tool_r: dict = {}         # (choice index, tool index) -> StreamRestorer
        last = None
        try:
            async for chunk in r.aiter_bytes():
                for _name, data in parser.feed(chunk):
                    if data.strip() == "[DONE]":
                        tail = _flush_all(last, content_r, tool_r)
                        if tail:
                            yield f"data: {json.dumps(tail)}\n\n"
                        yield "data: [DONE]\n\n"
                        continue
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        yield f"data: {data}\n\n"
                        continue
                    last = obj
                    _restore_chunk(obj, mp, content_r, tool_r)
                    yield f"data: {json.dumps(obj)}\n\n"
        finally:
            await r.aclose()
            await client.aclose()
            _audit(r.status_code)

    return StreamingResponse(
        relay(), media_type="text/event-stream",
        headers={"x-firewall-engine": xf["engine"],
                 "x-firewall-entities": str(xf["entities_redacted"])})


def _restore_chunk(obj, mp, content_r, tool_r):
    for choice in obj.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        idx = choice.get("index", 0)
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        fin = choice.get("finish_reason")
        if isinstance(delta.get("content"), str) or fin:
            rs = content_r.setdefault(idx, StreamRestorer(mp))
            text = rs.feed(delta.get("content") or "")
            if fin:
                text += rs.flush()
            if isinstance(delta.get("content"), str) or text:
                delta["content"] = text
        for tc in delta.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                key = (idx, tc.get("index", 0))
                rs = tool_r.setdefault(key, StreamRestorer(mp, json_escape=True))
                fn["arguments"] = rs.feed(fn["arguments"])
        if fin:
            for (ci, ti), rs in tool_r.items():
                if ci == idx and rs.pending:
                    delta.setdefault("tool_calls", []).append(
                        {"index": ti, "function": {"arguments": rs.flush()}})


def _flush_all(last, content_r, tool_r):
    """Anything still buffered when the stream ends (an upstream that never
    sent finish_reason) goes out as one final chunk."""
    choices = []
    for idx, rs in content_r.items():
        if rs.pending:
            choices.append({"index": idx, "delta": {"content": rs.flush()},
                            "finish_reason": None})
    for (ci, ti), rs in tool_r.items():
        if rs.pending:
            choices.append({"index": ci, "finish_reason": None, "delta": {
                "tool_calls": [{"index": ti,
                                "function": {"arguments": rs.flush()}}]}})
    if not choices:
        return None
    base = {k: last[k] for k in ("id", "object", "created", "model")
            if isinstance(last, dict) and k in last}
    base["choices"] = choices
    return base
