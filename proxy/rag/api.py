"""Privacy-preserving RAG endpoints.

POST /v1/rag/index   JSON {"index", "documents": [{"id", "text"}]} or
                     multipart (index=<name>, files=...) via proxy/ingest.
                     Stores RAW chunks locally (the index never leaves the
                     machine).
POST /v1/rag/query   {"index", "question", "k": 5, "retrieval": "hybrid"|"bm25"|"dense",
                      "style": "placeholder"|"pseudonym", "model", "session_id"?,
                      "policy"?}
                     Retrieves top-k chunks, then redacts the question and every
                     chunk with ONE session mapping (same entity, same stand-in
                     everywhere, see consistency.py), sends only redacted text
                     upstream (OpenAI-compatible chat completions), and restores
                     the answer locally.
GET  /v1/rag/indexes, DELETE /v1/rag/index/{name}

Policy profiles and block rules apply exactly as for chat. The audit log
records retrieval events as hashes only.
"""

from __future__ import annotations

import time

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .. import audit
from .. import policy as policy_mod
from ..errors import err
from ..session import Blocked, RedactionSession, value_hash
from ..settings import settings
from ..upstream import forward_headers, policy_for_request
from . import consistency, embed, store

router = APIRouter()

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages. Bracketed tokens of the "
    "form [NAME_n] or [EMAIL_n] (n a number) stand for private values that were hidden from you: copy them "
    "exactly as written when they are part of the answer, never invent new ones. If the "
    "context does not contain the answer, say so. Answer in one or two sentences.")


def _app():
    from .. import app as A
    return A


def build_messages(question: str, chunks: list[str]) -> list[dict]:
    ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(chunks))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]


def redact_for_rag(session: RedactionSession, texts: list[str]) -> list[str]:
    """Detect in every text, propagate values across texts, unify name
    variants, then render all texts with the one session mapping."""
    from ..redactor import resolve_any
    ents = []
    for t in texts:
        found, used, _tiers, vfail = resolve_any(t, session.engine, session.pol)
        session.engines.add(used)
        session.validation_failures += int(bool(vfail))
        ents.append(found)
    ents = consistency.propagate(texts, ents)
    if session.pol is not None:
        ents = [[e for e in es if e["type"] in session.pol.types
                 and not session.pol.allowlisted(e["value"])] for es in ents]
    names = [e["value"] for es in ents for e in es if e["type"] == "NAME"]
    canon = consistency.canonical_names(names)
    out = []
    for t, es in zip(texts, ents):
        es = [dict(e, value=canon.get(e["value"], e["value"])) if e["type"] == "NAME" else e
              for e in es]
        red, _ = session.render(t, es)
        out.append(red)
    return out


@router.post("/v1/rag/index")
async def rag_index(request: Request):
    A = _app()
    A.metrics.hit("/v1/rag/index")
    ctype = request.headers.get("content-type", "")
    docs, name = [], None
    try:
        if ctype.startswith("multipart/"):
            from .. import ingest
            form = await request.form()
            name = form.get("index")
            for f in form.getlist("files"):
                data = await f.read()
                ing = await run_in_threadpool(ingest.extract, f.filename or "file", data)
                docs.append({"id": f.filename or f"file{len(docs)}", "text": ing.text})
        else:
            body = await request.json()
            name = body.get("index")
            docs = body.get("documents") or []
    except Exception as e:
        return err("invalid_request", f"could not read documents ({type(e).__name__})")
    if not isinstance(docs, list) or not docs or not all(
            isinstance(d, dict) and isinstance(d.get("text"), str) for d in docs):
        return err("invalid_request", "documents must be a non-empty list of {id, text}")
    try:
        idx = store.Index(str(name or ""))
    except ValueError as e:
        return err("invalid_request", str(e))
    n = 0
    for i, d in enumerate(docs):
        n += idx.add(str(d.get("id") or f"doc{i}"), d["text"], str(d.get("source") or ""))
    await run_in_threadpool(idx.save, embed.doc_embedder())
    audit.record("/v1/rag/index", None, extra={"index": value_hash(idx.name, 16),
                                               "documents": len(docs), "chunks": n})
    return {"index": idx.name, "documents": len(docs), "chunks_added": n,
            "chunks_total": len(idx.chunks), "dense": idx.dense is not None}


@router.get("/v1/rag/indexes")
async def rag_indexes():
    return {"indexes": store.list_indexes()}


@router.delete("/v1/rag/index/{name}")
async def rag_delete(name: str):
    try:
        ok = store.delete_index(name)
    except ValueError as e:
        return err("invalid_request", str(e))
    return {"deleted": ok}


@router.post("/v1/rag/query")
async def rag_query(request: Request):
    A = _app()
    A.metrics.hit("/v1/rag/query")
    t0 = time.perf_counter()
    rid = audit.new_request_id()
    try:
        body = await request.json()
    except Exception:
        return err("invalid_request", "body must be JSON")
    q = body.get("question")
    if not isinstance(q, str) or not q.strip():
        return err("invalid_request", "field 'question' (non-empty string) is required")
    try:
        idx = store.Index(str(body.get("index") or ""))
    except ValueError as e:
        return err("invalid_request", str(e))
    if not idx.chunks:
        return err("invalid_request", "index is empty or does not exist")
    try:
        pol = policy_for_request(body.get("policy"), request.headers)
    except policy_mod.PolicyError as e:
        return err("invalid_request", str(e))
    style = body.get("style", "placeholder")
    if style not in ("placeholder", "pseudonym"):
        return err("invalid_request", "style must be placeholder or pseudonym")
    k = max(1, min(int(body.get("k", 5)), 20))
    mode = body.get("retrieval", "hybrid")
    hits = await run_in_threadpool(idx.search, q, k, mode, embed.query_embedder())

    sid = body.get("session_id")
    if sid is not None:
        if not isinstance(sid, str) or not (8 <= len(sid) <= 128):
            return err("invalid_request", "session_id must be a string of 8-128 chars")
        session = A.sessions.get(f"rag:{idx.name}:{sid}",
                                 lambda: RedactionSession(pol, A.engine, style))
    else:
        session = RedactionSession(pol, A.engine, style)
    texts = [q] + [h["text"] for h in hits]
    red = await run_in_threadpool(redact_for_rag, session, texts)
    retrieved = [value_hash(h["id"], 16) for h in hits]
    try:
        session.check_blocked()
    except Blocked as b:
        audit.record("/v1/rag/query", session, request_id=rid,
                     latency_ms=(time.perf_counter() - t0) * 1000,
                     extra={"retrieved": retrieved, "index": value_hash(idx.name, 16)})
        return err("blocked_by_policy", str(b))

    payload = {"model": body.get("model") or settings.rag_model,
               "messages": build_messages(red[0], red[1:]), "temperature": 0}
    auth = request.headers.get("authorization")
    if settings.upstream_api_key:
        auth = f"Bearer {settings.upstream_api_key}"
    headers = forward_headers(request.headers, (), {"authorization": auth} if auth else {})
    url = settings.upstream_base_url.rstrip("/") + "/v1/chat/completions"
    status = None
    try:
        async with httpx.AsyncClient(timeout=settings.upstream_timeout_s) as c:
            r = await c.post(url, json=payload, headers=headers)
        status = r.status_code
        if r.status_code >= 400:
            return JSONResponse(status_code=r.status_code, content={"error": {
                "code": "upstream_error", "message": f"upstream status {r.status_code}"}})
        data = r.json()
        answer_red = data["choices"][0]["message"]["content"] or ""
    except httpx.TimeoutException:
        return err("upstream_timeout", "upstream timed out")
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
        return err("upstream_error", f"bad upstream response ({type(e).__name__})")
    finally:
        audit.record("/v1/rag/query", session, request_id=rid,
                     latency_ms=(time.perf_counter() - t0) * 1000, upstream_status=status,
                     extra={"retrieved": retrieved, "index": value_hash(idx.name, 16),
                            "k": k, "retrieval": mode, "style": style})
    answer = consistency.lenient_restore(answer_red, session.mapping)
    return {"answer": answer,
            "sources": [{"doc_id": h["doc_id"], "chunk_id": h["id"], "score": h["score"]}
                        for h in hits],
            "x_firewall": {"engine": session.engine_summary, "style": style,
                           "entities_redacted": session.entities_redacted,
                           "retrieval": mode if (mode != "hybrid" or idx.dense is not None) else "bm25"}}
