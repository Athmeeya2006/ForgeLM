"""Test fixtures: in-process stub servers for the forge-engine and the upstream
OpenAI API, plus a TestClient wired to them (docs/SPEC.md Section 12).

Stubs are real threaded HTTP servers (per the spec), so the httpx transport in
engine_client and the chat passthrough are exercised for real.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from proxy import fallback


def _valid_redaction(text: str) -> str:
    """Produce a VALID redaction of `text` (input reproduced with typed
    placeholders), used as the 'good SLM' stub response."""
    ents = fallback.detect(text)
    out, cursor = [], 0
    for e in ents:
        out.append(text[cursor:e["start"]])
        out.append(f"[{e['type']}]")
        cursor = e["end"]
    out.append(text[cursor:])
    return "".join(out)


def _good_tag_spans(text: str) -> list:
    """Stub /tag response: the regex detector's spans, shaped like the engine's."""
    return [{"start": e["start"], "end": e["end"], "type": e["type"], "score": 0.99}
            for e in fallback.detect(text)]


class SSE:
    """Stub payload: stream these raw chunks as text/event-stream, one write
    (and flush) per chunk, so chunk boundaries reach the proxy as sent."""

    def __init__(self, chunks):
        self.chunks = list(chunks)


class _Stub:
    """A controllable HTTP stub. `handler(method, path, body_dict)` returns
    (status, dict_or_text). Swap `.handler` per test."""

    def __init__(self):
        self.handler = None
        self.last_headers = {}
        self.last_raw = b""      # raw request bytes (for the secret-leak canary)
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _do(self):
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw) if raw else {}
                except Exception:
                    body = {}
                stub.last_headers = {k.lower(): v for k, v in self.headers.items()}
                stub.last_raw = raw
                stub.last_path = self.path
                status, payload = stub.handler(self.command, self.path, body)
                if isinstance(payload, SSE):
                    self.send_response(status)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for ch in payload.chunks:
                        self.wfile.write(ch.encode() if isinstance(ch, str) else ch)
                        self.wfile.flush()
                    return
                if isinstance(payload, (dict, list)):
                    data = json.dumps(payload).encode()
                    ctype = "application/json"
                else:
                    data = str(payload).encode()
                    ctype = "text/plain"
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = _do
            do_GET = _do

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True)
        self._thread.start()

    def stop(self):
        self._server.shutdown()
        self._server.server_close()     # refuse connections, do not hang


def _extract_input(prompt: str) -> str:
    m = re.search(r"<\|input\|>(.*)<\|redact\|>", prompt, re.DOTALL)
    return m.group(1) if m else prompt


@pytest.fixture
def stub_engine():
    stub = _Stub()

    def good(method, path, body):
        if path.startswith("/tag"):          # a "good encoder": regex spans
            return 200, {"spans": _good_tag_spans(body.get("text", "")), "tokens": 1}
        text = _extract_input(body.get("prompt", ""))
        return 200, {"text": _valid_redaction(text), "tokens": 1,
                     "stop_reason": "stop"}

    stub.handler = good
    yield stub
    stub.stop()


@pytest.fixture
def stub_upstream():
    stub = _Stub()

    def echo(method, path, body):
        # echo the (already redacted) last user message so restore is testable
        msgs = body.get("messages", [])
        content = msgs[-1].get("content", "") if msgs else ""
        return 200, {"id": "chatcmpl-stub", "object": "chat.completion",
                     "choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant",
                                              "content": "Reply: " + content}}]}

    stub.handler = echo
    yield stub
    stub.stop()


@pytest.fixture
def client(stub_engine, stub_upstream):
    import proxy.app as A
    from proxy.engine_client import EngineClient

    A.engine = EngineClient(base_url=stub_engine.url, timeout_s=5.0)
    # the integration suite targets the validated generative Tier 3 path;
    # proxy/tests/test_tagger.py covers the encoder (/tag) path
    A.settings.tier3_mode = "generate"
    A.settings.upstream_base_url = stub_upstream.url
    A.settings.upstream_api_key = ""     # use incoming Authorization
    A.settings.anthropic_base_url = stub_upstream.url
    A.settings.anthropic_api_key = ""
    # reset metrics, the detection cache and sessions between tests
    A.metrics.__init__()
    from proxy.redactor import CACHE
    CACHE.clear()
    A.sessions._d.clear()
    c = TestClient(A.app, raise_server_exceptions=False)
    c._stub_engine = stub_engine
    c._stub_upstream = stub_upstream
    return c
