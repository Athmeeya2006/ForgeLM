"""Integration tests against the running app with stubbed engine + upstream
(docs/SPEC.md Section 12)."""

from __future__ import annotations

from proxy import mapping


def test_redact_slm_path(client):
    r = client.post("/redact", json={"text": "Call Priya Sharma at priya@x.com"})
    assert r.status_code == 200
    body = r.json()
    assert body["engine"] == "slm"
    assert "[NAME_1]" in body["redacted_text"]
    assert "[EMAIL_1]" in body["redacted_text"]
    # restore inverts
    assert mapping.restore(body["redacted_text"], body["mapping"]) == \
        "Call Priya Sharma at priya@x.com"


def test_redact_fallback_on_validation_failure(client):
    # stub returns garbage -> validation fails -> fallback engine
    client._stub_engine.handler = lambda m, p, b: (200, {"text": "totally different"})
    r = client.post("/redact", json={"text": "Call Priya Sharma at priya@x.com"})
    assert r.status_code == 200
    assert r.json()["engine"] == "fallback"


def test_redact_engine_down_uses_fallback(client):
    client._stub_engine.stop()   # engine now unreachable
    r = client.post("/redact", json={"text": "email priya@x.com please"})
    assert r.status_code == 200
    body = r.json()
    assert body["engine"] == "fallback"
    assert "[EMAIL_1]" in body["redacted_text"]


def test_redact_engine_timeout_uses_fallback(client):
    import time as _t
    import proxy.app as A
    from proxy.engine_client import EngineClient
    A.engine = EngineClient(base_url=client._stub_engine.url, timeout_s=0.3)

    def slow(m, p, b):
        _t.sleep(1.0)
        return 200, {"text": "x"}
    client._stub_engine.handler = slow
    r = client.post("/redact", json={"text": "email priya@x.com"})
    assert r.status_code == 200
    assert r.json()["engine"] == "fallback"


def test_redact_empty_text_400(client):
    r = client.post("/redact", json={"text": "   "})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_request"


def test_redact_payload_too_large_413(client):
    r = client.post("/redact", json={"text": "a" * (32 * 1024 + 1)})
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"


def test_redact_no_pii_passthrough(client):
    r = client.post("/redact", json={"text": "the weather is nice today"})
    assert r.status_code == 200
    body = r.json()
    assert body["redacted_text"] == "the weather is nice today"
    assert body["entities"] == [] and body["mapping"] == {}


def test_restore_endpoint(client):
    r = client.post("/restore", json={"text": "hi [NAME_1]",
                                      "mapping": {"[NAME_1]": "Ann Lee"}})
    assert r.status_code == 200
    assert r.json()["restored_text"] == "hi Ann Lee"


def test_restore_malformed_mapping_400(client):
    r = client.post("/restore", json={"text": "x", "mapping": {"[NAME_1]": 5}})
    assert r.status_code == 400


def test_health_when_engine_up(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["engine"] == "up"


def test_health_when_engine_down(client):
    client._stub_engine.stop()
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["engine"] == "down"


def test_chat_completions_shared_mapping_and_restore(client):
    body = {
        "model": "gpt-x",
        "messages": [
            {"role": "system", "content": "Agent for Priya Sharma."},
            {"role": "user", "content": "Priya Sharma wants a refund; mail priya@x.com"},
        ],
    }
    r = client.post("/v1/chat/completions", json=body,
                    headers={"Authorization": "Bearer test"})
    assert r.status_code == 200
    data = r.json()
    # the same name across two messages shares [NAME_1]
    assert data["x_firewall"]["engine"] in ("slm", "fallback", "mixed")
    # upstream echoed the redacted user content; restore must bring the name back
    assert "Priya Sharma" in data["choices"][0]["message"]["content"]
    assert "[NAME_1]" not in data["choices"][0]["message"]["content"]


def test_chat_completions_stream_emulation(client):
    body = {"model": "gpt-x", "stream": True,
            "messages": [{"role": "user", "content": "mail priya@x.com"}]}
    r = client.post("/v1/chat/completions", json=body,
                    headers={"Authorization": "Bearer test"})
    assert r.status_code == 200
    text = r.text
    assert "data: " in text
    assert "[DONE]" in text
    assert "priya@x.com" in text   # restored


def test_chat_completions_upstream_500_wrapped(client):
    client._stub_upstream.handler = lambda m, p, b: (500, {"oops": "boom"})
    body = {"model": "gpt-x",
            "messages": [{"role": "user", "content": "mail priya@x.com"}]}
    r = client.post("/v1/chat/completions", json=body,
                    headers={"Authorization": "Bearer test"})
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "upstream_error"


def test_chat_completions_authorization_forwarded(client):
    def ok(m, p, b):
        return 200, {"choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant", "content": "ok"}}]}
    client._stub_upstream.handler = ok

    # (a) with no configured key, the incoming Authorization is forwarded
    import proxy.app as A
    A.settings.upstream_api_key = ""
    client.post("/v1/chat/completions",
                json={"model": "gpt-x",
                      "messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": "Bearer sk-incoming"})
    assert client._stub_upstream.last_headers.get("authorization") == "Bearer sk-incoming"

    # (b) a configured key overrides the incoming header
    A.settings.upstream_api_key = "sk-configured"
    client.post("/v1/chat/completions",
                json={"model": "gpt-x",
                      "messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": "Bearer sk-incoming"})
    assert client._stub_upstream.last_headers.get("authorization") == "Bearer sk-configured"
    A.settings.upstream_api_key = ""


def test_metrics_endpoint(client):
    client.post("/redact", json={"text": "mail priya@x.com"})
    client.post("/redact", json={"text": "no pii here at all"})
    r = client.get("/metrics")
    assert r.status_code == 200
    m = r.json()
    assert m["requests"]["/redact"] >= 2
    assert "p50" in m["redact_latency_ms"]
