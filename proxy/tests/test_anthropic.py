"""Anthropic Messages API passthrough (/v1/messages) against a stub upstream:
what leaves the machine is redacted, what comes back is restored, streams
restore placeholders split across events, thinking blocks are untouched."""

from __future__ import annotations

import json

from proxy.tests.conftest import SSE

SECRET = "AKIAIOSFODNN7EXAMPLE"


def _last_user_text(body):
    msg = body["messages"][-1]
    c = msg["content"]
    if isinstance(c, str):
        return c
    out = []
    for b in c:
        if b.get("type") == "text":
            out.append(b["text"])
        elif b.get("type") == "tool_result":
            tc = b["content"]
            out.append(tc if isinstance(tc, str) else
                       " ".join(x.get("text", "") for x in tc))
    return " ".join(out)


def _echo(method, path, body):
    text = _last_user_text(body)
    return 200, {"id": "msg_1", "type": "message", "role": "assistant",
                 "model": body.get("model"), "stop_reason": "end_turn",
                 "content": [{"type": "text", "text": "Reply: " + text}],
                 "usage": {"input_tokens": 1, "output_tokens": 1}}


def _sse_events(text, tool_input_json=None, piece=3):
    evs = [("message_start", {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "content": [],
        "model": "m", "usage": {"input_tokens": 1, "output_tokens": 0}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "thinking", "thinking": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "thinking_delta",
                                           "thinking": "user is [NAME_1]"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("content_block_start", {"type": "content_block_start", "index": 1,
                                 "content_block": {"type": "text", "text": ""}})]
    for i in range(0, len(text), piece):
        evs.append(("content_block_delta", {
            "type": "content_block_delta", "index": 1,
            "delta": {"type": "text_delta", "text": text[i:i + piece]}}))
    evs.append(("content_block_stop", {"type": "content_block_stop", "index": 1}))
    if tool_input_json is not None:
        evs.append(("content_block_start", {
            "type": "content_block_start", "index": 2, "content_block": {
                "type": "tool_use", "id": "tu_1", "name": "send", "input": {}}}))
        for i in range(0, len(tool_input_json), piece):
            evs.append(("content_block_delta", {
                "type": "content_block_delta", "index": 2,
                "delta": {"type": "input_json_delta",
                          "partial_json": tool_input_json[i:i + piece]}}))
        evs.append(("content_block_stop", {"type": "content_block_stop", "index": 2}))
    evs.append(("message_delta", {"type": "message_delta",
                                  "delta": {"stop_reason": "end_turn"},
                                  "usage": {"output_tokens": 5}}))
    evs.append(("message_stop", {"type": "message_stop"}))
    raw = "".join(f"event: {n}\ndata: {json.dumps(d)}\n\n" for n, d in evs)
    # deliver in awkward network chunks that split events mid-line
    return SSE([raw[i:i + 37] for i in range(0, len(raw), 37)])


def _parse_sse(text):
    out = []
    for block in text.strip().split("\n\n"):
        name, data = None, None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        out.append((name, data))
    return out


def test_messages_redacts_and_restores(client):
    client._stub_upstream.handler = _echo
    r = client.post("/v1/messages", headers={"x-api-key": "sk-ant-test",
                                             "anthropic-version": "2023-06-01"},
                    json={"model": "claude-x", "max_tokens": 50,
                          "system": "Support agent for Priya Sharma.",
                          "messages": [{"role": "user", "content":
                                        f"Email priya@acme.com, key {SECRET}"}]})
    assert r.status_code == 200, r.text
    sent = client._stub_upstream.last_raw.decode()
    assert "priya@acme.com" not in sent and SECRET not in sent
    assert "Priya Sharma" not in sent
    body = r.json()
    text = body["content"][0]["text"]
    assert "priya@acme.com" in text            # restored
    assert SECRET not in text and "[API_KEY_1]" in text   # secrets never restored
    assert body["x_firewall"]["entities_redacted"] >= 3
    h = client._stub_upstream.last_headers
    assert h["x-api-key"] == "sk-ant-test" and h["anthropic-version"] == "2023-06-01"


def test_query_string_and_configured_key(client):
    import proxy.app as A
    client._stub_upstream.handler = _echo
    A.settings.anthropic_api_key = "sk-ant-configured"
    try:
        client.post("/v1/messages?beta=true", headers={"authorization": "Bearer x"},
                    json={"model": "m", "max_tokens": 5,
                          "messages": [{"role": "user", "content": "hi"}]})
    finally:
        A.settings.anthropic_api_key = ""
    assert client._stub_upstream.last_path == "/v1/messages?beta=true"
    h = client._stub_upstream.last_headers
    assert h["x-api-key"] == "sk-ant-configured" and "authorization" not in h


def test_tool_result_and_history_are_redacted_thinking_untouched(client):
    client._stub_upstream.handler = _echo
    thinking = {"type": "thinking", "thinking": "Priya Sharma asked",
                "signature": "sig=="}
    body = {"model": "m", "max_tokens": 5, "messages": [
        {"role": "user", "content": "read the env file"},
        {"role": "assistant", "content": [
            thinking,
            {"type": "text", "text": "Sure, reading it for priya@acme.com"},
            {"type": "tool_use", "id": "t1", "name": "read",
             "input": {"path": ".env", "notify": "priya@acme.com"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1",
             "content": f"AWS_KEY={SECRET}\nOWNER=priya@acme.com\n"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": "iVBORw0KGgo="}}]}]}
    r = client.post("/v1/messages", json=body)
    assert r.status_code == 200, r.text
    sent = json.loads(client._stub_upstream.last_raw)
    raw = client._stub_upstream.last_raw.decode()
    assert SECRET not in raw
    # assistant text, tool_use input and tool_result all redacted
    asst = sent["messages"][1]["content"]
    assert "priya@acme.com" not in asst[1]["text"]
    assert asst[2]["input"]["notify"].startswith("[EMAIL_")
    assert asst[2]["input"]["path"] == ".env"
    # thinking block forwarded byte-identical (signature must verify)
    assert asst[0] == thinking
    # image replaced by a marker (fail closed)
    assert sent["messages"][2]["content"][1]["type"] == "text"
    assert r.headers.get("x-firewall-warning")


def test_streaming_restores_split_placeholders(client):
    def stream(method, path, body):
        red = _last_user_text(body)          # e.g. "Mail [EMAIL_1] now"
        tool = json.dumps({"to": red})
        return 200, _sse_events("Reply: " + red, tool_input_json=tool, piece=3)
    client._stub_upstream.handler = stream
    r = client.post("/v1/messages", json={
        "model": "m", "max_tokens": 50, "stream": True,
        "messages": [{"role": "user", "content": "Mail priya@acme.com now"}]})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(r.text)
    names = [n for n, _ in events]
    assert names[0] == "message_start" and names[-1] == "message_stop"
    text = "".join(d["delta"]["text"] for n, d in events
                   if n == "content_block_delta" and d["index"] == 1)
    assert text == "Reply: Mail priya@acme.com now"
    # no partial placeholder ever reached the client
    for n, d in events:
        if n == "content_block_delta" and d["delta"].get("type") == "text_delta":
            assert "[" not in d["delta"]["text"]
    tool_json = "".join(d["delta"]["partial_json"] for n, d in events
                        if n == "content_block_delta" and d["index"] == 2)
    assert json.loads(tool_json) == {"to": "Mail priya@acme.com now"}
    # thinking is passed through unrestored (signature safety)
    think = [d for n, d in events if n == "content_block_delta" and d["index"] == 0]
    assert think[0]["delta"]["thinking"] == "user is [NAME_1]"


def test_count_tokens_is_redacted(client):
    seen = {}

    def ct(method, path, body):
        seen["path"] = path
        return 200, {"input_tokens": 12}
    client._stub_upstream.handler = ct
    r = client.post("/v1/messages/count_tokens", json={
        "model": "m", "messages": [{"role": "user", "content": "priya@acme.com"}]})
    assert r.status_code == 200 and r.json() == {"input_tokens": 12}
    assert seen["path"] == "/v1/messages/count_tokens"
    assert b"priya@acme.com" not in client._stub_upstream.last_raw


def test_upstream_errors_pass_through_verbatim(client):
    err_body = {"type": "error", "error": {"type": "rate_limit_error",
                                           "message": "slow down"}}
    client._stub_upstream.handler = lambda m, p, b: (429, err_body)
    r = client.post("/v1/messages", json={
        "model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 429 and r.json() == err_body


def test_bad_requests_use_anthropic_error_shape(client):
    r = client.post("/v1/messages", json={"model": "m"})
    assert r.status_code == 400
    assert r.json()["type"] == "error"
    assert r.json()["error"]["type"] == "invalid_request_error"
    r = client.post("/v1/messages", content=b"not json",
                    headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_upstream_down(client):
    client._stub_upstream.stop()
    r = client.post("/v1/messages", json={
        "model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "api_error"


def test_profile_header_selects_policy(client):
    client._stub_upstream.handler = _echo
    client.post("/v1/messages", headers={"x-firewall-profile": "secrets_only"},
                json={"model": "m", "max_tokens": 5, "messages": [
                    {"role": "user", "content": f"priya@acme.com {SECRET}"}]})
    raw = client._stub_upstream.last_raw.decode()
    assert "priya@acme.com" in raw and SECRET not in raw
    assert "x-firewall-profile" not in client._stub_upstream.last_headers


def test_pseudonym_style_end_to_end(client):
    client._stub_upstream.handler = _echo
    r = client.post("/v1/messages", headers={"x-firewall-style": "pseudonym"},
                    json={"model": "m", "max_tokens": 5, "messages": [
                        {"role": "user", "content": "Call Priya Sharma on +91 98765 43210"}]})
    raw = client._stub_upstream.last_raw.decode()
    assert "Priya Sharma" not in raw and "98765 43210" not in raw
    assert "[NAME_" not in raw           # realistic stand-ins, not placeholders
    assert r.json()["content"][0]["text"] == \
        "Reply: Call Priya Sharma on +91 98765 43210"
