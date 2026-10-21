"""OpenAI passthrough upgrades: true streaming with split-placeholder restore,
tool call arguments, all roles redacted, /v1/models passthrough."""

from __future__ import annotations

import json

from proxy.tests.conftest import SSE


def _chunks(text, piece=4, tool_args=None):
    out = [{"id": "c1", "object": "chat.completion.chunk", "created": 1,
            "model": "m", "choices": [{"index": 0, "delta": {"role": "assistant"},
                                       "finish_reason": None}]}]
    for i in range(0, len(text), piece):
        out.append({"id": "c1", "object": "chat.completion.chunk", "created": 1,
                    "model": "m", "choices": [{"index": 0, "delta": {
                        "content": text[i:i + piece]}, "finish_reason": None}]})
    if tool_args is not None:
        for i in range(0, len(tool_args), piece):
            out.append({"id": "c1", "object": "chat.completion.chunk",
                        "created": 1, "model": "m", "choices": [{
                            "index": 0, "finish_reason": None, "delta": {
                                "tool_calls": [{"index": 0, "function": {
                                    "arguments": tool_args[i:i + piece]}}]}}]})
    out.append({"id": "c1", "object": "chat.completion.chunk", "created": 1,
                "model": "m", "choices": [{"index": 0, "delta": {},
                                           "finish_reason": "stop"}]})
    raw = "".join(f"data: {json.dumps(c)}\n\n" for c in out) + "data: [DONE]\n\n"
    return SSE([raw[i:i + 29] for i in range(0, len(raw), 29)])


def _stream_text(resp_text):
    content, args, done = [], [], False
    for block in resp_text.strip().split("\n\n"):
        data = block[len("data: "):]
        if data == "[DONE]":
            done = True
            continue
        obj = json.loads(data)
        for ch in obj["choices"]:
            d = ch.get("delta", {})
            if d.get("content"):
                assert "[" not in d["content"], d["content"]   # no partial leak
                content.append(d["content"])
            for tc in d.get("tool_calls") or []:
                args.append(tc["function"]["arguments"])
    return "".join(content), "".join(args), done


def test_real_streaming_restores(client):
    def up(method, path, body):
        red = body["messages"][-1]["content"]
        return 200, _chunks("Reply: " + red, tool_args=json.dumps({"to": red}))
    client._stub_upstream.handler = up
    r = client.post("/v1/chat/completions", json={
        "model": "m", "stream": True,
        "messages": [{"role": "user", "content": "Ping Priya Sharma at priya@x.com"}]})
    assert r.status_code == 200
    sent = json.loads(client._stub_upstream.last_raw)
    assert sent["stream"] is True and "policy" not in sent
    text, args, done = _stream_text(r.text)
    assert done
    assert text == "Reply: Ping Priya Sharma at priya@x.com"
    assert json.loads(args) == {"to": "Ping Priya Sharma at priya@x.com"}
    assert int(r.headers["x-firewall-entities"]) >= 2


def test_all_roles_and_tool_calls_redacted(client):
    seen = {}

    def up(method, path, body):
        seen.update(body)
        return 200, {"id": "x", "object": "chat.completion", "choices": [{
            "index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{
                    "id": "c", "type": "function", "function": {
                        "name": "mail",
                        "arguments": body["messages"][1]["tool_calls"][0]
                        ["function"]["arguments"]}}]}}]}
    client._stub_upstream.handler = up
    r = client.post("/v1/chat/completions", json={"model": "m", "messages": [
        {"role": "user", "content": "mail her"},
        {"role": "assistant", "content": "Mailing priya@x.com", "tool_calls": [{
            "id": "c", "type": "function", "function": {
                "name": "mail", "arguments": json.dumps({"to": "priya@x.com"})}}]},
        {"role": "tool", "tool_call_id": "c",
         "content": "sent to priya@x.com, token AKIAIOSFODNN7EXAMPLE"}],
        "policy": {"profile": "standard"}})
    assert r.status_code == 200, r.text
    raw = client._stub_upstream.last_raw.decode()
    assert "priya@x.com" not in raw and "AKIAIOSFODNN7EXAMPLE" not in raw
    assert "policy" not in seen
    args = json.loads(r.json()["choices"][0]["message"]["tool_calls"][0]
                      ["function"]["arguments"])
    assert args == {"to": "priya@x.com"}       # restored for the client


def test_models_passthrough(client):
    client._stub_upstream.handler = lambda m, p, b: (200, {"data": [{"id": "m1"}]})
    r = client.get("/v1/models", headers={"authorization": "Bearer sk-x"})
    assert r.status_code == 200 and r.json()["data"][0]["id"] == "m1"
    assert client._stub_upstream.last_headers["authorization"] == "Bearer sk-x"
