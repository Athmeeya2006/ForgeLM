"""Secret-leak canary (V2 Gate V2-6, acceptance gate 3).

Plant one secret of every Tier 1 type in a chat request, send it through
/v1/chat/completions to the stub upstream, and assert the stub NEVER receives
any planted secret value (byte search over everything it saw). This is the whole
point of the firewall: secrets must not egress.
"""

from __future__ import annotations

import base64

# Each secret is planted in a line matching its published/structured format
# (Tier 1 detects machine-generated credentials by exact format; a bare
# low-entropy human password only in prose is out of Tier 1 scope, see README).
PLANTED = {
    "AWS": "AKIAIOSFODNN7EXAMPLE",
    "ANTHROPIC": "sk-ant-api03-" + "z" * 40,
    "OPENAI": "sk-" + "a" * 32,
    "GITHUB": "ghp_" + "b" * 36,
    "STRIPE": "sk_live_" + "c" * 24,
    "GOOGLE": "AIza" + "d" * 35,
    "HF": "hf_" + "e" * 34,
    "SLACK_WEBHOOK": "https://hooks.slack.com/services/T00000000/B11111111/" + "f" * 24,
    "PASSWORD": "hunter2secretXY",
    "CONN": "postgres://admin:pw12345678@db.example.com:5432/app",
    "JWT": (base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
            + "." + base64.urlsafe_b64encode(b'{"sub":"1"}').decode().rstrip("=")
            + ".signaturepart123"),
}

# how each secret appears in the document ({v} is the planted value)
LINES = {
    "PASSWORD": "db password={v} in the config.",
    "CONN": "connection string {v} in prod.",
}


def _doc():
    lines = ["Deployment notes:"]
    for name, val in PLANTED.items():
        tmpl = LINES.get(name, f"{name} credential is {{v}} please rotate.")
        lines.append(tmpl.format(v=val))
    return "\n".join(lines)


def test_no_secret_reaches_upstream(client):
    captured = {}

    def echo(m, p, b):
        return 200, {"choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant",
                                              "content": "acknowledged"}}]}
    client._stub_upstream.handler = echo

    body = {"model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "You are a deploy assistant."},
                {"role": "user", "content": _doc()},
            ]}
    r = client.post("/v1/chat/completions", json=body,
                    headers={"Authorization": "Bearer test"})
    assert r.status_code == 200

    seen = client._stub_upstream.last_raw
    # every planted secret value must be ABSENT from what the upstream received
    for name, val in PLANTED.items():
        assert val.encode() not in seen, f"LEAKED {name}: {val}"
    assert b"hunter2secret" not in seen

    # and the firewall must report it redacted secrets
    data = r.json()
    assert data["x_firewall"]["entities_redacted"] >= len(PLANTED)


def test_secret_not_restored_in_response(client):
    def echo(m, p, b):
        # upstream echoes back the redacted user content verbatim
        content = b["messages"][-1]["content"]
        return 200, {"choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant", "content": content}}]}
    client._stub_upstream.handler = echo

    secret = "AKIAIOSFODNN7EXAMPLE"
    r = client.post("/v1/chat/completions",
                    json={"model": "m", "messages": [
                        {"role": "user", "content": f"my key is {secret}"}]},
                    headers={"Authorization": "Bearer test"})
    out = r.json()["choices"][0]["message"]["content"]
    # secret is withheld from the mapping, so it is NOT restored on the way back
    assert secret not in out
    assert "[API_KEY_1]" in out
