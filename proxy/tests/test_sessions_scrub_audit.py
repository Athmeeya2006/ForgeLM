"""Sessions (/redact session_id), log scrubbing (/v1/scrub + forge-redact CLI)
and the hash-only audit log."""

from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_session_numbering_is_consistent_across_calls(client):
    a = client.post("/redact", json={"text": "mail priya@x.com", "session_id": "tab1"}).json()
    b = client.post("/redact", json={"text": "mail bob@y.com and priya@x.com",
                                     "session_id": "tab1"}).json()
    assert a["redacted_text"] == "mail [EMAIL_1]"
    assert b["redacted_text"] == "mail [EMAIL_2] and [EMAIL_1]"
    r = client.post("/restore", json={"text": "[EMAIL_1] [EMAIL_2]",
                                      "session_id": "tab1"}).json()
    assert r["restored_text"] == "priya@x.com bob@y.com"
    assert client.delete("/session/tab1").json() == {"dropped": True}
    r = client.post("/restore", json={"text": "[EMAIL_1]", "session_id": "tab1"})
    assert r.status_code == 404


def test_session_id_validation(client):
    r = client.post("/redact", json={"text": "x", "session_id": 5})
    assert r.status_code == 400


def test_scrub_endpoint_json_and_ndjson(client):
    lines = ['{"ts":"2026-10-22T10:00:00Z","user":"priya@x.com","ip":"10.1.2.3","n":1700000000}',
             "GET /api?email=priya@x.com 200 1700000000",
             "plain line without pii"]
    r = client.post("/v1/scrub", json={"lines": lines})
    assert r.status_code == 200
    out = r.json()["lines"]
    first = json.loads(out[0])                      # still valid JSON
    assert first["ts"] == "2026-10-22T10:00:00Z"   # timestamps untouched (logs profile)
    assert first["n"] == 1700000000
    assert first["user"].startswith("[EMAIL:") and first["ip"].startswith("[IP:")
    # same email -> same token on every line (correlatable, not identifiable)
    tok = first["user"]
    assert tok in out[1] and "1700000000" in out[1]
    assert out[2] == "plain line without pii"
    r = client.post("/v1/scrub", content="\n".join(lines).encode(),
                    headers={"content-type": "application/x-ndjson"})
    assert r.status_code == 200 and "priya@x.com" not in r.text


def _cli(args, stdin):
    env = dict(os.environ, PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-m", "proxy.cli"] + args, input=stdin,
                          capture_output=True, text=True, cwd=ROOT, env=env,
                          timeout=120)


def test_cli_filter_stdin(tmp_path):
    log = ("2026-10-22 10:00:01 ERROR login failed for priya@x.com from 10.0.0.7\n"
           '{"msg":"charge","card":"4111 1111 1111 1111","order":123456789012}\n'
           "key=AKIAIOSFODNN7EXAMPLE\n")
    p = _cli(["--stats"], log)
    assert p.returncode == 0, p.stderr
    out = p.stdout
    assert "priya@x.com" not in out and "4111 1111 1111 1111" not in out
    assert "AKIAIOSFODNN7EXAMPLE" not in out
    assert "2026-10-22 10:00:01" in out and "123456789012" in out
    assert json.loads(out.splitlines()[1])["order"] == 123456789012
    assert "redactions" in p.stderr
    mp = tmp_path / "map.json"
    p = _cli(["--style", "placeholder", "--mapping-out", str(mp)], log)
    assert "[EMAIL_1]" in p.stdout
    assert json.loads(mp.read_text())["[EMAIL_1]"] == "priya@x.com"
    assert (os.stat(mp).st_mode & 0o777) == 0o600


def test_cli_fail_on_find_gate():
    assert _cli(["--fail-on-find"], "all clean here\n").returncode == 0
    assert _cli(["--fail-on-find"], "mail priya@x.com\n").returncode == 3


def test_audit_log_has_hashes_never_values(client, tmp_path, monkeypatch):
    log = tmp_path / "audit.jsonl"
    monkeypatch.setenv("FIREWALL_AUDIT_LOG", str(log))
    client.post("/redact", json={"text": "mail priya@x.com"})
    client.post("/v1/chat/completions", json={"model": "m", "messages": [
        {"role": "user", "content": "call +91 98765 43210, key AKIAIOSFODNN7EXAMPLE"}]})
    raw = log.read_text()
    assert "priya@x.com" not in raw and "98765" not in raw
    assert "AKIAIOSFODNN7EXAMPLE" not in raw
    events = [json.loads(x) for x in raw.splitlines()]
    assert [e["endpoint"] for e in events] == ["/redact", "/v1/chat/completions"]
    assert events[0]["counts"] == {"EMAIL": 1}
    assert events[0]["values"][0][0] == "EMAIL" and len(events[0]["values"][0][1]) == 16
    assert events[1]["upstream_status"] == 200
    assert events[1]["counts"].get("API_KEY") == 1
    # an auditor holding the key can test membership
    from proxy.session import value_hash
    assert events[0]["values"][0][1] == value_hash("priya@x.com", 16)


def test_health_reports_version_and_policy(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["version"] and "policy" in h
