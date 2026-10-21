"""V2 API surface + hardening (Sections 5, 7)."""

from __future__ import annotations

import concurrent.futures
import io
import random
import zipfile


def test_policies_endpoint(client):
    r = client.get("/policies")
    assert r.status_code == 200
    body = r.json()
    assert {"secrets_only", "standard", "strict"} <= set(body["profiles"])
    assert "API_KEY" in body["tiers"]["secret"]
    assert "NAME" in body["tiers"]["contextual"]


def test_redact_reports_tiers_and_policy(client):
    r = client.post("/redact", json={
        "text": "Priya Sharma key AKIAIOSFODNN7EXAMPLE ip 10.0.0.1",
        "policy": {"profile": "standard"}})
    body = r.json()
    assert body["tiers"]["secret"] >= 1
    assert body["tiers"]["structured"] >= 1
    assert body["policy_effective"]["profile"] == "standard"


def test_redact_invalid_policy_400(client):
    r = client.post("/redact", json={"text": "x", "policy": {"profile": "nope"}})
    assert r.status_code == 400
    r2 = client.post("/redact", json={"text": "x", "policy": {"include": ["ZZZ"]}})
    assert r2.status_code == 400


def test_chat_drops_non_text_parts(client):
    # image part cannot be extracted safely -> dropped, not forwarded (fail closed)
    client._stub_upstream.handler = lambda m, p, b: (200, {"choices": [
        {"index": 0, "finish_reason": "stop",
         "message": {"role": "assistant", "content": "ok"}}]})
    body = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "my key AKIAIOSFODNN7EXAMPLE"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]}]}
    r = client.post("/v1/chat/completions", json=body,
                    headers={"Authorization": "Bearer t"})
    assert r.status_code == 200
    seen = client._stub_upstream.last_raw
    assert b"AKIAIOSFODNN7EXAMPLE" not in seen        # secret redacted
    assert b"data:image/png" not in seen              # image part dropped
    assert "x_firewall_warning" in r.json()


def test_redact_file_unsupported_415(client):
    r = client.post("/redact_file",
                    files={"file": ("x.bin", b"\x00\x01\x02\xff" * 40, "application/octet-stream")})
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_media_type"


def test_redact_file_zip_bomb_400(client):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("big.txt", b"0" * (5 * 1024 * 1024))
    r = client.post("/redact_file",
                    files={"file": ("b.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "archive_limits_exceeded"


def test_file_fuzz_2000_never_crashes(client):
    """V2-6: 2000 mutated files -> clean 2xx/4xx JSON, never a 500/crash."""
    rng = random.Random(99)
    prefixes = [b"%PDF-1.4", b"PK\x03\x04", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff",
                b"BM", b"", b"hello text"]
    for _ in range(2000):
        data = rng.choice(prefixes) + bytes(rng.randint(0, 255)
                                            for _ in range(rng.randint(0, 200)))
        r = client.post("/redact_file",
                        files={"file": ("f.bin", data, "application/octet-stream")})
        assert r.status_code in (200, 400, 413, 415), r.status_code
        assert "error" in r.json() or "redacted_text" in r.json()


def test_mixed_concurrency(client):
    """V2-6: 8 file uploads + 16 text requests concurrently, no deadlock."""
    txt = b"Priya Sharma priya@x.com key AKIAIOSFODNN7EXAMPLE"

    def do_file(i):
        return client.post("/redact_file",
                           files={"file": (f"f{i}.txt", txt, "text/plain")}).status_code

    def do_text(i):
        return client.post("/redact", json={"text": f"user {i} priya@x.com"}).status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(do_file, i) for i in range(8)] + \
               [ex.submit(do_text, i) for i in range(16)]
        results = [f.result() for f in futs]
    assert all(s == 200 for s in results)
