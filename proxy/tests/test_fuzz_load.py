"""Fuzz and load tests (docs/SPEC.md Section 12).

Fuzz: 10,000 random inputs with an engine stub returning random corruptions.
The server must never crash, never 500, and always return schema-valid JSON;
the fallback engine grounds correctness so a broken SLM cannot take the app down.

Load: 32 concurrent /redact requests x rounds; no deadlock, bounded RSS growth.
"""

from __future__ import annotations

import concurrent.futures
import os
import random

import pytest

FUZZ_N = int(os.environ.get("FUZZ_N", "10000"))


def _rand_codepoint(rng) -> int:
    # any scalar value except the surrogate range (D800-DFFF), which cannot
    # appear in real HTTP text (it is not UTF-8 encodable)
    c = rng.randint(0, 0x10FFFF)
    while 0xD800 <= c <= 0xDFFF:
        c = rng.randint(0, 0x10FFFF)
    return c


def _random_text(rng) -> str:
    kind = rng.random()
    n = rng.randint(0, 2000)
    if kind < 0.3:
        return "".join(chr(_rand_codepoint(rng)) for _ in range(min(n, 200)))
    if kind < 0.6:
        return bytes(rng.randint(0, 255) for _ in range(n)).decode("utf-8", "replace")
    # PII-ish so the redaction path is exercised
    frags = ["Priya Sharma", "priya@x.com", "+91 98765 43210", "hello", "\n",
             "123-45-6789", "ABCDE1234F", "4111 1111 1111 1111", " ", "\r\n", "🎉"]
    return "".join(rng.choice(frags) for _ in range(rng.randint(0, 40)))


def test_fuzz_never_crashes(client):
    rng = random.Random(12345)

    def corrupt(m, p, b):
        r = rng.random()
        if r < 0.2:
            return 200, {"text": ""}
        if r < 0.4:
            return 200, {"text": "[NAME] " + "x" * rng.randint(0, 50)}
        if r < 0.6:
            return 200, {"text": "[BOGUS] [NAME][PHONE]"}
        if r < 0.8:
            return 500, {"error": "boom"}
        return 200, {"text": "".join(chr(rng.randint(32, 200))
                                     for _ in range(rng.randint(0, 80)))}
    client._stub_engine.handler = corrupt

    from proxy import policy
    KNOWN = set(policy.ALL_TYPES)   # V1 + all V2 tiered types
    for _ in range(FUZZ_N):
        text = _random_text(rng)
        r = client.post("/redact", json={"text": text})
        # empty-after-strip -> 400; too-large -> 413; else 200. Never 500.
        assert r.status_code in (200, 400, 413), r.status_code
        body = r.json()
        if r.status_code == 200:
            assert set(body) >= {"redacted_text", "entities", "mapping",
                                 "engine", "latency_ms"}
            assert body["engine"] in ("slm", "fallback")
            for e in body["entities"]:
                assert e["type"] in KNOWN
                assert 0 <= e["start"] <= e["end"] <= len(text)
        else:
            assert body["error"]["code"] in ("invalid_request", "payload_too_large")


def _rss_bytes(pid):
    """Current resident set size of `pid` (not the VmHWM high-water mark, which
    never decreases and would make the growth check depend on warm-up)."""
    try:
        with open(f"/proc/{pid}/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return None


@pytest.mark.parametrize("rounds", [50])
def test_load_concurrent(stub_engine, rounds):
    """32 concurrent clients x `rounds` against a REAL uvicorn process (one
    event loop, as in production). Measuring inside TestClient is misleading:
    it spins up a fresh event loop per request per thread, and the allocator
    growth that causes is a harness artifact, not server behaviour."""
    import socket
    import subprocess
    import sys
    import time

    import httpx

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ, ENGINE_URL=stub_engine.url, PYTHONPATH=root)
    env.pop("FIREWALL_AUDIT_LOG", None)
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "proxy.app:app",
                             "--port", str(port), "--log-level", "warning"],
                            cwd=root, env=env)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if httpx.get(base + "/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.2)
        cl = httpx.Client(timeout=30, limits=httpx.Limits(max_connections=64))

        def one(i):
            r = cl.post(base + "/redact",
                        json={"text": f"user Priya Sharma {i} mail priya@x.com"})
            return r.status_code

        # warm up so lazy imports / pools are allocated before we baseline
        for _ in range(2):
            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
                list(ex.map(one, range(32)))
        rss0 = _rss_bytes(proc.pid)

        for _ in range(rounds):
            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
                results = list(ex.map(one, range(32)))
            assert all(s == 200 for s in results)

        rss1 = _rss_bytes(proc.pid)
        assert proc.poll() is None            # no crash / deadlock exit
        if rss0 is not None and rss1 is not None:
            # no unbounded growth (leak) across 50 x 32 requests
            assert (rss1 - rss0) < 50 * 1024 * 1024
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
