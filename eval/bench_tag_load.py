"""/tag under load (Phase 5.4): single-stream latency vs concurrent clients
against one engine server.

    python eval/bench_tag_load.py --url http://127.0.0.1:18101 --chars 500 \
        --single 200 --clients 16 --per-client 25

Prints one JSON line: single-stream p50/p95/req/s, concurrent aggregate req/s
and p50/p95 per request.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time

import httpx

BASE = ("Ticket 4417: customer Priya Sharma (priya.sharma@example.com, +91 98765 43210) reports "
        "that order 7781 for a standing desk was delayed. She lives at 14 MG Road, Bengaluru "
        "560001. Please call back before Friday and confirm the new delivery date. ")


def pct(xs, q):
    s = sorted(xs)
    return s[int(q * (len(s) - 1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--chars", type=int, default=500)
    ap.add_argument("--single", type=int, default=200)
    ap.add_argument("--clients", type=int, default=16)
    ap.add_argument("--per-client", type=int, default=25)
    args = ap.parse_args()
    t = (BASE * (args.chars // len(BASE) + 1))[: args.chars]
    url = args.url.rstrip("/") + "/tag"
    with httpx.Client(timeout=60) as c:
        for _ in range(5):
            c.post(url, json={"text": t})
        lat = []
        t0 = time.perf_counter()
        for _ in range(args.single):
            s = time.perf_counter()
            c.post(url, json={"text": t}).raise_for_status()
            lat.append(1000 * (time.perf_counter() - s))
        single_s = time.perf_counter() - t0
    clat, lock = [], threading.Lock()

    def worker():
        with httpx.Client(timeout=120) as c:
            for _ in range(args.per_client):
                s = time.perf_counter()
                c.post(url, json={"text": t}).raise_for_status()
                with lock:
                    clat.append(1000 * (time.perf_counter() - s))
    th = [threading.Thread(target=worker) for _ in range(args.clients)]
    t0 = time.perf_counter()
    for x in th:
        x.start()
    for x in th:
        x.join()
    conc_s = time.perf_counter() - t0
    print(json.dumps({
        "chars": args.chars,
        "single": {"n": args.single, "req_s": args.single / single_s, "p50_ms": pct(lat, .5),
                   "p95_ms": pct(lat, .95), "mean_ms": statistics.fmean(lat)},
        "concurrent": {"clients": args.clients, "n": len(clat), "req_s": len(clat) / conc_s,
                       "p50_ms": pct(clat, .5), "p95_ms": pct(clat, .95)}}))


if __name__ == "__main__":
    main()
