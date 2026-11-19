"""Latency + throughput of POST /redact (docs/SPEC.md 11.3).

p50/p95 for 100 / 500 / 2000-char inputs (200 requests each, single stream),
plus 16-way concurrent aggregate throughput. Requires the firewall running:

    uvicorn proxy.app:app --port 8080 &
    ./build/server --weights weights/model.bin --tokenizer weights/tokenizer.bin &
    python eval/run_latency.py --url http://127.0.0.1:8080

Records the CPU model next to the numbers (acceptance gate 5).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import platform
import statistics
import time

import httpx


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def make_text(n: int) -> str:
    unit = "Contact Priya Sharma at priya.sharma@example.com or +91 98765 43210. "
    s = (unit * ((n // len(unit)) + 1))[:n]
    return s


def measure(url, text, reps):
    lat = []
    with httpx.Client(timeout=30) as c:
        for _ in range(reps):
            t0 = time.perf_counter()
            r = c.post(f"{url}/redact", json={"text": text})
            r.raise_for_status()
            lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    p = lambda q: lat[min(len(lat) - 1, int(q / 100 * (len(lat) - 1)))]
    return p(50), p(95), statistics.mean(lat)


def throughput(url, text, concurrency, total):
    def one(_):
        with httpx.Client(timeout=30) as c:
            r = c.post(f"{url}/redact", json={"text": text})
            return r.status_code == 200
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        ok = list(ex.map(one, range(total)))
    dt = time.perf_counter() - t0
    return sum(ok) / dt, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out", default="results/latency.md")
    args = ap.parse_args()

    cpu = cpu_model()
    print(f"CPU: {cpu}")
    print(f"firewall: {args.url}")

    rows = []
    for n in (100, 500, 2000):
        p50, p95, mean = measure(args.url, make_text(n), args.reps)
        rows.append((n, p50, p95, mean))
        print(f"  {n:5d} chars: p50={p50:.1f}ms p95={p95:.1f}ms mean={mean:.1f}ms")

    tput, dt = throughput(args.url, make_text(500), 16, 16 * 20)
    print(f"  16-way concurrent (500 char): {tput:.1f} req/s over {dt:.2f}s")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write("# Latency and throughput\n\n")
        f.write(f"CPU: `{cpu}`. {args.reps} requests per size, single stream.\n\n")
        f.write("| input chars | p50 (ms) | p95 (ms) | mean (ms) |\n")
        f.write("|-------------|----------|----------|-----------|\n")
        for n, p50, p95, mean in rows:
            f.write(f"| {n} | {p50:.1f} | {p95:.1f} | {mean:.1f} |\n")
        f.write(f"\n16-way concurrent (500-char inputs): "
                f"**{tput:.1f} req/s** aggregate.\n")
        p95_500 = next(p95 for n, p50, p95, mean in rows if n == 500)
        f.write(f"\nAcceptance gate 5 (p95 < 250 ms at 500 chars): "
                f"**{'PASS' if p95_500 < 250 else 'FAIL'}** "
                f"(measured {p95_500:.1f} ms on {cpu}).\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
