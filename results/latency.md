# Latency and throughput

CPU: `13th Gen Intel(R) Core(TM) i7-13620H`. 200 requests per size, single stream.

| input chars | p50 (ms) | p95 (ms) | mean (ms) |
|-------------|----------|----------|-----------|
| 100 | 42.9 | 65.0 | 44.9 |
| 500 | 120.2 | 211.5 | 136.4 |
| 2000 | 413.4 | 421.6 | 414.3 |

16-way concurrent (500-char inputs): **8.2 req/s** aggregate.

Acceptance gate 5 (p95 < 250 ms at 500 chars): **PASS** (measured 211.5 ms on 13th Gen Intel(R) Core(TM) i7-13620H).
