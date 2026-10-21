# BENCHMARKS.md - tokens/sec ledger

One row per phase, same machine, model, prompt, and seed. Prefill and decode
tokens/sec are reported separately. The "Zx" in the README is
`decode_tok_s(final) / decode_tok_s(naive)`, both taken from rows in this file.

## Machine

| Field | Value |
|-------|-------|
| CPU   | Intel i7 (AVX2), 16 logical cores |
| RAM   | ~15 GiB |
| OS    | Ubuntu 24.04, Linux 6.17 |
| Compiler | g++ 13.3.0, `-O3 -march=native -fopenmp` (no `-ffast-math`) |

## Fixed benchmark config

| Field | Value |
|-------|-------|
| Model | byte-level GPT: L=4, heads=4, C=128, ffn=512, block=256, vocab=256 |
| Params | 858,880 (~0.86M) - small dev model; a larger showcase model can be swapped in later (loader is config-driven) |
| Checkpoint | `ckpt/best.pt` (iter 1000, val loss 0.293, corpus `data/sample.txt`) |
| Prompt | `"Once upon a time"` (16 byte tokens) |
| Seed | `1337` |
| Tokens generated | 256 (stops at block_size; ~241 decoded) |
| Threads | 1 (pinned via `taskset -c 0`) unless noted |
| Sampling | greedy (`--temp 0.0`) for deterministic timing |

## Ledger

| Phase | Description | Prefill tok/s | Decode tok/s | Speedup vs naive | Notes |
|------:|-------------|--------------:|-------------:|-----------------:|-------|
| 2 | Naive C++ baseline (no cache) | 903.6 | 20.38 | 1.00x | parity max\|delta\|=1.3e-5 vs golden; recompute whole seq each token |
| 3 | + KV-cache | 2358.2 | 2620.6 | **128.6x** | bit-identical to naive (delta=0); each decode step = 1-token forward over cached K/V |
| 4 | + 4-bit quant (int4, group 64) | 1705.8 | 1621.4 | 79.6x | **memory win: 3200->450 KiB = 7.11x smaller**; quality ppl 1.344->1.363 (+1.37%). Decode *slower* than P3 float: tiny model is compute-bound, scalar dequant adds overhead (bandwidth win shows on bigger models / SIMD dequant) |
| 5 | + AVX2 kernels (float) | 7666 | 6359 | **312x** | manual AVX2+FMA dot (compiler won't auto-vectorize a float reduction without breaking IEEE order) -> 2.4x over P3. Per-token matmul 287->65 us (microbench). 1 core. |
| 6 | + speculative decoding (draft 133K params, K=2) | - | 4169 | 0.87x vs P5 greedy | **output bit-identical to greedy**; accept-rate 50.6%; **target forwards 240->120 = 2.0x fewer**. Wall-clock *slower* on this tiny compute-bound CPU model (batched verify ~ Kx FLOPs, cache-resident). The 2x-fewer-target-forwards win shows as wall-clock only when the target forward dominates: memory-bandwidth-bound (large) models or parallel hardware (GPU). |
| 7 | + paged KV-cache + continuous batching (server) | - | - | **1.21x throughput-under-load** | 16 concurrent reqs x 128 tok: sequential 6921 -> batched **8362 tok/s aggregate** (1 thread). Paged blocks (tpb=16) + block table = bounded, fragmentation-free pool; parity (paged==contiguous) 9.5e-6. HTTP server serves concurrent requests. Bigger batches/models scale further (weight reuse + threadable matmuls). |

Phase 2 measured 2026-06-19 on the machine above (1 core). Decode is the headline
denominator. Later rows get filled in as each phase ships and is re-measured here.

**On speculative decoding (Phase 6):** correctly implemented with greedy-match
acceptance, so the output is bit-identical to plain greedy target decoding (the
correctness gate). Accept-rate vs K (1 core): K=2 -> 50.6%, K=3 -> 44.2%, K=4 ->
35.6% (a weak under-trained 133K-param draft + greedy repetition loops keep it
modest). It reduces target forwards ~2x (240->120 at K=2). But wall-clock is
*slower* (best 0.87x at K=2) because on this tiny model every matmul is
cache-resident and compute-bound, so the batched verify of K+1 tokens costs ~Kx
the FLOPs, and there's no parallelism to recover on one CPU core. It pays off
when the target forward is the bottleneck: large memory-bandwidth-bound models
(weights loaded once per batched verify) or a GPU that verifies K positions at
once. The output is the same either way, so it's a free correctness win.

**On OpenMP threading (Phase 5):** single-token decode matmuls are tiny
(out <= 512, in <= 512), so OpenMP fork/join (~20 matmuls/token) is net-negative -
measured: 2-8 threads were *slower* than 1 for decode. The engine therefore only
threads matmuls above `kThreadMinWork` (1<<18 elems), keeping decode serial-AVX2.
Threads are kept for where they pay off: larger models and Phase 7 continuous
batching (multiple requests -> wide matmuls). int4 `matmul_q4` does benefit from
threads (more work/element) but int4 is the memory track, not the speed headline.

| 2026-10-22 | space budget | 13th Gen Intel(R) Core(TM) i7-13620H | L6 C288 H768 V4096 T256 | 7.16M params | model.bin 27.3 MiB, int4 weights 4.26 MiB | engine RSS f32 87.2/87.7 MiB, int4 91.5/92.0 MiB (idle/peak @ 16 concurrent) | `python tools/space_budget.py` |

### 2026-10-22: prefill + decode tuning for the 7.16M PII model (i7-13620H, float32, greedy)

Workload: the 500-char latency input from `eval/run_latency.py` (146 prompt
tokens), plus a tiny prompt for decode-only. Correctness gate: parity unchanged
(max|delta| 5.245e-06, cached-vs-naive 0) and 200/200 greedy outputs on
`data/pii_test.jsonl` byte-identical between the old and new binaries.

| Change | Prefill 146 tok, p50 | Full /generate 500c, p50 | Decode 33 tok, p50 | Speedup |
|---|---|---|---|---|
| baseline (HEAD: per-row OpenMP region, all-position logits) | 331.4 ms | 462.2 ms | n/a | 1.0x |
| one parallel region per matmul over output blocks + last-row-only logits | 84.0 ms | 193.9 ms | 60.4 ms | prefill 3.9x, full 2.4x |
| + kThreadMinWork 1<<16, OMP_NUM_THREADS=4 | 67.6 ms | 158.6 ms | 32.9 ms | full 2.9x vs baseline |

Thread sweep (40 interleaved reps each, p50 / p95):

| config | decode 33 tok | prefill 500c | full 500c |
|---|---|---|---|
| 1<<18, 4 thr | 47.0 / 74.8 | 67.2 / 88.5 | 181.6 / 286.6 |
| 1<<18, 16 thr | 60.4 / 78.4 | 64.6 / 73.0 | 199.9 / 225.9 |
| 1<<16, 4 thr | 32.9 / 46.2 | 67.6 / 84.7 | 158.6 / 228.5 |
| 1<<16, 16 thr | 48.1 / 59.3 | 61.9 / 77.7 | 200.2 / 261.3 |

Negative result, recorded: int4 (group 32) decode is SLOWER than float32 on
this model (33 tokens: 273.7 ms vs 115.5 ms, same session): `matmul_q4`
dequantizes each weight row on every call. int4 is a size win only (4.26 MiB
vs 27.3 MiB), not a speed win.

Firewall side (not engine): a fresh TCP connection per engine call cost ~31 ms
(35.3 ms vs 3.8 ms keep-alive for a 1-token request); `EngineClient` now keeps
a pooled connection, and caps max_tokens at 1.25x the input tokens + 16.
