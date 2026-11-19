# ForgeLM Privacy Firewall: design spec

The binding design for the firewall: architecture, wire formats, the
validation algorithm, the HTTP API, the evaluation harness and the acceptance
gates. Section numbers are stable; code comments cite them as
`docs/SPEC.md N.M`. Design decisions and their tradeoffs live in
[DECISIONS.md](../DECISIONS.md).

## 1. Mission

Build a **local privacy firewall** on top of the ForgeLM inference stack. A
small language model, trained from scratch and served by our from-scratch C++
engine, runs fully on a CPU and rewrites text with personal data masked (names,
phone numbers, emails, addresses, account / card / SSN / Aadhaar / PAN numbers,
dates of birth) BEFORE that text is sent to a cloud LLM, logged, or shared.
Nothing sensitive leaves the machine.

The product is an OpenAI-compatible proxy: point any app's base URL at the
firewall, and user and system messages are redacted on the way out and restored
on the way back. The pitch: a privacy layer that runs on any laptop, no GPU, no
data egress.

This mission supersedes the earlier "storytelling SLM" framing. TinyStories
prose is retained only as benign negative carrier text (passages with no PII
that must pass through unchanged).

---

## 2. Project rules

1. Every number in `README.md`, `BENCHMARKS.md` or `results/` comes from a
   script in this repo and can be regenerated with the command printed next
   to it.
2. Held-out test sets (`data/pii_test.jsonl` and any external test split) are
   never used for training, tokenizer fitting, checkpoint selection or
   threshold tuning.
3. The weight format (`docs/WEIGHT_FORMAT.md`) changes only together with the
   exporter, the C++ loader and a version bump. Parity tests are never
   loosened or removed.
4. Dependencies are a closed list (Section 14); additions are justified in
   `DECISIONS.md`. No API keys in tracked files.

## 3. Non-negotiable engineering constraints (inherited, still binding)

- **The inference engine is C++, written from scratch.** Never link, wrap, or
  copy the forward pass from `llama.cpp`, `ggml`, ONNX Runtime, HuggingFace,
  PyTorch C++, or any other inference library. The matmuls, attention,
  KV-cache, quantization, and sampling are our code. A header-only or
  hand-rolled HTTP transport is fine (plumbing, not the engine).
- **Training is PyTorch, but the model architecture is hand-written** in
  `train/model.py`. "From scratch" means random init to trained with our own
  architecture code. We do not write our own autograd.
- **Must run on CPU.** No CUDA at inference time. Training may use a GPU, but
  the exported weights must run and benchmark on an ordinary laptop CPU.
- **Two gates on every optimization, no exceptions:**
  1. Correctness gate: output still matches the reference within tolerance.
  2. Benchmark gate: a measured, recorded speedup vs. the previous phase.
- **Laptop-safe training.** Cap threads (default 6 of 16), run nice'd. The
  machine must stay responsive and cool (build host: i7-13620H, 16 threads,
  Tjunction 100C). "Trains on your laptop without cooking it" is part of the
  product story, so keep it true.

---

## 4. Golden rules

**#1 Correctness before speed.** The PyTorch model is the single source of
truth. `train/reference.py` dumps golden logits; the C++ engine must match them
within tight tolerance (parity max abs logit delta < 1e-4) before any
optimization or product work. Re-run parity after every engine change.

- Lossless ops (KV-cache, SIMD, threading, paging, fusion): output must match
  the baseline to tight tolerance. A mismatch is a real bug.
- Lossy by design (int4 quantization): validate by output quality, not
  bit-parity. For this project, quality = redaction F1 and negative
  pass-through rate on held-out data.

Do not enable `-ffast-math` (it reorders float ops and breaks parity). Use
`-O3 -march=native -fopenmp`.

**#2 Measure, don't guess.** No optimization without a profile. After each
phase, append a `BENCHMARKS.md` row (same machine, model, prompt, seed;
prefill and decode separately). The headline "Zx" is a real ratio between two
recorded runs.

---

## 5. Target architecture (binding)

Two processes on localhost:

1. **`forge-engine`** (existing C++ server, minimally extended): pure
   inference. Given a prompt, generates tokens. Gains stop-token support.
   Nothing else moves into C++.
2. **`firewall`** (NEW, Python 3.11, FastAPI + uvicorn + httpx): the product.
   Owns request handling, calling forge-engine, output validation, placeholder
   numbering, mapping, restore, regex fallback, upstream forwarding, metrics.
   Lives in a new top-level `proxy/` directory.

Rationale (recorded in `DECISIONS.md`): TLS, JSON, and OpenAI-API compatibility
are plumbing where C++ adds risk and no story; the latency-critical token
generation stays in C++.

Data flow for one redaction:
user text -> firewall builds `<|input|>` + text + `<|redact|>` -> POST
forge-engine `/generate` (greedy, stop at `<|endoftext|>`) -> firewall validates
output against input (Section 9) -> on success: number placeholders, build
mapping -> on failure: regex fallback engine (Section 9) -> respond.

Placeholder type set (use exactly this everywhere: gen_pii, prepare_pii,
validator, fallback, proxy):
`NAME, PHONE, EMAIL, ADDRESS, ACCOUNT, CARD, SSN, DOB, ID`.
`ID` covers government identifiers (Aadhaar, PAN, IFSC). Bare form in model
output is `[NAME]`; numbered form after the proxy is `[NAME_1]`.

---

## 6. Phase 1: engine changes (C++)

Modify `engine/src/server.cpp` and the generation code it calls:

6.1 `/generate` accepts optional `"greedy": true` (temperature 0, argmax) and
optional `"stop": ["<|endoftext|>"]`. Stop strings resolve to special-token ids
at request time via the tokenizer; generation halts BEFORE emitting a stop
token. Response gains `"stop_reason": "stop" | "length"`.

6.2 Special tokens round-trip: encoding a string containing the literal
`<|input|>` etc. produces the single special id. Specials are recognized only
as exact literals (the firewall itself inserts them). Note the prompt-injection
implication in `DECISIONS.md`.

6.3 Add `engine/tests/test_stop.cpp`: generation with stop halts correctly;
without stop runs to max_tokens; greedy is deterministic across two runs.

6.4 Parity and tokenizer tests still pass.

Gate P1: all C++ tests green; a curl to `/generate` with a
`<|input|>...<|redact|>` prompt and stop returns text with no `<|endoftext|>`.

---

## 7. Phase 2: data upgrades (Python, `train/gen_pii.py`)

Extend, do not rewrite. Keep the JSONL schema and the held-out-family mechanism.

7.1 Add Indian PII formats as first-class template variants: +91 and 0-prefixed
10-digit phones with common spacings, Aadhaar (4-4-4 digits), PAN (5 letters, 4
digits, 1 letter), IFSC codes, 6-digit PIN codes in addresses, Indian
first/last name pools comparable in size to the existing pools. Map
Aadhaar/PAN/IFSC to the `ID` type.

7.2 Entity consistency: within one example, a repeated entity (same person
twice) appears identically both times in the input, and both occurrences are
redacted in the target.

7.3 Hard negatives: month names and name-like common words used as non-names
(June, Bill, Mark, Amber), street words without addresses, digit strings that
are not PII (order numbers, years, quantities). Negatives pass through unchanged.

7.4 Regenerate: 60k train, 3k val, plus a NEW 2k `data/pii_test.jsonl` drawn
ONLY from held-out families. The test file is never used for training,
tokenizer fitting, or checkpoint selection.

Gate P2: `tools/check_pii_data.py` confirms span offsets exact against input
strings, no held-out family in train, entity-consistency holds, at least 15
percent negatives. Exits nonzero on any violation.

---

## 8. Phase 3: train and export

8.1 Retrain tokenizer and model with `configs/slm.yaml` on the new data, seed
1337. Record final train/val loss in `results/training.md`. Train on CPU if
wall clock is under about 6 hours; otherwise document the GPU used. Do not chase
a loss number; the Phase 6 eval harness is the judge.

8.2 Export `weights/model.bin`, verify the C++ engine loads it and
`engine/tests/test_parity.cpp` passes against the new checkpoint.

Gate P3: parity max abs logit delta < 1e-4; a manual smoke test through
`/generate` produces a plausible redaction for
"Contact Priya Sharma at +91 98765 43210 about invoice 224."

---

## 9. Phase 4: the firewall proxy

Create `proxy/` with `app.py` (FastAPI), `validator.py`, `fallback.py`,
`mapping.py`, `engine_client.py`, `settings.py`, `tests/`.

### 9.1 Validation and span-recovery (implement exactly)

Input: original text S, model output R.
Placeholder pattern: `\[(NAME|PHONE|EMAIL|ADDRESS|ACCOUNT|CARD|SSN|DOB|ID)\]`.

1. Split R by the pattern into alternating literals L0, P1, L1, ..., Ln.
2. Anchored greedy alignment: require S to start with L0 exactly. Set cursor
   c = len(L0). For each placeholder Pi followed by literal Li: find the FIRST
   occurrence of Li in S at index >= c (if Li is empty and Pi is the last
   placeholder, the span runs to end of S). Pi's original span is S[c :
   match_start]. Set c = match_start + len(Li).
3. Reject if: any literal fails to match; c does not end exactly at len(S); any
   recovered span is empty or longer than 100 chars; any span itself contains a
   placeholder pattern; R contains a placeholder type outside the set; R is
   empty while S is not.
4. Consecutive placeholders separated by an empty literal are rejected in v1
   (ambiguous split). Record in `DECISIONS.md`.
5. On success: return ordered entities [(type, start, end, original_value)].

### 9.2 Numbering and mapping (`mapping.py`)

Assign numbered placeholders per request: the first distinct (type, value) pair
gets index 1 for that type; identical (type, value) pairs reuse the same index.
Final redacted text uses `[NAME_1]` style; mapping is
`{"[NAME_1]": "Priya Sharma", ...}`. `restore(text, mapping)` replaces every key
with its value (longest keys first, single pass). Invariant, tested:
`restore(redacted, mapping) == original input S` for validated output.

### 9.3 Regex fallback (`fallback.py`)

Deterministic patterns for every type, including the Indian formats of 7.1
(emails; +91 / 10-digit / US-style phones; 16-digit cards with spacing variants
and a Luhn check; SSN; Aadhaar; PAN; DOB formats; street-address shapes;
capitalized-bigram names best-effort). Emits the same entity structure as 9.1
so numbering/mapping is shared. Used when validation fails, or the engine is
unreachable or times out (engine timeout: 10 seconds).

---

## 10. Phase 4 continued: HTTP API (implement every endpoint exactly)

All endpoints return JSON. Error body everywhere:
`{"error": {"code": "<string>", "message": "<string>"}}`. Codes:
`invalid_request` (400), `payload_too_large` (413), `upstream_error` (502),
`upstream_timeout` (504), `internal` (500). Max input: 32 KB text (413 beyond).

- **GET /health**: 200 `{"status":"ok","engine":"up"|"down","model_loaded":bool}`.
  Responds even when forge-engine is down.
- **POST /redact**: req `{"text":"..."}` (non-empty after strip else 400).
  Resp 200 `{redacted_text, entities:[{placeholder,type,start,end}], mapping,
  engine:"slm"|"fallback", latency_ms}`. Offsets are into the ORIGINAL text.
  No-PII text returns input unchanged, empty entities/mapping, engine "slm".
- **POST /restore**: req `{"text","mapping"}`. Resp `{"restored_text"}`. Unknown
  placeholders left as-is. Malformed mapping (non-string keys/values) is 400.
- **POST /v1/chat/completions** (OpenAI-compatible): env `UPSTREAM_BASE_URL`
  (default https://api.openai.com), `UPSTREAM_API_KEY` (falls back to incoming
  Authorization). Redact user/system string messages (shared mapping across
  messages), forward to `{UPSTREAM_BASE_URL}/v1/chat/completions` (timeout
  120s), restore `choices[*].message.content`. Non-string content passes
  through with an `x_firewall_warning`. If `stream:true`: request
  NON-streaming upstream, emit restored answer as a single SSE data chunk then
  `data: [DONE]` (v1 limitation, recorded). Upstream non-2xx passes through
  status and body wrapped as `upstream_error`. Response includes
  `x_firewall:{engine,entities_redacted}`.
- **GET /metrics**: 200 JSON: per-endpoint request counts, slm vs fallback,
  validation-failure count, /redact latency p50/p95 (in-process rolling window
  of last 1000; no external metrics deps).

---

## 11. Phase 5: evaluation harness (`eval/`)

11.1 `eval/run_eval.py`: runs the real `/redact` code path (imported, not
re-implemented) over `data/pii_test.jsonl`. Metrics per type and overall:
span-level precision/recall/F1 under exact-match and under overlap (any char
overlap with correct type). Negatives: pass-through rate (byte-identical). Also
report fallback-trigger rate.

11.2 `eval/run_presidio.py`: same test set, same metrics, through
presidio-analyzer (default recognizers plus phone/email/credit-card). Same
table format.

11.3 `eval/run_latency.py`: p50/p95 of POST `/redact` for 100 / 500 / 2000-char
inputs, 200 requests each, single stream, plus 16-way concurrent aggregate
throughput.

11.4 `results/eval.md`: one combined table (ForgeLM firewall vs Presidio vs
regex-fallback-only), all metrics, the latency table, and exact repro commands.

---

## 12. Phases and gates summary

- P1 engine stop support: C++ tests green, curl demo works.
- P2 data: `check_pii_data.py` exits 0.
- P3 train/export: parity < 1e-4, smoke redaction sensible.
- P4 proxy core plus API: all unit and integration tests green.
- P5 eval: `results/eval.md` generated by scripts.
- P6 hardening: fuzz 10k zero crashes, load test passes.
- P7 docs: `run_all.sh` green end to end from a clean clone.

Phase 6 tests (`proxy/tests/`): validator unit cases (dropped/inserted/reordered
words, placeholder at pos 0 and end, adjacent placeholders rejected, unknown
type rejected, unicode incl. Devanagari, CRLF, 100 ok vs 101 rejected, empty
output rejected); mapping unit cases (repeated same index, restore==identity on
50 cases, overlapping [NAME_1] vs [NAME_12]); fallback unit cases (every type
positive+negative, Luhn rejects non-card); integration (slm + fallback path with
stubbed engine, engine down, timeout, 413, empty 400; chat completions with stub
upstream: shared mapping, restore, SSE emulation, upstream 500 wrapped,
Authorization forwarding); fuzz 10k random inputs with corrupting engine stub
(never crash, never 500, always valid JSON); load 32 concurrent x 50 rounds (no
deadlock, RSS growth < 50 MB).

---

## 13. Acceptance gates (hard numbers, measured by the eval harness)

1. Held-out overall recall (overlap) >= 0.90 and precision >= 0.90; per-type
   recall >= 0.85 for every type.
2. Negative pass-through rate >= 0.995.
3. Validator corruption suite: 100 percent of crafted corruption cases caught
   (zero corrupted outputs forwarded as slm-engine results).
4. Fuzz: 10,000 cases, zero crashes, zero 500s.
5. Latency: `/redact` p95 < 250 ms at 500-char inputs on the build machine
   (record the CPU model next to the number).
6. `results/eval.md` contains the Presidio comparison table.

A failing gate is fixed by changing the system, never by editing the gate.
Current measured values against each gate are in `results/`.

---

## 14. Dependencies (closed list)

Python: fastapi, uvicorn, httpx, pytest, numpy, torch, pyyaml,
presidio-analyzer + spacy model (eval only). Nothing else without a
justification in `DECISIONS.md`. C++: no new external libraries.

---

## 15. Repo layout

```
ForgeLM/
  docs/SPEC.md         # this file
  DECISIONS.md         # ambiguity resolutions, one line each
  BENCHMARKS.md        # tokens/sec ledger
  README.md            # punchline + firewall quickstart + results table
  run_all.sh           # build + all tests + eval; definition of done
  docs/WEIGHT_FORMAT.md
  configs/slm.yaml     # the real model (n_layer 6, n_embd 288)
  train/               # model.py, tokenizer.py, gen_pii.py, prepare_pii.py,
                       # train.py, export.py, reference.py
  engine/              # from-scratch C++ (src/, tests/, bench/, tools/)
  proxy/               # NEW: FastAPI firewall (app.py, validator.py,
                       # fallback.py, mapping.py, engine_client.py, tests/)
  eval/                # run_eval.py, run_presidio.py, run_latency.py
  results/             # training.md, eval.md (script-generated only)
  weights/             # model.bin, tokenizer.bin (gitignore large files)
  data/                # pii_train/val/test.jsonl, packed tokens, TinyStories
  tools/               # check_pii_data.py, tokenizer_golden.py, parity scripts
```

---

## 16. What already exists (the foundation, parity-green)

Built before the firewall phases; the spec assumes these:

- **BPE tokenizer** (`train/tokenizer.py` + `engine/src/tokenizer.{h,cpp}`):
  byte-level BPE, hand-written pre-tokenizer (no regex), specials
  `<|endoftext|>`, `<|input|>`, `<|redact|>`. Artifact `tokenizer.bin` (FLT1).
  Round-trip test `tokenizer_roundtrip` (17/17 vs Python).
- **Llama-style model v2** (`train/model.py` `SLM`): RoPE, RMSNorm, SwiGLU, no
  biases, tied embeddings. Weight format v2 (FLM2). C++ forward on all paths
  (naive / KV-cached / batched / paged). Parity max abs delta 3.8e-6.
- **PII corpus** (`train/gen_pii.py`, `train/prepare_pii.py`): synthetic
  entities in carrier templates plus TinyStories negatives; SFT packing with
  loss masked to the target region. (Phase 2 extends this with Indian formats,
  entity consistency, hard negatives, and the held-out test split.)
- **Engine optimizations** (from the original 8 phases): KV-cache, int4
  grouped quant, AVX2/FMA kernels, gated OpenMP, speculative decoding, paged
  KV-cache, continuous-batching HTTP server.

---

