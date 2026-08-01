# ForgeLM Privacy Firewall

A local privacy firewall built on a from-scratch stack: a small language model
(hand-written architecture, trained in PyTorch) served by a from-scratch C++
inference engine (no llama.cpp, ggml, ONNX, or libtorch), wrapped in an
OpenAI-compatible proxy. It rewrites text with personal data masked BEFORE that
text is sent to a cloud LLM, logged, or shared. Everything runs on a laptop CPU,
so nothing sensitive leaves the machine.

Point any app's OpenAI base URL at the firewall. User and system messages are
redacted on the way out ("Priya Sharma" becomes `[NAME_1]`, phone numbers become
`[PHONE_1]`, and so on), the upstream model sees only masked text, and the reply
is un-masked on the way back. If the model ever produces output that does not
line up perfectly with the input, a deterministic regex engine takes over, so a
hallucinating model can never silently corrupt or leak text.

Redacted types: `NAME, PHONE, EMAIL, ADDRESS, ACCOUNT, CARD, SSN, DOB, ID`
(ID covers Aadhaar, PAN, IFSC). Western and Indian formats are both supported.

## Why this design

- The token generation (the latency-critical, "from scratch" part) stays in the
  C++ engine: KV-cache, AVX2 kernels, int4 quantization, paged cache, continuous
  batching. See [BENCHMARKS.md](BENCHMARKS.md).
- The product logic (validation, numbering, restore, regex fallback, upstream
  forwarding, metrics) lives in a small Python FastAPI proxy, where TLS, JSON,
  and OpenAI compatibility are plumbing that adds no risk and no story.
- The redaction is verified, not trusted: the proxy re-derives every masked
  span's exact location in the original text by anchored greedy alignment and
  rejects anything that does not consume the input exactly.

Full spec and design decisions: [CLAUDE.md](CLAUDE.md), [DECISIONS.md](DECISIONS.md).

## Quickstart (three commands)

```bash
# 1. build the C++ engine
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j

# 2. start the inference engine (serves POST /generate)
./build/server --weights weights/model.bin --tokenizer weights/tokenizer.bin --port 8080

# 3. start the firewall (OpenAI-compatible proxy)
.venv/bin/python -m uvicorn proxy.app:app --port 8000
```

## API

```bash
# redact one blob of text
curl -s localhost:8000/redact -d '{"text":"Contact Priya Sharma at +91 98765 43210"}'
# -> {"redacted_text":"Contact [NAME_1] at [PHONE_1]",
#     "entities":[...], "mapping":{"[NAME_1]":"Priya Sharma","[PHONE_1]":"+91 98765 43210"},
#     "engine":"slm", "latency_ms": ...}

# put PII back
curl -s localhost:8000/restore \
  -d '{"text":"tell [NAME_1] hi","mapping":{"[NAME_1]":"Priya Sharma"}}'
# -> {"restored_text":"tell Priya Sharma hi"}

# OpenAI-compatible chat: redact outbound, restore inbound
curl -s localhost:8000/v1/chat/completions \
  -H 'Authorization: Bearer sk-...' \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Email priya@x.com the invoice"}]}'

curl -s localhost:8000/health
curl -s localhost:8000/metrics
```

Errors everywhere use `{"error":{"code","message"}}` with codes
`invalid_request` (400), `payload_too_large` (413, over 32 KB),
`upstream_error` (502), `upstream_timeout` (504), `internal` (500).

## Results

All numbers are produced by scripts in `eval/` and written to `results/`; run
`./run_all.sh` to regenerate them from a clean build. The combined accuracy
table (ForgeLM firewall vs Presidio vs regex-fallback-only), the latency table,
and exact repro commands live in [results/eval.md](results/eval.md) and
[results/latency.md](results/latency.md).

Measured baseline (regex-fallback-only, held-out test set of 2,000 examples,
overlap match): precision 0.918, recall 0.920, F1 0.919, negative pass-through
0.990. The SLM path numbers are filled in by `eval/run_eval.py` once the model
is trained and the engine is serving (see `results/eval.md`).

Acceptance gates (checked by the eval harness): overall recall and precision
>= 0.90, per-type recall >= 0.85, negative pass-through >= 0.995, validator
catches 100% of the crafted corruption cases, 10,000-case fuzz with zero
crashes, `/redact` p95 < 250 ms at 500-char inputs.

## Training the model (CPU, laptop-safe)

The model is a Llama-style decoder (RoPE, RMSNorm, SwiGLU, tied embeddings,
~7M parameters) written by hand in [train/model.py](train/model.py). It is
supervised-fine-tuned on a synthetic PII corpus with loss masked to the redacted
target. Training is capped at 6 threads and run nice'd so the machine stays
responsive; on an i7-13620H it takes a few hours on CPU (no GPU required).

```bash
python train/gen_pii.py --n 60000 --split train --out data/pii_train.jsonl
python train/gen_pii.py --n 3000  --split val   --out data/pii_val.jsonl
python train/gen_pii.py --n 2000  --split test  --out data/pii_test.jsonl
python tools/check_pii_data.py                 # data gate
python train/prepare_pii.py --vocab-size 4096  # BPE tokenizer + packed tokens
python train/train.py --config configs/slm.yaml
python train/export.py --ckpt ckpt/best.pt --out weights/model.bin
python train/reference.py --ckpt ckpt/best.pt --out tests/golden_logits.bin
ctest --test-dir build --output-on-failure   # parity gate (C++ == PyTorch)
```

## Universal ingestion and full-spectrum redaction (V2)

Beyond names and phone numbers, the firewall now runs **three detection tiers**,
merged with higher tiers winning on overlap:

1. **Tier 1, secrets** (`proxy/secrets.py`): deterministic, exact detection of
   machine-generated credentials, AWS/GCP/Azure keys, OpenAI/Anthropic/Stripe/
   GitHub/Slack/Twilio/SendGrid/HuggingFace tokens, JWTs, PEM private keys,
   connection strings, `key=value` credentials, and keyword-gated high-entropy
   blobs. Recall on published formats is 1.0 by construction. Secrets are never
   routed through the SLM and, by default, never round-trip back (fail closed).
2. **Tier 2, structured PII** (`proxy/fallback.py`): cards (Luhn), Aadhaar, PAN,
   IBAN (mod-97), IPs, MACs, IMEIs (Luhn), UPI IDs, crypto addresses, GPS,
   passports, emails, phones.
3. **Tier 3, contextual** (the SLM): names, addresses, contextual identifiers.

### Supported file types (all processed in memory, never stored)

| category | formats | notes |
|----------|---------|-------|
| documents | PDF, DOCX, PPTX, XLSX | text layer + tables/notes/headers; DOCX comment authors and doc metadata are scanned too |
| text | txt, md, csv, json, yaml, xml, html, source, .env | utf-8 with replacement fallback |
| images | png, jpeg, webp, tiff | EXIF (GPS, author, serial) always scanned; pixel OCR when `tesseract` is installed |
| archives | zip | recursive, with depth / count / size / ratio limits (zip bombs rejected) |

Dispatch is by **magic bytes, not extension**. Long documents are chunked for
the SLM (Tier 1 and 2 run on the full text so nothing straddling a boundary is
missed); numbering is request-global so the same entity shares one placeholder
across pages and chunks. Limits: 25 MB upload, 300 PDF pages, 60 s per file.

### Policy profiles

`secrets_only`, `standard` (default), `strict` (adds health / org keyword terms).
Every endpoint accepts `{"policy":{"profile","include","exclude"}}`. Set
`RETURN_SECRET_MAPPING=true` to allow secret originals back in the mapping
(default withholds them).

```bash
# redact with a profile and see per-tier counts
curl -s localhost:8000/redact -d '{"text":"key AKIAIOSFODNN7EXAMPLE for Priya Sharma","policy":{"profile":"standard"}}'
# upload a document
curl -s -F file=@report.pdf "localhost:8000/redact_file?profile=strict"
# list profiles and the full type set
curl -s localhost:8000/policies
```

The key guarantee, tested in CI (`proxy/tests/test_canary.py`): plant a secret of
every Tier 1 type in a chat request and the upstream provider never receives a
single planted byte. V2 numbers: `results/eval_v2.md`.

## What this does not protect against

- Semantic leakage: "my manager at the Hyderabad office" names a person
  indirectly; there is no explicit span to redact, so it passes through.
- Bare human passwords in prose (low entropy, no `key=value` structure) are out
  of Tier 1 scope, which targets machine-generated secrets with published
  formats; put them behind a `password=` assignment to catch them.
- OCR of scanned PDFs and images needs the system `tesseract` binary; without it
  those pages are skipped with a warning (EXIF is still scanned). Handwriting is
  unsupported.
- No true in-place file rebuild yet: output is redacted text, not a re-rendered
  PDF/DOCX with the original layout (deferred to V3).
- Streaming chat is emulated (the upstream call is non-streaming and the restored
  answer is sent as one SSE chunk); incremental cross-chunk restore is future work.

## Tests

```bash
./run_all.sh          # build + C++ tests + data check + pytest + eval + latency
ctest --test-dir build --output-on-failure   # C++: parity, tokenizer, stop
python -m pytest proxy/tests/ -q              # Python: validator/mapping/fallback/
                                              #         integration/fuzz(10k)/load
```

## Engine internals

The original ForgeLM build ladder (naive baseline through paged cache) is
documented in [BENCHMARKS.md](BENCHMARKS.md) and [PROGRESS.md](PROGRESS.md).
Decode went from ~20 tok/s (naive) to thousands of tok/s via KV-cache and
hand-written AVX2 kernels, with int4 quantization (~7x smaller weights), a
paged KV-cache, and continuous batching for concurrent requests. The weight
format is specified in [docs/WEIGHT_FORMAT.md](docs/WEIGHT_FORMAT.md); the C++
loader reads all dimensions from the header, so a larger model drops in by
re-exporting `model.bin`.
