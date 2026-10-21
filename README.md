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

Live demo (pattern tiers only, runs in the cloud, do not paste real data):
https://forgelm-firewall.vercel.app

## Where it plugs in

| Where data leaks | How the firewall sits in front of it |
|---|---|
| Coding assistants | Claude Code / Anthropic SDK: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`. Continue, Aider, OpenAI SDKs: `OPENAI_BASE_URL=http://127.0.0.1:8080/v1`. Tool results (`.env` files, stack traces) are redacted too; streams are restored chunk by chunk. |
| ChatGPT / Claude / Gemini web UIs | Browser extension in `extension/`: pastes and sends are redacted locally first; replies show your originals again, on your device only. |
| Logs | `kubectl logs -f deploy/api \| forge-redact`, a Kubernetes sidecar, Vector / Fluent Bit configs, `POST /v1/scrub`. Stable `[EMAIL:3fa9c2b1]` tokens keep logs debuggable. |
| Pull requests | `forge-redact --fail-on-find` as a CI gate against keys and personal data in diffs. |
| Documents | `POST /redact_file` and the web UI: PDF, DOCX, PPTX, XLSX, images, in memory. |

Regulated profiles: `dpdp` (India DPDP Act 2023, incl. quasi-identifiers such
as "the CFO of Acme who had the heart attack"), `hipaa` (Safe Harbor: MRN,
health plan ids, dates, ZIPs, ages over 89, ...), `legal` (eDiscovery). Styles:
`[NAME_1]` placeholders, realistic `pseudonym` stand-ins that keep locale and
format (so the cloud model answers better), keyed `hash` tokens, or
irreversible `block`. Policy-as-code YAML (`policies/`), allowlists, block
rules (refuse instead of forward), and a hash-only audit log.

Full guide: [docs/INTEGRATIONS.md](docs/INTEGRATIONS.md).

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

## Quickstart

```bash
# one container: C++ engine + firewall on http://127.0.0.1:8080
docker build -t forgelm/firewall . && docker run --rm -p 8080:8080 forgelm/firewall
# (or, with a persistent audit log and the coding policy)
docker compose -f deploy/docker-compose.yml up -d

# or ONE file, no Python install (engine + weights + firewall bundled; Linux x86_64)
bash tools/build_binary.sh            # -> dist/forgelm-linux-x86_64 (needs PyInstaller at build time)
./dist/forgelm-linux-x86_64           # http://127.0.0.1:8080 ; `... redact < app.log` filters stdin

# or natively
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
pip install -e .                      # adds forge-firewall and forge-redact
forge-firewall                        # starts build/server + the proxy, opens :8080
```

Then open http://127.0.0.1:8080 for the side-by-side UI (original / what the
cloud sees / what you get back), or point a tool at it (table above).

Manual three-process form (what `forge-firewall` does for you):

```bash
./build/server --weights weights/model.bin --tokenizer weights/tokenizer.bin --port 8081
ENGINE_URL=http://127.0.0.1:8081 python -m uvicorn proxy.app:app --port 8080
```

## API

```bash
# redact one blob of text
curl -s localhost:8080/redact -d '{"text":"Contact Priya Sharma at +91 98765 43210"}'
# -> {"redacted_text":"Contact [NAME_1] at [PHONE_1]",
#     "entities":[...], "mapping":{"[NAME_1]":"Priya Sharma","[PHONE_1]":"+91 98765 43210"},
#     "engine":"slm", "latency_ms": ...}

# put PII back
curl -s localhost:8080/restore \
  -d '{"text":"tell [NAME_1] hi","mapping":{"[NAME_1]":"Priya Sharma"}}'
# -> {"restored_text":"tell Priya Sharma hi"}

# OpenAI-compatible chat: redact outbound, restore inbound
curl -s localhost:8080/v1/chat/completions \
  -H 'Authorization: Bearer sk-...' \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Email priya@x.com the invoice"}]}'

curl -s localhost:8080/health
curl -s localhost:8080/metrics
```

Errors everywhere use `{"error":{"code","message"}}` with codes
`invalid_request` (400), `blocked_by_policy` (403), `payload_too_large` (413,
`/redact` over 32 KB, chat bodies over 16 MiB), `upstream_error` (502),
`upstream_timeout` (504), `internal` (500). `/v1/messages` uses Anthropic's
error shape so SDKs and Claude Code show the message.

## Results

All numbers are produced by scripts in `eval/` and written to `results/`; run
`./run_all.sh` to regenerate them from a clean build. The combined accuracy
table (ForgeLM firewall vs Presidio vs regex-fallback-only), the latency table,
and exact repro commands live in [results/eval.md](results/eval.md) and
[results/latency.md](results/latency.md).

Held-out test set (2,000 synthetic examples from template families never used
in training; overlap match; `results/eval.md`, generated by the eval scripts):

| system | precision | recall | F1 | benign text passed through untouched |
|---|---|---|---|---|
| ForgeLM firewall | 1.000 | 1.000 | 1.000 | 1.000 |
| regex fallback only | 0.999 | 1.000 | 0.999 | 0.993 |
| Microsoft Presidio (default recognizers, en_core_web_lg) | 0.645 | 0.850 | 0.733 | 0.516 |

Indian-format identifiers (`results/indian.md`): ForgeLM masks **100%** of
the 1,158 Aadhaar numbers, Indian phone numbers and PIN-code addresses with
the correct type; Presidio gets **63.6%** right (75.9% masked at all) and
leaves 71% of Aadhaar numbers completely unmasked.

Read these honestly: the test set is synthetic and comes from the same
generator family the patterns were written for. **On independent data the
picture reverses.** On 1,000 English rows of ai4privacy/pii-masking-400k (a
public dataset we did not generate; `results/external.md`), Presidio leads:
recall 0.668 vs ForgeLM 0.428, precision 0.683 vs 0.514. ForgeLM is strong
where its formats match (emails 0.99, SSNs 0.89) and weak on names, addresses,
dates and card formats it has not seen. The Indian-format advantage above has
no independent dataset behind it yet. Broader training data in the GPU retrain
is the fix; the numbers above are the honest starting point.

`/redact` latency on an i7-13620H (`results/latency.md`): 500-char inputs p95
about 210 ms (gate: < 250 ms), 16-way concurrent 8.2 req/s.

**Status of the SLM tier:** the validator accepts the model's output for about
40% of held-out inputs (fallback rate 0.604); the rest is served by the
deterministic fallback. Nothing unvalidated is ever used. The GPU retrain
(`tools/train_ada.sh`) is the next step for the contextual tier.

Space budget (measured by `tools/space_budget.py`, recorded in
[BENCHMARKS.md](BENCHMARKS.md), i7-13620H): 7.16M parameters; `model.bin`
27.3 MiB float32, **4.26 MiB int4** (group 32); forge-engine peak RSS about
88 MiB float32 / 92 MiB int4 under 16 concurrent requests. (int4 currently
shrinks the weights, not the process: the float weights stay mapped.)

Acceptance gates (checked by the eval harness): overall recall and precision
>= 0.90, per-type recall >= 0.85, negative pass-through >= 0.995, validator
catches 100% of the crafted corruption cases, 10,000-case fuzz with zero
crashes, `/redact` p95 < 250 ms at 500-char inputs.

## Training the model

**GPU (recommended next run):** `bash tools/train_ada.sh` regenerates 300k
procedurally varied examples (the frozen held-out test set is never touched),
trains `configs/slm_ada.yaml` (same architecture and weight format, about 7x
the CPU run's training budget) on CUDA, exports, re-runs the parity gate and
the held-out eval.

### CPU (laptop-safe)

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
curl -s localhost:8080/redact -d '{"text":"key AKIAIOSFODNN7EXAMPLE for Priya Sharma","policy":{"profile":"standard"}}'
# upload a document
curl -s -F file=@report.pdf "localhost:8080/redact_file?profile=strict"
# list profiles and the full type set
curl -s localhost:8080/policies
```

The key guarantee, tested in CI (`proxy/tests/test_canary.py`): plant a secret of
every Tier 1 type in a chat request and the upstream provider never receives a
single planted byte. V2 numbers: `results/eval_v2.md`.

## What this does not protect against

- Semantic leakage is only partly covered: the `dpdp` / `hipaa` profiles mask
  a unique role tied to an organisation when the same sentence carries a
  sensitive attribute ("the CFO of Acme who had the heart attack"). That is a
  rule layer with best-effort recall; "my manager at the Hyderabad office"
  without a sensitive attribute still passes through.
- Bare human passwords in prose (low entropy, no `key=value` structure) are out
  of Tier 1 scope, which targets machine-generated secrets with published
  formats; put them behind a `password=` assignment to catch them.
- OCR of scanned PDFs and images needs the system `tesseract` binary; without it
  those pages are skipped with a warning (EXIF is still scanned). Handwriting is
  unsupported.
- No true in-place file rebuild yet: output is redacted text, not a re-rendered
  PDF/DOCX with the original layout (deferred to V3).
- Streaming is real for `/v1/chat/completions` and `/v1/messages`, but the
  model's extended-thinking text is shown with placeholders: thinking blocks
  are signed, so they are never modified in either direction.
- Not supported: the OpenAI Responses API (`/v1/responses`), and Cursor (it
  calls custom models from its own servers, which cannot reach your localhost).
- Pseudonyms restore by exact match (plus unambiguous first/last-name
  aliases). If the cloud model inflects or abbreviates a stand-in, that form
  is not restored.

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
