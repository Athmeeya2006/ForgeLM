# DECISIONS.md

One line per resolved ambiguity (CLAUDE.md prime directive 4). Newest first.

## V2: universal ingestion + full-spectrum redaction

- Layered detection: Tier 1 secrets (proxy/secrets.py) > Tier 2 structured regex
  (fallback.py) > Tier 3 SLM (validator + fallback names). Higher tier wins on
  overlap; merge in redactor._merge. Secrets are never routed through the SLM.
- New placeholder types (deterministic tiers only, so the V1 validator's 9-type
  set is unchanged): API_KEY, SECRET, PRIVATE_KEY, JWT, PASSWORD, CONN_STRING,
  WEBHOOK (Tier 1); IP, MAC, DEVICE_ID, IBAN, UPI, CRYPTO, GPS, PLATE, PASSPORT
  (Tier 2); HEALTH, CUSTOM (strict-profile keyword terms).
- SWIFT/BIC detection deferred: the [A-Z]{6}[A-Z0-9]{2} shape false-positives on
  ordinary uppercase words and V2 gives it no distinct placeholder type. Noted.
- Bare human passwords in prose (low entropy, no key=value) are out of Tier 1
  scope (Tier 1 targets machine-generated secrets with published formats). The
  canary confirmed this boundary; documented in README limitations.
- RETURN_SECRET_MAPPING defaults false: Tier 1 originals are withheld (None) from
  the returned mapping and never restored, so a redacted secret cannot round-trip
  (fail closed). mapping.restore skips None values.
- Chat with non-text content parts (images, file refs) DROPS them (does not
  forward) and warns: fail closed. OCR of inline images needs tesseract (absent).
- New deps (user-requested V2 ingestion, recorded per prime directive 4):
  pdfplumber, pypdfium2, python-pptx, openpyxl, Pillow, python-magic. Test-only:
  piexif (builds the EXIF fixture; runtime uses PIL directly). Absent on this
  box, so gracefully optional: pytesseract/tesseract (OCR) and gitleaks (eval
  baseline). Their code paths degrade with a warning, never crash.
- Chunker: CHUNK_TOKENS = (block_size - 16) // 2, computed at import from
  configs/slm.yaml (input chunk plus its similar-length redacted output must fit
  the model context). Tier 1/2 run on full text; only Tier 3 (SLM) is chunked.
- New module proxy/ingest/ is a package (one dispatcher + per-format extractors)
  and proxy/chunker.py, proxy/secrets.py, proxy/policy.py, proxy/levels.py beyond
  the V1 file list; all pure additions.

## Web app (upload + redact, deployed-like-Claude)

- New endpoints on the firewall: GET / (self-contained HTML UI), POST
  /redact_file (multipart PDF/DOCX/TXT). Uploads are processed 100% IN MEMORY
  and never written to disk or logged (privacy is the product). The UI is a
  single inline-CSS/JS file so the "runs on your laptop, no build step" story
  holds.
- New deps (user-requested file upload, outside the original closed list):
  `pypdf` (pure-Python PDF text extraction) and `python-docx` (DOCX). Both are
  pure Python, no heavy C extensions, so laptop-only install stays true.
  Recorded here per prime directive 4.
- "Levels of redaction": preset levels map to a set of allowed types
  (Critical -> CARD/SSN/ID/ACCOUNT; Standard -> +EMAIL/PHONE/DOB; Aggressive ->
  +NAME/ADDRESS), with per-type overrides. A style toggle renders either
  reversible `[NAME_1]` placeholders (with a restore mapping) or irreversible
  block redaction (unicode blocks) for share-safe documents.

## Model quality (iter-1000 checkpoint)

- The first real SLM overfit to the 22 carrier templates: on held-out inputs it
  regurgitates the nearest memorized template instead of copying-and-masking the
  actual input (val loss bottomed at iter 1000, 2.355, then rose). The validator
  correctly rejects this misaligned output, so the firewall falls back to regex
  and never forwards corrupted text: the PRODUCT is safe and correct at the
  regex baseline, but the SLM adds little. Fix (highest leverage): inject PII
  into thousands of DIVERSE carriers (TinyStories sentences) so the model must
  learn general copy+mask instead of memorizing templates; secondary: a larger
  config and a copy-friendly objective. Verbatim copy is inherently hard for a
  7M model, so this is the honest bottleneck.

## Phase 2 / eval

- Synthetic CARD numbers are random 16-digit groups, not Luhn-valid. The regex
  fallback keeps a Luhn check (correct for real cards), so fallback-only CARD
  recall is a lower bound on this synthetic set; the SLM detects cards by shape
  regardless of Luhn, so the firewall (SLM) path is unaffected. Real-card
  realism (Luhn-valid generation) is a noted future improvement; not worth a
  full retrain mid-run.
- Model block_size is 256 tokens (~1 KB of text). The proxy accepts up to 32 KB;
  inputs longer than the model context are still handled correctly by the regex
  fallback (which has no length limit). Chunked SLM redaction of very long
  inputs is future work.

## Phase 1 (engine stop support)

- Stop generation halts BEFORE emitting the stop token: the sampled stop id is
  discarded, the job is marked done, retired next loop pass. stop_reason is
  "stop" only when a stop id was hit, else "length".
- The HTTP server encodes prompts with encode_with_specials so the firewall's
  literal `<|input|>`/`<|redact|>` become single special ids. Stop strings
  resolve via special_id first, else a single-token plain encoding, else are
  ignored.
- P1 curl demo + honest stop/parity run require model.bin vocab to match
  tokenizer.bin vocab. The interim tiny model is vocab 504 (sample-text
  tokenizer); the matching vocab-4096 model lands at P3. P1 engine code and the
  stop-mechanism unit test are complete now; the curl demo is verified once the
  P3 model exists. No throwaway training: P2 changes the tokenizer, so the one
  real training run happens after P2.

## Foundation / architecture

- Split C++ engine vs Python firewall: token generation stays in C++
  (latency-critical, the from-scratch story); TLS/JSON/OpenAI-compat plumbing
  lives in the Python proxy where it adds no risk. (CLAUDE.md Section 5.)
- Placeholder type set is fixed at 9: NAME, PHONE, EMAIL, ADDRESS, ACCOUNT,
  CARD, SSN, DOB, ID. Aadhaar/PAN/IFSC all map to ID (one government-identifier
  bucket) so the model does not have to distinguish visually similar formats.
- Model output uses BARE placeholders `[NAME]`; the proxy adds the numbering
  `[NAME_1]`. Keeps the training target simple and the numbering deterministic
  and testable in one place (mapping.py).

## Tokenizer

- Special tokens are recognized only as EXACT literal substrings during
  encoding (encode_with_specials). The firewall inserts `<|input|>`/`<|redact|>`
  itself, so user text that happens to contain the literal `<|redact|>` would be
  tokenized as that special. Prompt-injection implication: a user could embed
  `<|redact|>` to try to confuse framing. Mitigation deferred to the proxy,
  which controls prompt construction; noted here for Phase 1.

## Pre-tokenizer

- Hand-written scanner (no regex) so the C++ and Python sides can be mirrored
  line-for-line and verified by the round-trip test. Non-ASCII bytes are
  treated as word (alpha) bytes, keeping multi-byte utf-8 inside one chunk.

## Productization (2026-10-22): plug-in surfaces, verticals, distribution

- Anthropic `/v1/messages` added next to OpenAI chat: Claude Code and the
  Anthropic SDKs honour ANTHROPIC_BASE_URL, so coding-assistant traffic can be
  firewalled with one env var. Errors use Anthropic's error shape there.
- ALL roles are redacted on the way out (was: user/system only). An assistant
  turn in the history carries the restored originals back from the client, and
  tool results carry file contents; leaving them unredacted leaked PII on turn 2.
- Thinking / redacted_thinking blocks are forwarded byte-identical and never
  restored: they are signed, any change makes the API reject the conversation.
- Real streaming replaces the v1 single-chunk SSE emulation (CLAUDE.md 10
  recorded it as a v1 limitation). StreamRestorer holds back only the shortest
  tail that could still become a key; tool-call JSON is restored with
  JSON-escaped values. If an upstream answers a stream request with plain JSON,
  the old one-chunk emulation is kept as the fallback path.
- Pseudonym style: mapping is fake -> original, so restore/stream restore are
  unchanged. Deterministic per process (HMAC), never equal to any input
  substring, first/last-name aliases only when unambiguous and not present in
  the input. Formats chosen to be non-real where possible (SSN 9xx, example.*
  emails, Luhn-valid random cards).
- restore() gained word-boundary rules for keys that start/end with a word
  char (pseudonyms); bracketed placeholders are unaffected, so the 9.2 restore
  invariant and the [NAME_1] vs [NAME_12] case hold.
- Layer priority: secrets > organisation custom terms + keyword-gated PHI
  (MRN:, Member ID:) > PII (SLM or fallback) > URL/DATE/ZIP/AGE > quasi >
  health keywords. ZIP loses to PII so a full street address is never split.
- New profiles (coding, logs, dpdp, hipaa, legal) are additive; the three V2
  profiles keep their exact definitions. test_profiles_exist /
  test_policies_endpoint changed from "exactly these 3" to "at least these 3".
- `coding` and `logs` skip the SLM entirely (no Tier 3 types): no name guessing
  inside source code or log lines, and long contexts stay fast. Engine label
  "regex" in that case.
- Policy file: invalid file = refuse to start (PolicyError), never a silent
  fallback to weaker defaults. Clients may choose a profile per request but
  cannot override the file's allowlist, custom terms or block list.
- Block rules refuse the request (403 blocked_by_policy) before anything is
  forwarded; the audit log records it.
- Audit log stores keyed HMAC hashes only (never values), 0600, one atomic
  O_APPEND write per event. Unwritable audit path raises (loud), not ignored.
- Detection cache (LRU 4096, sha256(text) + policy) so a long chat's unchanged
  history is free on later turns; results produced while the engine was
  unreachable are not cached.
- Error handler no longer echoes exception text (it could contain the values
  being redacted); returns the exception type only.
- Fallback precision fixes found by the new tests: PHONE gets digit
  lookarounds (it matched inside 12-digit ids, "[PHONE_1]2"); IPv6 requires 8
  groups or "::" (it matched "10:00:01" log timestamps); title/filler words
  (Dr, Pt, Later, ...) no longer start a name bigram.
- Load test now measures a real uvicorn subprocess. Under TestClient, RSS grew
  ~14 KB/request; the same load against live uvicorn was flat (107.3 -> 107.6
  MB over ~2,400 more requests after ~9,000). TestClient creates an event loop
  per request per thread, so the growth was a harness artifact.
- int4 group size: 64 does not divide n_embd=288 (engine aborts "bad group
  size"); space budget uses 32. Valid for this config: 16/32/48/96.
- FORGE_ARCH CMake cache var (default native, so parity behaviour unchanged);
  Docker builds x86-64-v3 (AVX2+FMA) or armv8-a for portability.
- Cursor is documented as unsupported: it calls custom models from its own
  servers, which cannot reach a localhost firewall.
- Vercel: public demo only (FIREWALL_DEMO=1): no SLM, no LLM passthrough (would
  be an open relay for other people's keys), no uploads/sessions/scrub, 8 KB
  inputs, cloud-warning banner. The product itself stays local by design.
- Engine prefill (2026-10-22): `linear` multi-row path opens one OpenMP region
  per matmul over 16-row output blocks (was one region per input row);
  `paged_prefill` computes final norm + lm_head for the last position only.
  Lossless: each output is the same dot(); parity and 200/200 greedy outputs
  identical old vs new. kThreadMinWork 1<<18 -> 1<<16 and OMP_NUM_THREADS=4
  default (launcher + Docker) after an interleaved sweep on the 7.16M model;
  the Phase 5 "threading decode is net-negative" result held for the tiny
  model only.
- int4 stays opt-in: on this model it is slower than float32 for decode
  (per-call row dequantization); it is recorded as a size win only.
- Ports: the product firewall listens on 8080 (as in `docker run -p 8080:8080
  forgelm/firewall`), the engine behind it on 8081 (`FORGE_ENGINE_PORT`,
  settings default ENGINE_URL). run_all.sh / eval scripts keep their own
  explicit ports.
- forge-engine binds 127.0.0.1 by default (`--host`, was INADDR_ANY): it has no
  auth and only the local firewall should reach it.
- Keyword-gated ACCOUNT ("account", "acct", "A/C" + 9-18 digits) runs before
  PHONE: diagnosed on data/pii_val.jsonl (122/421 val accounts were bare
  10-11 digit numbers claimed by PHONE), never by inspecting test failures.
- Presidio baseline: default AnalyzerEngine with en_core_web_lg (Presidio's
  own default), label map in eval/run_presidio.py; run_presidio writes
  presidio.json so run_eval puts Presidio in the single combined table
  (CLAUDE.md 11.4). eval/run_indian.py classifies Indian identifiers BY FORMAT
  (Aadhaar, PAN, IFSC, Indian phones, PIN-code addresses); Indian names are not
  separable in the generator's mixed name pools, so they are not claimed.
- Context-aware leak detection stays a rule layer (proxy/quasi.py): teaching
  the SLM a QUASI placeholder would change the fixed 9-type model output set
  (CLAUDE.md 5), which is a spec change for the user to approve, and needs the
  GPU retrain anyway.
- Independent benchmark (eval/run_external.py, ai4privacy/pii-masking-400k,
  1,000 English validation rows): Presidio recall 0.668 / precision 0.683,
  ForgeLM 0.428 / 0.514 (identical to regex-only: the SLM adds nothing on this
  distribution). Reported in README next to the in-distribution numbers so the
  1.000 is not read as real-world accuracy.
- Single binary (tools/build_binary.sh -> dist/forgelm-linux-x86_64, 74 MB):
  PyInstaller one-file bundle of the Python runtime, the firewall, the C++
  engine and the weights. PyInstaller is a BUILD-TIME dependency only (an
  isolated build venv; not in requirements, not imported at runtime), which is
  the justification CLAUDE.md 14 asks for: it is the only way to ship "one file,
  no Python install" next to the Docker image. Linux x86_64, needs a glibc at
  least as new as the build host (2.39 here) and libgomp.
- Engine child gets PR_SET_PDEATHSIG(SIGTERM): found by testing the binary, the
  engine was orphaned (still listening) after the firewall stopped. Now it dies
  with the firewall on SIGTERM and SIGKILL (both verified).
