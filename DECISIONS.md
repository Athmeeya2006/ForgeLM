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
