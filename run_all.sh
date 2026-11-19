#!/usr/bin/env bash
# Definition of done (docs/SPEC.md P7): build the engine, run all tests (C++ +
# Python), check the data, run the eval + latency harness, and regenerate
# results/. Exits nonzero on the first failure. Safe to run from a clean clone
# once the weights are fetched (bash tools/fetch_weights.sh).
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"
ENGINE_PORT="${ENGINE_PORT:-8080}"
FIREWALL_PORT="${FIREWALL_PORT:-8000}"
FUZZ_N="${FUZZ_N:-10000}"
pids=()
cleanup() { for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

echo "== 1. build C++ engine =="
cmake -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j >/dev/null
echo "   ok"

echo "== 2. C++ tests (parity + tokenizer + stop; fixtures, plus real weights if present) =="
ctest --test-dir build --output-on-failure

echo "== 2b. training runtime (resume exactness) + SLURM tooling selftest =="
if $PY -c "import torch" 2>/dev/null; then
  $PY -m pytest train/tests -q
  $PY tools/make_test_fixtures.py --check
  PY="$PY" bash tools/slurm/selftest.sh
else
  echo "   (torch not installed; skipped)"
fi

echo "== 3. data check + seeded secrets corpus =="
$PY tools/check_pii_data.py
$PY tools/make_secrets_corpus.py

echo "== 4. Python tests (V1 + V2: validator/mapping/fallback/secrets/policy/"
echo "      ingest/canary/integration; fuzz 10k + 2k file fuzz; load) =="
FUZZ_N="$FUZZ_N" $PY -m pytest proxy/tests/ -q

echo "== 5. start forge-engine =="
./build/server --weights weights/model.bin --tokenizer weights/tokenizer.bin \
    --port "$ENGINE_PORT" >/tmp/forge_engine.log 2>&1 &
pids+=($!)
for i in $(seq 1 30); do
  curl -sf -X POST "http://127.0.0.1:$ENGINE_PORT/generate" \
    -d '{"prompt":"<|input|>hi<|redact|>","max_tokens":1,"greedy":true,"stop":["<|endoftext|>"]}' \
    >/dev/null 2>&1 && break
  sleep 0.5
done
echo "   engine up on :$ENGINE_PORT"

echo "== 6. accuracy eval (SLM + fallback vs regex-only) =="
ENGINE_URL="http://127.0.0.1:$ENGINE_PORT" $PY eval/run_eval.py --test data/pii_test.jsonl

echo "== 7. start firewall + latency =="
ENGINE_URL="http://127.0.0.1:$ENGINE_PORT" \
  $PY -m uvicorn proxy.app:app --port "$FIREWALL_PORT" >/tmp/firewall.log 2>&1 &
pids+=($!)
for i in $(seq 1 30); do
  curl -sf "http://127.0.0.1:$FIREWALL_PORT/health" >/dev/null 2>&1 && break
  sleep 0.5
done
$PY eval/run_latency.py --url "http://127.0.0.1:$FIREWALL_PORT"

echo "== 8. V2 eval (Tier 1 secrets benchmark + end-to-end structured PII) =="
$PY eval/run_eval_v2.py

echo "== 9. space budget (int4 weights + engine RSS, fails over budget) =="
$PY tools/space_budget.py

echo "== 10. browser extension (content script in headless Chrome + background vs firewall) =="
if command -v google-chrome >/dev/null || command -v chromium >/dev/null; then
  bash extension/test/run.sh "http://127.0.0.1:$FIREWALL_PORT"
else
  echo "   (no Chrome/Chromium found; skipped)"
fi

echo "== 11. Presidio baseline (optional) =="
$PY eval/run_presidio.py --test data/pii_test.jsonl || \
  echo "   (presidio not installed; skipped)"

echo ""
echo "ALL GREEN. Results in results/ (eval.md, eval_v2.md, latency.md)."
