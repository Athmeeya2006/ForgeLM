#!/usr/bin/env bash
# One-shot GPU retrain of the redaction SLM (configs/slm_ada.yaml).
# Run on the Ada box from the repo root:  bash tools/train_ada.sh
# Produces weights/model.bin + weights/tokenizer.bin, re-runs parity and the
# held-out eval. data/pii_test.jsonl is NEVER regenerated or trained on: it is
# the frozen held-out benchmark (CLAUDE.md 7.4), so numbers stay comparable.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
N_TRAIN="${N_TRAIN:-300000}"
N_VAL="${N_VAL:-3000}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'"

echo "== 1. data ($N_TRAIN train / $N_VAL val; test set frozen) =="
[ -f data/pii_test.jsonl ] || { echo "data/pii_test.jsonl missing: copy the frozen test set first"; exit 1; }
"$PY" train/gen_pii.py --split train --n "$N_TRAIN" --out data/pii_train.jsonl --seed 0
"$PY" train/gen_pii.py --split val --n "$N_VAL" --out data/pii_val.jsonl --seed 1
"$PY" tools/check_pii_data.py

echo "== 2. tokenizer + packed SFT tokens =="
"$PY" train/prepare_pii.py --train data/pii_train.jsonl --val data/pii_val.jsonl

echo "== 3. train (cuda) =="
"$PY" train/train.py --config configs/slm_ada.yaml

echo "== 4. export + golden reference =="
"$PY" train/export.py --ckpt ckpt_ada/best.pt --out weights/model.bin
"$PY" train/reference.py --ckpt ckpt_ada/best.pt --prompt "<|input|>Contact Priya Sharma at +91 98765 43210<|redact|>"

echo "== 5. parity (C++ engine vs PyTorch, gate < 1e-4) =="
cmake -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j >/dev/null
ctest --test-dir build --output-on-failure

echo "== 6. held-out eval (SLM path) =="
./build/server --weights weights/model.bin --tokenizer weights/tokenizer.bin --port 8080 &
ENGINE_PID=$!
trap 'kill $ENGINE_PID 2>/dev/null || true' EXIT
for i in $(seq 1 30); do curl -sf -X POST localhost:8080/generate -d '{"prompt":"<|input|>hi<|redact|>","max_tokens":1}' >/dev/null && break; sleep 0.5; done
ENGINE_URL=http://127.0.0.1:8080 "$PY" eval/run_eval.py --test data/pii_test.jsonl
echo "done: weights/model.bin, results/eval.md"
