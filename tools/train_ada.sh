#!/usr/bin/env bash
# Retrain pipeline for the redaction decoder, step by step. This is the INNER
# script: on Ada it runs inside a SLURM job (tools/slurm/cpu.sbatch for the CPU
# steps, tools/slurm/train.sbatch for the GPU step), never on the login node.
#
#   STEPS=data,prep        sbatch tools/slurm/cpu.sbatch tools/train_ada.sh
#   STEPS=train            (one line of a tools/slurm/tasks/*.tsv array)
#   STEPS=export,parity,eval sbatch tools/slurm/cpu.sbatch tools/train_ada.sh
#
# Steps: data, prep, train, export, parity, eval (default: all, in order).
# data/pii_test.jsonl is NEVER regenerated or trained on: it is the frozen
# held-out benchmark (docs/SPEC.md 7.4), so numbers stay comparable.
#
# Env: PY, N_TRAIN, N_VAL, CONFIG, DATA_PREFIX (packed SFT tokens, may be on
# local SSD), OUT_DIR (checkpoints, on shared storage), DEVICE.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
N_TRAIN="${N_TRAIN:-300000}"
N_VAL="${N_VAL:-3000}"
CONFIG="${CONFIG:-configs/slm_ada.yaml}"
DATA_PREFIX="${DATA_PREFIX:-data/pii}"
OUT_DIR="${OUT_DIR:-ckpt_ada}"
STEPS="${STEPS:-data,prep,train,export,parity,eval}"

# Refuse to do heavy work on a cluster login node: if this machine has SLURM
# but we are not inside a job, stop. (A laptop without SLURM is fine.)
if command -v sbatch >/dev/null 2>&1 && [ -z "${SLURM_JOB_ID:-}" ] \
   && [ "${FORGE_ALLOW_LOCAL:-0}" != 1 ]; then
  echo "refusing to run on a login node: submit through tools/slurm/submit.sh" >&2
  echo "(set FORGE_ALLOW_LOCAL=1 to override on a machine you own)" >&2
  exit 2
fi

has() { case ",$STEPS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

# Run a command in the background and forward USR1/TERM to it, so a SLURM
# pre-timeout signal reaches the trainer (which checkpoints and exits 99)
# instead of killing this shell and orphaning it. Returns the child's status.
run_fwd() {
  "$@" & local pid=$! rc=0
  trap "kill -USR1 $pid 2>/dev/null || true" USR1 TERM
  while :; do
    rc=0; wait "$pid" || rc=$?
    kill -0 "$pid" 2>/dev/null || break
  done
  trap - USR1 TERM
  return "$rc"
}

if has data; then
  echo "== data ($N_TRAIN train / $N_VAL val; test set frozen) =="
  [ -f data/pii_test.jsonl ] || { echo "data/pii_test.jsonl missing: copy the frozen test set first"; exit 1; }
  "$PY" train/gen_pii.py --split train --n "$N_TRAIN" --out data/pii_train.jsonl --seed 0
  "$PY" train/gen_pii.py --split val --n "$N_VAL" --out data/pii_val.jsonl --seed 1
  "$PY" tools/check_pii_data.py
fi

if has prep; then
  echo "== tokenizer + packed SFT tokens =="
  "$PY" train/prepare_pii.py --train data/pii_train.jsonl --val data/pii_val.jsonl
fi

if has train; then
  echo "== train ($CONFIG -> $OUT_DIR, data $DATA_PREFIX) =="
  run_fwd "$PY" train/train.py --config "$CONFIG" --data-prefix "$DATA_PREFIX" \
    --out-dir "$OUT_DIR" --resume auto ${DEVICE:+--device "$DEVICE"}
fi

if has export; then
  echo "== export + golden reference =="
  "$PY" train/export.py --ckpt "$OUT_DIR/best.pt" --out weights/model.bin
  "$PY" train/reference.py --ckpt "$OUT_DIR/best.pt" --prompt "<|input|>Contact Priya Sharma at +91 98765 43210<|redact|>"
fi

if has parity; then
  echo "== parity (C++ engine vs PyTorch, gate < 1e-4) =="
  cmake -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build build -j "${SLURM_CPUS_PER_TASK:-4}" >/dev/null
  ctest --test-dir build --output-on-failure
fi

if has eval; then
  echo "== held-out eval (SLM path) =="
  PORT="${ENGINE_PORT:-18080}"
  ./build/server --weights weights/model.bin --tokenizer weights/tokenizer.bin --port "$PORT" &
  ENGINE_PID=$!
  trap 'kill $ENGINE_PID 2>/dev/null || true' EXIT
  for i in $(seq 1 30); do curl -sf -X POST "localhost:$PORT/generate" -d '{"prompt":"<|input|>hi<|redact|>","max_tokens":1}' >/dev/null && break; sleep 0.5; done
  ENGINE_URL="http://127.0.0.1:$PORT" "$PY" eval/run_eval.py --test data/pii_test.jsonl
fi
echo "done: steps $STEPS"
