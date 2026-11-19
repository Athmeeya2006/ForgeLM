#!/usr/bin/env bash
# Regenerate the engine benchmarks on the REAL shipped models (Phase 5), as one
# exclusive cluster CPU job so nothing else shares the node:
#   sbatch -A <acct> -p <part> --exclusive --cpus-per-task=40 tools/slurm/cpu.sbatch bash tools/bench_all.sh
# Writes results/bench_real.json and rewrites BENCHMARKS.md
# (tools/render_benchmarks.py); the old toy-model rows stay, labelled historical.
#
# Env: DECODER_CKPT (PyTorch checkpoint of weights/model.bin, for the eager
# baseline), DRAFT (FLM2 draft model for speculative decoding), ENCODERS
# (space list of name=path.bin), ENCODER_CKPTS (space list of name=best.pt).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
OUT=results/bench_real.json
TMP="$(mktemp -d)"
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$TMP"' EXIT
B="${FORGE_BUILD:-$( . tools/slurm/common.sh; d=$(forge_scratch) && echo "$d/forge_build_${SLURM_JOB_ID:-$$}")}"
cmake -B "$B" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$B" -j "${SLURM_CPUS_PER_TASK:-8}" --target bench spec_bench serve_bench enc_bench server >/dev/null
CPU="$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
PROMPT="<|input|>Contact Priya Sharma at +91 98765 43210 about invoice 224 and email priya.sharma@example.com.<|redact|>"
TOK=weights/tokenizer.bin
j() { echo "$1" >> "$TMP/rows.jsonl"; }
# cores this job may use (SLURM pins jobs to specific cores); pin to the first N of them
ALLOWED="$(python3 -c 'import os; print(" ".join(map(str, sorted(os.sched_getaffinity(0)))))')"
cores() { echo $ALLOWED | tr " " "\n" | head -"$1" | paste -sd, -; }
num() { sed -n "s/.*$1[^=]*= *\([0-9.]*\) tok\/s.*/\1/p" | head -1; }

for th in ${BENCH_THREADS:-1 8}; do
  export OMP_NUM_THREADS=$th
  for mode in naive cached int4; do
    case $mode in
      naive)  args=(--cache 0 --n 64) ;;
      cached) args=(--cache 1 --n 128) ;;
      int4)   args=(--cache 1 --n 128 --quant 32) ;;   # group 32 divides C=288 and H=768
    esac
    o="$(taskset -c "$(cores $th)" "$B"/bench --weights weights/model.bin --tokenizer $TOK \
         --prompt "$PROMPT" "${args[@]}")"
    j "{\"kind\":\"decoder\",\"mode\":\"$mode\",\"threads\":$th,\"prefill_tok_s\":$(echo "$o" | num prefill),\"decode_tok_s\":$(echo "$o" | num decode)}"
  done
done
echo "decoder done"

export OMP_NUM_THREADS=1
o="$(taskset -c "$(cores 1)" "$B"/serve_bench --weights weights/model.bin --tokenizer $TOK --prompt "$PROMPT" --reqs 16 --n 128)"
seq="$(echo "$o" | sed -n 's/.*max_batch=1 .*= \([0-9.]*\) tok\/s.*/\1/p')"
bat="$(echo "$o" | sed -n 's/.*max_batch=16 .*= \([0-9.]*\) tok\/s.*/\1/p')"
j "{\"kind\":\"batching\",\"threads\":1,\"reqs\":16,\"n\":128,\"sequential_tok_s\":${seq:-null},\"batched_tok_s\":${bat:-null}}"

if [ -n "${DRAFT:-}" ] && [ -f "$DRAFT" ]; then
  o="$(taskset -c "$(cores 1)" "$B"/spec_bench --target weights/model.bin --draft "$DRAFT" --tokenizer $TOK \
       --prompt "$PROMPT" --n 120 --K 4)"
  echo "$o" | tail -8
  match="$(echo "$o" | sed -n 's/^output match (spec == greedy): \([a-zA-Z]*\).*/\1/p')"
  acc="$(echo "$o" | sed -n 's/^accept-rate: \([0-9.]*\)%.*/\1/p')"
  tpf="$(echo "$o" | sed -n 's/.*tokens\/target-forward: \([0-9.]*\).*/\1/p')"
  g="$(echo "$o" | sed -n 's/^greedy *: .*= \([0-9.]*\) tok\/s.*/\1/p')"
  s="$(echo "$o" | sed -n 's/^speculative: .*= \([0-9.]*\) tok\/s.*/\1/p')"
  j "{\"kind\":\"speculative\",\"threads\":1,\"K\":4,\"output_match\":\"$match\",\"accept_rate_pct\":${acc:-null},\"tokens_per_target_forward\":${tpf:-null},\"greedy_tok_s\":${g:-null},\"spec_tok_s\":${s:-null}}"
fi
echo "batching/speculative done"

for spec in ${ENCODERS:-}; do
  name="${spec%%=*}"; path="${spec#*=}"
  for th in ${BENCH_THREADS:-1 8}; do
    export OMP_NUM_THREADS=$th
    for ch in 100 500 2000; do
      o="$(taskset -c "$(cores $th)" "$B"/enc_bench --encoder "$path" --tokenizer $TOK --chars $ch --iters 100)"
      j "{\"kind\":\"encoder\",\"name\":\"$name\",\"engine\":$o}"
    done
  done
done
echo "encoder done"

if [ -n "${DECODER_CKPT:-}" ] || [ -n "${ENCODER_CKPTS:-}" ]; then
  for th in ${BENCH_THREADS:-1 8}; do
    export OMP_NUM_THREADS=$th
    o="$(taskset -c "$(cores $th)" "$PY" eval/bench_pytorch.py ${DECODER_CKPT:+--decoder "$DECODER_CKPT"} --tokenizer $TOK | sed -n 's/^RESULT //p')"
    j "{\"kind\":\"pytorch_decoder\",\"threads\":$th,\"result\":$o}"
    for spec in ${ENCODER_CKPTS:-}; do
      name="${spec%%=*}"; path="${spec#*=}"
      o="$(taskset -c "$(cores $th)" "$PY" eval/bench_pytorch.py --encoder "$path" --tokenizer $TOK | sed -n 's/^RESULT //p')"
      j "{\"kind\":\"pytorch_encoder\",\"name\":\"$name\",\"threads\":$th,\"result\":$o}"
    done
  done
fi
echo "pytorch done"

first="$(echo ${ENCODERS:-} | awk '{print $1}')"
if [ -n "$first" ]; then
  export OMP_NUM_THREADS=${BENCH_SERVER_THREADS:-8}
  "$B"/server --weights none --encoder "${first#*=}" --tokenizer $TOK --port 18990 >"$TMP/srv.log" 2>&1 &
  sleep 2
  o="$("$PY" eval/bench_tag_load.py --url http://127.0.0.1:18990 --chars 500)"
  j "{\"kind\":\"tag_load\",\"name\":\"${first%%=*}\",\"server_threads\":${BENCH_SERVER_THREADS:-8},\"result\":$o}"
fi

"$PY" - "$TMP/rows.jsonl" "$OUT" "$CPU" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
json.dump({"cpu": sys.argv[3], "rows": rows}, open(sys.argv[2], "w"), indent=1)
EOF
"$PY" tools/render_benchmarks.py "$OUT" BENCHMARKS.md
echo "wrote $OUT and BENCHMARKS.md"
