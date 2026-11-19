#!/usr/bin/env bash
# Phase 2 evaluation, run as ONE cluster CPU job so every system is timed on
# the same CPU with the same thread count:
#   tools/slurm/submit.sh cpu 16 -- bash tools/slurm/phase2_eval.sh
# 1. build the engine; export every finished encoder run to FLE1
# 2. start the C++ engine: decoder (generative baseline) + one per encoder
# 3. tune thresholds per tagger on VALIDATION data (syn_val + nem_val)
# 4. evaluate all systems on the frozen test sets -> results/tagging_eval.json
# 5. render results/tagging_eval.md
set -euo pipefail
cd "$(dirname "$0")/../.."
. tools/slurm/common.sh
PY="${PY:-python}"
RUNS="$FORGE_SHARE/runs"
SCR="$(forge_scratch)" || exit 1
LOCAL="$SCR/forge_eval_${SLURM_JOB_ID:-local}"
mkdir -p "$LOCAL" weights results configs/thresholds
pids=()
cleanup() { for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done; rm -rf "$LOCAL"; }
trap cleanup EXIT
export OMP_NUM_THREADS="${EVAL_THREADS:-8}"

echo "== 1. build + export =="
B="${FORGE_BUILD:-$( . tools/slurm/common.sh; d=$(forge_scratch) && echo "$d/forge_build_${SLURM_JOB_ID:-$$}")}"
cmake -B "$B" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$B" -j "${SLURM_CPUS_PER_TASK:-8}" --target server >/dev/null
encs=()
# ONLY_RUNS="enc_7m_v2 enc_25m_v2" restricts to those runs; SKIP_BASELINES=1
# skips regex / decoder / DistilBERT / Presidio and merges into the existing
# results/tagging_eval.json (used to add runs trained later)
for r in "$RUNS"/enc_*; do
  [ -f "$r/best.pt" ] || continue
  if [ -n "${ONLY_RUNS:-}" ] && ! [[ " $ONLY_RUNS " == *" $(basename "$r") "* ]]; then continue; fi
  [ -f "$r/DONE" ] || { echo "skip $(basename "$r"): still training"; continue; }
  n="$(basename "$r")"
  "$PY" train/encoder.py export --ckpt "$r/best.pt" --out "$LOCAL/encoder_$n.bin" >/dev/null
  encs+=("$n")
done
echo "encoders: ${encs[*]:-none}"

echo "== 2. engines =="
port=18100
"$B"/server --weights weights/model.bin --tokenizer weights/tokenizer.bin --port $port >"$LOCAL/dec.log" 2>&1 &
pids+=($!)
declare -A URL
for n in "${encs[@]}"; do
  port=$((port + 1))
  "$B"/server --weights none --encoder "$LOCAL/encoder_$n.bin" --tokenizer weights/tokenizer.bin \
    --port $port >"$LOCAL/$n.log" 2>&1 &
  pids+=($!)
  URL[$n]="http://127.0.0.1:$port"
done
sleep 3

echo "== 3. thresholds (validation only) =="
"$PY" tools/fetch_datasets.py --out "$LOCAL/ext" --only nemotron_pii
NEM="$LOCAL/ext/nemotron_pii/train-00000-of-00001.parquet"
for n in "${encs[@]}"; do
  if [ -f "configs/thresholds/$n.json" ] && [ "configs/thresholds/$n.json" -nt "$RUNS/$n/best.pt" ]; then
    echo "thresholds for $n already tuned"; continue
  fi
  "$PY" eval/tune_thresholds.py --engine-url "${URL[$n]}" --nemotron "$NEM" \
    --model-name "$n" --out "configs/thresholds/$n.json"
done
if [ -f "$RUNS/hf_distilbert/DONE" ] && [ "${SKIP_BASELINES:-0}" != 1 ] && ! [ -f configs/thresholds/hf_distilbert.json ]; then
  "$PY" eval/tune_thresholds.py --hf-model "$RUNS/hf_distilbert/best" --nemotron "$NEM" \
    --model-name hf_distilbert --out configs/thresholds/hf_distilbert.json
fi

if [ "${SKIP_BASELINES:-0}" != 1 ]; then
echo "== 4. presidio (eval-only dependency) =="
pip install -q presidio-analyzer && "$PY" -m spacy download en_core_web_lg -q \
  || echo "presidio install failed; it will be reported as not run"
pip show presidio-analyzer spacy en_core_web_lg 2>/dev/null | grep -E "^(Name|Version)" > results/presidio_versions.txt || true
fi

echo "== 5. evaluate =="
"$PY" - "$LOCAL/systems.json" "${encs[@]}" <<PYEOF
import json, sys
out, encs = sys.argv[1], sys.argv[2:]
urls = json.loads('''$(for n in "${encs[@]}"; do printf '"%s": "%s",' "$n" "${URL[$n]}"; done | sed 's/,$//; s/^/{/; s/$/}/')''')
import os
BASE = os.environ.get("SKIP_BASELINES", "0") != "1"
S = [{"name": "regex only", "kind": "regex"},
     {"name": "decoder SLM 7M + regex (generative, previous design)", "kind": "engine", "url": "http://127.0.0.1:18100", "mode": "generate"}] if BASE else []
for n in encs:
    S.append({"name": n.replace("enc_", "encoder ").replace("_syn", " (synthetic only)") + " + regex",
              "kind": "engine", "url": urls[n], "mode": "tag", "thresholds": f"configs/thresholds/{n}.json"})
import os
if BASE and os.path.exists("$RUNS/hf_distilbert/DONE"):
    S.append({"name": "DistilBERT fine-tuned + regex (baseline)", "kind": "hf",
              "path": "$RUNS/hf_distilbert/best", "mode": "tag", "threads": 8,
              "thresholds": "configs/thresholds/hf_distilbert.json"})
if BASE:
    S.append({"name": "Presidio", "kind": "presidio"})
json.dump(S, open(out, "w"), indent=1)
PYEOF
MERGE=()
[ "${SKIP_BASELINES:-0}" = 1 ] && MERGE=(--merge-into results/tagging_eval.json)
"$PY" eval/run_tagging_eval.py --systems "$LOCAL/systems.json" --out results/tagging_eval.json "${MERGE[@]}"
"$PY" eval/render_tagging_eval.py results/tagging_eval.json results/tagging_eval.md
"$PY" eval/error_analysis.py results/tagging_eval.json results/error_analysis.md
echo "done: results/tagging_eval.{json,md}"
