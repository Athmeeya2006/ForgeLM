#!/usr/bin/env bash
# Phase 3 (RAG) and Phase 4 (agent) evaluation, one cluster CPU job; the
# upstream model is the cluster-hosted LLM (tools/llm/serve_llm.sbatch):
#   ENCODER=weights/encoder_enc_25m.bin THRESHOLDS=configs/thresholds/enc_25m.json \
#     sbatch ... tools/slurm/cpu.sbatch bash tools/slurm/phase34_eval.sh
# Writes results/rag.{md,json}, results/agent.{md,json}, results/agent_traces/.
set -euo pipefail
cd "$(dirname "$0")/../.."
. tools/slurm/common.sh
PY="${PY:-python}"
LLM="$(cat "$FORGE_SHARE/llm/endpoint")"
curl -sf -m 10 "$LLM/v1/models" >/dev/null || { echo "LLM endpoint $LLM is not up"; exit 1; }
# RESULTS_DIR keeps a second detector's results apart from the shipped one's
RD="${RESULTS_DIR:-results}"
mkdir -p "$RD"
cp "$FORGE_SHARE/llm/endpoint.json" "$RD/llm_endpoint.json"
# ENCODER_RUN: a finished run under $FORGE_SHARE/runs (exported and its
# thresholds tuned on validation data here), or ENCODER/THRESHOLDS given directly
SCR="$(forge_scratch)" || exit 1
WORK="$SCR/forge_p34_${SLURM_JOB_ID:-local}"
mkdir -p "$WORK"
if [ -n "${ENCODER_RUN:-}" ]; then
  "$PY" train/encoder.py export --ckpt "$FORGE_SHARE/runs/$ENCODER_RUN/best.pt" --out "$WORK/encoder.bin"
  ENCODER="$WORK/encoder.bin"
fi
ENC="${ENCODER:?ENCODER (FLE1 path) or ENCODER_RUN not set}"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0    # bge-small download for dense retrieval
pids=()
trap 'for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done; rm -rf "${WORK:-/nonexistent}"' EXIT

B="${FORGE_BUILD:-$( . tools/slurm/common.sh; d=$(forge_scratch) && echo "$d/forge_build_${SLURM_JOB_ID:-$$}")}"
cmake -B "$B" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$B" -j "${SLURM_CPUS_PER_TASK:-8}" --target server >/dev/null
OMP_NUM_THREADS=4 "$B"/server --weights none --encoder "$ENC" --tokenizer weights/tokenizer.bin \
  --port 18201 >/dev/null 2>&1 &
pids+=($!)
sleep 2
ENG=http://127.0.0.1:18201
if [ -n "${ENCODER_RUN:-}" ] && [ -z "${THRESHOLDS:-}" ]; then
  "$PY" tools/fetch_datasets.py --out "$WORK/ext" --only nemotron_pii
  mkdir -p configs/thresholds
  "$PY" eval/tune_thresholds.py --engine-url "$ENG" --nemotron "$WORK/ext/nemotron_pii/train-00000-of-00001.parquet" \
    --model-name "$ENCODER_RUN" --out "configs/thresholds/$ENCODER_RUN.json"
  THRESHOLDS="configs/thresholds/$ENCODER_RUN.json"
fi
export TAG_THRESHOLDS="${THRESHOLDS:-configs/tag_thresholds.json}"
echo "detector: ${ENCODER_RUN:-$ENC}, thresholds: $TAG_THRESHOLDS" | tee "$RD/phase34_detector.txt"

# corpus and agent world: generated once (seeded, deterministic), reused by later runs
[ -s data/rag/questions.jsonl ] || "$PY" tools/rag/gen_corpus.py --out data/rag --seed 7
[ -s data/agent/tasks.jsonl ] || "$PY" -m agent.bench.gen --rag data/rag --out data/agent --seed 11

if [ "${RAG_DIAG:-0}" = 1 ]; then
  echo "== RAG diagnostic rerun (accuracy only, per-question records) =="
  "$PY" eval/run_rag_eval.py --engine-url "$ENG" --llm-url "$LLM" --llm-model qwen2.5-7b-instruct \
    --embedder --skip-leakage --out "$RD/rag_diag"
  exit 0
fi
if [ "${SKIP_RAG:-0}" != 1 ]; then
  echo "== RAG =="
  "$PY" eval/run_rag_eval.py --engine-url "$ENG" --llm-url "$LLM" --llm-model qwen2.5-7b-instruct \
    --embedder --out "$RD/rag"
fi

echo "== agent (4 configurations in parallel) =="
mkdir -p "$RD/agent_parts"
for c in none placeholder pseudonym policy; do
  "$PY" -m agent.bench.run --world data/agent --rag data/rag --llm-url "$LLM" \
    --engine-url "$ENG" --configs "$c" --out "$RD/agent_parts/$c" > "$RD/agent_parts/$c.log" 2>&1 &
  pids+=($!)
  sleep 5
done
for p in "${pids[@]:1}"; do wait "$p" || echo "agent run $p failed"; done
RD="$RD" "$PY" - <<'EOF'
import json, os
RD = os.environ["RD"]
parts = {c: json.load(open(f"{RD}/agent_parts/{c}.json")) for c in ("none", "placeholder", "pseudonym", "policy")
         if os.path.exists(f"{RD}/agent_parts/{c}.json")}
first = next(iter(parts.values()))
res = {k: v for k, v in first.items() if k != "configs"}
res["configs"] = {c: p["configs"][c] for c, p in parts.items()}
json.dump(res, open(f"{RD}/agent.json", "w"), indent=1)
md = [open(f"{RD}/agent_parts/{c}.md").read().splitlines() for c in parts]
head = md[0][:6]
rows = [m[6] for m in md if len(m) > 6]
open(f"{RD}/agent.md", "w").write("\n".join(head + rows) + "\n")
print(f"merged {RD}/agent.json/.md")
EOF
echo "phase 3/4 evaluation done"
