#!/usr/bin/env bash
# Regenerate the report files that read cluster-side data:
#   sbatch ... tools/slurm/cpu.sbatch bash tools/slurm/finalize.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-python}"
"$PY" tools/write_splits.py
"$PY" eval/render_tagging_eval.py results/tagging_eval.json results/tagging_eval.md
"$PY" eval/error_analysis.py results/tagging_eval.json results/error_analysis.md
[ -f results/bench_real.json ] && "$PY" tools/render_benchmarks.py results/bench_real.json BENCHMARKS.md || true

# shipped detector: export the chosen run and record its hash
SHIP="${SHIP_RUN:-enc_7m}"
. tools/slurm/common.sh
"$PY" train/encoder.py export --ckpt "$FORGE_SHARE/runs/$SHIP/best.pt" --out weights/encoder.bin
cp "configs/thresholds/$SHIP.json" configs/tag_thresholds.json
sha256sum weights/encoder.bin weights/model.bin weights/tokenizer.bin
echo "finalize done"
