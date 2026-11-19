#!/usr/bin/env bash
# Cluster wrapper for tools/bench_all.sh: export the encoder runs to scratch and
# point the benchmark at them, the decoder checkpoint and the draft model.
#   sbatch ... --cpus-per-task=16 tools/slurm/cpu.sbatch bash tools/slurm/bench_job.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. tools/slurm/common.sh
PY="${PY:-python}"
SCR="$(forge_scratch)" || exit 1
W="$SCR/forge_bench_${SLURM_JOB_ID:-$$}"
mkdir -p "$W"
trap 'rm -rf "$W"' EXIT
ENCODERS=""; ENCODER_CKPTS=""
for n in ${BENCH_RUNS:-enc_7m_v2 enc_25m_v2 enc_60m}; do
  "$PY" train/encoder.py export --ckpt "$FORGE_SHARE/runs/$n/best.pt" --out "$W/$n.bin" >/dev/null
  ENCODERS="$ENCODERS $n=$W/$n.bin"
  ENCODER_CKPTS="$ENCODER_CKPTS $n=$FORGE_SHARE/runs/$n/best.pt"
done
export ENCODERS ENCODER_CKPTS DECODER_CKPT="$FORGE_SHARE/decoder_best.pt" \
       DRAFT="$FORGE_SHARE/runs/draft_v2/draft_v2.bin" FORGE_BUILD="$W/build"
bash tools/bench_all.sh
