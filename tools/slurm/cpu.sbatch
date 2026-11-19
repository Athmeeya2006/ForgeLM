#!/usr/bin/env bash
#SBATCH --job-name=forge-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
# CPU work (data generation, tokenizer fitting, export, parity, eval, the
# Presidio baseline): no GPU held. Submit through submit.sh, which checks the
# CPU limit and lets you pick the core count:
#
#   tools/slurm/submit.sh cpu 16 -- env STEPS=data,prep bash tools/train_ada.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
. tools/slurm/common.sh
if [ "${FORGE_SKIP_ENV:-0}" != 1 ]; then . tools/slurm/env.sh; fi
: "${PY:=python}"; export PY
[ "$#" -gt 0 ] || { echo "usage: cpu.sbatch <command...>" >&2; exit 2; }
echo "== cpu job on $(hostname), ${SLURM_CPUS_PER_TASK:-?} cpus: $* =="
forge_run_group "$(printf '%q ' "$@")"
