#!/usr/bin/env bash
#SBATCH --job-name=forge-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=slurm-%x-%A_%a.out
# One GPU per array task. Submit through tools/slurm/submit.sh, which checks
# live usage against the per-user limit and sets --array:
#
#   tools/slurm/submit.sh gpu tools/slurm/tasks/<file>.tsv
#
# Each task file line is:   <name> <stage-list> <command...>
#   name        run name; checkpoints go to $FORGE_SHARE/runs/<name> ($OUT)
#   stage-list  comma list of paths copied to local SSD ($LOCAL) before the
#               run: relative to $FORGE_SHARE, or to the repo root with a
#               leading @ (the @ is dropped under $LOCAL); "-" for none
#   command     run with bash -c from the repo root; may use $LOCAL, $OUT,
#               $PY, $FORGE_SHARE. Must resume from $OUT on restart.
# Line k (0-based, comments and blank lines skipped) is array task k.
#
# Wall-clock limit: SLURM sends USR1 300 s before the limit. It is forwarded to
# the trainer, which checkpoints to $OUT and exits 99; this script then
# requeues the task, and the next start resumes from the newest checkpoint.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
. tools/slurm/common.sh
TASKS="${FORGE_TASKS:?FORGE_TASKS (task file) not set; use tools/slurm/submit.sh}"
IDX="${SLURM_ARRAY_TASK_ID:-0}"

line="$(grep -vE '^\s*(#|$)' "$TASKS" | sed -n "$((IDX + 1))p")"
[ -n "$line" ] || { echo "no task line $IDX in $TASKS" >&2; exit 2; }
read -r NAME STAGE CMD <<<"$line"
export OUT="$FORGE_SHARE/runs/$NAME"
mkdir -p "$OUT"
SCR="$(forge_scratch)" || exit 1
export LOCAL="$SCR/forge_${SLURM_JOB_ID:-local}_${IDX}"
# resume checkpoints (optimizer state) stay on this node's scratch, outside
# $LOCAL so they survive a requeue onto the same node; $OUT on shared storage
# keeps only the small best weights and the curves
export CKPT="$SCR/forge_ckpt/$NAME"
mkdir -p "$CKPT"
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT

echo "== task $IDX: $NAME (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname) =="
if [ "${FORGE_SKIP_ENV:-0}" != 1 ]; then . tools/slurm/env.sh; fi
: "${PY:=python}"; export PY

# stage inputs from shared storage to local SSD (training reads only $LOCAL)
if [ "$STAGE" != "-" ]; then
  IFS=',' read -ra items <<<"$STAGE"
  for it in "${items[@]}"; do
    if [ "${it:0:1}" = "@" ]; then src="$FORGE_REPO/${it:1}"; it="${it:1}"
    else src="$FORGE_SHARE/$it"; fi
    mkdir -p "$LOCAL/$(dirname "$it")"
    cp -r "$src" "$LOCAL/$it"
    echo "staged $it"
  done
fi

rc=0
forge_run_group "$CMD" || rc=$?
if [ "$rc" = 99 ]; then
  n="${SLURM_RESTART_COUNT:-0}"
  if [ "$n" -ge "$FORGE_MAX_REQUEUES" ]; then
    echo "checkpoint saved but requeue limit $FORGE_MAX_REQUEUES reached; stopping" >&2
    exit 1
  fi
  echo "checkpoint saved; requeueing ${SLURM_JOB_ID:-?} (restart $((n + 1)))"
  scontrol requeue "${SLURM_JOB_ID:?}"
  exit 0
fi
echo "task $NAME finished with status $rc"
exit "$rc"
