#!/usr/bin/env bash
# Submit Ada jobs without ever exceeding the per-user limit (4 GPUs, 40 CPUs,
# 125000 MB memory at a time). Live usage (running AND pending jobs, array tasks expanded) is
# read from squeue before every submission.
#
#   tools/slurm/submit.sh usage                          # show current usage
#   tools/slurm/submit.sh probe                          # driver/glibc probe (1 GPU, 5 min)
#   tools/slurm/submit.sh gpu <tasks.tsv> [sbatch args]  # one GPU per task line
#   tools/slurm/submit.sh cpu <ncpus> -- <command...>    # CPU-only job (MEM_MB=..., default 12000)
#
# GPU arrays are throttled (--array=0-N%K) so K tasks run at once, where K is
# what fits next to your other jobs. DRY_RUN=1 prints the sbatch command only.
set -euo pipefail
cd "$(dirname "$0")/../.."
. tools/slurm/common.sh
forge_sbatch_flags

to_mb() {   # SLURM memory string (e.g. 30G, 2000M, 1T) -> MB
  local v="${1%%[!0-9]*}" u="${1//[0-9.]/}"
  [ -n "$v" ] || { echo 0; return; }
  case "$u" in K*) echo $((v / 1024)) ;; G*) echo $((v * 1024)) ;; T*) echo $((v * 1024 * 1024)) ;; *) echo "$v" ;; esac
}

usage_now() {   # sets USED_GPU, USED_CPU and USED_MEM (MB)
  USED_GPU=0; USED_CPU=0; USED_MEM=0
  local cpus gres mem n
  while IFS='|' read -r cpus gres mem; do
    [ -n "$cpus" ] || continue
    USED_CPU=$((USED_CPU + cpus))
    USED_MEM=$((USED_MEM + $(to_mb "${mem:-0}")))
    case "$gres" in
      *gpu*) n="${gres##*:}"; n="${n%%(*}"; [[ "$n" =~ ^[0-9]+$ ]] || n=1
             USED_GPU=$((USED_GPU + n)) ;;
    esac
  done < <(squeue -r -h -u "$USER" -t PENDING,RUNNING,CONFIGURING,COMPLETING,SUSPENDED -o "%C|%b|%m")
}

run_sbatch() {
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN: sbatch $*"; else sbatch "$@"; fi
}

cmd="${1:-}"; shift || true
usage_now
echo "current usage: $USED_GPU/$FORGE_GPU_LIMIT GPUs, $USED_CPU/$FORGE_CPU_LIMIT CPUs, $USED_MEM/$FORGE_MEM_LIMIT_MB MB (running + pending)"

case "$cmd" in
  usage) ;;
  probe)
    [ $((USED_GPU + 1)) -le "$FORGE_GPU_LIMIT" ] && [ $((USED_CPU + 1)) -le "$FORGE_CPU_LIMIT" ] \
      || { echo "no free GPU under the limit; try later" >&2; exit 1; }
    run_sbatch "${FORGE_SBATCH_FLAGS[@]}" tools/slurm/probe.sbatch
    ;;
  gpu)
    tasks="${1:?task file}"; shift
    [ -f "$tasks" ] || { echo "no such task file: $tasks" >&2; exit 2; }
    n="$(grep -cvE '^\s*(#|$)' "$tasks" || true)"
    [ "$n" -ge 1 ] || { echo "task file has no tasks" >&2; exit 2; }
    k=$((FORGE_GPU_LIMIT - USED_GPU))
    by_cpu=$(((FORGE_CPU_LIMIT - USED_CPU) / FORGE_CPUS_PER_GPU))
    [ "$by_cpu" -lt "$k" ] && k="$by_cpu"
    by_mem=$(((FORGE_MEM_LIMIT_MB - USED_MEM) / FORGE_MEM_PER_GPU_MB))
    [ "$by_mem" -lt "$k" ] && k="$by_mem"
    [ "$n" -lt "$k" ] && k="$n"
    if [ "$k" -le 0 ]; then
      echo "refusing: no GPU (or $FORGE_CPUS_PER_GPU CPUs / $FORGE_MEM_PER_GPU_MB MB) free under the limit" >&2; exit 1
    fi
    [ "$k" -lt "$n" ] && echo "note: $n tasks, $k at a time (limit)"
    run_sbatch "${FORGE_SBATCH_FLAGS[@]}" --array="0-$((n - 1))%$k" \
      --cpus-per-task="$FORGE_CPUS_PER_GPU" --mem="${FORGE_MEM_PER_GPU_MB}M" \
      --export="ALL,FORGE_TASKS=$(cd "$(dirname "$tasks")" && pwd)/$(basename "$tasks")" \
      "$@" tools/slurm/train.sbatch
    ;;
  cpu)
    ncpu="${1:?ncpus}"; shift
    [ "${1:-}" = "--" ] && shift
    [ "$#" -gt 0 ] || { echo "usage: submit.sh cpu <ncpus> -- <command...>" >&2; exit 2; }
    if [ $((USED_CPU + ncpu)) -gt "$FORGE_CPU_LIMIT" ]; then
      echo "refusing: $ncpu more CPUs would exceed $FORGE_CPU_LIMIT (in use: $USED_CPU)" >&2; exit 1
    fi
    mem="${MEM_MB:-$FORGE_CPU_JOB_MEM_MB}"
    if [ $((USED_MEM + mem)) -gt "$FORGE_MEM_LIMIT_MB" ]; then
      echo "refusing: $mem MB more would exceed $FORGE_MEM_LIMIT_MB MB (in use: $USED_MEM)" >&2; exit 1
    fi
    run_sbatch "${FORGE_SBATCH_FLAGS[@]}" --cpus-per-task="$ncpu" --mem="${mem}M" tools/slurm/cpu.sbatch "$@"
    ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
