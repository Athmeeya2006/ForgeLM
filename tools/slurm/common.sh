# Shared settings for tools/slurm/*. Sourced, not executed.
#
# Override any of these in tools/slurm/local.env (gitignored), for example:
#   FORGE_SHARE=/share1/$USER/forgelm      # shared storage, visible on all nodes
#   FORGE_SLURM_ACCOUNT=my_account          # passed as sbatch -A
#   FORGE_SLURM_PARTITION=long              # passed as sbatch -p
#   FORGE_GPU_LIMIT=4  FORGE_CPU_LIMIT=40   # per-user limits on Ada
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORGE_REPO="$(cd "$_here/../.." && pwd)"
# local.env fills in settings that are NOT already set in the environment, so
# an explicit FORGE_SHARE=... (the selftest's temporary share, a one-off run)
# always wins over the per-user defaults.
if [ -f "$_here/local.env" ]; then
  while IFS= read -r _line || [ -n "$_line" ]; do
    case "$_line" in ''|\#*) continue ;; esac
    _k="${_line%%=*}"; _v="${_line#*=}"
    [[ "$_k" =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue
    if [ -z "${!_k:-}" ]; then eval "export $_k=\"$_v\""; fi
  done < "$_here/local.env"
fi

# Must be visible on BOTH the login node and the compute nodes. On Ada that
# is only $HOME (/share1 is login-node only, and compute nodes cannot ssh back),
# so the default is under $HOME. See docs/CLUSTER.md, "Storage".
: "${FORGE_SHARE:=$HOME/forgelm_share}"
# Per-user QoS on Ada ("medium"): cpu=40, gres/gpu=4, mem=125000M, 4-day wall.
: "${FORGE_GPU_LIMIT:=4}"
: "${FORGE_CPU_LIMIT:=40}"
: "${FORGE_MEM_LIMIT_MB:=125000}"
: "${FORGE_CPUS_PER_GPU:=10}"       # Ada allocates 10 CPUs per GPU job (measured), so 4 GPU jobs use all 40
: "${FORGE_MEM_PER_GPU_MB:=28000}"  # 4 x 28 GB = 112 GB, 13 GB left for a CPU job
: "${FORGE_CPU_JOB_MEM_MB:=12000}"
: "${FORGE_MAX_REQUEUES:=20}"
FORGE_ENV="$FORGE_SHARE/env"         # conda env (python + torch), built by prefetch.sh
FORGE_MANIFEST="$FORGE_SHARE/MANIFEST.sha256"
export FORGE_SHARE FORGE_REPO FORGE_ENV FORGE_MANIFEST

# Local SSD scratch for this job: first candidate that is writable AND has at
# least FORGE_SCRATCH_MIN_GB free (some Ada nodes have full disks). Fails
# loudly instead of returning an empty path.
: "${FORGE_SCRATCH_MIN_GB:=20}"
forge_scratch() {
  local c free
  for c in "${FORGE_SCRATCH:-}" "/ssd_scratch/$USER" "/scratch/$USER" "${TMPDIR:-/tmp}/$USER"; do
    [ -n "$c" ] || continue
    free="$(df -Pk "$(dirname "$c")" 2>/dev/null | awk 'NR==2 {print int($4 / 1048576)}')"
    [ -n "$free" ] && [ "$free" -ge "$FORGE_SCRATCH_MIN_GB" ] || continue
    if mkdir -p "$c" 2>/dev/null && [ -w "$c" ]; then echo "$c"; return 0; fi
  done
  echo "no scratch dir with >= ${FORGE_SCRATCH_MIN_GB} GB free on $(hostname); add it to FORGE_EXCLUDE_NODES" >&2
  return 1
}

# sbatch flags from local.env (account, partition), as an array.
forge_sbatch_flags() {
  FORGE_SBATCH_FLAGS=()
  [ -n "${FORGE_SLURM_ACCOUNT:-}" ] && FORGE_SBATCH_FLAGS+=(-A "$FORGE_SLURM_ACCOUNT")
  [ -n "${FORGE_SLURM_PARTITION:-}" ] && FORGE_SBATCH_FLAGS+=(-p "$FORGE_SLURM_PARTITION")
  # nodes known to be unusable (e.g. full local disks), comma list
  [ -n "${FORGE_EXCLUDE_NODES:-}" ] && FORGE_SBATCH_FLAGS+=(--exclude="$FORGE_EXCLUDE_NODES")
  return 0
}

# Run a command in the background, forwarding USR1/TERM to it (see
# tools/train_ada.sh). Returns the child's exit status.
forge_run_fwd() {
  "$@" & local pid=$! rc=0
  trap "kill -USR1 $pid 2>/dev/null || true" USR1 TERM
  while :; do
    rc=0; wait "$pid" || rc=$?
    kill -0 "$pid" 2>/dev/null || break
  done
  trap - USR1 TERM
  return "$rc"
}

# Run `bash -c CMD` in its own process group (setsid) with USR1 ignored by
# every shell layer in it; USR1/TERM received here is sent to the whole group,
# so the Python trainer gets it directly however many shells sit in between
# (a shell would otherwise die on USR1 and orphan the trainer). Python installs
# its own handler, which overrides the inherited ignore.
forge_run_group() {
  setsid bash -c "trap '' USR1; $1" & local pid=$! rc=0
  trap "kill -USR1 -- -$pid 2>/dev/null || true" USR1 TERM
  while :; do
    rc=0; wait "$pid" || rc=$?
    kill -0 "$pid" 2>/dev/null || break
  done
  trap - USR1 TERM
  return "$rc"
}
