# Job environment for Ada. Source it inside a job:
#     . tools/slurm/env.sh
#
# Storage on Ada (measured, docs/CLUSTER.md): only $HOME is shared between the
# login node and compute nodes, and it is nearly full, so the Python env is
# NOT shared. Each job uses a venv on the node's local SSD,
#     /ssd_scratch/$USER/forgelm/env-<hash>
# where <hash> covers requirements-cluster.txt and the base interpreter. The
# first job on a node builds it (a few minutes; compute nodes have internet),
# later jobs on that node reuse it. A file lock serialises concurrent builds by
# array tasks on one node. Every build writes its `pip freeze` to
# $FORGE_SHARE/env-locks/ as the hash record of what was installed.
#
# Sourced with --no-activate it only defines the helpers.
#
# torch_choice: from the probe (Ubuntu 22.04, glibc 2.35, driver 580, sm_61):
# torch 2.7.1 + cu126 (cu126 still ships sm_61; 12.8+ lines dropped Pascal).
# A node with glibc < 2.28 would need torch 2.5.1 (FORGE_TORCH overrides).
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

probe_field() {   # oldest value of a field across probe files (driver:, glibc:)
  cat "$FORGE_SHARE"/probe/*.txt 2>/dev/null | sed -n "s/^$1: *//p" | sort -V | head -1
}
probe_driver() { probe_field driver; }

torch_choice() {
  if [ -n "${FORGE_TORCH:-}" ]; then echo "$FORGE_TORCH"; return; fi
  local d; d="$(probe_driver)"
  local g; g="$(ldd --version 2>/dev/null | head -1 | awk '{print $NF}')"
  local gmin; gmin="$(printf '%s\n2.28\n' "${g:-0}" | sort -V | head -1)"
  local major="${d%%.*}"; [ -n "$major" ] || major=999
  if [ "$major" -ge 525 ] && [ "$gmin" = "2.28" ]; then echo "2.7.1 https://download.pytorch.org/whl/cu126"
  elif [ "$major" -ge 525 ]; then echo "2.5.1 https://download.pytorch.org/whl/cu121"
  elif [ "$major" -ge 450 ]; then echo "2.5.1 https://download.pytorch.org/whl/cu118"
  else echo "driver $d is older than 450.80: no supported PyTorch 2.x CUDA build" >&2; return 1
  fi
}

base_python() {   # Python 3.12 on this node's local SSD (torch wheels need <= 3.13)
  local root py sc
  sc="$(forge_scratch)" || return 1
  root="$sc/forgelm"
  py="$root/py312/bin/python3"
  if [ -n "${FORGE_BASE_PY:-}" ]; then echo "$FORGE_BASE_PY"; return; fi
  mkdir -p "$root"
  (
    set -e
    flock 8
    if [ ! -x "$py" ]; then
      local conda="$HOME/miniforge3/bin/conda"
      [ -x "$conda" ] || { echo "need ~/miniforge3 (conda) to create Python 3.12" >&2; exit 1; }
      echo "creating Python 3.12 base on $(hostname)" >&2
      CONDA_PKGS_DIRS="$root/conda_pkgs" "$conda" create -y -q -p "$root/py312" -c conda-forge python=3.12 pip >&2
      rm -rf "$root/conda_pkgs"   # never cache downloads in $HOME (quota)
    fi
  ) 8>"$root/.py.lock" || return 1
  echo "$py"
}

node_env() {   # print the env path for this node, building it if needed
  local py req h root env
  py="$(base_python)" || return 1
  req="$FORGE_REPO/requirements-cluster.txt"
  read -r TV TI < <(torch_choice) || return 1
  h="$( { cat "$req" "$FORGE_REPO/requirements-firewall.txt"; "$py" --version; echo "$TV $TI"; } | sha256sum | cut -c1-12)"
  local sc; sc="$(forge_scratch)" || return 1
  root="$sc/forgelm"
  env="$root/env-$h"
  mkdir -p "$root"
  (
    set -e   # (errexit is not inherited inside $(...); a failed install must fail the build)
    flock 9
    if [ ! -f "$env/.ready" ]; then
      echo "building env $env on $(hostname) (python $("$py" --version 2>&1), torch $TV)" >&2
      rm -rf "$env"
      export PIP_NO_CACHE_DIR=1   # the torch wheel alone is 2.5 GB; $HOME has a small quota
      "$py" -m venv "$env" >&2
      "$env/bin/pip" install -q --upgrade pip >&2
      "$env/bin/pip" install -q "torch==$TV" --index-url "$TI" >&2
      grep -v '^torch==' "$req" | "$env/bin/pip" install -q -r /dev/stdin >&2
      "$env/bin/pip" install -q -r "$FORGE_REPO/requirements-firewall.txt" >&2
      mkdir -p "$FORGE_SHARE/env-locks"
      "$env/bin/python" -c "import torch, numpy, yaml, pyarrow, fastapi, transformers, docx, pptx, openpyxl, PIL, magic" >&2
      "$env/bin/pip" freeze > "$FORGE_SHARE/env-locks/$(hostname)-env-$h.txt"
      touch "$env/.ready"
    fi
  ) 9>"$root/.env.lock" || { echo "env build failed on $(hostname)" >&2; return 1; }
  echo "$env"
}

if [ "${1:-}" != "--no-activate" ]; then
  if [ -z "${FORGE_ENV_DIR:-}" ]; then FORGE_ENV_DIR="$(node_env)" || { return 1 2>/dev/null || exit 1; }; fi
  export FORGE_ENV_DIR PATH="$FORGE_ENV_DIR/bin:$PATH" PY="$FORGE_ENV_DIR/bin/python"
  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
  # Hugging Face downloads go to node-local scratch, never to $HOME (quota)
  export HF_HOME="${HF_HOME:-$(dirname "$FORGE_ENV_DIR")/hf_home}" PIP_NO_CACHE_DIR=1
  echo "node: $(hostname)  glibc: $(ldd --version | head -1 | awk '{print $NF}')  cpus: ${SLURM_CPUS_PER_TASK:-?}  env: $FORGE_ENV_DIR"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU on this node"
  fi
  "$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), 'archs', torch.cuda.get_arch_list() if torch.cuda.is_available() else '-')"
  # A job that was given a GPU must be able to use it: some nodes have a
  # broken CUDA stack ("unknown error"), and a trainer that silently falls
  # back to CPU would burn the whole allocation (this happened on gnode042).
  if [ -n "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}" ] && [ "${FORGE_ALLOW_CPU_FALLBACK:-0}" != 1 ]; then
    "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || {
      echo "GPU allocated but CUDA is unusable on $(hostname): add it to FORGE_EXCLUDE_NODES" >&2
      return 1 2>/dev/null || exit 1; }
  fi
fi
