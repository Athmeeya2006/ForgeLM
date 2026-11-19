#!/usr/bin/env bash
#SBATCH --job-name=forge-probe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=slurm-%x-%j.out
# Read the GPU driver, CUDA, glibc and CPU of a compute node, so the PyTorch
# build can be chosen before the env is created. No downloads, no torch needed.
#   tools/slurm/submit.sh probe
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
. tools/slurm/common.sh
mkdir -p "$FORGE_SHARE/probe"
out="$FORGE_SHARE/probe/$(hostname).txt"
{
  echo "node: $(hostname)"
  echo "date: $(date -Is)"
  echo "os: $(. /etc/os-release && echo "$PRETTY_NAME")"
  echo "glibc: $(ldd --version | head -1 | awk '{print $NF}')"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
  echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  echo "cuda_max: $(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)"
  nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader 2>/dev/null \
    || nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
} | tee "$out"
echo "wrote $out"
