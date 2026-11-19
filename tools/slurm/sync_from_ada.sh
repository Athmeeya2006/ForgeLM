#!/usr/bin/env bash
# Bring cluster outputs back: run directories (curves, run_info.json, best.pt),
# exported weights and generated results. latest.pt (optimizer state) stays on
# the cluster.
#
#   bash tools/slurm/sync_from_ada.sh [host] [remote_dir]
set -euo pipefail
cd "$(dirname "$0")/../.."
HOST="${1:-ada}"
SRC="${2:-forgelm/ForgeLM}"
RUNS="${FORGE_REMOTE_RUNS:-forgelm_share/runs}"
mkdir -p runs results weights configs/thresholds
# curves and run metadata only: checkpoints are large (fetch a shipped model
# explicitly with rsync if needed)
rsync -az --info=stats1 --exclude '*.pt' --exclude '*.bin' --exclude 'best/' --exclude '*.tmp.*' "$HOST:$RUNS/" runs/
rsync -az --info=stats1 "$HOST:$SRC/configs/thresholds/" configs/thresholds/
rsync -az --info=stats1 "$HOST:$SRC/results/" results/
mkdir -p configs/thresholds
echo "synced back from $HOST"
