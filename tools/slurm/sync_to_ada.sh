#!/usr/bin/env bash
# Copy the working tree and the prepared training data to the cluster, so jobs
# run the exact code you have locally (nothing is committed or pushed).
#
#   bash tools/slurm/sync_to_ada.sh [host] [remote_dir]
#
# Defaults: host "ada" (an ssh alias), remote dir ~/forgelm/ForgeLM. Only $HOME
# is visible to compute nodes on Ada, so the copy lives there; large raw
# downloads (parquet, TinyStories) and the generated training data stay local:
# the cluster regenerates them (tools/slurm/prep_data.sh, seeded, checked
# against local hashes). The small frozen eval sets go along.
#
#   bash tools/slurm/sync_from_ada.sh   # bring runs/ back (results, weights)
set -euo pipefail
cd "$(dirname "$0")/../.."
HOST="${1:-ada}"
DEST="${2:-forgelm/ForgeLM}"
ssh "$HOST" "mkdir -p $DEST"
# --delete never touches excluded paths, so cluster outputs (logs, results,
# tuned thresholds, model weights, regenerated data) survive a re-sync. Weights
# move only through the release (tools/fetch_weights.sh) or sync_from_ada.sh.
# --checksum without --times: a changed file gets a fresh mtime on the cluster,
# so make/cmake always rebuild what changed (preserved laptop mtimes could look
# older than an existing build output)
rsync -rlpDz --checksum --delete --info=stats1 \
  --exclude '.git/' --exclude '.venv/' --exclude 'build/' --exclude 'dist/' \
  --exclude 'ckpt*/' --exclude 'runs/' --exclude '__pycache__/' --exclude '*.egg-info/' \
  --exclude 'data/TinyStories*' --exclude 'data/old/' --exclude 'data/external/nemotron_pii/' \
  --exclude 'data/tag*/' --exclude 'data/pii_train*.jsonl' --exclude 'data/pii_val.jsonl' \
  --exclude 'data/*.npy' --exclude 'data/sample.txt' \
  --exclude 'slurm-*.out' --exclude 'results/' --exclude 'configs/thresholds/' \
  --exclude 'weights/*.bin' --exclude 'weights/.*' \
  --exclude 'data/rag/' --exclude 'data/agent/' \
  --exclude 'weights/draft.bin' --exclude 'node_modules/' --exclude '.claude/' \
  --exclude-from=.git/info/exclude --exclude 'tools/slurm/local.env' \
  ./ "$HOST:$DEST/"
echo "synced to $HOST:$DEST"
