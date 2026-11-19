#!/usr/bin/env bash
# v2 training data: the v1 generator plus interrogative/imperative name contexts
# and more hard negatives (see DECISIONS.md, "v2 data"). Validation stays the v1
# file so checkpoint selection is comparable; the frozen test set is untouched.
#   sbatch ... tools/slurm/cpu.sbatch bash tools/slurm/prep_data_v2.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. tools/slurm/common.sh
PY="${PY:-python}"
SCR="$(forge_scratch)" || exit 1
LOCAL="$SCR/forge_prep2_${SLURM_JOB_ID:-local}"
mkdir -p "$LOCAL" data/tag_v2
trap 'rm -rf "$LOCAL"' EXIT
ts=data/TinyStoriesV2-GPT4-valid.txt
want="$(grep " $ts\$" tools/slurm/expected_data.sha256 | cut -d' ' -f1)"
[ "$(sha256sum "$ts" 2>/dev/null | cut -d' ' -f1)" = "$want" ] || \
  curl -fsSL -o "$ts" https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
[ "$(sha256sum "$ts" | cut -d' ' -f1)" = "$want" ] || { echo "TinyStories hash mismatch"; exit 1; }
sha256sum data/pii_test.jsonl
"$PY" train/gen_pii.py --split train --n 300000 --out data/pii_train_v2.jsonl --seed 0
"$PY" tools/check_pii_data.py --train data/pii_train_v2.jsonl --val data/pii_val.jsonl --test data/pii_test.jsonl
"$PY" tools/fetch_datasets.py --out "$LOCAL/ext" --only nemotron_pii
"$PY" train/prepare_tagging.py --workers "${SLURM_CPUS_PER_TASK:-8}" --out data/tag_v2 \
  --syn-train data/pii_train_v2.jsonl --syn-val data/pii_val.jsonl \
  --nemotron "$LOCAL/ext/nemotron_pii/train-00000-of-00001.parquet"
sha256sum data/pii_test.jsonl data/pii_train_v2.jsonl | tee data/tag_v2/SOURCES.sha256
rm -f "$ts"
echo "prep_data_v2 done"
