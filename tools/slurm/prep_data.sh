#!/usr/bin/env bash
# Regenerate the encoder training data on the cluster (CPU job) and check it
# byte for byte against tools/slurm/expected_data.sha256:
#   tools/slurm/submit.sh cpu 16 -- bash tools/slurm/prep_data.sh
# Synthetic rows are seeded (train/gen_pii.py); TinyStories negatives and
# Nemotron-PII are downloaded and hash-checked first. data/pii_test.jsonl is
# never regenerated.
set -euo pipefail
cd "$(dirname "$0")/../.."
. tools/slurm/common.sh
PY="${PY:-python}"
EXP=tools/slurm/expected_data.sha256
SCR="$(forge_scratch)" || exit 1
LOCAL="$SCR/forge_prep_${SLURM_JOB_ID:-local}"
mkdir -p "$LOCAL" data/tag
trap 'rm -rf "$LOCAL"' EXIT
want() { grep " $1\$" "$EXP" | cut -d' ' -f1; }

ts=data/TinyStoriesV2-GPT4-valid.txt
if [ "$(sha256sum "$ts" 2>/dev/null | cut -d' ' -f1)" != "$(want $ts)" ]; then
  curl -fsSL -o "$ts" https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
fi
[ "$(sha256sum "$ts" | cut -d' ' -f1)" = "$(want $ts)" ] || { echo "TinyStories hash mismatch"; exit 1; }

"$PY" train/gen_pii.py --split train --n 300000 --out data/pii_train.jsonl --seed 0
"$PY" train/gen_pii.py --split val --n 3000 --out data/pii_val.jsonl --seed 1
"$PY" tools/check_pii_data.py
for f in data/pii_train.jsonl data/pii_val.jsonl; do
  [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$(want $f)" ] && echo "match $f" || { echo "MISMATCH $f"; exit 1; }
done

"$PY" tools/fetch_datasets.py --out "$LOCAL/ext" --only nemotron_pii
"$PY" train/prepare_tagging.py --workers "${SLURM_CPUS_PER_TASK:-8}" \
  --nemotron "$LOCAL/ext/nemotron_pii/train-00000-of-00001.parquet"
"$PY" - "$EXP" <<'PYEOF'
import hashlib, sys, numpy as np
want = {l.split()[1]: l.split()[0] for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")}
bad = 0
for s in ["syn_train", "syn_val", "nem_train", "nem_val"]:
    p = f"data/tag/{s}.npz"
    z = np.load(p); h = hashlib.sha256()
    for k in ("ids", "labels", "lens"):
        h.update(np.ascontiguousarray(z[k]).tobytes())
    ok = h.hexdigest() == want[p]
    bad += not ok
    print(("match " if ok else "MISMATCH ") + p)
sys.exit(1 if bad else 0)
PYEOF
rm -f "$ts"   # 22 MB; home space is tight
echo "prep_data: all regenerated data matches the expected hashes"
