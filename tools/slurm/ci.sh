#!/usr/bin/env bash
# Full check suite, run as a cluster CPU job (nothing runs on the laptop):
#   tools/slurm/submit.sh cpu 16 -- bash tools/slurm/ci.sh
# 1. engine build + ctest (fixtures; real weights too if present), then
#    encoder parity on the shipped checkpoint (tools/encoder_parity_real.py)
# 2. fixture reproducibility (tools/make_test_fixtures.py --check)
# 3. pytest: proxy (FUZZ_N=1000) + train (resume exactness)
# 4. SLURM tooling selftest
# 5. encoder pipeline smoke: 300 CPU steps with a forced preemption at step
#    120, resume, and the resumed run must equal an uninterrupted one
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-python}"
J="${SLURM_CPUS_PER_TASK:-8}"
T="$(mktemp -d "${TMPDIR:-/tmp}/forge_ci.XXXX")"
trap 'rm -rf "$T"' EXIT
step() { echo; echo "== $* =="; }

step "1. engine build + ctest"
B="${FORGE_BUILD:-$( . tools/slurm/common.sh; d=$(forge_scratch) && echo "$d/forge_build_${SLURM_JOB_ID:-$$}")}"
cmake -B "$B" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$B" -j "$J" 2>&1 | grep -E "error|warning" || true
ctest --test-dir "$B" --output-on-failure

step "1b. encoder parity on the shipped checkpoint (engine /tag vs PyTorch)"
CK="$( . tools/slurm/common.sh; echo "$FORGE_SHARE/runs/enc_7m/best.pt")"
if [ -f weights/encoder.bin ] && [ -f "$CK" ] && [ -f data/pii_val.jsonl ]; then
  OMP_NUM_THREADS=2 "$B"/server --weights none --encoder weights/encoder.bin \
    --tokenizer weights/tokenizer.bin --port 18992 >/dev/null 2>&1 &
  SRV=$!; sleep 2
  rc=0; "$PY" tools/encoder_parity_real.py --ckpt "$CK" --engine-url http://127.0.0.1:18992 || rc=$?
  kill $SRV; wait $SRV 2>/dev/null || true
  [ "$rc" = 0 ] || exit 1
else
  echo "skipped: shipped checkpoint, weights or validation data not present"
fi

step "2. fixtures reproducible"
"$PY" tools/make_test_fixtures.py --check

step "3. pytest"
"$PY" tools/make_secrets_corpus.py >/dev/null
FUZZ_N="${FUZZ_N:-1000}" "$PY" -m pytest proxy/tests train/tests agent/tests -q -p no:cacheprovider

step "4. slurm selftest"
PY="$PY" bash tools/slurm/selftest.sh

step "5. encoder smoke (300 steps, preempt at 120, resume, compare)"
for d in a b; do
  args=(--config configs/enc_smoke.yaml --data-dir data/tag --out-dir "$T/$d" --device cpu --threads "$J")
  if [ "$d" = b ]; then
    rc=0; FORGE_FAKE_PREEMPT_AT=120 "$PY" train/train_encoder.py "${args[@]}" > "$T/b1.log" || rc=$?
    [ "$rc" = 99 ] || { echo "expected exit 99 on preemption, got $rc"; tail "$T/b1.log"; exit 1; }
  fi
  "$PY" train/train_encoder.py "${args[@]}" > "$T/$d.log"
done
grep -q "resumed from" "$T/b.log" || { echo "no resume"; exit 1; }
"$PY" - "$T/a/best.pt" "$T/b/best.pt" <<'EOF'
import sys, torch
a = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
b = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
same = all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
print(f"best step {a['step']} val f1 {a['val_f1_mean']:.4f}; resumed run identical: {same}")
sys.exit(0 if same else 1)
EOF
tail -3 "$T/a.log"
echo; echo "CI: ALL GREEN"
