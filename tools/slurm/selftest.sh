#!/usr/bin/env bash
# CPU smoke test of the SLURM tooling, on any machine (no cluster needed).
#   bash tools/slurm/selftest.sh
# Stubs squeue/sbatch/scontrol, then checks:
#   1. submit.sh never exceeds the GPU/CPU limits and throttles arrays;
#   2. train.sbatch stages inputs to the local scratch dir;
#   3. a real USR1 to the batch shell reaches the trainer through every shell
#      layer, the checkpoint is saved, the task requeues, and the restarted
#      task resumes and ends bit-identical to an uninterrupted run.
set -euo pipefail
OUTER_SLURM_JOB="${SLURM_JOB_ID:-}"   # set when this selftest itself runs inside a cluster job
cd "$(dirname "$0")/../.."
PY="${PY:-python}"
T="$(mktemp -d)"
trap 'pkill -f "$T/" 2>/dev/null || true; rm -rf "$T"' EXIT
fails=0
ok()   { echo "ok    $*"; }
bad()  { echo "FAIL  $*"; fails=$((fails + 1)); }

# ---- stubs ------------------------------------------------------------------
mkdir -p "$T/bin"
cat > "$T/bin/squeue" <<'EOF'
#!/usr/bin/env bash
printf '%b' "${FAKE_SQUEUE:-}"
EOF
cat > "$T/bin/sbatch" <<'EOF'
#!/usr/bin/env bash
echo "sbatch $*" >> "$STUB_LOG"; echo "Submitted batch job 1"
EOF
cat > "$T/bin/scontrol" <<'EOF'
#!/usr/bin/env bash
echo "scontrol $*" >> "$STUB_LOG"
EOF
chmod +x "$T/bin/"*
export PATH="$T/bin:$PATH" STUB_LOG="$T/stub.log" FORGE_SHARE="$T/share" FORGE_SCRATCH="$T/scratch" FORGE_SCRATCH_MIN_GB=0
: > "$STUB_LOG"

# ---- 1. submit.sh limits ----------------------------------------------------
printf 'a - true\nb - true\nc - true\nd - true\n' > "$T/four.tsv"
out="$(FAKE_SQUEUE='8|gres:gpu:1\n8|gpu:1\n' DRY_RUN=1 bash tools/slurm/submit.sh gpu "$T/four.tsv")"
grep -q -- "--array=0-3%2" <<<"$out" && ok "2 GPUs in use -> 4-task array throttled to 2" || bad "throttle: $out"
out="$(FAKE_SQUEUE='' DRY_RUN=1 bash tools/slurm/submit.sh gpu "$T/four.tsv")"
grep -q -- "--array=0-3%4" <<<"$out" && ok "idle -> 4 at a time" || bad "idle: $out"
if FAKE_SQUEUE='8|gpu:4\n' DRY_RUN=1 bash tools/slurm/submit.sh gpu "$T/four.tsv" >/dev/null 2>&1; then
  bad "submitted with 4 GPUs already in use"; else ok "4 GPUs in use -> refused"; fi
out="$(FAKE_SQUEUE='36|N/A\n' DRY_RUN=1 bash tools/slurm/submit.sh gpu "$T/four.tsv" 2>&1 || true)"
grep -q "refusing" <<<"$out" && ok "36 CPUs in use -> GPU task (10 CPUs) refused" || bad "cpu-bound gpu: $out"
if FAKE_SQUEUE='16|N/A\n' DRY_RUN=1 bash tools/slurm/submit.sh cpu 30 -- true >/dev/null 2>&1; then
  bad "cpu job over the CPU limit submitted"; else ok "16+30 CPUs -> refused"; fi
out="$(FAKE_SQUEUE='8|gpu:1|28G\n8|gpu:1|28G\n8|gpu:1|28G\n' DRY_RUN=1 bash tools/slurm/submit.sh gpu "$T/four.tsv")"
grep -q -- "--array=0-3%1" <<<"$out" && ok "84 GB in use -> 1 more GPU task (28 GB) fits" || bad "mem throttle: $out"
if FAKE_SQUEUE='8|N/A|120000M\n' DRY_RUN=1 bash tools/slurm/submit.sh cpu 4 -- true >/dev/null 2>&1; then
  bad "cpu job over the memory limit submitted"; else ok "120 GB + 12 GB -> refused (125000 MB cap)"; fi
out="$(FAKE_SQUEUE='16|N/A\n' DRY_RUN=1 bash tools/slurm/submit.sh cpu 24 -- true)"
grep -q -- "--cpus-per-task=24" <<<"$out" && ok "16+24 CPUs -> submitted" || bad "cpu ok: $out"

# ---- 2/3. train.sbatch: staging, signal, requeue, resume ----------------------
mkdir -p "$FORGE_SHARE/data"
"$PY" - "$T" <<'EOF'
import sys
t = sys.argv[1]
corpus = ("Once upon a time there was a little girl named Lily. Call 555-867-5309. ") * 80
open(f"{t}/share/data/corpus.txt", "w").write(corpus)
open(f"{t}/tiny.yaml", "w").write(f"""
n_layer: 2
n_head: 2
n_embd: 32
block_size: 32
tokenizer: byte
data: {t}/share/data/corpus.txt
val_split: 0.1
batch_size: 8
learning_rate: 3.0e-3
lr_decay: false
max_iters: 600
warmup_iters: 0
min_lr: 3.0e-4
weight_decay: 0.1
grad_clip: 1.0
eval_interval: 10
eval_iters: 2
log_interval: 1000
sample_interval: 0
threads: 1
seed: 3
device: cpu
""")
EOF
cat > "$T/tasks.tsv" <<EOF
# name stage command
tiny  -  STEPS=train CONFIG=$T/tiny.yaml OUT_DIR=\$OUT DEVICE=cpu bash tools/train_ada.sh
stagecheck  data/corpus.txt  test -s \$LOCAL/data/corpus.txt && echo STAGED_OK
EOF
# `env` execs bash, so the pid of a backgrounded `job_cmd` IS the batch shell,
# which is what SLURM signals with --signal=B:USR1.
job_env() {
  echo SLURM_JOB_ID=4242 SLURM_ARRAY_TASK_ID="$1" SLURM_RESTART_COUNT="$2" \
       SLURM_SUBMIT_DIR="$PWD" FORGE_TASKS="$T/tasks.tsv" FORGE_SKIP_ENV=1 PY="$PY"
}
job() { env $(job_env "$1" "$2") bash tools/slurm/train.sbatch; }

out="$(job 1 0 2>&1)"
grep -q STAGED_OK <<<"$out" && ok "inputs staged to local scratch" || bad "staging: $out"

if [ -n "${OUTER_SLURM_JOB:-}" ]; then
  # Inside a real cluster job the wrapper shells' signal setup differs from
  # what SLURM gives a batch script, so the simulated signal tests cannot be
  # faithful there. The real path is checked live instead with
  # tasks/requeue_probe.tsv (docs/CLUSTER.md): on Ada it checkpointed at step
  # 168, requeued itself and resumed at step 169.
  echo "skip  simulated signal/requeue checks inside a SLURM job (verified live: tasks/requeue_probe.tsv)"
else
# reference: uninterrupted run
"$PY" train/train.py --config "$T/tiny.yaml" --out-dir "$T/ref" --resume never >/dev/null

env $(job_env 0 0) bash tools/slurm/train.sbatch > "$T/job.log" 2>&1 & JPID=$!
for i in $(seq 1 600); do grep -q "^iter    10" "$T/job.log" 2>/dev/null && break; sleep 0.1; done
kill -USR1 "$JPID"
rc=0; wait "$JPID" || rc=$?
if [ "$rc" = 0 ] && grep -q "preempted after iter" "$T/job.log" && grep -q "scontrol requeue 4242" "$STUB_LOG"; then
  ok "USR1 -> trainer checkpointed through all shell layers -> requeued"
else
  bad "signal path (rc=$rc)"; tail -20 "$T/job.log"
fi
stopped="$(sed -n 's/.*preempted after iter \([0-9]*\).*/\1/p' "$T/job.log")"
if pgrep -f "out-dir $FORGE_SHARE/runs/tiny" >/dev/null; then bad "trainer orphaned"; else ok "no orphaned trainer"; fi

job 0 1 > "$T/job2.log" 2>&1 || true
grep -q "resumed from" "$T/job2.log" && ok "restart resumed from checkpoint (stopped at iter ${stopped:-?})" || { bad "no resume"; tail -20 "$T/job2.log"; }
"$PY" - "$T/ref/latest.pt" "$FORGE_SHARE/runs/tiny/latest.pt" <<'EOF' && ok "resumed run is bit-identical to uninterrupted run" || bad "weights differ"
import sys, torch
a = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["model"]
b = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["model"]
sys.exit(0 if a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a) else 1)
EOF
"$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['segments']==2 and d.get('done'), d" \
  "$FORGE_SHARE/runs/tiny/run_info.json" && ok "run_info.json: 2 segments, done" || bad "run_info.json"
fi

# login-node guard: sbatch on PATH and no job -> refuse
if env -u SLURM_JOB_ID STEPS=train bash tools/train_ada.sh >/dev/null 2>&1; then
  bad "train_ada.sh ran outside a job on a SLURM host"; else ok "train_ada.sh refuses to run on a login node"; fi

echo; [ "$fails" = 0 ] && echo "slurm selftest: PASS" || { echo "slurm selftest: $fails FAILED"; exit 1; }
