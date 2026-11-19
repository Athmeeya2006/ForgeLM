# Training on a SLURM GPU cluster (Ada, IIIT Hyderabad)

Everything that needs a GPU runs as a SLURM job. The laptop only builds,
tests and serves. The scripts live in `tools/slurm/` and are tested on CPU by
`bash tools/slurm/selftest.sh` (stubbed `squeue`/`sbatch`/`scontrol`, real
signals, real resume).

## The cluster, and what follows from it

| Fact | Consequence in the scripts |
|---|---|
| 4x GTX 1080 Ti (Pascal, sm_61) or 4x RTX 2080 Ti (Turing, sm_75), 11 GB each | `--precision auto`: fp16 autocast + GradScaler on sm_70+, fp32 on Pascal (GeForce Pascal fp16 runs at 1/64 rate). No bf16 on either. The choice is logged. |
| 11 GB per GPU | Micro-batch is measured at startup (halve until one step fits in 85% of memory), with gradient accumulation up to the configured batch. |
| Per-user limit: 4 GPUs or 40 CPUs | `submit.sh` reads live `squeue` usage (running and pending, array tasks expanded) and refuses or throttles (`--array=0-N%K`). GPU tasks take 8 CPUs each, so 4 GPU tasks leave 8 CPUs free. |
| Gigabit Ethernet between nodes | No multi-node training. The 4 GPUs run 4 independent array tasks by default. |
| Downloads | All downloads go through `prefetch.sh`, hashed in `$FORGE_SHARE/MANIFEST.sha256`; jobs set the HF/pip offline variables. (Measured: compute nodes can in fact reach pypi.org, download.pytorch.org, github.com and huggingface.co.) |
| Local SSD scratch per node | `train.sbatch` copies its inputs to local scratch (`/ssd_scratch/$USER`, else `/scratch/$USER`, else `$TMPDIR`) and writes checkpoints to `$FORGE_SHARE`. |
| Wall-clock limits | `#SBATCH --signal=B:USR1@300`: the trainer saves `latest.pt` (atomic rename) and exits 99, the task requeues itself, and the restart resumes with the optimizer, scaler and RNG state, so the result is the same as an uninterrupted run. |
| OS, glibc and driver, measured by the probe | Compute nodes: Ubuntu 22.04, glibc 2.35, driver 580.178 (CUDA 13.0). Login node: Rocky Linux 9.8. `torch_choice` picks torch 2.7.1 + cu126 (keeps sm_61 for the 1080 Ti), or 2.5.1 if a node has glibc < 2.28. Python 3.11 comes from conda-forge in user space, no root. |
| Per-user memory cap 125000 MB | `submit.sh` also sums requested memory: GPU tasks ask 28 GB each, CPU jobs 12 GB by default (`MEM_MB=`). |

## Storage (measured, and the open question)

`$FORGE_SHARE` must be visible from both the login node and compute nodes.
On Ada only `$HOME` is: `/share1` is mounted on the login node only, compute
nodes cannot ssh back to the login node (Kerberos only), and `/data3/u22` is
read-only. `$HOME` has a 50 GB quota. `/ssd_scratch` (about 340 GB free) is
local to each compute node. Training data (about 30 MB) and small-model
checkpoints (tens to hundreds of MB) fit in `$HOME`; a full PyTorch env (about
5 GB) needs either free space there or a per-node env on `/ssd_scratch`.

## One-time setup (login node)

```bash
git clone https://github.com/Athmeeya2006/ForgeLM.git && cd ForgeLM
cat > tools/slurm/local.env <<'EOF'      # gitignored
FORGE_SHARE=$HOME/forgelm_share           # visible on login AND compute nodes
FORGE_SLURM_ACCOUNT=your_account          # if your cluster needs -A
FORGE_SLURM_PARTITION=                    # if it needs -p
EOF

tools/slurm/submit.sh probe               # 5-minute GPU job: driver, CUDA, glibc
cat "$FORGE_SHARE"/probe/*.txt            # (after it ran) check the driver line
tools/slurm/prefetch.sh micromamba
tools/slurm/prefetch.sh env               # python 3.11 + torch (from the probe) + deps
tools/slurm/prefetch.sh verify
```

Datasets and pretrained models are fetched only after their licenses have been
checked, at a pinned revision:

```bash
tools/slurm/prefetch.sh hf-dataset <org/name> <commit-sha> --license-ok
```

## Running work

```bash
tools/slurm/submit.sh usage
# CPU steps: data generation and packing (no GPU held)
tools/slurm/submit.sh cpu 16 -- env STEPS=data,prep bash tools/train_ada.sh
# GPU array: one task per line of the task file, up to 4 at a time
tools/slurm/submit.sh gpu tools/slurm/tasks/decoder_retrain.tsv
# export, parity, eval (CPU)
tools/slurm/submit.sh cpu 8 -- env STEPS=export,parity,eval bash tools/train_ada.sh
```

A task file line is `<name> <stage-list> <command...>`. Checkpoints go to
`$FORGE_SHARE/runs/<name>/` together with `run_info.json` (host, GPU, precision
and why, micro-batch, peak memory, wall time and GPU-hours summed over
requeues). `tools/train_ada.sh` refuses to run on a host that has `sbatch`
unless it is inside a job.

## Checking preemption for real

`tools/slurm/selftest.sh` simulates SLURM on any machine. To check the real
wall-clock path on the cluster (signal, checkpoint, requeue, resume), submit
the probe with a short limit and an early signal:

```bash
sbatch -A <acct> -p <part> --gres=gpu:0 --cpus-per-task=2 --mem=6000M \
  --time=00:03:00 --signal=B:USR1@90 --array=0-0 \
  --export=ALL,FORGE_TASKS=$PWD/tools/slurm/tasks/requeue_probe.tsv tools/slurm/train.sbatch
```

On Ada (2026-11-19) the log showed `preempted after step 168 ... exit 99`,
`requeueing (restart 1)` and `resumed ... at step 169`; cancel the probe after
that.
