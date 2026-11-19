"""Training runtime helpers shared by the trainers: precision choice,
micro-batch probing, preemption-safe checkpoints, RNG state, run logging.

Built for the Ada cluster (docs/CLUSTER.md): GTX 1080 Ti (Pascal, sm_61) and
RTX 2080 Ti (Turing, sm_75), 11 GB each, no bf16 on either. Everything also
works on CPU so resume can be tested on a laptop.
"""

from __future__ import annotations

import json
import os
import random
import signal
import socket
import time

import numpy as np
import torch

PREEMPT_EXIT = 99   # exit code meaning "checkpoint saved, requeue me"


def pick_precision(device: str, requested: str = "auto") -> tuple[str, str]:
    """Return (mode, reason), mode in {"fp32", "fp16"}.

    auto: fp16 autocast + GradScaler on CUDA compute capability >= 7.0 (Turing
    has fast fp16 tensor cores), fp32 below that (Pascal fp16 throughput is
    1/64 of fp32 on GeForce parts) and on CPU. bf16 is never chosen: neither
    Ada GPU supports it."""
    if requested in ("fp32", "fp16"):
        if requested == "fp16" and not device.startswith("cuda"):
            raise ValueError("fp16 needs a CUDA device")
        return requested, "requested"
    if requested != "auto":
        raise ValueError(f"unknown precision {requested!r}")
    if not device.startswith("cuda"):
        return "fp32", "cpu"
    major, minor = torch.cuda.get_device_capability(torch.device(device))
    name = torch.cuda.get_device_name(torch.device(device))
    if major >= 7:
        return "fp16", f"{name} sm_{major}{minor} has fast fp16"
    return "fp32", f"{name} sm_{major}{minor}: fp16 is slow here"


def probe_micro_batch(step_fn, batch_size: int, device: str) -> int:
    """Largest micro-batch <= batch_size (halving) for which one forward and
    backward pass fits, measured, not guessed. step_fn(n) must run one full
    training step's forward+backward at micro-batch n (no optimizer step).
    On CPU the full batch is used. Returns the micro-batch size."""
    if not device.startswith("cuda"):
        return batch_size
    n = batch_size
    while n >= 1:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            step_fn(n)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            total = torch.cuda.get_device_properties(torch.device(device)).total_memory
            # leave headroom for allocator fragmentation and eval batches
            if peak < 0.85 * total:
                return n
        except torch.cuda.OutOfMemoryError:
            pass
        n //= 2
    raise RuntimeError("even micro-batch 1 does not fit on this GPU")


class Preempt:
    """Flag set by SIGUSR1 / SIGTERM (SLURM sends USR1 before the wall-clock
    limit with --signal=B:USR1@300 and the batch script forwards it). The
    training loop checks .requested after each step, saves, and exits with
    PREEMPT_EXIT. FORGE_FAKE_PREEMPT_AT=<iter> raises the flag at that iteration
    (used by the CPU resume test)."""

    def __init__(self):
        self.requested = False
        self.fake_at = int(os.environ.get("FORGE_FAKE_PREEMPT_AT", "-1"))
        for s in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(s, self._handler)

    def _handler(self, signum, frame):
        print(f"signal {signum}: will checkpoint and exit after this step", flush=True)
        self.requested = True

    def check(self, it: int) -> bool:
        if it == self.fake_at:
            self.requested = True
        return self.requested


def save_atomic(obj, path: str) -> None:
    """torch.save to a temp file then rename, so a kill mid-write never leaves
    a truncated checkpoint where resume would find it."""
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rng_state() -> dict:
    st = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
          "python": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    # checkpoints are loaded with map_location=<device>, which moves these
    # ByteTensors to the GPU; the RNG setters need them on the CPU
    torch.set_rng_state(st["torch"].cpu())
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in st["cuda"]])


class RunLog:
    """Accumulates wall time across requeues and writes run_info.json (GPU
    type, precision, peak memory, wall time, GPU-hours) next to the
    checkpoints."""

    def __init__(self, out_dir: str, device: str, precision: str, reason: str,
                 micro_batch: int, prior: dict | None = None):
        self.path = os.path.join(out_dir, "run_info.json")
        self.t0 = time.time()
        self.prior_wall = float((prior or {}).get("wall_s", 0.0))
        self.segments = int((prior or {}).get("segments", 0)) + 1
        gpu = None
        if device.startswith("cuda"):
            gpu = torch.cuda.get_device_name(torch.device(device))
        self.info = {
            "host": socket.gethostname(), "device": device, "gpu": gpu,
            "precision": precision, "precision_reason": reason,
            "micro_batch": micro_batch, "torch": torch.__version__,
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        }

    def state(self) -> dict:
        return {"wall_s": self.prior_wall + (time.time() - self.t0),
                "segments": self.segments}

    def write(self, extra: dict | None = None) -> None:
        st = self.state()
        info = dict(self.info, **st)
        if self.info["gpu"]:
            info["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            info["gpu_hours"] = round(st["wall_s"] / 3600, 3)
        if extra:
            info.update(extra)
        with open(self.path, "w") as f:
            json.dump(info, f, indent=2)
