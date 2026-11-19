"""Checkpoint resume is exact: a run that is preempted (fake flag, a real
SIGUSR1, or a clean stop at an eval checkpoint) and resumed ends with weights
bit-identical to an uninterrupted run. CPU only, about 20 s.

    python -m pytest train/tests -q
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "train" / "train.py"
CORPUS = ("Once upon a time there was a little girl named Lily. She liked to play "
          "in the park with her dog. Contact Priya at 555-867-5309. ") * 60


def _config(tmp: Path) -> Path:
    data = tmp / "corpus.txt"
    data.write_text(CORPUS)
    cfg = tmp / "tiny.yaml"
    cfg.write_text(f"""
n_layer: 2
n_head: 2
n_embd: 32
block_size: 32
dropout: 0.0
tokenizer: byte
data: {data}
val_split: 0.1
batch_size: 8
learning_rate: 3.0e-3
lr_decay: false
max_iters: 30
warmup_iters: 0
min_lr: 3.0e-4
weight_decay: 0.1
grad_clip: 1.0
eval_interval: 10
eval_iters: 2
log_interval: 1000
sample_interval: 0
threads: 1
seed: 7
device: cpu
""")
    return cfg


def _run(cfg: Path, out: Path, *extra, env=None, check=0):
    e = dict(os.environ, **(env or {}))
    p = subprocess.run([sys.executable, str(TRAIN), "--config", str(cfg),
                        "--out-dir", str(out), *extra],
                       capture_output=True, text=True, env=e, timeout=300)
    assert p.returncode == check, p.stdout + p.stderr
    return p.stdout


def _weights(out: Path) -> dict:
    return torch.load(out / "latest.pt", map_location="cpu", weights_only=False)["model"]


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ref")
    cfg = _config(tmp)
    _run(cfg, tmp / "out")
    return cfg, _weights(tmp / "out")


def test_fake_preempt_then_resume_is_exact(ref, tmp_path):
    cfg, want = ref
    out = tmp_path / "out"
    log = _run(cfg, out, env={"FORGE_FAKE_PREEMPT_AT": "14"}, check=99)
    assert "preempted after iter 14" in log
    log = _run(cfg, out)
    assert "resumed from" in log and "at iter 15" in log
    assert _same(_weights(out), want)


def test_resume_from_eval_checkpoint_is_exact(ref, tmp_path):
    """Stop cleanly at iter 20 (the eval checkpoint, eval_done=True), then
    continue to 30: the eval at 20 must not run twice."""
    cfg, want = ref
    out = tmp_path / "out"
    _run(cfg, out, "--max-iters", "20")
    log = _run(cfg, out)
    assert "at iter 20" in log
    assert log.count("iter    20 |") == 0
    assert _same(_weights(out), want)


def test_real_sigusr1_then_resume_is_exact(ref, tmp_path):
    cfg, want = ref
    out = tmp_path / "out"
    p = subprocess.Popen([sys.executable, str(TRAIN), "--config", str(cfg),
                          "--out-dir", str(out), "--max-iters", "100000"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:                       # wait for the first eval line
        if line.startswith("iter    10"):
            break
    time.sleep(0.2)
    p.send_signal(signal.SIGUSR1)
    rest = p.stdout.read()
    assert p.wait(timeout=120) == 99, rest
    assert "preempted after iter" in rest
    # continue with the reference schedule (lr_decay is off, so max_iters only
    # sets where training stops)
    stopped = int(rest.split("preempted after iter ")[1].split(":")[0])
    if stopped >= 30:
        pytest.skip(f"signal landed late (iter {stopped}); nothing left to compare")
    _run(cfg, out)
    assert _same(_weights(out), want)
