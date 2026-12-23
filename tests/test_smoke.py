"""Smoke test: the template trains end to end on CPU with 1 and with 2 processes.

Run: uv run --project examples/basic pytest -q

Baseline for later steps: it proves the present behaviour, so a later change that
breaks training, the checkpoints or the metrics CSV shows up here.
"""

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "basic"
MAX_EPOCHS = 2


@pytest.mark.parametrize("nproc", [1, 2])
def test_train_two_epochs(tmp_path, nproc):
    run_dir = tmp_path / "run"
    # CPU only: same result on every machine and in CI. On a machine with fewer GPUs
    # than processes, the template asks for a GPU index that does not exist.
    env = dict(os.environ, MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="")
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", f"--nproc_per_node={nproc}",
        "-m", "example_project.main",
        f"trainer_config.max_epochs={MAX_EPOCHS}",
        f"hydra.run.dir={run_dir}",
    ]
    result = subprocess.run(
        cmd, cwd=EXAMPLE, env=env, capture_output=True, text=True, timeout=600,
    )
    output = f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"

    assert result.returncode == 0, output
    for name in ("checkpoints/latest", "checkpoints/best", "metrics.csv"):
        assert (run_dir / name).is_file(), f"{name} missing\n{output}"

    with open(run_dir / "metrics.csv", newline="") as f:
        epochs = [int(row["epoch"]) for row in csv.DictReader(f)]
    assert epochs == list(range(1, MAX_EPOCHS + 1)), output


def test_same_seed_gives_the_same_metrics(tmp_path):
    env = dict(os.environ, MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="")
    metrics = []
    for name in ("first", "second"):
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", "--nproc_per_node=1",
            "-m", "example_project.main",
            "trainer_config.seed=0", "trainer_config.data_loader_workers=0",
            f"trainer_config.max_epochs={MAX_EPOCHS}",
            f"hydra.run.dir={tmp_path / name}",
        ]
        result = subprocess.run(
            cmd, cwd=EXAMPLE, env=env, capture_output=True, text=True, timeout=600,
        )
        assert result.returncode == 0, result.stderr
        metrics.append((tmp_path / name / "metrics.csv").read_text())
    assert metrics[0] == metrics[1]
