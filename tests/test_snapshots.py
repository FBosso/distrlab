"""Snapshots and metrics history: a damaged file stops the run, a good one resumes it.

Run: uv run --project examples/basic pytest -q tests/test_snapshots.py

Rule (step 0.4, P2 and P8): no file means start from zero; a file that exists but
cannot be read stops the run with an error that names the file, and leaves the
run directory unchanged. Snapshots are written to a temporary file, then renamed.
"""

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "basic"


def train(run_dir, max_epochs):
    # CPU only, as in test_smoke.py
    env = dict(os.environ, MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="")
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nproc_per_node=1",
        "-m", "example_project.main",
        f"trainer_config.max_epochs={max_epochs}",
        f"hydra.run.dir={run_dir}",
    ]
    result = subprocess.run(
        cmd, cwd=EXAMPLE, env=env, capture_output=True, text=True, timeout=600,
    )
    return result, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def read_epochs(run_dir):
    with open(run_dir / "metrics.csv", newline="") as f:
        return [int(row["epoch"]) for row in csv.DictReader(f)]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A run directory after 2 good epochs. Tests copy it, never change it."""
    run_dir = tmp_path_factory.mktemp("trained") / "run"
    result, output = train(run_dir, 2)
    assert result.returncode == 0, output
    return run_dir


@pytest.fixture
def run_dir(trained, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(trained, copy)
    return copy


def damage_truncate(path):
    os.truncate(path, 100)


def damage_garbage_csv(path):
    path.write_text("this is not\nthe metrics file\n")


@pytest.mark.parametrize(
    "name, damage",
    [
        ("snapshot.pt", damage_truncate),
        ("best_snapshot.pt", damage_truncate),
        ("metrics.csv", damage_garbage_csv),
    ],
)
def test_damaged_file_stops_the_run(run_dir, name, damage):
    damage(run_dir / name)
    before = {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}

    result, output = train(run_dir, 3)

    assert result.returncode != 0, output
    assert str(run_dir / name) in output, f"message must name {name}\n{output}"
    after = {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}
    for kept in ("snapshot.pt", "best_snapshot.pt", "metrics.csv"):
        assert after[kept] == before[kept], f"{kept} changed\n{output}"


def test_good_snapshot_continues_at_next_epoch(run_dir):
    result, output = train(run_dir, 3)

    assert result.returncode == 0, output
    assert "Resuming training from snapshot at epoch 2" in output, output
    assert read_epochs(run_dir) == [1, 2, 3], output
    assert not list(run_dir.glob("*.tmp")), "temporary file left behind"


def test_atomic_save_keeps_old_file_when_save_fails(tmp_path, monkeypatch):
    from example_project.trainer import atomic_torch_save

    path = tmp_path / "snapshot.pt"
    atomic_torch_save({"epoch": 1}, path)

    def broken_save(obj, f):
        # write part of a file, then die, like a job killed during a save
        with open(f, "wb") as fh:
            fh.write(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(KeyboardInterrupt):
        atomic_torch_save({"epoch": 2}, path)

    assert torch.load(path) == {"epoch": 1}
    assert os.listdir(tmp_path) == ["snapshot.pt"]


def test_atomic_save_replaces_file(tmp_path):
    from example_project.trainer import atomic_torch_save

    path = tmp_path / "snapshot.pt"
    atomic_torch_save({"epoch": 1}, path)
    atomic_torch_save({"epoch": 2}, path)

    assert torch.load(path) == {"epoch": 2}
    assert os.listdir(tmp_path) == ["snapshot.pt"]
