"""Checkpoints and metrics history: a damaged file stops the run, a good one resumes it.

Run: uv run --project examples/basic pytest -q tests/test_checkpoints.py

No checkpoint means start from zero; a checkpoint that exists but cannot be read stops
the run with an error that names it, and leaves the run directory unchanged. A job
killed during a save leaves the previous checkpoint usable.
"""

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from distrlab.engine import checkpoint

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "basic"
WORKER = Path(__file__).resolve().parent / "dcp_worker.py"


def torchrun(nproc, *args):
    # CPU only, as in test_smoke.py
    env = dict(os.environ, MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="")
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", f"--nproc_per_node={nproc}", *map(str, args),
    ]
    result = subprocess.run(
        cmd, cwd=EXAMPLE, env=env, capture_output=True, text=True, timeout=600,
    )
    return result, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def train(run_dir, max_epochs, *overrides, nproc=1):
    return torchrun(
        nproc, "-m", "example_project.main",
        f"trainer_config.max_epochs={max_epochs}", f"hydra.run.dir={run_dir}", *overrides,
    )


def files(run_dir):
    return {
        str(p.relative_to(run_dir)): p.read_bytes()
        for p in run_dir.rglob("*") if p.is_file() and ".hydra" not in p.parts
        and p.suffix != ".log"
    }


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


def pointed(run_dir, pointer):
    return Path(checkpoint.read_pointer(str(run_dir / "checkpoints"), pointer))


def truncate(path):
    os.truncate(path, 20)


def damage_state(run_dir):
    path = pointed(run_dir, "latest")
    truncate(path / "state.pt")
    return path


def damage_weights(run_dir):
    path = pointed(run_dir, "latest")
    truncate(next(path.glob("*.distcp")))
    return path


def damage_pointer(run_dir):
    (run_dir / "checkpoints" / "latest").write_text("epoch_000099\n")
    return run_dir / "checkpoints" / "latest"


def damage_best(run_dir):
    (run_dir / "checkpoints" / "best").write_text("garbage\n")
    return run_dir / "checkpoints" / "best"


def damage_metrics(run_dir):
    (run_dir / "metrics.csv").write_text("this is not\nthe metrics file\n")
    return run_dir / "metrics.csv"


@pytest.mark.parametrize(
    "damage", [damage_state, damage_weights, damage_pointer, damage_best, damage_metrics]
)
def test_damaged_file_stops_the_run(run_dir, damage):
    named = damage(run_dir)
    before = files(run_dir)

    result, output = train(run_dir, 3)

    assert result.returncode != 0, output
    assert str(named) in output, f"message must name {named}\n{output}"
    assert files(run_dir) == before, f"run directory changed\n{output}"


@pytest.mark.parametrize("name", ["snapshot.pt", "best_snapshot.pt"])
def test_old_snapshot_file_stops_the_run(tmp_path, name):
    (tmp_path / name).write_bytes(b"old")
    result, output = train(tmp_path, 1)
    assert result.returncode != 0, output
    assert str(tmp_path / name) in output, output
    assert not (tmp_path / "checkpoints").exists()


def test_good_checkpoint_continues_at_next_epoch(run_dir):
    result, output = train(run_dir, 3)

    assert result.returncode == 0, output
    assert "Resuming training from checkpoint at epoch 2" in output, output
    assert read_epochs(run_dir) == [1, 2, 3], output
    assert not list(run_dir.rglob("*.tmp*")), "temporary file left behind"


@pytest.mark.parametrize("nproc, workers", [(1, 0), (2, 0), (2, 2)])
def test_resumed_run_equals_uninterrupted_run(tmp_path, nproc, workers):
    seed = ["trainer_config.seed=0", f"trainer_config.data_loader_workers={workers}"]
    for name, epochs in (("straight", 4), ("resumed", 2), ("resumed", 4)):
        result, output = train(tmp_path / name, epochs, *seed, nproc=nproc)
        assert result.returncode == 0, output
    assert (tmp_path / "resumed" / "metrics.csv").read_text() == (
        tmp_path / "straight" / "metrics.csv"
    ).read_text()


@pytest.mark.parametrize("nproc", [1, 3])
def test_save_with_2_processes_load_with_another_number(tmp_path, nproc):
    directory, reference = tmp_path / "checkpoints", tmp_path / "reference.pt"
    result, output = torchrun(2, WORKER, "save", directory, reference)
    assert result.returncode == 0, output
    result, output = torchrun(nproc, WORKER, "load", directory, reference)
    assert result.returncode == 0, output


@pytest.fixture
def process_group(tmp_path):
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1
    )
    yield
    dist.destroy_process_group()


def make_objects(seed):
    torch.manual_seed(seed)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    return model, optimizer


def save(directory, epoch, model, optimizer, pointers=("latest",), keep_last=3):
    checkpoint.save(
        str(directory), epoch, model, optimizer, None, float(epoch), torch.device("cpu"),
        list(pointers), keep_last,
    )


@pytest.mark.parametrize("broken", ["rename", "replace"])
def test_failure_during_save_keeps_previous_checkpoint(
    tmp_path, process_group, monkeypatch, broken
):
    directory = tmp_path / "checkpoints"
    model, optimizer = make_objects(1)
    save(directory, 1, model, optimizer)
    weights = model.weight.detach().clone()

    real = getattr(os, broken)

    def die(source, target):
        # DCP renames files of its own: fail only the step that publishes the checkpoint
        if ".tmp-epoch_" in os.path.basename(source) or str(target).endswith("latest"):
            raise KeyboardInterrupt  # like a job killed between write and rename
        return real(source, target)

    with torch.no_grad():
        model.weight.add_(1)
    with monkeypatch.context() as patch:
        patch.setattr(os, broken, die)
        with pytest.raises(KeyboardInterrupt):
            save(directory, 2, model, optimizer)

    path = checkpoint.read_pointer(str(directory), "latest")
    assert path.endswith("epoch_000001")
    other, other_optimizer = make_objects(2)
    checkpoint.load(path, other, other_optimizer, None, torch.device("cpu"))
    assert torch.equal(other.weight, weights)

    save(directory, 2, model, optimizer)  # the next save works, and cleans up
    assert not list(directory.glob("*.tmp*"))


def test_keeps_last_and_best(tmp_path, process_group):
    directory = tmp_path / "checkpoints"
    model, optimizer = make_objects(1)
    save(directory, 1, model, optimizer, ("latest", "best"), keep_last=2)
    for epoch in (2, 3, 4):
        save(directory, epoch, model, optimizer, keep_last=2)
    assert sorted(p.name for p in directory.iterdir() if p.is_dir()) == [
        "epoch_000001", "epoch_000003", "epoch_000004",
    ]

    # an epoch that is trained again does not write over the one that `best` names
    save(directory, 1, model, optimizer, keep_last=2)
    assert checkpoint.read_pointer(str(directory), "latest").endswith("epoch_000001-1")
    assert (directory / "epoch_000001").is_dir()


def test_other_model_stops_the_load(tmp_path, process_group):
    directory = tmp_path / "checkpoints"
    model, optimizer = make_objects(1)
    save(directory, 1, model, optimizer)
    smaller = torch.nn.Linear(2, 2, bias=False)
    with pytest.raises(RuntimeError, match="other parameters"):
        checkpoint.load(
            checkpoint.read_pointer(str(directory), "latest"), smaller,
            torch.optim.Adam(smaller.parameters()), None, torch.device("cpu"),
        )
