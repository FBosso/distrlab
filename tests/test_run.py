"""`distrlab run` and strategy single.

Run: uv run --project examples/basic pytest -q tests/test_run.py
"""

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

from distrlab.cli.main import project_module, run_command

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "basic"
CLI = [sys.executable, "-c", "from distrlab.cli.main import main; main()"]

# runs the example, and fails on any use of a process group or of the DDP wrapper
NO_COLLECTIVES = """
import runpy, sys
import torch.distributed as dist
import torch.nn.parallel

def forbidden(*args, **kwargs):
    raise AssertionError("strategy single made a distributed call")

dist.init_process_group = dist.barrier = dist.all_reduce = forbidden
dist.destroy_process_group = forbidden
# the constructor only: PyTorch uses the class itself in isinstance checks
torch.nn.parallel.DistributedDataParallel.__init__ = forbidden
runpy.run_module("example_project.main", run_name="__main__")
"""


def cpu_env():
    env = dict(os.environ, MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="")
    for name in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
        env.pop(name, None)
    return env


def start(command):
    result = subprocess.run(
        command, cwd=EXAMPLE, env=cpu_env(), capture_output=True, text=True, timeout=600,
    )
    return result, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def epochs(run_dir):
    with open(run_dir / "metrics.csv", newline="") as f:
        return [int(row["epoch"]) for row in csv.DictReader(f)]


@pytest.mark.parametrize("processes", [[], ["-n", "2"]])
def test_distrlab_run_trains(tmp_path, processes):
    result, output = start(
        [*CLI, "run", *processes, "trainer_config.max_epochs=2", f"hydra.run.dir={tmp_path}"]
    )
    assert result.returncode == 0, output
    assert epochs(tmp_path) == [1, 2], output


def test_distrlab_run_reports_a_failed_training(tmp_path):
    result, output = start([*CLI, "run", "experiment=does_not_exist"])
    assert result.returncode != 0, output


def test_single_makes_no_distributed_call_and_resumes(tmp_path):
    for max_epochs in (1, 2):
        result, output = start([
            sys.executable, "-c", NO_COLLECTIVES, "trainer_config.strategy=single",
            f"trainer_config.max_epochs={max_epochs}", f"hydra.run.dir={tmp_path}",
        ])
        assert result.returncode == 0, output
    assert epochs(tmp_path) == [1, 2], output


def test_single_gives_the_metrics_of_ddp_with_1_process_and_reads_its_checkpoint(tmp_path):
    seed = ["trainer_config.seed=0", "trainer_config.data_loader_workers=0"]

    def train(strategy, name, max_epochs):
        result, output = start([
            *CLI, "run", f"trainer_config.strategy={strategy}", *seed,
            f"trainer_config.max_epochs={max_epochs}", f"hydra.run.dir={tmp_path / name}",
        ])
        assert result.returncode == 0, output

    train("ddp", "ddp", 3)
    train("single", "single", 3)
    train("ddp", "mixed", 2)
    train("single", "mixed", 3)
    expected = (tmp_path / "ddp" / "metrics.csv").read_text()
    assert (tmp_path / "single" / "metrics.csv").read_text() == expected
    assert (tmp_path / "mixed" / "metrics.csv").read_text() == expected


def test_commands():
    one = run_command("m", 1, ["a=1"])
    assert one[1:] == ["-m", "m", "trainer_config.strategy=single", "a=1"]
    assert "torch.distributed.run" in run_command("m", 1, ["trainer_config.strategy=ddp"])
    two = run_command("m", 2, ["a=1"])
    assert "--nproc_per_node=2" in two and two[-2:] == ["m", "a=1"]
    with pytest.raises(SystemExit):
        run_command("m", 2, ["trainer_config.strategy=single"])


def test_project_module(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[tool.distrlab]\nmodule = "p.main"\n')
    (tmp_path / "sub").mkdir()
    assert project_module(tmp_path / "sub") == "p.main"
    (tmp_path / "sub" / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    with pytest.raises(SystemExit, match="tool.distrlab"):
        project_module(tmp_path / "sub")
