"""Tests for the example's src/train_multi_node.sh with stand-in cluster commands.

No PBS needed: stand-in `pbsdsh`, `torchrun`, `nvidia-smi` and `module` commands run the
script on this machine. The job must exit with a failure when one node fails or when one
node writes no status (P1). Each node must count its own GPUs (P5), the port must depend
on the job (P6) and the overrides must reach the program unchanged (P7).

Run: uv run --project examples/basic pytest -q tests/test_pbs_script.py
"""

import os
import shlex
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "examples" / "basic" / "src" / "train_multi_node.sh"
NODES = ["nodeA", "nodeB"]
RUN_DIR = "outputs/run"  # relative to PBS_O_WORKDIR, as in real use

# pbsdsh -n <i> -- <command...>: runs the command as node <i>. A node listed in
# STUB_PBSDSH_SKIP never runs it, like a node that dies before it starts, and pbsdsh
# still returns 0.
PBSDSH = """#!/bin/bash
[ "$1" = "-n" ] && [ "$3" = "--" ] || { echo "stub pbsdsh: bad args: $*" >&2; exit 2; }
node=$2
shift 3
for skip in ${STUB_PBSDSH_SKIP:-}; do
    [ "$skip" = "$node" ] && exit 0
done
PBS_NODENUM=$node exec "$@"
"""

# torchrun: exits with STUB_TORCHRUN_EXIT_<node_rank>, default 0.
TORCHRUN = """#!/bin/bash
rank=
for arg in "$@"; do
    case "$arg" in --node_rank=*) rank=${arg#--node_rank=} ;; esac
done
printf '%s\\0' "$@" > "$STUB_ARGS_DIR/args_$rank"
var=STUB_TORCHRUN_EXIT_$rank
echo "stub torchrun on node $rank"
exit "${!var:-0}"
"""

# nvidia-smi -L: lists STUB_GPUS_<node> GPUs, default 1. With 0 it fails, like on a node
# with no GPU or no driver.
NVIDIA_SMI = """#!/bin/bash
var=STUB_GPUS_${PBS_NODENUM:-0}
count=${!var:-1}
[ "$count" = 0 ] && { echo "No devices were found"; exit 6; }
for ((g=0; g<count; g++)); do echo "GPU $g: stub"; done
"""

MODULE = """#!/bin/bash
exit 0
"""


@pytest.fixture
def cluster(tmp_path):
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name, body in [
        ("pbsdsh", PBSDSH),
        ("torchrun", TORCHRUN),
        ("nvidia-smi", NVIDIA_SMI),
        ("module", MODULE),
    ]:
        path = stubs / name
        path.write_text(body)
        path.chmod(0o755)

    # the script runs each node command in `bash -lc`. A login shell can reset PATH,
    # so the stand-in path is set again in the venv's activate file
    workdir = tmp_path / "work"
    (workdir / ".venv" / "bin").mkdir(parents=True)
    (workdir / ".venv" / "bin" / "activate").write_text(f'export PATH="{stubs}:$PATH"\n')

    nodefile = tmp_path / "nodefile"
    nodefile.write_text("".join(f"{n}\n" for n in NODES))

    home = tmp_path / "home"  # keeps the user's own login files out of the test
    home.mkdir()

    env = {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(home),
        "PBS_O_WORKDIR": str(workdir),
        "PBS_NODEFILE": str(nodefile),
        "run_dir": RUN_DIR,
        "STUB_ARGS_DIR": str(tmp_path),
    }
    return workdir, env


def run_job(env, **extra):
    result = subprocess.run(
        ["bash", str(SCRIPT)], env={**env, **extra},
        capture_output=True, text=True, timeout=60,
    )
    output = f"exit={result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    return result.returncode, output


def test_all_nodes_succeed(cluster):
    _, env = cluster
    code, output = run_job(env)
    assert code == 0, output


def test_one_node_fails(cluster):
    workdir, env = cluster
    code, output = run_job(env, STUB_TORCHRUN_EXIT_1="3")
    assert code != 0, output
    assert (workdir / RUN_DIR / "node_1.exit").read_text().strip() == "3", output


def test_one_node_writes_no_status(cluster):
    _, env = cluster
    code, output = run_job(env, STUB_PBSDSH_SKIP="1")
    assert code != 0, output


def test_status_from_an_earlier_job_does_not_count(cluster):
    # resume: run_dir points at an existing run, which holds the exit files of the
    # job before. They must not stand in for a node that writes nothing this time.
    workdir, env = cluster
    (workdir / RUN_DIR).mkdir(parents=True)
    for i in range(len(NODES)):
        (workdir / RUN_DIR / f"node_{i}.exit").write_text("0\n")
    code, output = run_job(env, STUB_PBSDSH_SKIP="1")
    assert code != 0, output


def torchrun_args(env, node):
    text = (Path(env["STUB_ARGS_DIR"]) / f"args_{node}").read_text()
    return text.split("\0")[:-1]


@pytest.mark.parametrize("gpus, processes", [((4, 2), (4, 2)), ((0, 8), (1, 8))])
def test_each_node_counts_its_own_gpus(cluster, gpus, processes):
    _, env = cluster
    code, output = run_job(env, STUB_GPUS_0=str(gpus[0]), STUB_GPUS_1=str(gpus[1]))
    assert code == 0, output
    for node, expected in enumerate(processes):
        assert f"--nproc_per_node={expected}" in torchrun_args(env, node), output


@pytest.mark.parametrize("extra, port", [
    ({"PBS_JOBID": "1234.server"}, 21234),
    ({"PBS_JOBID": "123456.server"}, 23456),
    ({"PBS_JOBID": "0099[3].server"}, 20099),
    ({"PBS_JOBID": "1234.server", "master_port": "12345"}, 12345),
])
def test_master_port(cluster, extra, port):
    _, env = cluster
    code, output = run_job(env, **extra)
    assert code == 0, output
    for node in range(len(NODES)):
        assert f"--master_port={port}" in torchrun_args(env, node), output


def test_overrides_reach_the_program_unchanged(cluster):
    _, env = cluster
    # a space, both quotes, and text that a second shell parse would expand or run
    overrides = ["+note=\"it's a test\"", "+ref=${n_embd}", "+cmd=$(exit 1); *"]
    code, output = run_job(env, hydra_overrides=shlex.join(overrides))
    assert code == 0, output
    for node in range(len(NODES)):
        assert torchrun_args(env, node)[-len(overrides):] == overrides, output


def test_overrides_with_an_open_quote_fail(cluster):
    _, env = cluster
    code, output = run_job(env, hydra_overrides="+note='open")
    assert code != 0, output


def test_overrides_are_not_expanded_on_the_node(cluster):
    # no inner quotes: a Hydra interpolation must not be read as a shell variable
    _, env = cluster
    code, output = run_job(env, hydra_overrides="+ref=${n_embd} +home=$HOME;true")
    assert code == 0, output
    assert torchrun_args(env, 0)[-2:] == ["+ref=${n_embd}", "+home=$HOME;true"], output
