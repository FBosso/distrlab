"""Tests for src/train_multi_node.sh with stand-in cluster commands.

No PBS needed: stand-in `pbsdsh`, `torchrun`, `nvidia-smi` and `module` commands run the
script on this machine. The job must exit with a failure when one node fails or when one
node writes no status (P1).

Run: uv run pytest -q tests/test_pbs_script.py
"""

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "src" / "train_multi_node.sh"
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
var=STUB_TORCHRUN_EXIT_$rank
echo "stub torchrun on node $rank"
exit "${!var:-0}"
"""

NVIDIA_SMI = """#!/bin/bash
echo "GPU 0: stub"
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
