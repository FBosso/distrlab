"""distrlab run [-n N] [overrides]: train on this machine.
distrlab cluster add [name]: describe a cluster by answering questions.

The project's pyproject.toml names the module to start:

    [tool.distrlab]
    module = "example_project.main"
"""

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path

STRATEGY = "trainer_config.strategy="


def project_module(start):
    """The module that the nearest pyproject.toml at or above `start` names."""
    for folder in (start, *start.parents):
        path = folder / "pyproject.toml"
        if path.is_file():
            with open(path, "rb") as f:
                module = tomllib.load(f).get("tool", {}).get("distrlab", {}).get("module")
            if not module:
                sys.exit(f'distrlab: {path} has no [tool.distrlab] module = "<package>.main"')
            return module
    sys.exit(f"distrlab: no pyproject.toml in {start} or above it")


def run_command(module, processes, overrides):
    """The command that starts the training.

    One process runs without torchrun, so with strategy `single`, unless the overrides ask
    for ddp. More processes, or ddp, go through torchrun.
    """
    strategy = next(
        (o.lstrip("+")[len(STRATEGY):] for o in reversed(overrides)
         if o.lstrip("+").startswith(STRATEGY)),
        None,
    )
    if processes > 1 and strategy == "single":
        sys.exit("distrlab: strategy single uses 1 process; remove -n or the override")
    if processes == 1 and strategy != "ddp":
        extra = [] if strategy else [f"{STRATEGY}single"]
        return [sys.executable, "-m", module, *extra, *overrides]
    return [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", f"--nproc_per_node={processes}", "-m", module, *overrides,
    ]


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def cluster_add(name):
    # imported here: `distrlab run` does not need the questions
    from distrlab.cluster.add import Aborted, add_cluster
    from distrlab.cluster.config import ClusterError

    try:
        path = add_cluster(name)
    except (Aborted, KeyboardInterrupt, EOFError):  # EOFError: there is no terminal
        sys.exit("distrlab: stopped, nothing was written")
    except (ClusterError, OSError) as e:
        sys.exit(f"distrlab: {e}")
    print(f"Saved {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="distrlab")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train on this machine")
    run.add_argument("-n", type=positive, default=1, dest="processes",
                     help="number of processes (default 1: no process group)")
    run.add_argument("overrides", nargs=argparse.REMAINDER, help="Hydra overrides")
    cluster = commands.add_parser("cluster", help="cluster files")
    actions = cluster.add_subparsers(dest="action", required=True)
    add = actions.add_parser("add", help="answer questions and write a cluster file")
    add.add_argument("name", nargs="?", help="name of the cluster file")
    args = parser.parse_args(argv)

    if args.command == "cluster":
        cluster_add(args.name)
        return
    command = run_command(project_module(Path.cwd()), args.processes, args.overrides)
    try:
        sys.exit(subprocess.run(command).returncode)
    except KeyboardInterrupt:
        sys.exit(130)
