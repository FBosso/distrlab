"""Schema, validation, search and overrides of cluster files. No torch is needed.

    scheduler: pbs            # pbs | slurm | local
    account: null             # optional
    setup: []                 # commands that run on each node before the training
    gpu_resource: null        # optional: the scheduler's name for GPUs, if not the usual one
    default_profile: <name>   # optional if there is only one profile
    profiles:
      <name>:
        queue: <queue>
        walltime: "HH:MM:SS"
        nodes:                # one item for each group of equal nodes
          - {count: 1, gpus: 0, cpus: 1, resources: {<name>: <value>}}
    extra_directives: []      # raw #PBS or #SBATCH lines
"""

import re
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

SCHEDULERS = ("pbs", "slurm", "local")

# queue, account and resource values end up in a job script: one word, nothing to escape
_WORD = re.compile(r"[A-Za-z0-9_.@/-]+")
_RESOURCE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_CLUSTER_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_WALLTIME = re.compile(r"(\d+):([0-5]\d):([0-5]\d)")


class ClusterError(ValueError):
    """A cluster file or an override is wrong. The message says where and why."""


@dataclass(frozen=True)
class NodeGroup:
    count: int
    gpus: int
    cpus: int
    resources: dict  # extra resources of a node, for example memory or GPU type


@dataclass(frozen=True)
class Profile:
    name: str
    queue: str | None  # None only with the local scheduler
    walltime: str | None  # None only with the local scheduler
    nodes: tuple[NodeGroup, ...]


@dataclass(frozen=True)
class Cluster:
    name: str
    scheduler: str
    account: str | None
    setup: tuple[str, ...]
    default_profile: str | None
    profiles: dict[str, Profile]
    gpu_resource: str | None
    extra_directives: tuple[str, ...]


def _fail(where, message):
    raise ClusterError(f"{where}: {message}")


def _mapping(value, where, required=(), optional=()):
    """A mapping with all required keys and no unknown ones, so that a typo cannot pass."""
    if not isinstance(value, dict):
        _fail(where, "must be a mapping of keys to values")
    known = (*required, *optional)
    unknown = [str(key) for key in value if key not in known]
    if unknown:
        _fail(where, f"unknown key {', '.join(unknown)}; known keys are {', '.join(known)}")
    missing = [key for key in required if value.get(key) is None]
    if missing:
        _fail(where, f"missing {', '.join(missing)}")
    return value


def _integer(value, minimum, where):
    # bool is a subclass of int: "gpus: yes" must not mean 1
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        _fail(where, f"must be a whole number, {minimum} or more, not {value!r}")
    return value


def _word(value, where):
    if not isinstance(value, str) or not _WORD.fullmatch(value):
        _fail(where, f"must be one word (letters, digits, . _ - @ /), not {value!r}")
    return value


def _lines(value, where):
    if value is None:
        return ()
    if not isinstance(value, list):
        _fail(where, "must be a list")
    for line in value:
        if not isinstance(line, str) or not line.strip() or "\n" in line:
            _fail(where, f"each item must be one line of text, not {line!r}")
    return tuple(value)


def _walltime(value, where):
    # YAML reads an unquoted 12:00:00 as the number 43200
    if not isinstance(value, str):
        _fail(where, f'must be text "HH:MM:SS" in quotes, not {value!r}')
    match = _WALLTIME.fullmatch(value)
    if not match or not any(int(part) for part in match.groups()):
        _fail(where, f'must be "HH:MM:SS" and more than zero, not {value!r}')
    return value


def _resources(value, where):
    if value is None:
        return {}
    if not isinstance(value, dict):
        _fail(where, "must be a mapping of resource names to values")
    for name, amount in value.items():
        if not isinstance(name, str) or not _RESOURCE_NAME.fullmatch(name):
            _fail(where, f"{name!r} is not a resource name")
        if name in ("ncpus", "ngpus", "cpus", "gpus"):
            _fail(where, f"give {name} with the cpus or gpus key of the node group")
        if isinstance(amount, str):
            _word(amount, f"{where}.{name}")
        elif not isinstance(amount, (int, float)) or isinstance(amount, bool) or amount <= 0:
            _fail(f"{where}.{name}", f"must be a word or a positive number, not {amount!r}")
    return dict(value)


def _node_group(value, where):
    _mapping(value, where, required=("count", "cpus"), optional=("gpus", "resources"))
    gpus = value.get("gpus")
    return NodeGroup(
        count=_integer(value["count"], 1, f"{where}.count"),
        gpus=0 if gpus is None else _integer(gpus, 0, f"{where}.gpus"),
        cpus=_integer(value["cpus"], 1, f"{where}.cpus"),
        resources=_resources(value.get("resources"), f"{where}.resources"),
    )


def _profile(name, value, scheduler, where):
    needed = () if scheduler == "local" else ("queue", "walltime")
    optional = ("queue", "walltime") if scheduler == "local" else ()
    _mapping(value, where, required=(*needed, "nodes"), optional=optional)
    nodes = value["nodes"]
    if not isinstance(nodes, list) or not nodes:
        _fail(f"{where}.nodes", "must be a list with at least one node group")
    queue, walltime = value.get("queue"), value.get("walltime")
    return Profile(
        name=name,
        queue=None if queue is None else _word(queue, f"{where}.queue"),
        walltime=None if walltime is None else _walltime(walltime, f"{where}.walltime"),
        nodes=tuple(_node_group(g, f"{where}.nodes[{i}]") for i, g in enumerate(nodes)),
    )


def parse_cluster(data, name, source=None):
    """Check the content of a cluster file and return a Cluster. `source` is for messages."""
    where = str(source or name)
    _mapping(
        data,
        where,
        required=("scheduler", "profiles"),
        optional=("account", "setup", "gpu_resource", "default_profile", "extra_directives"),
    )
    scheduler = data["scheduler"]
    if scheduler not in SCHEDULERS:
        _fail(f"{where}: scheduler", f"must be {', '.join(SCHEDULERS)}, not {scheduler!r}")
    profiles = data["profiles"]
    if not isinstance(profiles, dict) or not profiles:
        _fail(f"{where}: profiles", "must hold at least one profile")
    parsed = {}
    for key, value in profiles.items():
        if not isinstance(key, str):
            _fail(f"{where}: profiles", f"a profile name must be text, not {key!r}")
        parsed[key] = _profile(key, value, scheduler, f"{where}: profiles.{key}")
    default = data.get("default_profile")
    if default is not None and default not in parsed:
        _fail(f"{where}: default_profile", f"there is no profile {default!r}")
    account = data.get("account")
    gpu_resource = data.get("gpu_resource")
    if gpu_resource is not None and not (
        isinstance(gpu_resource, str) and _RESOURCE_NAME.fullmatch(gpu_resource)
    ):
        _fail(f"{where}: gpu_resource", f"{gpu_resource!r} is not a resource name")
    return Cluster(
        name=name,
        scheduler=scheduler,
        account=None if account is None else _word(account, f"{where}: account"),
        setup=_lines(data.get("setup"), f"{where}: setup"),
        default_profile=default,
        profiles=parsed,
        gpu_resource=gpu_resource,
        extra_directives=_lines(data.get("extra_directives"), f"{where}: extra_directives"),
    )


class _Loader(yaml.SafeLoader):
    """SafeLoader keeps the last of two equal keys, which would drop a profile silently."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if isinstance(key, str):
                if key in seen:
                    raise ClusterError(
                        f"the key {key!r} appears twice (line {key_node.start_mark.line + 1})"
                    )
                seen.add(key)
        return super().construct_mapping(node, deep)


def load_cluster(path):
    """Read and check one cluster file. The cluster's name is the file name."""
    path = Path(path)
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
    except OSError as e:
        raise ClusterError(f"{path}: cannot read it ({e.strerror})") from e
    except (yaml.YAMLError, UnicodeDecodeError, ClusterError) as e:
        raise ClusterError(f"{path}: {e}") from e
    return parse_cluster(data, path.stem, source=path)


def find_cluster(name, project_dir, user_dir=None):
    """The file of cluster `name`: the project's clusters/ first, then the user's folder."""
    if not _CLUSTER_NAME.fullmatch(name):
        raise ClusterError(f"{name!r} is not a cluster name (no folders, no file ending)")
    if user_dir is None:
        user_dir = Path.home() / ".config" / "distrlab" / "clusters"
    folders = (Path(project_dir) / "clusters", Path(user_dir))
    for folder in folders:
        path = folder / f"{name}.yaml"
        if path.is_file():
            return path
    searched = " and ".join(str(folder) for folder in folders)
    raise ClusterError(f"no cluster file {name}.yaml in {searched}")


def resolve(cluster, profile=None, nodes=None, walltime=None, queue=None):
    """The job to run: the profile, then the command line overrides on top of it."""
    name = profile or cluster.default_profile
    if name is None:
        if len(cluster.profiles) != 1:
            raise ClusterError(
                f"{cluster.name} has no default_profile: choose one of "
                f"{', '.join(cluster.profiles)}"
            )
        name = next(iter(cluster.profiles))
    if name not in cluster.profiles:
        raise ClusterError(
            f"{cluster.name} has no profile {name!r}; it has {', '.join(cluster.profiles)}"
        )
    job = cluster.profiles[name]
    changes = {}
    if nodes is not None:
        if len(job.nodes) != 1:
            raise ClusterError(
                f"--nodes cannot say which of the {len(job.nodes)} node groups of "
                f"profile {name!r} to change"
            )
        changes["nodes"] = (replace(job.nodes[0], count=_integer(nodes, 1, "--nodes")),)
    if walltime is not None:
        changes["walltime"] = _walltime(walltime, "--walltime")
    if queue is not None:
        changes["queue"] = _word(queue, "--queue")
    return replace(job, **changes)
