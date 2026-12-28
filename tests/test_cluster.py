"""Cluster files (step 2.1). Every cluster here is made up, and they differ on purpose.

Run: uv run --project examples/basic pytest -q tests/test_cluster.py
"""

import copy

import pytest
import yaml

from distrlab.cluster import (
    ClusterError,
    find_cluster,
    load_cluster,
    parse_cluster,
    resolve,
)

GPU_PBS = {
    "scheduler": "pbs",
    "setup": ["module load toolchain/1.0", "source .venv/bin/activate"],
    "default_profile": "short",
    "profiles": {
        "short": {
            "queue": "q_small",
            "walltime": "00:20:00",
            "nodes": [{"count": 1, "gpus": 2, "cpus": 12}],
        },
        "big": {
            "queue": "q_large",
            "walltime": "48:00:00",
            "nodes": [{"count": 3, "gpus": 8, "cpus": 96}],
        },
    },
}

OTHERS = {
    "cpu-only": {
        "scheduler": "pbs",
        "profiles": {
            "only": {
                "queue": "batch@server1",
                "walltime": "120:00:00",
                "nodes": [{"count": 4, "cpus": 128}],
            }
        },
    },
    "slurm": {
        "scheduler": "slurm",
        "account": "proj-42",
        "gpu_resource": "tesla",
        "extra_directives": ["#SBATCH --exclusive"],
        "profiles": {
            "a100": {
                "queue": "gpu-a100",
                "walltime": "04:00:00",
                "nodes": [
                    {"count": 2, "gpus": 4, "cpus": 32,
                     "resources": {"mem": "256gb", "gpu_type": "a100", "scratch": 2}}
                ],
            }
        },
    },
    "mixed": {
        "scheduler": "pbs",
        "profiles": {
            "two-shapes": {
                "queue": "gpu",
                "walltime": "12:00:00",
                "nodes": [
                    {"count": 1, "gpus": 8, "cpus": 64},
                    {"count": 1, "gpus": 4, "cpus": 32},
                ],
            }
        },
    },
    "local": {
        "scheduler": "local",
        "profiles": {"here": {"nodes": [{"count": 1, "cpus": 8}]}},
    },
}


def changed(path, value, base=GPU_PBS):
    """A copy of `base` with one value set, or removed if `value` is ... ."""
    data = copy.deepcopy(base)
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is ...:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


def write(folder, name, data):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.yaml"
    path.write_text(data if isinstance(data, str) else yaml.safe_dump(data, sort_keys=False))
    return path


@pytest.mark.parametrize("name", ["gpu", *OTHERS])
def test_different_clusters_load(tmp_path, name):
    data = OTHERS.get(name, GPU_PBS)
    cluster = load_cluster(write(tmp_path, name, data))
    assert cluster.name == name
    assert list(cluster.profiles) == list(data["profiles"])


def test_values_come_through(tmp_path):
    cluster = load_cluster(write(tmp_path, "s", OTHERS["slurm"]))
    group = cluster.profiles["a100"].nodes[0]
    assert (group.count, group.gpus, group.cpus) == (2, 4, 32)
    assert group.resources == {"mem": "256gb", "gpu_type": "a100", "scratch": 2}
    assert cluster.account == "proj-42"
    assert cluster.gpu_resource == "tesla"
    assert cluster.extra_directives == ("#SBATCH --exclusive",)
    assert cluster.setup == ()


def test_gpus_default_to_zero():
    cluster = parse_cluster(OTHERS["cpu-only"], "c")
    assert cluster.profiles["only"].nodes[0].gpus == 0


P = ("profiles", "short")
G = (*P, "nodes", 0)


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("scheduler",), "torque", "scheduler"),
        (("scheduler",), ..., "missing scheduler"),
        (("profiles",), {}, "at least one profile"),
        (("defualt_profile",), "short", "unknown key defualt_profile"),
        (("default_profile",), "nope", "no profile 'nope'"),
        (("setup",), "module load x", "setup: must be a list"),
        (("setup",), ["a\nb"], "one line"),
        (("account",), "two words", "account"),
        (("gpu_resource",), "n gpus", "not a resource name"),
        ((*P, "queue"), ..., "missing queue"),
        ((*P, "queue"), "a b", "queue"),
        ((*P, "queue"), "q\n#PBS -q other", "queue"),
        ((*P, "walltime"), ..., "missing walltime"),
        ((*P, "walltime"), 43200, "in quotes"),
        ((*P, "walltime"), "4h", "HH:MM:SS"),
        ((*P, "walltime"), "00:00:00", "more than zero"),
        ((*P, "walltime"), "01:75:00", "HH:MM:SS"),
        ((*P, "nodes"), [], "at least one node group"),
        ((*G, "count"), 0, "count"),
        ((*G, "cpus"), ..., "missing cpus"),
        ((*G, "cpus"), "12", "cpus"),
        ((*G, "gpus"), -1, "gpus"),
        ((*G, "gpus"), True, "gpus"),
        ((*G, "gpu"), 1, "unknown key gpu"),
        ((*G, "resources"), {"ngpus": 4}, "give ngpus"),
        ((*G, "resources"), {"mem": "1gb:ncpus=64"}, "one word"),
        ((*G, "resources"), {"bad name": 1}, "not a resource name"),
        ((*G, "resources"), {"mem": 0}, "positive number"),
    ],
)
def test_wrong_input(path, value, message):
    with pytest.raises(ClusterError, match=message):
        parse_cluster(changed(path, value), "c")


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "mapping"),
        ("- a\n- b\n", "mapping"),
        ("scheduler: [pbs\n", "c.yaml"),
        ("scheduler: pbs\nprofiles:\n  a: {}\n  a: {}\n", "'a' appears twice"),
        ('scheduler: pbs\nprofiles:\n  a:\n    queue: q\n    walltime: 12:00:00\n'
         "    nodes: [{count: 1, cpus: 1}]\n", "in quotes"),
    ],
)
def test_wrong_file(tmp_path, text, message):
    with pytest.raises(ClusterError, match=message):
        load_cluster(write(tmp_path, "c", text))


def test_missing_file(tmp_path):
    with pytest.raises(ClusterError, match="cannot read"):
        load_cluster(tmp_path / "none.yaml")


def test_profile_only():
    job = resolve(parse_cluster(GPU_PBS, "c"), profile="big")
    assert (job.name, job.queue, job.walltime, job.nodes[0].count) == (
        "big", "q_large", "48:00:00", 3,
    )


def test_default_profile():
    assert resolve(parse_cluster(GPU_PBS, "c")).name == "short"


def test_single_profile_needs_no_default():
    assert resolve(parse_cluster(OTHERS["cpu-only"], "c")).name == "only"


def test_several_profiles_without_default():
    cluster = parse_cluster(changed(("default_profile",), ...), "c")
    with pytest.raises(ClusterError, match="choose one of short, big"):
        resolve(cluster)


def test_unknown_profile():
    with pytest.raises(ClusterError, match="it has short, big"):
        resolve(parse_cluster(GPU_PBS, "c"), profile="huge")


def test_overrides_win_over_profile():
    cluster = parse_cluster(GPU_PBS, "c")
    job = resolve(cluster, profile="big", nodes=5, walltime="01:00:00", queue="q_other")
    assert (job.queue, job.walltime, job.nodes[0].count) == ("q_other", "01:00:00", 5)
    assert (job.nodes[0].gpus, job.nodes[0].cpus) == (8, 96)
    # the cluster itself does not change
    assert resolve(cluster, profile="big").nodes[0].count == 3


@pytest.mark.parametrize(
    "override, message",
    [({"nodes": 0}, "--nodes"), ({"walltime": "1h"}, "--walltime"), ({"queue": "a b"}, "--queue")],
)
def test_wrong_override(override, message):
    with pytest.raises(ClusterError, match=message):
        resolve(parse_cluster(GPU_PBS, "c"), **override)


def test_nodes_override_with_two_groups():
    with pytest.raises(ClusterError, match="2 node groups"):
        resolve(parse_cluster(OTHERS["mixed"], "c"), nodes=4)


def test_project_folder_comes_first(tmp_path):
    project, user = tmp_path / "project", tmp_path / "user"
    in_user = write(user, "mine", GPU_PBS)
    assert find_cluster("mine", project, user) == in_user
    in_project = write(project / "clusters", "mine", GPU_PBS)
    assert find_cluster("mine", project, user) == in_project


def test_user_folder_is_under_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = write(tmp_path / ".config" / "distrlab" / "clusters", "mine", GPU_PBS)
    assert find_cluster("mine", tmp_path / "project") == path


def test_cluster_not_found(tmp_path):
    with pytest.raises(ClusterError, match="no cluster file other.yaml"):
        find_cluster("other", tmp_path, tmp_path)


@pytest.mark.parametrize("name", ["../x", "a/b", ""])
def test_cluster_name_is_not_a_path(tmp_path, name):
    with pytest.raises(ClusterError, match="not a cluster name"):
        find_cluster(name, tmp_path, tmp_path)
