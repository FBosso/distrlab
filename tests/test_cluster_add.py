"""distrlab cluster add (step 2.2a): scripted answers give the expected file.

The questions are real questionary prompts; the answers are typed into them.

Run: uv run --project examples/basic pytest -q tests/test_cluster_add.py
"""

import pytest
import questionary
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from distrlab.cli.main import main
from distrlab.cluster import find_cluster, load_cluster
from distrlab.cluster.add import Aborted, add_cluster

ENTER = "\r"
DOWN = "\x1b[B"
CLEAR = "\x15"  # Ctrl+U: remove a default answer
CTRL_C = "\x03"


def typed(function, *answers):
    """Run `function` with each answer typed into the next question."""
    with create_pipe_input() as pipe:
        pipe.send_text("".join(answers))
        pipe.close()  # too few answers must fail the test, not wait
        with create_app_session(input=pipe, output=DummyOutput()):
            return function()


def line(text=""):
    return text + ENTER


# pbs is the first choice, then slurm, then local
PBS_TWO_PROFILES = [
    line(),                                   # scheduler: pbs
    line(),                                   # account: none
    line("module load tool/1.0"), line("source env/bin/activate"), line(),
    line("small"), line("q1"), line("00:30:00"),
    line("1"), line("2"), line("8"), line(), # 1 node, 2 GPUs, 8 CPUs, no other resource
    line("n"),                                      # no other node size
    line("y"),                                      # another profile
    line("large"), line("q2"), line("12:00:00"),
    line("3"), line("8"), line("64"), line("mem=256gb"), line("scratch=2"), line(),
    line("y"),                                      # a different node size
    line("1"), line("4"), line("32"), line(),
    line("n"), line("n"),
    DOWN + ENTER,                             # default profile: large
    line("#PBS -m abe"), line(),
]


def test_pbs_answers_give_the_expected_file(tmp_path):
    user = tmp_path / "user"
    path = typed(lambda: add_cluster("work", start=tmp_path, user_dir=user), *PBS_TWO_PROFILES)
    assert path == user / "work.yaml"
    cluster = load_cluster(path)
    assert cluster.scheduler == "pbs"
    assert cluster.account is None and cluster.gpu_resource is None
    assert cluster.setup == ("module load tool/1.0", "source env/bin/activate")
    assert cluster.default_profile == "large"
    assert cluster.extra_directives == ("#PBS -m abe",)
    small, large = cluster.profiles["small"], cluster.profiles["large"]
    assert (small.queue, small.walltime) == ("q1", "00:30:00")
    assert [(g.count, g.gpus, g.cpus) for g in small.nodes] == [(1, 2, 8)]
    assert (large.queue, large.walltime) == ("q2", "12:00:00")  # not the number 43200
    assert [(g.count, g.gpus, g.cpus) for g in large.nodes] == [(3, 8, 64), (1, 4, 32)]
    assert large.nodes[0].resources == {"mem": "256gb", "scratch": 2}


def test_slurm_with_account(tmp_path):
    path = typed(
        lambda: add_cluster("s", start=tmp_path, user_dir=tmp_path),
        DOWN + ENTER, line("proj-1"), line(),
        line("one"), line("gpu"), line("01:00:00"),
        line("1"), line("1"), line("4"), line(), line("n"), line("n"),
        line(),
    )
    cluster = load_cluster(path)
    assert (cluster.scheduler, cluster.account, cluster.gpu_resource) == ("slurm", "proj-1", None)
    assert cluster.setup == () and cluster.default_profile is None


def test_local_asks_no_queue(tmp_path):
    path = typed(
        lambda: add_cluster("here", start=tmp_path, user_dir=tmp_path),
        DOWN + DOWN + ENTER, line(),
        line("cpu"), line("1"), line("0"), line("8"), line(), line("n"), line("n"),
    )
    job = load_cluster(path).profiles["cpu"]
    assert (job.queue, job.walltime, job.nodes[0].gpus) == (None, None, 0)


SHORT = [  # one profile, nothing optional
    line(), line(), line(),
    line("p"), line("q"), line("01:00:00"),
    line("1"), line("1"), line("4"), line(), line("n"), line("n"),
    line(),
]


def test_project_folder_is_the_first_choice(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    sub = tmp_path / "src"
    sub.mkdir()
    path = typed(lambda: add_cluster("mine", start=sub, user_dir=tmp_path / "u"), ENTER, *SHORT)
    assert path == tmp_path / "clusters" / "mine.yaml"
    assert find_cluster("mine", tmp_path, tmp_path / "u") == path


def test_user_folder_can_be_chosen(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    path = typed(
        lambda: add_cluster("mine", start=tmp_path, user_dir=tmp_path / "u"), DOWN + ENTER, *SHORT
    )
    assert path == tmp_path / "u" / "mine.yaml"


def test_name_is_asked_and_a_wrong_answer_is_asked_again(tmp_path):
    path = typed(
        lambda: add_cluster(start=tmp_path, user_dir=tmp_path),
        line("a/b"), CLEAR + line("ok"),       # not a name, then a good one
        *SHORT[:5],
        line("1h"), CLEAR + line("01:00:00"),  # not a walltime, then a good one
        *SHORT[6:],
    )
    assert path.name == "ok.yaml"
    assert load_cluster(path).profiles["p"].walltime == "01:00:00"


def test_ctrl_c_writes_nothing(tmp_path):
    with pytest.raises(Aborted):
        typed(lambda: add_cluster("c", start=tmp_path, user_dir=tmp_path / "u"), line(), CTRL_C)
    assert not (tmp_path / "u").exists()


def test_existing_file_stays_unless_confirmed(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("old")
    with pytest.raises(Aborted):
        typed(lambda: add_cluster("c", start=tmp_path, user_dir=tmp_path), line("n"))
    assert path.read_text() == "old"
    typed(lambda: add_cluster("c", start=tmp_path, user_dir=tmp_path), line("y"), *SHORT)
    assert list(load_cluster(path).profiles) == ["p"]


def test_command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    typed(lambda: main(["cluster", "add", "cli"]), *SHORT)
    path = tmp_path / "home" / ".config" / "distrlab" / "clusters" / "cli.yaml"
    assert f"Saved {path}" in capsys.readouterr().out
    assert load_cluster(path).scheduler == "pbs"


def test_command_stopped(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="nothing was written"):
        typed(lambda: main(["cluster", "add", "cli"]), CTRL_C)


def test_typed_number_is_the_number(tmp_path):
    path = typed(
        lambda: add_cluster("c", start=tmp_path, user_dir=tmp_path),
        *SHORT[:6], line("2"), *SHORT[7:],
    )
    assert load_cluster(path).profiles["p"].nodes[0].count == 2


def test_yes_no_waits_for_enter(tmp_path):
    path = typed(
        lambda: add_cluster("c", start=tmp_path, user_dir=tmp_path),
        *SHORT[:10], line("n"), line("n"), line("#PBS -V"), line(),
    )
    assert load_cluster(path).extra_directives == ("#PBS -V",)


def test_command_without_a_terminal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="nothing was written"):
        typed(lambda: main(["cluster", "add", "cli"]))  # the input ends at once


@pytest.mark.parametrize(
    "keys, own, other",
    [("", ("qsub", "#PBS"), ("sbatch", "#SBATCH")),
     (DOWN, ("sbatch", "#SBATCH"), ("qsub", "#PBS"))],
    ids=["pbs", "slurm"],
)
def test_examples_match_the_scheduler(tmp_path, monkeypatch, keys, own, other):
    shown = []
    monkeypatch.setattr(questionary, "print", lambda text, **_: shown.append(text))
    typed(
        lambda: add_cluster("c", start=tmp_path, user_dir=tmp_path), keys + ENTER, *SHORT[1:]
    )
    text = "\n".join(shown)
    assert all(word in text for word in own), text
    assert not any(word in text for word in other), text
