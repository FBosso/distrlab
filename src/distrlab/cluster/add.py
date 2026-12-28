"""distrlab cluster add: ask questions and write a cluster file. No torch is needed.

Nothing here knows a particular cluster: every value in the file is the user's answer.
"""

from pathlib import Path

import questionary
import yaml

from . import config
from .config import SCHEDULERS, ClusterError, load_cluster, parse_cluster


# what the explanations show, so that a user sees only their own scheduler's commands
EXAMPLES = {
    "pbs": {"account": "qsub -A", "line": "#PBS -m abe"},
    "slurm": {"account": "sbatch --account", "line": "#SBATCH --mail-type=END"},
}


class Aborted(Exception):
    """The user stopped the questions. Nothing is written."""


def _answer(question):
    value = question.ask()  # None after Ctrl+C
    if value is None:
        raise Aborted
    return value


def _checked(check, convert=str.strip, optional=False):
    """A questionary validator that shows the message of the cluster file's own check."""

    def validate(text):
        if optional and not text.strip():
            return True
        try:
            check(convert(text), "value")
        except (ClusterError, ValueError) as e:
            return str(e).removeprefix("value: ")
        return True

    return validate


def _text(message, check, optional=False):
    """A text answer, or None for an empty optional one."""
    value = _answer(
        questionary.text(message, validate=_checked(check, optional=optional))
    ).strip()
    return value or None


def _number(message, minimum):
    def check(value, where):
        config._integer(value, minimum, where)

    def convert(text):
        try:
            return int(text.strip())
        except ValueError:
            return text  # the check says that it is not a whole number

    return int(_answer(
        questionary.text(message, validate=_checked(check, convert))
    ))


def _yes(message):
    # wait for Enter: otherwise the Enter after "n" answers the next question
    return _answer(questionary.confirm(message, default=False, auto_enter=False))


def _explain(*lines):
    """What the next question is about, so that the question itself can stay short."""
    questionary.print("")
    for line in lines:
        questionary.print(line, style="italic")


def _lines(message):
    """One line for each answer, until an empty one."""

    def check(value, where):
        config._lines([value], where)

    lines = []
    while True:
        line = _text(f"{message} (Enter to finish)", check, optional=True)
        if line is None:
            return lines
        lines.append(line)


def _resources():
    """Extra resources of a node, typed as name=value."""

    def convert(text):
        name, separator, value = text.strip().partition("=")
        if not separator or not value:
            raise ClusterError("type it as name=value, for example mem=64gb")
        return name, int(value) if value.isdecimal() else value

    def check(pair, where):
        config._resources(dict([pair]), where)

    resources = {}
    while True:
        text = _answer(questionary.text(
            "Extra resource per node, e.g. mem=64gb (Enter to skip)",
            validate=_checked(check, convert, optional=True),
        )).strip()
        if not text:
            return resources
        name, value = convert(text)
        resources[name] = value


def _node_groups():
    _explain("How many nodes (machines) a job uses, and what it takes on each one.")
    groups = []
    while True:
        group = {
            "count": _number("Number of nodes", 1),
            "gpus": _number("GPUs per node (0 for none)", 0),
            "cpus": _number("CPUs per node", 1),
        }
        resources = _resources()
        if resources:
            group["resources"] = resources
        groups.append(group)
        if not _yes("Add nodes with other GPU or CPU numbers?"):
            return groups


def _profiles(scheduler):
    profiles = {}
    _explain(
        "A profile is a saved job size: queue, time limit and nodes.",
        "You can save several, for example a short test and a long training.",
    )
    while True:
        def new_name(value, where):
            if not value:
                raise ClusterError("give the profile a name")
            if value in profiles:
                raise ClusterError(f"there is already a profile {value!r}")

        name = _text("Name of this profile, e.g. test or train", new_name)
        profile = {}
        if scheduler != "local":
            profile["queue"] = _text("Queue to submit to", config._word)
            profile["walltime"] = _text("Time limit of a job (HH:MM:SS)", config._walltime)
        profile["nodes"] = _node_groups()
        profiles[name] = profile
        if not _yes("Add another profile?"):
            return profiles


def ask_cluster():
    """Ask everything that a cluster file holds and return it as the file's content."""
    _explain("The program that queues the jobs. local means no queue, this machine.")
    scheduler = _answer(questionary.select("Scheduler", choices=list(SCHEDULERS)))
    data = {"scheduler": scheduler}
    if scheduler != "local":
        _explain(
            "Some clusters require a billing code on each job, to know which budget pays:",
            f"what you write after {EXAMPLES[scheduler]['account']}. It is not your user name.",
            "Your cluster's administrators give it to you. Most users can skip this.",
        )
        account = _text("Billing code (Enter to skip)", config._word, optional=True)
        if account:
            data["account"] = account
    _explain(
        "Commands that prepare each node before the training starts, for example",
        "loading CUDA (module load ...) or activating your Python environment",
        "(source .venv/bin/activate). Type one command at a time.",
    )
    setup = _lines("Setup command")
    if setup:
        data["setup"] = setup
    profiles = _profiles(scheduler)
    if len(profiles) > 1:
        data["default_profile"] = _answer(
            questionary.select("Profile to use when you name none", choices=list(profiles))
        )
    data["profiles"] = profiles
    if scheduler != "local":
        _explain(f"Advanced: more option lines for the job script, such as {EXAMPLES[scheduler]['line']}.")
        directives = _lines("Extra job script line")
        if directives:
            data["extra_directives"] = directives
    return data


def project_folder(start):
    """The nearest folder at or above `start` with a pyproject.toml, or None."""
    return next((f for f in (start, *start.parents) if (f / "pyproject.toml").is_file()), None)


def _target(name, start, user_dir):
    """The file to write. The user chooses the folder if there is a project."""
    places = {}
    project = project_folder(start)
    if project:
        places[f"in the project, goes with the code ({project / 'clusters'})"] = (
            project / "clusters"
        )
    places[f"in your home, for all projects on this computer ({user_dir})"] = user_dir
    choice = next(iter(places))
    if len(places) > 1:
        choice = _answer(questionary.select("Where to save it", choices=list(places)))
    return places[choice] / f"{name}.yaml"


def add_cluster(name=None, start=None, user_dir=None):
    """Ask the questions, write the file and return its path."""
    start = Path(start or Path.cwd())
    user_dir = Path(user_dir or Path.home() / ".config" / "distrlab" / "clusters")

    def cluster_name(value, where):
        if not config._CLUSTER_NAME.fullmatch(value):
            raise ClusterError("use letters, digits, . _ - (no folders)")

    if name is None:
        name = _text("Name for this cluster", cluster_name)
    else:
        cluster_name(name, "name")
    path = _target(name, start, user_dir)
    if path.exists() and not _yes(f"{path} exists. Replace it?"):
        raise Aborted

    data = ask_cluster()
    parse_cluster(data, name)  # never write a file that cannot be loaded
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    load_cluster(path)
    return path
