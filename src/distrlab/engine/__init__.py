"""Training engine: the loop, snapshots and metrics. Needs distrlab[torch].

A project describes its training in a Task and starts it with run(task, cfg).
"""

from distrlab.engine.run import run
from distrlab.engine.task import Task
from distrlab.engine.trainer import Snapshot, Trainer, TrainerConfig, atomic_torch_save

__all__ = ["Snapshot", "Task", "Trainer", "TrainerConfig", "atomic_torch_save", "run"]
