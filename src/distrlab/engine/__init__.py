"""Training engine: the loop, checkpoints and metrics. Needs distrlab[torch].

A project describes its training in a Task and starts it with run(task, cfg).
"""

from distrlab.engine.run import run
from distrlab.engine.task import Task
from distrlab.engine.trainer import Trainer, TrainerConfig

__all__ = ["Task", "Trainer", "TrainerConfig", "run"]
