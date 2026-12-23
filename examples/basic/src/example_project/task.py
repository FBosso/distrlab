from hydra.utils import instantiate

from distrlab.engine import Task
from example_project.models.model import Model


class ExampleTask(Task):
    """The data, the loss and the training steps come from the config and from the
    defaults of Task. Override them here if your project needs something else."""

    def build_model(self, cfg):
        return Model(
            instantiate(cfg.component_1),
            instantiate(cfg.component_2),
            instantiate(cfg.component_3),
        )
