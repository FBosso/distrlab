import hydra
from omegaconf import DictConfig

from distrlab.backends.torch import ddp_cleanup, ddp_setup
from distrlab.engine import run
from example_project.task import ExampleTask


@hydra.main(
    version_base=None, config_path="../../config", config_name="config"
)
def main(cfg: DictConfig):
    ddp_setup()
    try:
        run(ExampleTask(), cfg)
    finally:
        ddp_cleanup()


if __name__ == "__main__":
    main()
