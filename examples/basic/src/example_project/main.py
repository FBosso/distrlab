import hydra
from omegaconf import DictConfig

from distrlab.engine import run
from example_project.task import ExampleTask


@hydra.main(
    version_base=None, config_path="../../config", config_name="config"
)
def main(cfg: DictConfig):
    run(ExampleTask(), cfg)


if __name__ == "__main__":
    main()
