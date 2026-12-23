import hydra
from distrlab.backends.torch import ddp_cleanup, ddp_setup
from omegaconf import DictConfig
from example_project.utils import TrainerConfig, get_train_objs
from example_project.trainer import Trainer




@hydra.main(
    version_base=None, config_path="../../config", config_name="config"
)
def main(cfg: DictConfig):
    ddp_setup()
    try:
        trainer_cfg = TrainerConfig(**cfg.trainer_config)
        model, optimizer, scheduler, loss_fn, train_dataset, val_dataset, collate_fn = get_train_objs(cfg)
        trainer = Trainer(
            trainer_cfg, model, optimizer, loss_fn,
            train_dataset, val_dataset, collate_fn, scheduler=scheduler,
        )
        trainer.train()
    finally:
        ddp_cleanup()

if __name__=="__main__":
    main()