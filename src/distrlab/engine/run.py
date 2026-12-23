"""Build everything that a Task and a config describe, then train."""

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from distrlab.engine.trainer import Trainer, TrainerConfig


def build_optimizer(cfg, model):
    """Return (optimizer, scheduler or None) from cfg.optimizer and its `scheduler` block."""
    optimizer_cfg = OmegaConf.to_container(cfg.optimizer, resolve=True)
    scheduler_cfg = optimizer_cfg.pop("scheduler", None)
    optimizer = instantiate(optimizer_cfg, model.parameters())
    scheduler = instantiate(scheduler_cfg, optimizer) if scheduler_cfg is not None else None
    return optimizer, scheduler


def run(task, cfg):
    """Train. The process group must exist (distrlab.backends.torch.ddp_setup)."""
    trainer_cfg = TrainerConfig(**cfg.trainer_config)
    # before the model, so that its initial weights repeat
    if trainer_cfg.seed is not None:
        torch.manual_seed(trainer_cfg.seed)

    model = task.build_model(cfg)
    task.loss_fn = task.build_loss(cfg)
    train_set, val_set = task.build_datasets(cfg)

    Trainer(
        trainer_cfg, task, model, lambda m: build_optimizer(cfg, m),
        train_set, val_set, task.build_collate(cfg),
    ).train()
