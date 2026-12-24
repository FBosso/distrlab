"""Build everything that a Task and a config describe, then train."""

import torch
import torch.distributed as dist
from hydra.utils import instantiate
from omegaconf import OmegaConf

from distrlab.backends.torch import ddp_cleanup, ddp_setup
from distrlab.engine.trainer import Trainer, TrainerConfig


STRATEGIES = ("single", "ddp")


def build_optimizer(cfg, model):
    """Return (optimizer, scheduler or None) from cfg.optimizer and its `scheduler` block."""
    optimizer_cfg = OmegaConf.to_container(cfg.optimizer, resolve=True)
    scheduler_cfg = optimizer_cfg.pop("scheduler", None)
    optimizer = instantiate(optimizer_cfg, model.parameters())
    scheduler = instantiate(scheduler_cfg, optimizer) if scheduler_cfg is not None else None
    return optimizer, scheduler


def run(task, cfg):
    """Train with trainer_config.strategy: "ddp" (under torchrun) or "single"."""
    trainer_cfg = TrainerConfig(**cfg.trainer_config)
    if trainer_cfg.strategy not in STRATEGIES:
        raise ValueError(
            f"unknown strategy {trainer_cfg.strategy!r}: use one of {', '.join(STRATEGIES)}"
        )
    # a process group that exists already belongs to the caller, who also closes it
    own_group = trainer_cfg.strategy == "ddp" and not dist.is_initialized()
    if own_group:
        ddp_setup()
    try:
        _train(task, cfg, trainer_cfg)
    finally:
        if own_group:
            ddp_cleanup()


def _train(task, cfg, trainer_cfg):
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
