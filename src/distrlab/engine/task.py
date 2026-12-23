"""The interface between a project and the training engine."""

import torch
from hydra.utils import instantiate
from torch.utils.data import random_split


class Task:
    """What to train. A project subclasses it and defines build_model; the other methods
    have defaults that follow the config, and can be overridden.

    A batch is what the collate function returns, already on the device of the process.
    """

    loss_fn = None

    def build_model(self, cfg):
        raise NotImplementedError("a Task must define build_model(cfg)")

    def build_loss(self, cfg):
        return instantiate(cfg.loss)

    def build_datasets(self, cfg):
        """Return (train set, validation set)."""
        dataset = instantiate(cfg.dataset)
        if hasattr(dataset, "train_val_split"):
            # a dataset can define this to control its own train/val split (e.g. splitting
            # by some grouping key so a given group's samples never end up on both sides)
            return dataset.train_val_split(cfg.dataset.train_split, seed=42)
        train_len = int(len(dataset) * cfg.dataset.train_split)
        return random_split(
            dataset, [train_len, len(dataset) - train_len],
            generator=torch.Generator().manual_seed(42)
        )

    def build_collate(self, cfg):
        """Turns raw dataset items into a batch. None: the default of the DataLoader."""
        return instantiate(cfg.collate) if cfg.get("collate") is not None else None

    def training_step(self, model, batch):
        """Return the loss of one batch, as a mean over its samples."""
        x, y = batch
        return self.loss_fn(model(x), y)  # call model(...), so that DDP can work

    def validation_step(self, model, batch):
        """Return a dict of metrics. The engine reads "loss", a mean over the samples."""
        x, y = batch
        return {"loss": self.loss_fn(model(x), y)}
