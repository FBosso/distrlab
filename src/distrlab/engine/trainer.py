import csv
import os
import time

import matplotlib

import matplotlib.pyplot as plt

import torch
from distrlab.backends.torch import get_device
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import fsspec

from distrlab.engine import checkpoint
from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainerConfig:
    max_epochs: int = None
    batch_size: int = None
    data_loader_workers: int = None
    checkpoint_dir: Optional[str] = None
    save_every: int = None
    keep_last: int = 3
    seed: Optional[int] = None
    strategy: str = "ddp"  # "single": one process, no process group



class Trainer():

    def __init__(
            self,
            trainer_config: TrainerConfig,
            task,
            model,
            build_optimizer,
            train_dataset,
            val_dataset=None,
            collate_fn=None,
    ):
        self.config = trainer_config
        self.task = task
        self.collate_fn = collate_fn

        # "single" makes no collective call and needs no torchrun
        self.distributed = self.config.strategy == "ddp"
        self.local_rank = int(os.environ["LOCAL_RANK"]) if self.distributed else 0
        self.global_rank = int(os.environ["RANK"]) if self.distributed else 0
        self.world_size = dist.get_world_size() if self.distributed else 1

        # device and backend agnostic accelleration (CUDA, MPS, XPU,...)
        self.device = get_device(self.local_rank)
        self.device_type = self.device.type

        # data
        self.train_dataset = train_dataset
        self.train_loader = self._prepare_dataloader(train_dataset)
        self.val_loader = self._prepare_dataloader(val_dataset, train=False) if val_dataset else None

        # init train state. The order matters: model, then strategy (DDP), optimizer,
        # scheduler and checkpoint. A sharding strategy (FSDP) needs this order.
        self.epochs_run = 0
        model = model.to(self.device)
        # self.model runs the training forward pass. self.raw_model is the module itself,
        # for the optimizer, the evaluation and the checkpoints
        self.raw_model = self.model = model
        if self.distributed:
            # device_ids must be None for CPU, [index] for an accelerator device
            device_ids = None if self.device.type == "cpu" else [self.local_rank]
            self.model = DDP(model, device_ids=device_ids)
        self.optimizer, self.scheduler = build_optimizer(self.raw_model)
        self.save_every = self.config.save_every

        # checkpoint to resume training
        if self.config.checkpoint_dir is None:
            self.config.checkpoint_dir = "checkpoints"
        self.config.checkpoint_dir = os.fspath(self.config.checkpoint_dir)
        if "://" in self.config.checkpoint_dir:
            raise ValueError(f"checkpoint_dir must be a local path: {self.config.checkpoint_dir}")
        if self.config.keep_last < 1:
            raise ValueError("keep_last must be 1 or more")
        # if present, load it
        self._load_checkpoint()

        history = self._load_metrics_history()

        # best val_loss seen so far. recovered on resume, so a resumed run doesn't
        # reset to +inf and replace a better `best` checkpoint with a worse one.
        self.best_val_loss = self._load_best_val_loss()

        # epochs past the loaded checkpoint are going to be trained again, so drop their
        # rows to avoid duplicates
        self.metrics_history = [row for row in history if row["epoch"] <= self.epochs_run]

        # let process wait till all are ready to run
        if self.distributed:
            dist.barrier()

    def _prepare_dataloader(self, dataset: Dataset, train: bool = True):
        if train:
            sampler = DistributedSampler(
                dataset, num_replicas=self.world_size, rank=self.global_rank,
                seed=self.config.seed or 0,
            )
        else:
            # each sample exactly once, in order. DistributedSampler would shuffle by
            # default and repeat samples to give all ranks the same count
            sampler = range(self.global_rank, len(dataset), self.world_size)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            pin_memory=True,  # optimize the host-to-device transfer time
            shuffle=False,  # needs to be false when using distributedsampler
            num_workers=self.config.data_loader_workers,
            sampler=sampler,
            collate_fn=self.collate_fn,
        )

    def _load_best_val_loss(self):
        best = checkpoint.read_pointer(self.config.checkpoint_dir, "best")
        return checkpoint.read_state(best)["val_loss"] if best else float("inf")

    def _load_checkpoint(self):
        latest = checkpoint.read_pointer(self.config.checkpoint_dir, "latest")
        if latest is None:
            # a run from an earlier version must not start again from zero
            for name in ("snapshot.pt", "best_snapshot.pt"):
                old = os.path.join(self._run_dir(), name)
                if os.path.exists(old):
                    raise RuntimeError(
                        f"Cannot load {old}: this version does not read snapshot files. "
                        "Finish that run with the version that started it, or use a new "
                        "run directory."
                    )
            print("No checkpoint found. Starting training from scratch")
            return

        state = checkpoint.load(
            latest, self.raw_model, self.optimizer, self.scheduler, self.device
        )
        self.epochs_run = state["epoch"]
        print(f"Resuming training from checkpoint at epoch {self.epochs_run}")

    def _run_dir(self):
        return os.path.dirname(os.path.normpath(self.config.checkpoint_dir)) or "."

    def _metrics_paths(self):
        metrics_dir = self._run_dir()
        return f"{metrics_dir}/metrics.csv", f"{metrics_dir}/metrics.png"

    def _load_metrics_history(self):
        csv_path, _ = self._metrics_paths()
        # same rule as for checkpoints: no file means no history; a file that exists
        # but cannot be read stops the run, so it is never overwritten
        def to_float(value):
            return float(value) if value not in (None, "") else None

        try:
            with fsspec.open(csv_path, "r", newline="") as f:
                rows = list(csv.DictReader(f))
            return [
                {
                    "epoch": int(row["epoch"]),
                    "train_loss": to_float(row.get("train_loss")),
                    "val_loss": to_float(row.get("val_loss")),
                    "lr": to_float(row.get("lr")),
                }
                for row in rows
            ]
        except FileNotFoundError:
            return []
        except Exception as e:
            raise RuntimeError(
                f"Cannot read metrics history {csv_path}: {e!r}. The file exists, so the "
                "run stops instead of overwriting it. Repair or remove the file."
            ) from e

    def _save_metrics(self):
        csv_path, png_path = self._metrics_paths()

        fieldnames = ["epoch", "train_loss", "val_loss", "lr"]
        with fsspec.open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.metrics_history)

        epochs = [row["epoch"] for row in self.metrics_history]
        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax1.plot(epochs, [row["train_loss"] for row in self.metrics_history], label="train_loss")
        if any(row["val_loss"] is not None for row in self.metrics_history):
            ax1.plot(epochs, [row["val_loss"] for row in self.metrics_history], label="val_loss")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("loss")
        ax1.set_title("Training metrics")
        ax1.legend(loc="upper left")

        if any(row["lr"] is not None for row in self.metrics_history):
            ax2 = ax1.twinx()
            ax2.plot(epochs, [row["lr"] for row in self.metrics_history], label="lr", linestyle="--", color="gray")
            ax2.set_ylabel("learning rate")
            ax2.legend(loc="upper right")

        fig.tight_layout()
        with fsspec.open(png_path, "wb") as f:
            fig.savefig(f, format="png")
        plt.close(fig)

    def _move_to_device(self, obj):
        # recursively move any nesting of tensors (list/tuple/dict) to self.device,
        # leaving non-tensor entries (e.g. None for an absent modality) untouched
        if torch.is_tensor(obj):
            return obj.to(self.device, non_blocking=True)
        if isinstance(obj, tuple) and hasattr(obj, "_fields"):  # namedtuple
            return type(obj)(*(self._move_to_device(item) for item in obj))
        if isinstance(obj, (list, tuple)):
            return type(obj)(self._move_to_device(item) for item in obj)
        if isinstance(obj, dict):
            return {key: self._move_to_device(value) for key, value in obj.items()}
        return obj

    def _run_batch(self, model, batch, train: bool = True):
        with torch.set_grad_enabled(train):
            if train:
                loss = self.task.training_step(model, batch)
            else:
                loss = self.task.validation_step(model, batch)["loss"]

        if train:
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        return loss.item()

    def _run_epoch(self, epoch: int, dataloader: DataLoader, train: bool = True):
        # if False is passed, is like doing model.eval()
        self.model.train(train)

        # DistributedSampler reuses the same shuffle order every epoch unless told
        # which epoch it is. only the train loader uses one (val isn't shuffled).
        if isinstance(dataloader.sampler, DistributedSampler):
            dataloader.sampler.set_epoch(epoch)

        # ranks can hold different numbers of val batches, so eval skips the DDP wrapper
        # to avoid any collective call inside forward
        model = self.model if train else self.raw_model

        total_loss, total_weight = 0.0, 0
        remaining = len(dataloader.sampler)
        for batch in dataloader:
            loss = self._run_batch(model, self._move_to_device(batch), train=train)
            # train: every batch weighs the same. eval: weigh by number of samples, so
            # a smaller last batch doesn't count as much as a full one
            weight = 1 if train else min(dataloader.batch_size, remaining)
            remaining -= weight
            total_loss += loss * weight
            total_weight += weight

        # average across GPUs so the reported/logged/plotted loss reflects the whole batch
        # across all ranks, not just this rank's local shard.
        totals = torch.tensor([total_loss, total_weight], dtype=torch.float32, device=self.device)
        if self.distributed:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        return (totals[0] / totals[1]).item()

    def _log_epoch(self, epoch, train_loss, val_loss, lr, elapsed):
        self.metrics_history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr}
        )
        val_str = f"{val_loss:>10.4f}" if val_loss is not None else f"{'--':>10}"
        lr_str = f"{lr:>10.6f}" if lr is not None else f"{'--':>10}"
        print(
            f"{epoch:>10d} | {train_loss:>10.4f} | {val_str} | {lr_str} | {elapsed:>6.1f}s"
        )

    def train(self):
        if self.global_rank == 0:
            print(f"{'epoch':>10} | {'train_loss':>10} | {'val_loss':>10} | {'lr':>10} | {'time':>7}")
            print("-" * 63)

        for epoch in range(self.epochs_run, self.config.max_epochs):
            epoch += 1  # from 0-based to 1-based
            start_time = time.time()

            train_loss = self._run_epoch(epoch, self.train_loader, train=True)
            # step the scheduler before saving, so a resumed run's scheduler state
            # is never behind the persisted finished_epoch.
            if self.scheduler is not None:
                self.scheduler.step()
            # eval run
            val_loss = self._run_epoch(epoch, self.val_loader, train=False) if self.val_loader else None

            # every rank takes part in a save. val_loss is the same on all of them
            pointers = ["latest"] if epoch % self.save_every == 0 else []
            if val_loss is not None and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                pointers.append("best")
            if pointers:
                checkpoint.save(
                    self.config.checkpoint_dir, epoch, self.raw_model, self.optimizer,
                    self.scheduler, val_loss, self.device, pointers, self.config.keep_last,
                )
                if self.global_rank == 0:
                    print(f"Checkpoint saved at epoch {epoch} ({', '.join(pointers)})")

            if self.global_rank == 0:
                lr = self.scheduler.get_last_lr()[0] if self.scheduler is not None else None
                self._log_epoch(epoch, train_loss, val_loss, lr, time.time() - start_time)
                # every epoch, independently of save_every
                self._save_metrics()

        if self.global_rank == 0:
            self._save_metrics()
            csv_path, png_path = self._metrics_paths()
            print(f"Metrics saved to {csv_path} and {png_path}")
            print("Training complete.")
