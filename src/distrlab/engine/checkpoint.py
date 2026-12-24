"""Checkpoints with PyTorch Distributed Checkpoint (DCP). Local paths, on a file system
that all nodes share. Every rank must call save and load. Without a
process group there is one rank.

    <checkpoint_dir>/
      latest          name of the checkpoint to resume from
      best            name of the checkpoint with the best validation loss
      epoch_000003/   one checkpoint: DCP files (model, optimizer), state.pt
                      (epoch, val_loss, scheduler) and rng_<rank>.pt for each rank

A checkpoint is written to a temporary directory, renamed, and only then named by a
pointer. A job killed at any point leaves the pointers on complete checkpoints.
"""

import os
import random
import re
import shutil

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

NAME = re.compile(r"epoch_(\d+)(?:-(\d+))?")
STATE_FILE = "state.pt"


# without a process group (strategy single) there is one rank and nothing to wait for
def _rank():
    return dist.get_rank() if dist.is_initialized() else 0


def _world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def _barrier():
    if dist.is_initialized():
        dist.barrier()


def read_pointer(checkpoint_dir, pointer):
    """The path that `latest` or `best` names, or None if there is no such pointer."""
    pointer_path = os.path.join(checkpoint_dir, pointer)
    try:
        with open(pointer_path) as f:
            name = f.read().strip()
    except FileNotFoundError:
        return None
    path = os.path.join(checkpoint_dir, name)
    if not NAME.fullmatch(name) or not os.path.isdir(path):
        raise RuntimeError(
            f"Cannot load checkpoint: {pointer_path} names {name!r}, which is not a "
            "checkpoint directory. The run stops instead of starting from zero."
        )
    return path


def _cannot_load(path, error):
    return RuntimeError(
        f"Cannot load checkpoint {path}: {error}. It exists, so the run stops instead of "
        "starting from zero. Repair or remove it."
    )


def read_state(path):
    """Epoch, val_loss and scheduler state of a checkpoint."""
    try:
        return torch.load(os.path.join(path, STATE_FILE), map_location="cpu")
    except Exception as e:
        raise _cannot_load(path, e) from e


def _rng_state(device):
    name, keys, pos, has_gauss, cached = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
    }
    if device.type == "mps":
        state["device"] = torch.mps.get_rng_state()
    elif device.type != "cpu":
        state["device"] = getattr(torch, device.type).get_rng_state(device)
    return state


def _set_rng_state(state, device):
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    # a checkpoint from another kind of device has no state for this one
    if "device" in state and device.type == "mps":
        torch.mps.set_rng_state(state["device"])
    elif "device" in state and device.type != "cpu":
        getattr(torch, device.type).set_rng_state(state["device"], device)


def _fsync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_pointer(checkpoint_dir, pointer, name):
    path = os.path.join(checkpoint_dir, pointer)
    with open(f"{path}.tmp", "w") as f:
        f.write(name + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f"{path}.tmp", path)


def _free_name(checkpoint_dir, epoch):
    # never write over a checkpoint: a resumed run can train an epoch again while
    # `best` still names the first one
    name, n = f"epoch_{epoch:06d}", 0
    while os.path.exists(os.path.join(checkpoint_dir, name)):
        n += 1
        name = f"epoch_{epoch:06d}-{n}"
    return name


def _prune(checkpoint_dir, epoch, keep_last):
    """Keep the last `keep_last` checkpoints up to `epoch`, and what the pointers name."""
    found = {}
    for name in os.listdir(checkpoint_dir):
        match = NAME.fullmatch(name)
        if match:
            found[name] = (int(match[1]), int(match[2] or 0))
    recent = sorted((n for n in found if found[n][0] <= epoch), key=found.get)[-keep_last:]
    pointed = [read_pointer(checkpoint_dir, p) for p in ("latest", "best")]
    keep = set(recent) | {os.path.basename(p) for p in pointed if p}
    for name in set(found) - keep:
        shutil.rmtree(os.path.join(checkpoint_dir, name))


def save(checkpoint_dir, epoch, model, optimizer, scheduler, val_loss, device,
         pointers, keep_last):
    """Save one checkpoint and point `pointers` ("latest", "best") to it.

    model is the module without its DDP wrapper.
    """
    rank = _rank()
    tmp = os.path.join(checkpoint_dir, f".tmp-epoch_{epoch:06d}")
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        # left by a job that was killed during a save
        for name in os.listdir(checkpoint_dir):
            if name.startswith(".tmp-"):
                shutil.rmtree(os.path.join(checkpoint_dir, name))
        os.makedirs(tmp)
    _barrier()

    model_state, optimizer_state = get_state_dict(model, optimizer)
    dcp.save({"model": model_state, "optimizer": optimizer_state}, checkpoint_id=tmp)
    torch.save(_rng_state(device), os.path.join(tmp, f"rng_{rank}.pt"))
    if rank == 0:
        torch.save(
            {
                "epoch": epoch,
                "val_loss": val_loss,
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "world_size": _world_size(),
                "model_keys": sorted(model_state),
            },
            os.path.join(tmp, STATE_FILE),
        )
    _barrier()

    if rank == 0:
        for name in os.listdir(tmp):
            _fsync(os.path.join(tmp, name))
        name = _free_name(checkpoint_dir, epoch)
        os.rename(tmp, os.path.join(checkpoint_dir, name))
        _fsync(checkpoint_dir)
        for pointer in pointers:
            _write_pointer(checkpoint_dir, pointer, name)
        _prune(checkpoint_dir, epoch, keep_last)
    _barrier()


def load(path, model, optimizer, scheduler, device):
    """Load a checkpoint in place, with any number of processes. Return its state.

    The random state is restored only with the same number of processes as at the save:
    with another number, the run cannot repeat the earlier one anyway.
    """
    state = read_state(path)
    try:
        model_state, optimizer_state = get_state_dict(model, optimizer)
        if sorted(model_state) != state["model_keys"]:
            raise ValueError("its model has other parameters than the present model")
        target = {"model": model_state, "optimizer": optimizer_state}
        dcp.load(target, checkpoint_id=path)
        set_state_dict(
            model, optimizer,
            model_state_dict=target["model"], optim_state_dict=target["optimizer"],
        )
        if scheduler is not None and state["scheduler"] is not None:
            scheduler.load_state_dict(state["scheduler"])
        if state["world_size"] == _world_size():
            rng = torch.load(os.path.join(path, f"rng_{_rank()}.pt"), map_location="cpu")
            _set_rng_state(rng, device)
    # DCP raises CheckpointException, which is not an Exception
    except (Exception, CheckpointException) as e:
        raise _cannot_load(path, e) from e
    return state
