"""Run under torchrun by test_checkpoints.py: save a checkpoint, or load it and compare.

The model has a frozen layer, like a pretrained backbone that is not trained.
"""

import sys

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from distrlab.engine import checkpoint

mode, checkpoint_dir, reference = sys.argv[1:]
dist.init_process_group("gloo")
torch.manual_seed(1 if mode == "save" else 2)  # other weights before the load
model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
model[0].requires_grad_(False)
ddp = DDP(model)
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
device = torch.device("cpu")


def snapshot():
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict()["state"],
        "lr": optimizer.param_groups[0]["lr"],
    }


if mode == "save":
    ddp(torch.ones(3, 4)).sum().backward()
    optimizer.step()
    scheduler.step()
    checkpoint.save(checkpoint_dir, 1, model, optimizer, scheduler, 0.5, device,
                    ["latest", "best"], keep_last=3)
    if dist.get_rank() == 0:
        torch.save(snapshot(), reference)
else:
    expected = torch.load(reference)
    assert not torch.equal(model[1].weight, expected["model"]["1.weight"])
    path = checkpoint.read_pointer(checkpoint_dir, "latest")
    state = checkpoint.load(path, model, optimizer, scheduler, device)
    assert state["epoch"] == 1 and state["val_loss"] == 0.5
    got = snapshot()
    assert got["lr"] == expected["lr"] == 0.05
    for name, value in expected["model"].items():
        assert torch.equal(got["model"][name], value), name
    for index, values in expected["optimizer"].items():
        for name, value in values.items():
            assert torch.equal(got["optimizer"][index][name], value), (index, name)

dist.destroy_process_group()
