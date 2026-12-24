"""Device selection and process group setup and teardown. Needs distrlab[torch]."""

import os

import torch
from torch.distributed import destroy_process_group, init_process_group


def get_device(rank):
    """The device of the process with this local rank, on any accelerator or on CPU."""
    acc = torch.accelerator.current_accelerator(check_available=True)
    return torch.device(f"{acc.type}:{rank}") if acc is not None else torch.device("cpu")


def ddp_setup():
    """Join the process group. Reads the environment variables that torchrun sets."""
    rank = int(os.environ["LOCAL_RANK"])

    #code for device and backend agnostic execution
    device = get_device(rank)
    backend = torch.distributed.get_default_backend_for_device(device)
    # init_process_group's device_id must be an accelerator device with an index. CPU
    # takes none
    if device.type == "cpu":
        init_process_group(backend=backend)
    else:
        torch.accelerator.set_device_index(rank)
        init_process_group(backend=backend, device_id=device)


def ddp_cleanup():
    """Leave the process group."""
    destroy_process_group()
