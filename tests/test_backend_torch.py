"""distrlab.backends.torch: device selection, process group setup and teardown, on CPU.

Run: uv run --project examples/basic pytest -q tests/test_backend_torch.py
"""

import socket

import pytest
import torch

from distrlab.backends.torch import ddp_cleanup, ddp_setup, get_device


@pytest.fixture
def no_accelerator(monkeypatch):
    # the same result on a machine with a GPU and in CI
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda **kwargs: None)


@pytest.mark.parametrize("rank", [0, 3])
def test_device_is_cpu_without_accelerator(no_accelerator, rank):
    assert get_device(rank) == torch.device("cpu")


def test_device_uses_the_local_rank(monkeypatch):
    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", lambda **kwargs: torch.device("cuda")
    )
    assert get_device(3) == torch.device("cuda:3")


def test_setup_and_cleanup_on_cpu(no_accelerator, monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {"LOCAL_RANK": "0", "RANK": "0", "WORLD_SIZE": "1",
           "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    ddp_setup()
    try:
        assert torch.distributed.get_backend() == "gloo"
    finally:
        ddp_cleanup()
    assert not torch.distributed.is_initialized()
