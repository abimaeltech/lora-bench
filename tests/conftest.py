"""Shared fixtures: force CPU and deterministic seeds."""

from __future__ import annotations

import torch


def pytest_runtest_setup() -> None:
    torch.set_default_device("cpu")
    torch.manual_seed(0)
