"""Real CPU training loop for PEFT adapters."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from lora_bench.data import ClassificationData
from lora_bench.exceptions import LoraBenchError


def train_classifier_adapter(
    model: nn.Module,
    data: ClassificationData,
    *,
    steps: int = 40,
    batch_size: int = 32,
    lr: float = 5e-2,
    seed: int = 0,
) -> nn.Module:
    if steps < 1:
        raise LoraBenchError("training steps must be >= 1")
    model.train()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=lr)
    loader = data.train.loader(batch_size, shuffle=True, seed=seed)
    iterator = iter(loader)
    for _ in range(steps):
        try:
            features, labels = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            features, labels = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
    model.eval()
    return model
