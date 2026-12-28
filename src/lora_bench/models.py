"""Small real PyTorch models used by the CPU profiler and regression checks."""

from __future__ import annotations

import torch
from torch import nn


class TinyClassifier(nn.Module):
    """Two-hidden-layer MLP classifier with real ``nn.Linear`` weights."""

    def __init__(
        self,
        in_features: int = 16,
        hidden_features: int = 32,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.num_classes = num_classes
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, hidden_features)
        self.fc3 = nn.Linear(hidden_features, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(self.fc1(inputs))
        hidden = torch.tanh(self.fc2(hidden))
        return self.fc3(hidden)


class TinyTokenModel(nn.Module):
    """Token embedding, two linear projections, and a vocabulary head."""

    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 64,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embed(token_ids)
        hidden = torch.tanh(self.fc1(hidden))
        hidden = torch.tanh(self.fc2(hidden))
        return self.lm_head(hidden)


def clone_module(model: nn.Module) -> nn.Module:
    clone = type(model)(**_constructor_kwargs(model))
    clone.load_state_dict(model.state_dict())
    return clone


def _constructor_kwargs(model: nn.Module) -> dict[str, int]:
    if isinstance(model, TinyClassifier):
        return {
            "in_features": model.in_features,
            "hidden_features": model.hidden_features,
            "num_classes": model.num_classes,
        }
    if isinstance(model, TinyTokenModel):
        return {"vocab_size": model.vocab_size, "d_model": model.d_model}
    raise TypeError(f"clone_module does not support {type(model)!r}")
