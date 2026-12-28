"""Deterministic, real tensor datasets generated on CPU with PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lora_bench.exceptions import LoraBenchError


@dataclass(frozen=True)
class ClassificationSplit:
    features: torch.Tensor
    labels: torch.Tensor

    def loader(self, batch_size: int, *, shuffle: bool = False, seed: int = 0) -> DataLoader:
        dataset = TensorDataset(self.features, self.labels)
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator if shuffle else None,
        )


@dataclass(frozen=True)
class ClassificationData:
    train: ClassificationSplit
    val: ClassificationSplit
    in_features: int
    num_classes: int


def make_classification_data(
    *,
    n_train: int = 256,
    n_val: int = 128,
    in_features: int = 16,
    num_classes: int = 4,
    seed: int = 0,
    label_permutation: tuple[int, ...] | None = None,
) -> ClassificationData:
    """Label Gaussian features with a frozen teacher MLP (real forward pass)."""
    if n_train < 1 or n_val < 1:
        raise LoraBenchError("n_train and n_val must be >= 1")
    generator = torch.Generator().manual_seed(seed)
    teacher = nn.Sequential(
        nn.Linear(in_features, 32),
        nn.Tanh(),
        nn.Linear(32, num_classes),
    )
    teacher_gen = torch.Generator().manual_seed(seed + 17)
    with torch.no_grad():
        for parameter in teacher.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=teacher_gen))
        teacher.eval()

        def _split(count: int) -> ClassificationSplit:
            features = torch.randn(count, in_features, generator=generator)
            logits = teacher(features)
            labels = logits.argmax(dim=-1)
            if label_permutation is not None:
                if len(label_permutation) != num_classes:
                    raise LoraBenchError("label_permutation length must equal num_classes")
                mapping = torch.tensor(label_permutation, dtype=torch.long)
                labels = mapping[labels]
            return ClassificationSplit(features=features, labels=labels)

        return ClassificationData(
            train=_split(n_train),
            val=_split(n_val),
            in_features=in_features,
            num_classes=num_classes,
        )


def make_token_batch(
    *,
    batch_size: int = 8,
    seq_len: int = 32,
    vocab_size: int = 128,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if batch_size < 1 or seq_len < 2:
        raise LoraBenchError("batch_size must be >= 1 and seq_len must be >= 2")
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len), generator=generator)
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]
    return inputs, targets
