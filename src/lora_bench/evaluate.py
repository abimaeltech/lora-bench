"""Real evaluation of classifiers on deterministic validation batches."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from lora_bench.data import ClassificationSplit
from lora_bench.exceptions import LoraBenchError


@dataclass(frozen=True)
class EvalMetrics:
    loss: float
    accuracy: float
    n_examples: int
    logits: torch.Tensor

    def to_public_dict(self) -> dict[str, float | int]:
        payload = asdict(self)
        payload.pop("logits")
        return payload


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    split: ClassificationSplit,
    *,
    batch_size: int = 64,
) -> EvalMetrics:
    if split.features.shape[0] != split.labels.shape[0]:
        raise LoraBenchError("features and labels must have the same length")
    model.eval()
    logits_chunks: list[torch.Tensor] = []
    total_loss = 0.0
    total_correct = 0
    n_examples = int(split.labels.shape[0])
    if n_examples < 1:
        raise LoraBenchError("cannot evaluate an empty split")

    for start in range(0, n_examples, batch_size):
        features = split.features[start : start + batch_size]
        labels = split.labels[start : start + batch_size]
        logits = model(features)
        total_loss += float(F.cross_entropy(logits, labels, reduction="sum").item())
        total_correct += int((logits.argmax(dim=-1) == labels).sum().item())
        logits_chunks.append(logits.detach().cpu())

    logits = torch.cat(logits_chunks, dim=0)
    return EvalMetrics(
        loss=total_loss / n_examples,
        accuracy=total_correct / n_examples,
        n_examples=n_examples,
        logits=logits,
    )


def mean_output_drift(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    if reference.shape != candidate.shape:
        raise LoraBenchError(
            f"logit shapes differ: {tuple(reference.shape)} vs {tuple(candidate.shape)}"
        )
    return float((candidate - reference).abs().mean().item())
