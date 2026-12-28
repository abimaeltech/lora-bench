"""End-to-end CPU workflows used by the CLI and Python API."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from lora_bench.data import ClassificationData, make_classification_data
from lora_bench.exceptions import LoraBenchError
from lora_bench.inject import (
    apply_deltas_to_base,
    extract_adapter_deltas,
    extract_base_weights,
    inject_peft,
    merge_peft_model,
)
from lora_bench.layers import PeftMethod
from lora_bench.merge import merge_adapter_deltas
from lora_bench.models import TinyClassifier, clone_module
from lora_bench.regression import RegressionReport, RegressionTolerances, check_regression
from lora_bench.train import train_classifier_adapter


@dataclass
class TrainedAdapter:
    name: str
    model: nn.Module
    deltas: dict[str, torch.Tensor]


@dataclass
class MergeWorkflowResult:
    strategy: str
    method: str
    rank: int
    base_model: nn.Module
    adapters: dict[str, nn.Module]
    merged_model: nn.Module
    merged_deltas: dict[str, torch.Tensor]
    data: ClassificationData
    regression: RegressionReport | None = None


def _fresh_classifier(data: ClassificationData, seed: int) -> TinyClassifier:
    torch.manual_seed(seed)
    return TinyClassifier(
        in_features=data.in_features,
        hidden_features=32,
        num_classes=data.num_classes,
    )


def train_named_adapter(
    base_model: nn.Module,
    data: ClassificationData,
    *,
    name: str,
    method: PeftMethod,
    rank: int,
    alpha: float | None,
    steps: int,
    seed: int,
) -> TrainedAdapter:
    model = clone_module(base_model)
    inject_peft(model, method=method, rank=rank, alpha=alpha)
    train_classifier_adapter(model, data, steps=steps, seed=seed)
    return TrainedAdapter(name=name, model=model, deltas=extract_adapter_deltas(model))


def run_merge_workflow(
    *,
    method: PeftMethod = "lora",
    rank: int = 4,
    alpha: float | None = None,
    strategy: str = "linear",
    density: float = 0.5,
    weights: tuple[float, ...] | None = None,
    train_steps: int = 40,
    seed: int = 0,
    evaluate: bool = True,
    tolerances: RegressionTolerances | None = None,
) -> MergeWorkflowResult:
    if strategy not in {"linear", "ties"}:
        raise LoraBenchError(f"unknown merge strategy: {strategy}")

    data = make_classification_data(seed=seed)
    base = _fresh_classifier(data, seed=seed)
    adapter_a = train_named_adapter(
        base,
        data,
        name="adapter_a",
        method=method,
        rank=rank,
        alpha=alpha,
        steps=train_steps,
        seed=seed + 1,
    )
    adapter_b = train_named_adapter(
        base,
        data,
        name="adapter_b",
        method=method,
        rank=rank,
        alpha=alpha,
        steps=train_steps,
        seed=seed + 2,
    )

    merged_deltas = merge_adapter_deltas(
        [adapter_a.deltas, adapter_b.deltas],
        strategy=strategy,
        weights=weights,
        density=density,
    )
    dense_base = clone_module(base)
    merged_model = apply_deltas_to_base(
        dense_base,
        merged_deltas,
        base_weights=extract_base_weights(adapter_a.model),
    )

    adapter_dense = {
        "adapter_a": merge_peft_model(clone_module_from_adapter(adapter_a.model, base)),
        "adapter_b": merge_peft_model(clone_module_from_adapter(adapter_b.model, base)),
    }

    result = MergeWorkflowResult(
        strategy=strategy,
        method=method,
        rank=rank,
        base_model=clone_module(base),
        adapters=adapter_dense,
        merged_model=merged_model,
        merged_deltas=merged_deltas,
        data=data,
    )
    if evaluate:
        result.regression = check_regression(
            base_model=result.base_model,
            adapter_models=result.adapters,
            merged_model=result.merged_model,
            split=data.val,
            tolerances=tolerances,
        )
    return result


def clone_module_from_adapter(adapted: nn.Module, base: nn.Module) -> nn.Module:
    """Rebuild an adapted classifier with the same adapter parameter values."""
    clone = clone_module(base)
    # Re-inject using the adapted module metadata from the first adapter layer.
    from lora_bench.inject import iter_adapter_modules

    adapters = list(iter_adapter_modules(adapted))
    if not adapters:
        raise LoraBenchError("expected an adapted model")
    _, first = adapters[0]
    inject_peft(clone, method=first.method, rank=first.rank, alpha=first.alpha)
    clone.load_state_dict(adapted.state_dict())
    return clone
