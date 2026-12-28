"""Wrap, inspect, and merge PEFT adapters inside real ``nn.Module`` graphs."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from torch import nn

from lora_bench.exceptions import LoraBenchError
from lora_bench.layers import AdapterLinear, PeftMethod, build_adapter


def freeze_base_parameters(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False


def _resolve_parent(root: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    if not dotted_name:
        raise LoraBenchError("cannot replace the root module")
    parts = dotted_name.split(".")
    parent: nn.Module = root
    for part in parts[:-1]:
        if part.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
            parent = parent[int(part)]
        else:
            child = getattr(parent, part, None)
            if child is None:
                raise LoraBenchError(f"module path {dotted_name!r} is missing {part!r}")
            parent = child
    return parent, parts[-1]


def _set_child(parent: nn.Module, attr: str, module: nn.Module) -> None:
    if attr.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(attr)] = module
    else:
        setattr(parent, attr, module)


def _matches_target(name: str, target_modules: Sequence[str] | None) -> bool:
    if not target_modules:
        return True
    leaf = name.rsplit(".", 1)[-1]
    return any(token in (name, leaf) or token in name for token in target_modules)


def iter_adapter_modules(model: nn.Module) -> Iterable[tuple[str, AdapterLinear]]:
    for name, module in model.named_modules():
        if isinstance(module, AdapterLinear):
            yield name, module


def inject_peft(
    model: nn.Module,
    method: PeftMethod,
    rank: int,
    alpha: float | None = None,
    target_modules: Sequence[str] | None = None,
) -> nn.Module:
    """Replace matching ``nn.Linear`` layers with LoRA / rsLoRA / DoRA adapters.

    Base parameters are frozen. Adapter parameters remain trainable.
    """
    freeze_base_parameters(model)
    replacements: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and _matches_target(name, target_modules):
            replacements.append((name, module))
    if not replacements:
        raise LoraBenchError("no nn.Linear layers matched the injection targets")

    for name, linear in replacements:
        parent, attr = _resolve_parent(model, name)
        current = parent[int(attr)] if attr.isdigit() else getattr(parent, attr)
        if isinstance(current, AdapterLinear):
            continue
        _set_child(parent, attr, build_adapter(method, linear, rank, alpha))
    return model


def merge_peft_model(model: nn.Module) -> nn.Module:
    """Fold every adapter into a plain ``nn.Linear`` with the effective weight."""
    replacements = [(name, module.merge()) for name, module in iter_adapter_modules(model)]
    if not replacements:
        raise LoraBenchError("model does not contain PEFT adapters to merge")
    for name, merged in replacements:
        parent, attr = _resolve_parent(model, name)
        _set_child(parent, attr, merged)
    return model


def extract_adapter_deltas(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return ``effective_weight - base_weight`` for every adapted layer."""
    deltas: dict[str, torch.Tensor] = {}
    for name, module in iter_adapter_modules(model):
        deltas[name] = module.delta_weight().detach().clone()
    if not deltas:
        raise LoraBenchError("model does not contain PEFT adapters")
    return deltas


def extract_base_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    adapters = dict(iter_adapter_modules(model))
    if adapters:
        for name, module in adapters.items():
            weights[name] = module.base_layer.weight.detach().clone()
            if module.base_layer.bias is not None:
                weights[f"{name}.bias"] = module.base_layer.bias.detach().clone()
        return weights

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weights[name] = module.weight.detach().clone()
            if module.bias is not None:
                weights[f"{name}.bias"] = module.bias.detach().clone()
    if not weights:
        raise LoraBenchError("model does not contain linear weights")
    return weights


def apply_deltas_to_base(
    model: nn.Module,
    deltas: dict[str, torch.Tensor],
    base_weights: dict[str, torch.Tensor] | None = None,
) -> nn.Module:
    """Write ``W_base + delta`` into matching ``nn.Linear`` layers."""
    linear_layers = {
        name: module for name, module in model.named_modules() if isinstance(module, nn.Linear)
    }
    adapter_layers = dict(iter_adapter_modules(model))
    if adapter_layers:
        raise LoraBenchError("apply_deltas_to_base expects a dense (unadapted) model")

    for name, delta in deltas.items():
        if name not in linear_layers:
            raise LoraBenchError(f"delta target {name!r} is not an nn.Linear in the model")
        layer = linear_layers[name]
        base = layer.weight.detach() if base_weights is None else base_weights[name]
        if delta.shape != base.shape:
            raise LoraBenchError(
                f"delta shape {tuple(delta.shape)} != base shape {tuple(base.shape)} for {name}"
            )
        with torch.no_grad():
            layer.weight.copy_(base + delta.to(dtype=base.dtype, device=base.device))
            bias_key = f"{name}.bias"
            if base_weights is not None and bias_key in base_weights and layer.bias is not None:
                layer.bias.copy_(base_weights[bias_key])
    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = 0
    trainable = 0
    for parameter in model.parameters():
        n = parameter.numel()
        total += n
        if parameter.requires_grad:
            trainable += n
    return trainable, total


def parameter_footprint_bytes(model: nn.Module, *, trainable_only: bool = False) -> int:
    total = 0
    for parameter in model.parameters():
        if trainable_only and not parameter.requires_grad:
            continue
        total += parameter.numel() * parameter.element_size()
    return total
