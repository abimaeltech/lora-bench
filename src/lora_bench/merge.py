"""Linear and TIES merging of adapter task vectors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from lora_bench.exceptions import LoraBenchError

DeltaMap = dict[str, torch.Tensor]


def _validate_deltas(deltas: Sequence[Mapping[str, torch.Tensor]]) -> list[str]:
    if len(deltas) < 1:
        raise LoraBenchError("at least one adapter delta is required")
    keys = list(deltas[0].keys())
    if not keys:
        raise LoraBenchError("adapter deltas must contain at least one tensor")
    keyset = set(keys)
    for index, delta in enumerate(deltas):
        if set(delta.keys()) != keyset:
            raise LoraBenchError(f"adapter {index} delta keys do not match the first adapter")
        for key in keys:
            if delta[key].shape != deltas[0][key].shape:
                raise LoraBenchError(
                    f"adapter {index} tensor {key!r} shape {tuple(delta[key].shape)} "
                    f"!= {tuple(deltas[0][key].shape)}"
                )
    return keys


def _normalize_weights(count: int, weights: Sequence[float] | None) -> torch.Tensor:
    if weights is None:
        values = torch.ones(count, dtype=torch.float64)
    else:
        if len(weights) != count:
            raise LoraBenchError("weights length must equal the number of adapters")
        values = torch.tensor(list(weights), dtype=torch.float64)
        if torch.any(values < 0):
            raise LoraBenchError("merge weights must be non-negative")
        if float(values.sum()) <= 0:
            raise LoraBenchError("merge weights must sum to a positive value")
    return values / values.sum()


def linear_merge(
    deltas: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> DeltaMap:
    """Weighted combination of adapter deltas: ``sum_i w_i * delta_i``."""
    keys = _validate_deltas(deltas)
    weight_tensor = _normalize_weights(len(deltas), weights)
    merged: DeltaMap = {}
    for key in keys:
        stacked = torch.stack([delta[key].to(dtype=torch.float32) for delta in deltas], dim=0)
        scale = weight_tensor.to(dtype=stacked.dtype).view(-1, *([1] * (stacked.ndim - 1)))
        merged[key] = (stacked * scale).sum(dim=0)
    return merged


def _trim_topk(vector: torch.Tensor, density: float) -> torch.Tensor:
    if density <= 0 or density > 1:
        raise LoraBenchError(f"density must be in (0, 1], got {density}")
    flat = vector.reshape(-1)
    numel = flat.numel()
    keep = max(1, round(density * numel))
    if keep >= numel:
        return vector.clone()
    magnitudes = flat.abs()
    threshold = torch.topk(magnitudes, keep, largest=True).values.min()
    trimmed = torch.where(magnitudes >= threshold, flat, torch.zeros_like(flat))
    # If ties at the threshold keep more than `keep` entries, drop extras by index order.
    kept_idx = torch.nonzero(trimmed != 0, as_tuple=False).reshape(-1)
    if kept_idx.numel() > keep:
        kept_mags = trimmed[kept_idx].abs()
        order = torch.argsort(kept_mags, descending=True)
        selected = kept_idx[order[:keep]]
        rebuilt = torch.zeros_like(trimmed)
        rebuilt[selected] = trimmed[selected]
        trimmed = rebuilt
    return trimmed.view_as(vector)


def ties_merge(
    deltas: Sequence[Mapping[str, torch.Tensor]],
    *,
    density: float = 0.5,
    weights: Sequence[float] | None = None,
) -> DeltaMap:
    """TIES-Merging: trim by magnitude density, elect sign, disjoint merge.

    1. Trim: keep the top ``density`` fraction of entries in each adapter delta.
    2. Elect: per-parameter sign is ``sign(sum_i w_i * trimmed_i)``.
    3. Disjoint merge: average only the values whose sign matches the elected sign.
    """
    keys = _validate_deltas(deltas)
    weight_tensor = _normalize_weights(len(deltas), weights)
    merged: DeltaMap = {}
    for key in keys:
        trimmed = [_trim_topk(delta[key].to(dtype=torch.float32), density) for delta in deltas]
        stacked = torch.stack(trimmed, dim=0)
        scale = weight_tensor.to(dtype=stacked.dtype).view(-1, *([1] * (stacked.ndim - 1)))
        elected = torch.sign((stacked * scale).sum(dim=0))
        aligned = torch.sign(stacked) == elected.unsqueeze(0)
        nonzero = stacked != 0
        mask = aligned & nonzero & (elected.unsqueeze(0) != 0)
        weighted = stacked * scale * mask.to(dtype=stacked.dtype)
        weight_mass = (scale * mask.to(dtype=stacked.dtype)).sum(dim=0)
        merged_tensor = torch.zeros_like(stacked[0])
        valid = weight_mass > 0
        merged_tensor[valid] = weighted.sum(dim=0)[valid] / weight_mass[valid]
        merged[key] = merged_tensor
    return merged


def merge_adapter_deltas(
    deltas: Sequence[Mapping[str, torch.Tensor]],
    *,
    strategy: str = "linear",
    weights: Sequence[float] | None = None,
    density: float = 0.5,
) -> DeltaMap:
    if strategy == "linear":
        return linear_merge(deltas, weights=weights)
    if strategy == "ties":
        return ties_merge(deltas, density=density, weights=weights)
    raise LoraBenchError(f"unknown merge strategy: {strategy}")
