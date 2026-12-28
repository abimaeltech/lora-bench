"""PyTorch PEFT linear adapters: LoRA, rsLoRA, and DoRA."""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from lora_bench.exceptions import LoraBenchError

ScalingMode = Literal["lora", "rslora"]
PeftMethod = Literal["lora", "rslora", "dora"]

_EPS = 1e-12


def _validate_rank(rank: int, in_features: int, out_features: int) -> None:
    if rank < 1:
        raise LoraBenchError(f"rank must be >= 1, got {rank}")
    if rank > min(in_features, out_features) * 4:
        # Allow ranks larger than min(in, out) but reject pathological values.
        raise LoraBenchError(
            f"rank {rank} is unreasonably large for Linear({in_features}, {out_features})"
        )


def _freeze_linear(linear: nn.Linear) -> None:
    linear.weight.requires_grad = False
    if linear.bias is not None:
        linear.bias.requires_grad = False


def lora_scaling(alpha: float, rank: int) -> float:
    if rank < 1:
        raise LoraBenchError(f"rank must be >= 1, got {rank}")
    return float(alpha) / float(rank)


def rslora_scaling(alpha: float, rank: int) -> float:
    if rank < 1:
        raise LoraBenchError(f"rank must be >= 1, got {rank}")
    return float(alpha) / math.sqrt(float(rank))


class AdapterLinear(nn.Module):
    """Common interface for low-rank adapters wrapping ``nn.Linear``."""

    method: PeftMethod

    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise LoraBenchError("AdapterLinear can only wrap nn.Linear modules")
        _validate_rank(rank, base_layer.in_features, base_layer.out_features)
        if alpha <= 0:
            raise LoraBenchError(f"alpha must be > 0, got {alpha}")

        self.base_layer = base_layer
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.merged = False
        _freeze_linear(self.base_layer)

    @property
    def weight(self) -> torch.Tensor:
        return self.effective_weight()

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def delta_weight(self) -> torch.Tensor:
        raise NotImplementedError

    def effective_weight(self) -> torch.Tensor:
        raise NotImplementedError

    def merge(self) -> nn.Linear:
        """Return a plain ``nn.Linear`` whose weights equal the adapted mapping."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base_layer.bias is not None,
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self.effective_weight())
            if self.base_layer.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base_layer.bias)
        merged.weight.requires_grad = False
        if merged.bias is not None:
            merged.bias.requires_grad = False
        return merged

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, method={self.method}"
        )


class LoRALinear(AdapterLinear):
    """LoRA: ``W + (alpha / r) B A`` wrapping a frozen ``nn.Linear``."""

    method: PeftMethod = "lora"

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float | None = None,
        *,
        scaling_mode: ScalingMode = "lora",
    ) -> None:
        alpha_value = float(rank if alpha is None else alpha)
        super().__init__(base_layer, rank, alpha_value)
        self.scaling_mode = scaling_mode
        self.scaling = (
            lora_scaling(self.alpha, self.rank)
            if scaling_mode == "lora"
            else rslora_scaling(self.alpha, self.rank)
        )
        factory_kwargs = {
            "device": base_layer.weight.device,
            "dtype": base_layer.weight.dtype,
        }
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features, **factory_kwargs))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, self.rank, **factory_kwargs))
        self.reset_adapter_parameters()

    def reset_adapter_parameters(self) -> None:
        # Match the original LoRA initialization: A ~ Kaiming, B = 0 so ΔW = 0 at step 0.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def delta_weight(self) -> torch.Tensor:
        return self.scaling * (self.lora_B @ self.lora_A)

    def effective_weight(self) -> torch.Tensor:
        return self.base_layer.weight + self.delta_weight()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(inputs, self.base_layer.weight, self.base_layer.bias)
        lora_out = F.linear(F.linear(inputs, self.lora_A), self.lora_B)
        return base_out + lora_out * self.scaling


class RSLoRALinear(LoRALinear):
    """rsLoRA: ``W + (alpha / sqrt(r)) B A`` wrapping a frozen ``nn.Linear``."""

    method: PeftMethod = "rslora"

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float | None = None,
    ) -> None:
        super().__init__(base_layer, rank, alpha, scaling_mode="rslora")


class DoRALinear(AdapterLinear):
    """DoRA with a trainable magnitude vector and column-normalized direction.

    The adapted weight is::

        V = W_0 + (alpha / r) B A
        W' = m * V / ||V||_c

    where ``||·||_c`` is the L2 norm of each column of ``V`` (input-feature axis)
    and ``m`` is initialized to the column norms of ``W_0``. The column norm is
    detached from the backward graph, matching the DoRA paper.
    """

    method: PeftMethod = "dora"

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float | None = None,
        *,
        eps: float = _EPS,
    ) -> None:
        alpha_value = float(rank if alpha is None else alpha)
        super().__init__(base_layer, rank, alpha_value)
        self.scaling = lora_scaling(self.alpha, self.rank)
        self.eps = float(eps)
        factory_kwargs = {
            "device": base_layer.weight.device,
            "dtype": base_layer.weight.dtype,
        }
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features, **factory_kwargs))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, self.rank, **factory_kwargs))
        # Column-wise magnitude: one scalar per input feature.
        self.magnitude = nn.Parameter(torch.empty(1, self.in_features, **factory_kwargs))
        self.reset_adapter_parameters()

    def reset_adapter_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        with torch.no_grad():
            column_norms = self.base_layer.weight.norm(p=2, dim=0, keepdim=True)
            self.magnitude.copy_(column_norms)

    def directional_weight(self) -> torch.Tensor:
        return self.base_layer.weight + self.scaling * (self.lora_B @ self.lora_A)

    def column_normalize(self, weight: torch.Tensor) -> torch.Tensor:
        norms = weight.norm(p=2, dim=0, keepdim=True).clamp_min(self.eps)
        return weight / norms.detach()

    def delta_weight(self) -> torch.Tensor:
        return self.effective_weight() - self.base_layer.weight

    def effective_weight(self) -> torch.Tensor:
        direction = self.column_normalize(self.directional_weight())
        return self.magnitude * direction

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.linear(inputs, self.effective_weight(), self.base_layer.bias)


def build_adapter(
    method: PeftMethod,
    base_layer: nn.Linear,
    rank: int,
    alpha: float | None = None,
) -> AdapterLinear:
    if method == "lora":
        return LoRALinear(base_layer, rank, alpha)
    if method == "rslora":
        return RSLoRALinear(base_layer, rank, alpha)
    if method == "dora":
        return DoRALinear(base_layer, rank, alpha)
    raise LoraBenchError(f"unknown PEFT method: {method}")
