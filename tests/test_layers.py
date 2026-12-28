"""Behavioral tests for LoRA, rsLoRA, and DoRA math."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from lora_bench.exceptions import LoraBenchError
from lora_bench.layers import DoRALinear, LoRALinear, RSLoRALinear, lora_scaling, rslora_scaling


def _linear(in_features: int = 6, out_features: int = 4) -> nn.Linear:
    torch.manual_seed(0)
    layer = nn.Linear(in_features, out_features)
    return layer


def test_lora_step0_matches_base_linear() -> None:
    base = _linear()
    inputs = torch.randn(5, base.in_features)
    expected = base(inputs).detach()
    adapted = LoRALinear(base, rank=3, alpha=6)
    actual = adapted(inputs)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert adapted.base_layer.weight.requires_grad is False
    assert adapted.lora_A.requires_grad is True
    assert adapted.lora_B.requires_grad is True
    torch.testing.assert_close(adapted.lora_B, torch.zeros_like(adapted.lora_B))


def test_rslora_step0_matches_base_linear() -> None:
    base = _linear()
    inputs = torch.randn(3, base.in_features)
    expected = nn.functional.linear(inputs, base.weight, base.bias).detach()
    adapted = RSLoRALinear(base, rank=4, alpha=8)
    torch.testing.assert_close(adapted(inputs), expected, atol=1e-6, rtol=1e-5)


def test_dora_step0_matches_base_linear() -> None:
    base = _linear()
    inputs = torch.randn(4, base.in_features)
    expected = base(inputs).detach()
    adapted = DoRALinear(base, rank=2, alpha=4)
    torch.testing.assert_close(adapted(inputs), expected, atol=1e-5, rtol=1e-5)
    expected_magnitude = base.weight.norm(p=2, dim=0, keepdim=True)
    torch.testing.assert_close(adapted.magnitude, expected_magnitude)
    assert adapted.magnitude.requires_grad is True


def test_lora_forward_matches_explicit_delta() -> None:
    base = _linear()
    adapted = LoRALinear(base, rank=2, alpha=4)
    with torch.no_grad():
        adapted.lora_A.copy_(torch.arange(12, dtype=torch.float32).view(2, 6) / 10)
        adapted.lora_B.copy_(torch.arange(8, dtype=torch.float32).view(4, 2) / 7)
    inputs = torch.randn(7, 6)
    scale = 4 / 2
    delta = scale * (adapted.lora_B @ adapted.lora_A)
    expected = nn.functional.linear(inputs, base.weight + delta, base.bias)
    torch.testing.assert_close(adapted(inputs), expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(adapted.delta_weight(), delta)


def test_rslora_uses_sqrt_rank_scaling() -> None:
    assert lora_scaling(8, 4) == 2.0
    assert rslora_scaling(8, 4) == 4.0
    base = _linear()
    lora = LoRALinear(base, rank=4, alpha=8)
    rslora = RSLoRALinear(_linear(), rank=4, alpha=8)
    with torch.no_grad():
        values_a = torch.linspace(-0.3, 0.4, steps=rslora.lora_A.numel()).view_as(rslora.lora_A)
        values_b = torch.linspace(0.2, -0.5, steps=rslora.lora_B.numel()).view_as(rslora.lora_B)
        lora.lora_A.copy_(values_a)
        lora.lora_B.copy_(values_b)
        rslora.lora_A.copy_(values_a)
        rslora.lora_B.copy_(values_b)
        # Use the same frozen base weights for a fair scaling comparison.
        rslora.base_layer.weight.copy_(lora.base_layer.weight)
        rslora.base_layer.bias.copy_(lora.base_layer.bias)
    lora_delta = lora.delta_weight()
    rslora_delta = rslora.delta_weight()
    torch.testing.assert_close(rslora_delta, lora_delta * math.sqrt(4), atol=1e-6, rtol=1e-5)
    inputs = torch.randn(2, 6)
    assert not torch.allclose(lora(inputs), rslora(inputs))


def test_dora_column_normalized_directional_update() -> None:
    base = _linear()
    adapted = DoRALinear(base, rank=2, alpha=2)
    with torch.no_grad():
        adapted.lora_A.fill_(0.15)
        adapted.lora_B.fill_(-0.2)
        adapted.magnitude.copy_(torch.linspace(0.5, 1.5, steps=base.in_features).view(1, -1))
    direction = base.weight + (2 / 2) * (adapted.lora_B @ adapted.lora_A)
    norms = direction.norm(p=2, dim=0, keepdim=True)
    expected_weight = adapted.magnitude * (direction / norms)
    torch.testing.assert_close(adapted.effective_weight(), expected_weight, atol=1e-5, rtol=1e-5)
    inputs = torch.randn(3, base.in_features)
    expected = nn.functional.linear(inputs, expected_weight, base.bias)
    torch.testing.assert_close(adapted(inputs), expected, atol=1e-5, rtol=1e-5)
    # Column norms of the directional matrix are restored by the magnitude vector.
    reconstructed = adapted.effective_weight().norm(p=2, dim=0)
    torch.testing.assert_close(reconstructed, adapted.magnitude.reshape(-1), atol=1e-5, rtol=1e-5)


def test_merge_returns_linear_with_effective_weight() -> None:
    base = _linear()
    adapted = LoRALinear(base, rank=2, alpha=2)
    with torch.no_grad():
        adapted.lora_B.normal_()
    merged = adapted.merge()
    inputs = torch.randn(4, base.in_features)
    torch.testing.assert_close(merged(inputs), adapted(inputs), atol=1e-5, rtol=1e-5)
    assert isinstance(merged, nn.Linear)


def test_invalid_rank_and_alpha_raise() -> None:
    base = _linear()
    with pytest.raises(LoraBenchError):
        LoRALinear(base, rank=0, alpha=1)
    with pytest.raises(LoraBenchError):
        DoRALinear(_linear(), rank=2, alpha=0)
