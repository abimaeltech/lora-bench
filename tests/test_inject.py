"""Injection, freezing, delta extraction, and weight merging."""

from __future__ import annotations

import torch

from lora_bench.inject import (
    count_parameters,
    extract_adapter_deltas,
    inject_peft,
    merge_peft_model,
    parameter_footprint_bytes,
)
from lora_bench.layers import DoRALinear, LoRALinear, RSLoRALinear
from lora_bench.models import TinyClassifier


def test_inject_wraps_linear_layers_and_freezes_base() -> None:
    model = TinyClassifier()
    inject_peft(model, method="lora", rank=4, alpha=8)
    assert isinstance(model.fc1, LoRALinear)
    assert isinstance(model.fc2, LoRALinear)
    assert isinstance(model.fc3, LoRALinear)
    trainable, total = count_parameters(model)
    assert 0 < trainable < total
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            assert parameter.requires_grad
        else:
            assert parameter.requires_grad is False


def test_inject_rslora_and_dora_types() -> None:
    rslora_model = TinyClassifier()
    inject_peft(rslora_model, method="rslora", rank=2)
    assert isinstance(rslora_model.fc1, RSLoRALinear)
    dora_model = TinyClassifier()
    inject_peft(dora_model, method="dora", rank=2)
    assert isinstance(dora_model.fc1, DoRALinear)
    dora_trainable, _ = count_parameters(dora_model)
    lora_model = TinyClassifier()
    inject_peft(lora_model, method="lora", rank=2)
    lora_trainable, _ = count_parameters(lora_model)
    # DoRA stores an extra column-magnitude vector per wrapped Linear.
    assert dora_trainable == lora_trainable + 16 + 32 + 32


def test_delta_extraction_and_merge_preserve_outputs() -> None:
    torch.manual_seed(1)
    model = TinyClassifier()
    inputs = torch.randn(8, 16)
    inject_peft(model, method="dora", rank=3, alpha=6)
    with torch.no_grad():
        model.fc1.lora_B.normal_(std=0.05)
        model.fc2.lora_B.normal_(std=0.05)
        model.fc3.magnitude.add_(0.01)
    adapted_out = model(inputs).detach()
    deltas = extract_adapter_deltas(model)
    assert set(deltas) == {"fc1", "fc2", "fc3"}
    merge_peft_model(model)
    merged_out = model(inputs)
    torch.testing.assert_close(merged_out, adapted_out, atol=1e-5, rtol=1e-5)
    assert parameter_footprint_bytes(model) > 0
