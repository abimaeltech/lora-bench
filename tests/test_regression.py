"""Post-merge regression pass/fail detection on real validation batches."""

from __future__ import annotations

import torch

from lora_bench.data import make_classification_data
from lora_bench.inject import inject_peft, merge_peft_model
from lora_bench.models import TinyClassifier, clone_module
from lora_bench.regression import RegressionTolerances, check_regression
from lora_bench.report import format_regression_table
from lora_bench.train import train_classifier_adapter


def _trained_adapter(base: TinyClassifier, data, seed: int) -> TinyClassifier:
    model = clone_module(base)
    inject_peft(model, method="lora", rank=4, alpha=8)
    train_classifier_adapter(model, data, steps=25, seed=seed)
    merge_peft_model(model)
    return model


def test_regression_passes_when_merged_matches_adapters() -> None:
    data = make_classification_data(n_train=192, n_val=96, seed=3)
    torch.manual_seed(3)
    base = TinyClassifier()
    adapter = _trained_adapter(base, data, seed=4)
    report = check_regression(
        base_model=base,
        adapter_models={"adapter_a": adapter, "adapter_b": clone_module(adapter)},
        merged_model=clone_module(adapter),
        split=data.val,
        tolerances=RegressionTolerances(
            loss_tolerance=1e-5,
            acc_tolerance=1e-5,
            drift_tolerance=1e-5,
        ),
    )
    assert report.passed
    assert report.merged_vs_adapter_mean_drift <= 1e-5
    table = format_regression_table(report)
    assert "PASS" in table
    assert "merged" in table
    payload = report.to_dict()
    assert payload["passed"] is True
    assert payload["scores"]


def test_regression_fails_when_merged_model_is_corrupted() -> None:
    data = make_classification_data(n_train=192, n_val=96, seed=5)
    torch.manual_seed(5)
    base = TinyClassifier()
    adapter_a = _trained_adapter(base, data, seed=6)
    adapter_b = _trained_adapter(base, data, seed=7)
    corrupted = clone_module(base)
    with torch.no_grad():
        for parameter in corrupted.parameters():
            parameter.add_(torch.randn_like(parameter) * 2.5)
    report = check_regression(
        base_model=base,
        adapter_models={"adapter_a": adapter_a, "adapter_b": adapter_b},
        merged_model=corrupted,
        split=data.val,
        tolerances=RegressionTolerances(
            loss_tolerance=0.01,
            acc_tolerance=0.01,
            drift_tolerance=0.05,
        ),
    )
    assert report.passed is False
    assert report.reasons
    table = format_regression_table(report)
    assert "FAIL" in table
    assert report.merged_vs_adapter_mean_drift > 0.05
