"""Deterministic data generation and the merge workflow."""

from __future__ import annotations

import torch

from lora_bench.data import make_classification_data, make_token_batch
from lora_bench.pipeline import run_merge_workflow
from lora_bench.regression import RegressionTolerances


def test_classification_data_is_deterministic_and_real() -> None:
    first = make_classification_data(seed=11)
    second = make_classification_data(seed=11)
    torch.testing.assert_close(first.train.features, second.train.features)
    torch.testing.assert_close(first.train.labels, second.train.labels)
    assert first.train.features.dtype == torch.float32
    assert first.val.labels.min() >= 0
    assert int(first.val.labels.max()) < first.num_classes
    inputs, targets = make_token_batch(batch_size=2, seq_len=8, vocab_size=32, seed=1)
    assert inputs.shape == (2, 7)
    assert targets.shape == (2, 7)


def test_merge_workflow_linear_and_ties_produce_real_deltas() -> None:
    linear = run_merge_workflow(
        method="lora",
        rank=2,
        strategy="linear",
        train_steps=10,
        seed=1,
        tolerances=RegressionTolerances(5.0, 1.0, 10.0),
    )
    ties = run_merge_workflow(
        method="dora",
        rank=2,
        strategy="ties",
        density=0.6,
        train_steps=10,
        seed=1,
        tolerances=RegressionTolerances(5.0, 1.0, 10.0),
    )
    assert linear.regression is not None and linear.regression.passed
    assert ties.regression is not None and ties.regression.passed
    assert set(linear.merged_deltas) == {"fc1", "fc2", "fc3"}
    linear_nnz = sum(int((tensor != 0).sum()) for tensor in linear.merged_deltas.values())
    ties_nnz = sum(int((tensor != 0).sum()) for tensor in ties.merged_deltas.values())
    assert linear_nnz > 0
    assert 0 < ties_nnz <= linear_nnz
