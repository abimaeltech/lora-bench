"""Linear merge and TIES-merging sign-conflict behavior."""

from __future__ import annotations

import pytest
import torch

from lora_bench.exceptions import LoraBenchError
from lora_bench.merge import linear_merge, ties_merge


def test_linear_merge_is_weighted_average_of_deltas() -> None:
    delta_a = {"fc": torch.tensor([[1.0, 3.0], [5.0, 7.0]])}
    delta_b = {"fc": torch.tensor([[3.0, 5.0], [7.0, 9.0]])}
    merged = linear_merge([delta_a, delta_b], weights=[1.0, 3.0])
    expected = 0.25 * delta_a["fc"] + 0.75 * delta_b["fc"]
    torch.testing.assert_close(merged["fc"], expected)


def test_ties_resolves_sign_conflicts_by_weighted_election() -> None:
    # density=1 keeps every entry so the test isolates elect + disjoint merge.
    delta_a = {"w": torch.tensor([1.0, -2.0, 0.5, 0.25])}
    delta_b = {"w": torch.tensor([-0.4, -1.0, 0.3, -3.0])}
    merged = ties_merge([delta_a, delta_b], density=1.0, weights=[1.0, 1.0])
    # Weighted sums: [0.3, -1.5, 0.4, -1.375] -> signs [+, -, +, -]
    # Position 0: only A is positive -> 1.0
    # Position 1: both negative -> mean(-2, -1) = -1.5
    # Position 2: both positive -> mean(0.5, 0.3) = 0.4
    # Position 3: only B is negative -> -3.0
    expected = torch.tensor([1.0, -1.5, 0.4, -3.0])
    torch.testing.assert_close(merged["w"], expected)


def test_ties_trims_low_magnitude_entries_before_election() -> None:
    delta_a = {"w": torch.tensor([5.0, 0.1, -4.0, 0.05])}
    delta_b = {"w": torch.tensor([4.0, -0.2, -3.0, 0.01])}
    merged = ties_merge([delta_a, delta_b], density=0.5)
    # Top 50% keeps the two largest magnitudes in each vector: indices 0 and 2.
    assert merged["w"][1].item() == 0.0
    assert merged["w"][3].item() == 0.0
    torch.testing.assert_close(merged["w"][0], torch.tensor(4.5))
    torch.testing.assert_close(merged["w"][2], torch.tensor(-3.5))


def test_ties_weighted_sign_election_can_flip_majority() -> None:
    delta_a = {"w": torch.tensor([2.0])}
    delta_b = {"w": torch.tensor([-1.0])}
    equal = ties_merge([delta_a, delta_b], density=1.0, weights=[1.0, 1.0])
    # Equal weights elect the positive sign; disjoint merge keeps only A.
    torch.testing.assert_close(equal["w"], torch.tensor([2.0]))
    weighted = ties_merge([delta_a, delta_b], density=1.0, weights=[1.0, 4.0])
    # Weighted sum = 0.2*2 + 0.8*(-1) = -0.4 -> negative; keep only B.
    torch.testing.assert_close(weighted["w"], torch.tensor([-1.0]))


def test_merge_rejects_mismatched_shapes_and_bad_density() -> None:
    with pytest.raises(LoraBenchError):
        linear_merge([{"w": torch.ones(2)}, {"w": torch.ones(3)}])
    with pytest.raises(LoraBenchError):
        ties_merge([{"w": torch.ones(4)}], density=0.0)
    with pytest.raises(LoraBenchError):
        linear_merge([])
