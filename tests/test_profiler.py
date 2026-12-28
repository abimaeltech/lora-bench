"""Profiler reports real parameter counts, memory, latency, and throughput."""

from __future__ import annotations

import pytest

from lora_bench.exceptions import LoraBenchError
from lora_bench.profiler import profile_methods
from lora_bench.report import format_profile_table


def test_profiler_emits_real_cpu_measurements() -> None:
    report = profile_methods(
        methods=("lora", "rslora", "dora"),
        ranks=(2, 4),
        batch_size=4,
        seq_len=16,
        warmup_steps=1,
        measure_steps=2,
        seed=0,
        d_model=32,
        vocab_size=64,
    )
    assert report.device == "cpu"
    assert len(report.rows) == 6
    table = format_profile_table(report)
    assert "tokens/s" in table
    for row in report.rows:
        assert row.trainable_params > 0
        assert row.trainable_params < row.total_params
        assert 0.0 < row.trainable_pct < 100.0
        assert row.parameter_bytes > row.trainable_bytes > 0
        assert row.step_latency_ms > 0.0
        assert row.tokens_per_sec > 0.0
        assert row.method in table

    lora_r2 = next(row for row in report.rows if row.method == "lora" and row.rank == 2)
    lora_r4 = next(row for row in report.rows if row.method == "lora" and row.rank == 4)
    dora_r2 = next(row for row in report.rows if row.method == "dora" and row.rank == 2)
    rslora_r2 = next(row for row in report.rows if row.method == "rslora" and row.rank == 2)
    assert lora_r4.trainable_params > lora_r2.trainable_params
    assert dora_r2.trainable_params > lora_r2.trainable_params
    assert rslora_r2.trainable_params == lora_r2.trainable_params
    assert rslora_r2.parameter_bytes == lora_r2.parameter_bytes


def test_profiler_rejects_empty_methods() -> None:
    with pytest.raises(LoraBenchError):
        profile_methods(methods=(), ranks=(2,))
