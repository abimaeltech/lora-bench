"""Formatted tables and JSON serialization for CLI and API reports."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence

from lora_bench.profiler import ProfileReport, ProfileRow
from lora_bench.regression import RegressionReport


def _format_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    rows_list = [list(row) for row in rows]
    widths = [len(header) for header in headers]
    for row in rows_list:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def _fmt(row: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row))

    divider = "  ".join("-" * width for width in widths)
    lines = [_fmt(headers), divider]
    lines.extend(_fmt(row) for row in rows_list)
    return "\n".join(lines)


def format_profile_table(report: ProfileReport) -> str:
    headers = [
        "method",
        "rank",
        "trainable",
        "trainable_%",
        "param_KiB",
        "train_KiB",
        "latency_ms",
        "tokens/s",
    ]
    rows = [
        [
            row.method,
            str(row.rank),
            str(row.trainable_params),
            f"{row.trainable_pct:.2f}",
            f"{row.parameter_bytes / 1024:.2f}",
            f"{row.trainable_bytes / 1024:.2f}",
            f"{row.step_latency_ms:.3f}",
            f"{row.tokens_per_sec:.1f}",
        ]
        for row in report.rows
    ]
    return _format_table(headers, rows)


def format_regression_table(report: RegressionReport) -> str:
    headers = ["model", "loss", "accuracy", "drift_vs_base", "drift_vs_adapter_mean"]
    rows = [
        [
            score.name,
            f"{score.loss:.6f}",
            f"{score.accuracy:.4f}",
            f"{score.drift_vs_base:.6f}",
            "n/a" if score.drift_vs_adapter_mean is None else f"{score.drift_vs_adapter_mean:.6f}",
        ]
        for score in report.scores
    ]
    status = "PASS" if report.passed else "FAIL"
    lines = [
        _format_table(headers, rows),
        "",
        f"status: {status}",
        (
            "deltas: "
            f"loss+{report.merged_vs_best_adapter_loss_delta:.6f}  "
            f"acc-{report.merged_vs_best_adapter_acc_delta:.6f}  "
            f"drift={report.merged_vs_adapter_mean_drift:.6f}"
        ),
    ]
    if report.reasons:
        lines.append("reasons:")
        lines.extend(f"  - {reason}" for reason in report.reasons)
    return "\n".join(lines)


def dumps_json(payload: object) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)


def profile_row_as_dict(row: ProfileRow) -> dict[str, float | int | str]:
    return row.to_dict()
