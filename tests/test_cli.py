"""CLI execution for profile, merge, and check-regression."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from lora_bench.cli import main

_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = _SRC if not existing else f"{_SRC}{os.pathsep}{existing}"
    return env


def test_cli_profile_table_and_json(capsys) -> None:
    exit_code = main(
        [
            "profile",
            "--methods",
            "lora,dora",
            "--ranks",
            "2",
            "--batch-size",
            "4",
            "--seq-len",
            "12",
            "--warmup",
            "1",
            "--steps",
            "2",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "lora" in captured.out
    assert "dora" in captured.out
    assert "tokens/s" in captured.out

    exit_code = main(
        [
            "profile",
            "--methods",
            "rslora",
            "--ranks",
            "2",
            "--warmup",
            "0",
            "--steps",
            "1",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["device"] == "cpu"
    assert payload["rows"][0]["method"] == "rslora"
    assert payload["rows"][0]["tokens_per_sec"] > 0


def test_cli_merge_and_regression_json() -> None:
    merge_code = main(
        [
            "merge",
            "--method",
            "lora",
            "--rank",
            "2",
            "--strategy",
            "ties",
            "--density",
            "0.7",
            "--train-steps",
            "12",
            "--json",
        ]
    )
    assert merge_code == 0

    check = subprocess.run(
        [
            sys.executable,
            "-m",
            "lora_bench",
            "check-regression",
            "--method",
            "rslora",
            "--rank",
            "2",
            "--strategy",
            "linear",
            "--train-steps",
            "12",
            "--loss-tolerance",
            "5.0",
            "--acc-tolerance",
            "1.0",
            "--drift-tolerance",
            "10.0",
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=_cli_env(),
    )
    assert check.returncode == 0, check.stderr
    payload = json.loads(check.stdout)
    assert payload["passed"] is True
    names = [score["name"] for score in payload["scores"]]
    assert names[0] == "base"
    assert "merged" in names


def test_cli_regression_detects_failure_with_zero_tolerance() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "lora_bench",
            "check-regression",
            "--train-steps",
            "8",
            "--loss-tolerance",
            "0",
            "--acc-tolerance",
            "0",
            "--drift-tolerance",
            "0",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=_cli_env(),
    )
    assert result.returncode == 2
    assert "FAIL" in result.stdout


def test_cli_rejects_unknown_method() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "lora_bench", "profile", "--methods", "qlora"],
        check=False,
        capture_output=True,
        text=True,
        env=_cli_env(),
    )
    assert result.returncode != 0
