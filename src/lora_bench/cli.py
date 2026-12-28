"""Console entrypoint for ``lora-bench``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from lora_bench import __version__
from lora_bench.exceptions import LoraBenchError
from lora_bench.layers import PeftMethod
from lora_bench.pipeline import run_merge_workflow
from lora_bench.profiler import profile_methods
from lora_bench.regression import RegressionTolerances
from lora_bench.report import dumps_json, format_profile_table, format_regression_table

_METHODS: tuple[PeftMethod, ...] = ("lora", "rslora", "dora")


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    try:
        items = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, got {value!r}"
        ) from exc
    if not items:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return items


def _parse_csv_floats(value: str) -> tuple[float, ...]:
    try:
        items = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated floats, got {value!r}") from exc
    if not items:
        raise argparse.ArgumentTypeError("expected at least one float")
    return items


def _parse_methods(value: str) -> tuple[PeftMethod, ...]:
    items = tuple(part.strip() for part in value.split(",") if part.strip())
    if not items:
        raise argparse.ArgumentTypeError("expected at least one method")
    unknown = [item for item in items if item not in _METHODS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown methods {unknown}; choose from {', '.join(_METHODS)}"
        )
    return items  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lora-bench",
        description=(
            "CPU PEFT profiler for LoRA, rsLoRA, and DoRA with linear/TIES merging "
            "and post-merge regression checks."
        ),
    )
    parser.add_argument("--version", action="version", version=f"lora-bench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    profile = sub.add_parser("profile", help="Compare PEFT methods across ranks on CPU")
    profile.add_argument("--methods", type=_parse_methods, default=_METHODS)
    profile.add_argument("--ranks", type=_parse_csv_ints, default=(4, 8))
    profile.add_argument("--alpha", type=float, default=None)
    profile.add_argument("--batch-size", type=int, default=8)
    profile.add_argument("--seq-len", type=int, default=32)
    profile.add_argument("--warmup", type=int, default=2)
    profile.add_argument("--steps", type=int, default=6)
    profile.add_argument("--seed", type=int, default=0)
    profile.add_argument("--json", action="store_true", help="Emit JSON instead of a table")

    merge = sub.add_parser("merge", help="Train two adapters and merge their deltas")
    merge.add_argument("--method", choices=_METHODS, default="lora")
    merge.add_argument("--rank", type=int, default=4)
    merge.add_argument("--alpha", type=float, default=None)
    merge.add_argument("--strategy", choices=("linear", "ties"), default="linear")
    merge.add_argument("--density", type=float, default=0.5)
    merge.add_argument("--weights", type=_parse_csv_floats, default=None)
    merge.add_argument("--train-steps", type=int, default=40)
    merge.add_argument("--seed", type=int, default=0)
    merge.add_argument("--json", action="store_true")

    check = sub.add_parser(
        "check-regression",
        help="Train, merge, and score base/adapters/merged model on validation data",
    )
    check.add_argument("--method", choices=_METHODS, default="lora")
    check.add_argument("--rank", type=int, default=4)
    check.add_argument("--alpha", type=float, default=None)
    check.add_argument("--strategy", choices=("linear", "ties"), default="linear")
    check.add_argument("--density", type=float, default=0.5)
    check.add_argument("--weights", type=_parse_csv_floats, default=None)
    check.add_argument("--train-steps", type=int, default=40)
    check.add_argument("--seed", type=int, default=0)
    check.add_argument("--loss-tolerance", type=float, default=0.15)
    check.add_argument("--acc-tolerance", type=float, default=0.08)
    check.add_argument("--drift-tolerance", type=float, default=0.75)
    check.add_argument("--json", action="store_true")
    return parser


def _cmd_profile(args: argparse.Namespace) -> int:
    report = profile_methods(
        methods=args.methods,
        ranks=args.ranks,
        alpha=args.alpha,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        warmup_steps=args.warmup,
        measure_steps=args.steps,
        seed=args.seed,
    )
    if args.json:
        print(dumps_json(report.to_dict()))
    else:
        print(format_profile_table(report))
    return 0


def _merge_payload(result: object) -> dict[str, object]:
    from lora_bench.pipeline import MergeWorkflowResult

    assert isinstance(result, MergeWorkflowResult)
    delta_stats = {
        name: {
            "shape": list(tensor.shape),
            "l2": float(tensor.norm().item()),
            "nnz": int((tensor != 0).sum().item()),
        }
        for name, tensor in result.merged_deltas.items()
    }
    payload: dict[str, object] = {
        "strategy": result.strategy,
        "method": result.method,
        "rank": result.rank,
        "merged_deltas": delta_stats,
    }
    if result.regression is not None:
        payload["regression"] = result.regression.to_dict()
    return payload


def _cmd_merge(args: argparse.Namespace) -> int:
    result = run_merge_workflow(
        method=args.method,
        rank=args.rank,
        alpha=args.alpha,
        strategy=args.strategy,
        density=args.density,
        weights=args.weights,
        train_steps=args.train_steps,
        seed=args.seed,
        evaluate=True,
    )
    if args.json:
        print(dumps_json(_merge_payload(result)))
    else:
        print(f"strategy={result.strategy} method={result.method} rank={result.rank}")
        for name, tensor in result.merged_deltas.items():
            print(
                f"{name}: shape={tuple(tensor.shape)} "
                f"l2={float(tensor.norm().item()):.6f} nnz={int((tensor != 0).sum().item())}"
            )
        if result.regression is not None:
            print()
            print(format_regression_table(result.regression))
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    tolerances = RegressionTolerances(
        loss_tolerance=args.loss_tolerance,
        acc_tolerance=args.acc_tolerance,
        drift_tolerance=args.drift_tolerance,
    )
    result = run_merge_workflow(
        method=args.method,
        rank=args.rank,
        alpha=args.alpha,
        strategy=args.strategy,
        density=args.density,
        weights=args.weights,
        train_steps=args.train_steps,
        seed=args.seed,
        evaluate=True,
        tolerances=tolerances,
    )
    assert result.regression is not None
    if args.json:
        print(dumps_json(result.regression.to_dict()))
    else:
        print(format_regression_table(result.regression))
    return 0 if result.regression.passed else 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "profile":
            return _cmd_profile(args)
        if args.command == "merge":
            return _cmd_merge(args)
        if args.command == "check-regression":
            return _cmd_check(args)
        parser.error(f"unknown command {args.command}")
    except LoraBenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
