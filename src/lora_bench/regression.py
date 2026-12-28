"""Post-merge regression checks against configurable tolerances."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from lora_bench.data import ClassificationSplit
from lora_bench.evaluate import EvalMetrics, evaluate_classifier, mean_output_drift
from lora_bench.exceptions import LoraBenchError


@dataclass(frozen=True)
class RegressionTolerances:
    loss_tolerance: float = 0.15
    acc_tolerance: float = 0.08
    drift_tolerance: float = 0.75

    def validate(self) -> None:
        if self.loss_tolerance < 0 or self.acc_tolerance < 0 or self.drift_tolerance < 0:
            raise LoraBenchError("regression tolerances must be >= 0")


@dataclass(frozen=True)
class ModelScore:
    name: str
    loss: float
    accuracy: float
    drift_vs_base: float
    drift_vs_adapter_mean: float | None = None


@dataclass(frozen=True)
class RegressionReport:
    passed: bool
    reasons: tuple[str, ...]
    tolerances: RegressionTolerances
    scores: tuple[ModelScore, ...]
    merged_vs_best_adapter_loss_delta: float
    merged_vs_best_adapter_acc_delta: float
    merged_vs_adapter_mean_drift: float

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "tolerances": asdict(self.tolerances),
            "scores": [asdict(score) for score in self.scores],
            "merged_vs_best_adapter_loss_delta": self.merged_vs_best_adapter_loss_delta,
            "merged_vs_best_adapter_acc_delta": self.merged_vs_best_adapter_acc_delta,
            "merged_vs_adapter_mean_drift": self.merged_vs_adapter_mean_drift,
        }


def _score_model(name: str, metrics: EvalMetrics, base_logits: torch.Tensor) -> ModelScore:
    return ModelScore(
        name=name,
        loss=metrics.loss,
        accuracy=metrics.accuracy,
        drift_vs_base=mean_output_drift(base_logits, metrics.logits),
    )


def check_regression(
    *,
    base_model: nn.Module,
    adapter_models: dict[str, nn.Module],
    merged_model: nn.Module,
    split: ClassificationSplit,
    tolerances: RegressionTolerances | None = None,
    batch_size: int = 64,
) -> RegressionReport:
    """Evaluate base, adapters, and merged model; pass/fail against tolerances.

    The merged model passes when:
    - its loss is at most ``best_adapter_loss + loss_tolerance``
    - its accuracy is at least ``best_adapter_accuracy - acc_tolerance``
    - its mean absolute logit drift versus the adapter-mean logits is
      at most ``drift_tolerance``
    """
    limits = tolerances or RegressionTolerances()
    limits.validate()
    if not adapter_models:
        raise LoraBenchError("at least one adapter model is required")

    base_metrics = evaluate_classifier(base_model, split, batch_size=batch_size)
    adapter_metrics = {
        name: evaluate_classifier(model, split, batch_size=batch_size)
        for name, model in adapter_models.items()
    }
    merged_metrics = evaluate_classifier(merged_model, split, batch_size=batch_size)

    adapter_logit_mean = torch.stack(
        [metrics.logits for metrics in adapter_metrics.values()], dim=0
    ).mean(dim=0)
    merged_drift = mean_output_drift(adapter_logit_mean, merged_metrics.logits)

    scores: list[ModelScore] = [
        ModelScore(
            name="base",
            loss=base_metrics.loss,
            accuracy=base_metrics.accuracy,
            drift_vs_base=0.0,
            drift_vs_adapter_mean=mean_output_drift(adapter_logit_mean, base_metrics.logits),
        )
    ]
    for name, metrics in adapter_metrics.items():
        score = _score_model(name, metrics, base_metrics.logits)
        scores.append(
            ModelScore(
                name=score.name,
                loss=score.loss,
                accuracy=score.accuracy,
                drift_vs_base=score.drift_vs_base,
                drift_vs_adapter_mean=mean_output_drift(adapter_logit_mean, metrics.logits),
            )
        )
    scores.append(
        ModelScore(
            name="merged",
            loss=merged_metrics.loss,
            accuracy=merged_metrics.accuracy,
            drift_vs_base=mean_output_drift(base_metrics.logits, merged_metrics.logits),
            drift_vs_adapter_mean=merged_drift,
        )
    )

    best_adapter_loss = min(metrics.loss for metrics in adapter_metrics.values())
    best_adapter_acc = max(metrics.accuracy for metrics in adapter_metrics.values())
    loss_delta = merged_metrics.loss - best_adapter_loss
    acc_delta = best_adapter_acc - merged_metrics.accuracy

    reasons: list[str] = []
    if loss_delta > limits.loss_tolerance:
        reasons.append(
            f"merged loss {merged_metrics.loss:.6f} exceeds best adapter loss "
            f"{best_adapter_loss:.6f} by {loss_delta:.6f} "
            f"(tolerance {limits.loss_tolerance:.6f})"
        )
    if acc_delta > limits.acc_tolerance:
        reasons.append(
            f"merged accuracy {merged_metrics.accuracy:.6f} is below best adapter accuracy "
            f"{best_adapter_acc:.6f} by {acc_delta:.6f} "
            f"(tolerance {limits.acc_tolerance:.6f})"
        )
    if merged_drift > limits.drift_tolerance:
        reasons.append(
            f"merged output drift {merged_drift:.6f} exceeds tolerance {limits.drift_tolerance:.6f}"
        )

    return RegressionReport(
        passed=not reasons,
        reasons=tuple(reasons),
        tolerances=limits,
        scores=tuple(scores),
        merged_vs_best_adapter_loss_delta=loss_delta,
        merged_vs_best_adapter_acc_delta=acc_delta,
        merged_vs_adapter_mean_drift=merged_drift,
    )
