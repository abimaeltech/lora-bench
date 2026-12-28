"""Real CPU profiler for LoRA, rsLoRA, and DoRA adapters."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from lora_bench.data import make_token_batch
from lora_bench.exceptions import LoraBenchError
from lora_bench.inject import count_parameters, inject_peft, parameter_footprint_bytes
from lora_bench.layers import PeftMethod
from lora_bench.models import TinyTokenModel, clone_module


@dataclass(frozen=True)
class ProfileRow:
    method: str
    rank: int
    alpha: float
    trainable_params: int
    total_params: int
    trainable_pct: float
    parameter_bytes: int
    trainable_bytes: int
    step_latency_ms: float
    tokens_per_sec: float
    batch_size: int
    seq_len: int
    steps: int

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


@dataclass(frozen=True)
class ProfileReport:
    device: str
    rows: tuple[ProfileRow, ...]

    def to_dict(self) -> dict[str, object]:
        return {"device": self.device, "rows": [row.to_dict() for row in self.rows]}


def _synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _train_step(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
    loss.backward()
    optimizer.step()


def profile_adapter(
    base_model: nn.Module,
    *,
    method: PeftMethod,
    rank: int,
    alpha: float | None = None,
    batch_size: int = 8,
    seq_len: int = 32,
    warmup_steps: int = 2,
    measure_steps: int = 6,
    lr: float = 1e-2,
    seed: int = 0,
    vocab_size: int = 128,
) -> ProfileRow:
    if warmup_steps < 0 or measure_steps < 1:
        raise LoraBenchError("warmup_steps must be >= 0 and measure_steps must be >= 1")
    if not isinstance(base_model, TinyTokenModel):
        raise LoraBenchError("profile_adapter currently expects TinyTokenModel")

    model = clone_module(base_model)
    alpha_value = float(rank if alpha is None else alpha)
    inject_peft(model, method=method, rank=rank, alpha=alpha_value)
    model.train()

    trainable, total = count_parameters(model)
    inputs, targets = make_token_batch(
        batch_size=batch_size,
        seq_len=seq_len,
        vocab_size=vocab_size,
        seed=seed,
    )
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)

    for _ in range(warmup_steps):
        _train_step(model, inputs, targets, optimizer)

    _synchronize()
    start = time.perf_counter()
    for _ in range(measure_steps):
        _train_step(model, inputs, targets, optimizer)
    _synchronize()
    elapsed = time.perf_counter() - start

    tokens = batch_size * (seq_len - 1) * measure_steps
    latency_ms = (elapsed / measure_steps) * 1000.0
    throughput = tokens / elapsed if elapsed > 0 else 0.0
    return ProfileRow(
        method=method,
        rank=rank,
        alpha=alpha_value,
        trainable_params=trainable,
        total_params=total,
        trainable_pct=(100.0 * trainable / total) if total else 0.0,
        parameter_bytes=parameter_footprint_bytes(model),
        trainable_bytes=parameter_footprint_bytes(model, trainable_only=True),
        step_latency_ms=latency_ms,
        tokens_per_sec=throughput,
        batch_size=batch_size,
        seq_len=seq_len,
        steps=measure_steps,
    )


def profile_methods(
    *,
    methods: Sequence[PeftMethod] = ("lora", "rslora", "dora"),
    ranks: Sequence[int] = (4, 8),
    alpha: float | None = None,
    batch_size: int = 8,
    seq_len: int = 32,
    warmup_steps: int = 2,
    measure_steps: int = 6,
    seed: int = 0,
    d_model: int = 64,
    vocab_size: int = 128,
) -> ProfileReport:
    if not methods:
        raise LoraBenchError("at least one method is required")
    if not ranks:
        raise LoraBenchError("at least one rank is required")
    torch.manual_seed(seed)
    base = TinyTokenModel(vocab_size=vocab_size, d_model=d_model)
    rows = [
        profile_adapter(
            base,
            method=method,
            rank=rank,
            alpha=alpha,
            batch_size=batch_size,
            seq_len=seq_len,
            warmup_steps=warmup_steps,
            measure_steps=measure_steps,
            seed=seed,
            vocab_size=vocab_size,
        )
        for method in methods
        for rank in ranks
    ]
    return ProfileReport(device="cpu", rows=tuple(rows))
