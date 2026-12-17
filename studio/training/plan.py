from __future__ import annotations

import math
from dataclasses import dataclass

@dataclass(frozen=True)
class TrainingPlan:
    # Everything about a training run that must be decided before it starts.

    micro_batch: int = 1
    grad_accum: int = 1
    total_steps: int = 100
    warmup_steps: int = 10
    peak_lr: float = 1e-3
    min_lr: float = 0.0

    def __post_init__(self) -> None:
        if self.micro_batch < 1:
            raise ValueError("micro_batch must be >= 1")
        if self.grad_accum < 1:
            raise ValueError("grad_accum must be >= 1")
        if self.total_steps < 1:
            raise ValueError("total_steps must be >= 1")
        if not 0 <= self.warmup_steps < self.total_steps:
            raise ValueError("warmup_steps must be in [0, total_steps)")
        if self.peak_lr <= 0:
            raise ValueError("peak_lr must be > 0")
        if not 0 <= self.min_lr <= self.peak_lr:
            raise ValueError("min_lr must be in [0, peak_lr]")

    @property
    def effective_batch(self) -> int:
        return self.micro_batch * self.grad_accum

    def lr_at(self, step: int) -> float:
        if step < 0 or step >= self.total_steps:
            raise ValueError(f"step {step} outside [0, {self.total_steps})")
        if self.warmup_steps and step < self.warmup_steps:
            return self.peak_lr * (step + 1) / self.warmup_steps
        span = max(1, self.total_steps - self.warmup_steps)
        progress = (step - self.warmup_steps) / span
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.peak_lr - self.min_lr) * cosine

def estimate_memory(
    params: int,
    *,
    weight_bytes: int = 2,
    grad_bytes: int = 2,
    optimizer: str = "adam",
    trainable_fraction: float = 1.0,
) -> dict:
    # Where the gigabytes go for a training run.
    if params < 1:
        raise ValueError("params must be >= 1")
    if not 0.0 < trainable_fraction <= 1.0:
        raise ValueError("trainable_fraction must be in (0, 1]")
    if optimizer not in ("adam", "sgd"):
        raise ValueError("optimizer must be 'adam' or 'sgd'")

    trainable = int(params * trainable_fraction)
    per_param_state = 8 if optimizer == "adam" else 0

    weights = params * weight_bytes
    grads = trainable * grad_bytes
    state = trainable * per_param_state

    return {
        "weights": weights,
        "grads": grads,
        "optimizer": state,
        "total": weights + grads + state,
        "trainable_params": trainable,
    }