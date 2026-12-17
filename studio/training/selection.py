from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class SelectionState:
    # Tracks the best held-out loss seen and how much patience is left.
    #
    # Deliberately model-free: it consumes numbers and returns decisions, so the
    # checkpoint policy can be tested without loading weights.

    patience: int = 3
    min_delta: float = 1e-3
    best_loss: float = math.inf
    best_step: int = -1
    checks: int = 0
    misses: int = 0
    history: list = field(default_factory=list)
    stopped: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}")
        if self.min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {self.min_delta}")

    def record(self, step: int, eval_loss: float) -> bool:
        # Fold in one measurement; return True when it is a new best.
        if not isinstance(eval_loss, (int, float)) or not math.isfinite(eval_loss):
            raise ValueError(f"eval loss must be finite, got {eval_loss!r}")

        self.checks += 1
        self.history.append({"step": step, "loss": round(float(eval_loss), 6)})

        threshold = self.best_loss - self.min_delta
        improved = float(eval_loss) < threshold

        if improved:
            self.best_loss = float(eval_loss)
            self.best_step = step
            self.misses = 0
            return True

        self.misses += 1
        if self.misses >= self.patience:
            self.stopped = True
            self.reason = (
                f"no improvement for {self.misses} checks "
                f"(best {self.best_loss:.4f} at step {self.best_step})"
            )
        return False

    def should_stop(self) -> bool:
        return self.stopped

    def report(self, *, total_steps: int, cap: int) -> dict:
        # Everything needed to justify the shipped checkpoint.
        if not self.reason:
            self.reason = (
                "reached iteration cap" if total_steps >= cap
                else "training finished"
            )
        return {
            "best_step": self.best_step,
            "best_eval_loss": None if self.best_loss == math.inf
            else round(self.best_loss, 6),
            "checks": self.checks,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "eval_history": self.history,
            "total_steps": total_steps,
            "iteration_cap": cap,
            "stop_reason": self.reason,
        }

def evaluate_loss(model, encoded, *, limit: int | None = None, seed: int = 0) -> float:
    # Forward-only mean cross-entropy over a stable subset of encoded examples.
    import random as _random

    import mlx.core as mx

    from studio.training.lora import IGNORE_INDEX, _cross_entropy

    if not encoded:
        raise ValueError("evaluate_loss needs at least one example")

    sample = list(encoded)
    if limit is not None and limit < len(sample):
        _random.Random(seed).shuffle(sample)
        sample = sample[:limit]

    total, seen = 0.0, 0
    for item in sample:
        ids = mx.array([item["input_ids"]])
        labels = mx.array([item["labels"]])
        loss = _cross_entropy(model(ids), labels)
        mx.eval(loss)
        value = float(loss)
        if math.isfinite(value):
            total += value
            seen += 1

    if not seen:
        raise RuntimeError("evaluate_loss produced no finite loss")
    return total / seen

def promote(partial: Path, target: Path) -> Path:
    # Move the best snapshot into its final directory, replacing any previous.
    partial, target = Path(partial), Path(target)
    if not partial.exists():
        raise FileNotFoundError(f"no checkpoint at {partial}")

    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(partial), str(target))
    return target

def write_report(path: Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + chr(10), encoding="utf-8")
    return path


def select_best(measurements, *, patience: int = 3, min_delta: float = 1e-3):
    # Convenience wrapper: fold a list of (step, loss) pairs through the policy.
    state = SelectionState(patience=patience, min_delta=min_delta)
    for step, loss in measurements:
        state.record(step, loss)
        if state.should_stop():
            break
    return state