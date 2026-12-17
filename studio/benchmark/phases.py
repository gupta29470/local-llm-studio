from __future__ import annotations

import time
from dataclasses import dataclass

@dataclass(frozen=True)
class PhaseBreakdown:
    # Prefill and decode costs for one prompt.

    prompt_tokens: int
    prefill_seconds: float
    cached_step_seconds: float
    uncached_step_seconds: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.prompt_tokens < 1:
            raise ValueError("prompt_tokens must be >= 1")
        if self.prefill_seconds < 0:
            raise ValueError("prefill_seconds must be non-negative")
        if self.cached_step_seconds < 0:
            raise ValueError("cached_step_seconds must be non-negative")

    @property
    def uncached_mean(self) -> float:
        if not self.uncached_step_seconds:
            return 0.0
        return sum(self.uncached_step_seconds) / len(self.uncached_step_seconds)

    @property
    def predicted_speedup(self) -> float:
        if self.cached_step_seconds <= 0:
            return 0.0
        return self.uncached_mean / self.cached_step_seconds

    def summary(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "prefill_seconds": self.prefill_seconds,
            "cached_step_seconds": self.cached_step_seconds,
            "uncached_step_mean": self.uncached_mean,
            "predicted_speedup": self.predicted_speedup,
            "steps": len(self.uncached_step_seconds),
        }

def forward_cost(engine, ids, *, repeats: int = 3) -> float:
    # Median time for one forward pass over these ids.
    if not ids:
        raise ValueError("ids must not be empty")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        logits = engine.forward(list(ids))
        _ = logits[0, -1, 0]
        samples.append(time.perf_counter() - started)

    samples.sort()
    return samples[len(samples) // 2]

def token_costs(engine, ids, *, steps: int) -> tuple[float, ...]:
    # Cost of each uncached decode step, appending a token as we go.
    if not ids:
        raise ValueError("ids must not be empty")
    if steps < 1:
        raise ValueError("steps must be >= 1")

    working = list(ids)
    costs = []
    for _ in range(steps):
        working.append(0)
        costs.append(forward_cost(engine, working, repeats=1))
    return tuple(costs)

def breakdown(engine, prompt: str, *, steps: int = 8) -> PhaseBreakdown:
    # Prefill cost, cached ideal, and the uncached reality.
    ids = engine.encode(engine.chat_prompt(prompt))
    prefill = forward_cost(engine, ids)
    cached = forward_cost(engine, [ids[0]])
    uncached = token_costs(engine, ids, steps=steps)
    return PhaseBreakdown(
        prompt_tokens=len(ids),
        prefill_seconds=prefill,
        cached_step_seconds=cached,
        uncached_step_seconds=uncached,
    )