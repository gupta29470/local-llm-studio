from __future__ import annotations

import math
import time
from dataclasses import dataclass

@dataclass(frozen=True)
class ITLProfile:
    # Per-token step times for one generation.

    prompt_tokens: int
    step_seconds: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.step_seconds:
            raise ValueError("a profile needs at least one step")
        for value in self.step_seconds:
            if value < 0:
                raise ValueError("step times must be non-negative")

    @property
    def n(self) -> int:
        return len(self.step_seconds)

    @property
    def mean(self) -> float:
        return sum(self.step_seconds) / self.n

    @property
    def median(self) -> float:
        ordered = sorted(self.step_seconds)
        return ordered[self.n // 2]

    @property
    def min(self) -> float:
        return min(self.step_seconds)

    @property
    def max(self) -> float:
        return max(self.step_seconds)

    def halves(self) -> tuple[float, float]:
        # Mean of the first and second halves, excluding the first step.
        body = self.step_seconds[1:]
        if len(body) < 2:
            return (self.mean, self.mean)
        cut = len(body) // 2
        first = sum(body[:cut]) / cut
        second = sum(body[cut:]) / (len(body) - cut)
        return (first, second)

    @property
    def tokens_per_second(self) -> float:
        return 1.0 / self.mean if self.mean else 0.0

    def summary(self) -> dict:
        first, second = self.halves()
        return {
            "prompt_tokens": self.prompt_tokens,
            "steps": self.n,
            "mean_seconds": self.mean,
            "median_seconds": self.median,
            "min_seconds": self.min,
            "max_seconds": self.max,
            "tokens_per_second": self.tokens_per_second,
            "first_half_mean": first,
            "second_half_mean": second,
            "drift": second / first if first else 1.0,
        }

def itl_profile(runtime, prompt: str, *, max_tokens: int = 24) -> ITLProfile:
    # Time each decode step of ONE continuous generation.
    if max_tokens < 2:
        raise ValueError("max_tokens must be >= 2 to measure a gap")

    engine = runtime.engine
    ids = engine.encode(engine.chat_prompt(prompt))
    prompt_tokens = len(ids)

    step_times = []
    for _ in range(max_tokens):
        started = time.perf_counter()
        token = engine.next_token(ids)
        step_times.append(time.perf_counter() - started)
        ids.append(token)

    return ITLProfile(
        prompt_tokens=prompt_tokens,
        step_seconds=tuple(step_times),
    )


def drift(profile: ITLProfile) -> float:
    # Second-half mean over first-half mean.
    first, second = profile.halves()
    if first <= 0:
        return 1.0
    return second / first