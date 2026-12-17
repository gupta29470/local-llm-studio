from __future__ import annotations

import time
from dataclasses import dataclass

@dataclass(frozen=True)
class TtftPoint:
    # One prompt length and the TTFT measured for it.

    prompt_tokens: int
    ttft_seconds: float
    repeats: int

def time_to_first_token(runtime, prompt: str, *, repeats: int = 3) -> TtftPoint:
    # Measure TTFT for one prompt: time until ONE token exists.
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    
    samples = []
    prompt_tokens = 0
    for _ in range(repeats):
        started = time.perf_counter()
        result = runtime.generate(prompt, max_tokens=1)
        samples.append(time.perf_counter() - started)
        prompt_tokens = int(result["prompt_tokens"])

    samples.sort()
    median = samples[len(samples) // 2]
    return TtftPoint(
        prompt_tokens=prompt_tokens,
        ttft_seconds=median,
        repeats=repeats,
    )

def ttft_sweep(
    runtime,
    prompts,
    *,
    repeats: int = 3,
) -> list[TtftPoint]:
    # Measure TTFT for several prompts, in the order given.
    if not prompts:
        raise ValueError("prompts must not be empty")

    points = []
    for prompt in prompts:
        points.append(time_to_first_token(runtime, prompt, repeats=repeats))
    return points


def fit_scaling(points) -> dict:
    # Least-squares line through (prompt_tokens, ttft_seconds).
    if len(points) < 2:
        raise ValueError("need at least two points to fit a line")
    
    xs = [float(point.prompt_tokens) for point in points]
    ys = [float(point.ttft_seconds) for point in points]
    n = len(xs)

    sum_x = sum(xs)
    sum_y = sum(ys)
    sum_xy = sum(x * y for x, y in zip(xs, ys))
    sum_xx = sum(x * x for x in xs)

    denominator = n * sum_xx - sum_x * sum_x
    if denominator == 0:
        raise ValueError("all points share the same prompt length")
    
    slope = (n * sum_xy - sum_x * sum_y) / denominator
    intercept = (sum_y - slope * sum_x) / n

    mean_y = sum_y / n
    total = sum((y - mean_y) ** 2 for y in ys)
    residual = sum(
        (y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys)
    )
    r_squared = 1.0 - (residual / total) if total > 0 else 1.0

    return {
        "slope_seconds_per_token": slope,
        "intercept_seconds": intercept,
        "r_squared": r_squared,
        "points": n,
    }