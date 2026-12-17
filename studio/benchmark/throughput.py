from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass(frozen=True)
class ThroughputResult:
    # What a sequential run of N requests achieved.

    requests: int
    tokens: int
    wall_seconds: float
    generation_seconds: float
    total_seconds: float

    def __post_init__(self) -> None:
        if self.requests < 1:
            raise ValueError("requests must be >= 1")
        if self.tokens < 1:
            raise ValueError("tokens must be >= 1")
        if self.wall_seconds <= 0:
            raise ValueError("wall_seconds must be > 0")

    @property
    def tokens_per_second(self) -> float:
        return self.tokens / self.wall_seconds

    @property
    def steady_tokens_per_second(self) -> float:
        if self.generation_seconds <= 0:
            return 0.0
        return self.tokens / self.generation_seconds

    @property
    def requests_per_second(self) -> float:
        return self.requests / self.wall_seconds

    @property
    def mean_latency(self) -> float:
        return self.generation_seconds / self.requests

    @property
    def startup_seconds(self) -> float:
        return max(0.0, self.wall_seconds - self.generation_seconds)

    def summary(self) -> dict:
        return {
            "requests": self.requests,
            "tokens": self.tokens,
            "wall_seconds": self.wall_seconds,
            "generation_seconds": self.generation_seconds,
            "startup_seconds": self.startup_seconds,
            "tokens_per_second": self.tokens_per_second,
            "steady_tokens_per_second": self.steady_tokens_per_second,
            "requests_per_second": self.requests_per_second,
            "mean_latency": self.mean_latency,
        }


def measure_throughput(
    runtime,
    prompt: str,
    *,
    max_tokens: int = 8,
    requests: int = 10,
    warm: bool = True,
) -> ThroughputResult:
    # Run N sequential requests and account for where the time went.
    if requests < 1:
        raise ValueError("requests must be >= 1")
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")

    started = time.perf_counter()
    if warm:
        runtime.warmup()

    generation_seconds = 0.0
    tokens = 0
    for _ in range(requests):
        result = runtime.generate(prompt, max_tokens=max_tokens)
        generation_seconds += float(result["total"])
        tokens += int(result["new_tokens"])

    wall_seconds = time.perf_counter() - started
    return ThroughputResult(
        requests=requests,
        tokens=tokens,
        wall_seconds=wall_seconds,
        generation_seconds=generation_seconds,
        total_seconds=wall_seconds,
    )


def little_law(concurrency: float, latency: float) -> float:
    # Throughput implied by a concurrency and a latency.
    if concurrency <= 0:
        raise ValueError("concurrency must be > 0")
    if latency <= 0:
        raise ValueError("latency must be > 0")
    return concurrency / latency