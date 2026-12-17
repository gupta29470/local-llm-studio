from __future__ import annotations

import math
import time
from dataclasses import dataclass

@dataclass(frozen=True)
class Measurement:
    # A named set of samples with the statistics that matter.

    name: str
    samples: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.samples:
            raise ValueError("a measurement needs at least one sample")
        for value in self.samples:
            if value < 0:
                raise ValueError("samples must be non-negative")

    @property
    def n(self) -> int:
        return len(self.samples)

    @property
    def mean(self) -> float:
        return sum(self.samples) / self.n
    
    @property
    def stdev(self) -> float:
        if self.n < 2:
            return 0.0
        mean = self.mean
        variance = sum((x - mean) ** 2 for x in self.samples) / (self.n - 1)
        return math.sqrt(variance)

    @property
    def standard_error(self) -> float:
        return self.stdev / math.sqrt(self.n)

    @property
    def cv(self) -> float:
        return self.stdev / self.mean if self.mean else 0.0

    @property
    def min(self) -> float:
        return min(self.samples)

    @property
    def max(self) -> float:
        return max(self.samples)

    def percentile(self, p: float) -> float:
        # Nearest-rank percentile: always an observed sample.
        if not 0.0 < p <= 100.0:
            raise ValueError("p must be in (0, 100]")
        ordered = sorted(self.samples)
        rank = max(1, math.ceil(p / 100.0 * self.n))
        return ordered[min(rank, self.n) - 1]

    @property
    def p50(self) -> float:
        return self.percentile(50)

    @property
    def p95(self) -> float:
        return self.percentile(95)

    @property
    def p99(self) -> float:
        return self.percentile(99)

    def summary(self) -> dict:
        return {
            "name": self.name,
            "n": self.n,
            "mean": self.mean,
            "stdev": self.stdev,
            "standard_error": self.standard_error,
            "cv": self.cv,
            "min": self.min,
            "p50": self.p50,
            "p95": self.p95,
            "p99": self.p99,
            "max": self.max,
        }

def summarise(name: str, samples) -> Measurement:
    # Build a Measurement from raw numbers (seconds).
    return Measurement(name=name, samples=tuple(float(s) for s in samples))

def measure(
    name: str,
    fn,
    *,
    repeats: int = 20,
    warmup: int = 2,
    clock=time.perf_counter,
) -> Measurement:
    # Time `fn` repeatedly, discarding warm-up runs.
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")

    for _ in range(warmup):
        fn()

    samples = []
    for _ in range(repeats):
        started = clock()
        fn()
        samples.append(clock() - started)

    return Measurement(name=name, samples=tuple(samples))