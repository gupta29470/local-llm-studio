from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from studio.benchmark.latency import summarise
from studio.benchmark.memory import snapshot

@dataclass(frozen=True)
class BenchmarkReport:
    # One benchmark run, with everything needed to interpret it.

    name: str
    config: dict
    metrics: dict
    environment: dict
    created_at: str

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "config": self.config,
            "metrics": self.metrics,
            "environment": self.environment,
            "created_at": self.created_at,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Benchmark: {self.name}",
            "",
            f"Created: {self.created_at}",
            "",
            "## Configuration",
            "",
            "| key | value |",
            "|---|---|",
        ]
        for key, value in self.config.items():
            lines.append(f"| {key} | {value} |")

        lines += [
            "",
            "## Metrics",
            "",
            "| metric | n | p50 | p95 | mean | unit |",
            "|---|---|---|---|---|---|",
        ]
        for name, stats in self.metrics.items():
            lines.append(
                f"| {name} | {stats['n']} | {stats['p50']:.4f} | "
                f"{stats['p95']:.4f} | {stats['mean']:.4f} | "
                f"{stats.get('unit', '')} |"
            )
        
        lines += ["", "## Environment", "", "| key | value |", "|---|---|"]
        for key, value in self.environment.items():
            lines.append(f"| {key} | {value} |")
        return chr(10).join(lines) + chr(10)

    def save(self, directory: str | Path, stem: str | None = None) -> tuple:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        base = stem or self.name.replace(" ", "-").lower()

        json_path = target / f"{base}.json"
        md_path = target / f"{base}.md"
        json_path.write_text(json.dumps(self.to_dict(), indent=2) + chr(10))
        md_path.write_text(self.to_markdown())
        return (json_path, md_path)

def run_benchmark(
    runtime,
    *,
    name: str,
    prompt: str,
    max_tokens: int = 8,
    requests: int = 12,
    warmup: int = 2,
) -> BenchmarkReport:
    # Run one benchmark and package the result.
    if requests < 1:
        raise ValueError("requests must be >= 1")
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")

    started = time.perf_counter()
    for _ in range(warmup):
        runtime.generate(prompt, max_tokens=1)

    ttfts, totals, itls = [], [], []
    tokens = 0
    prompt_tokens = 0

    for _ in range(requests):
        request_started = time.perf_counter()
        first = runtime.generate(prompt, max_tokens=1)
        ttft = time.perf_counter() - request_started

        rest = runtime.generate(prompt, max_tokens=max_tokens)
        total = time.perf_counter() - request_started

        prompt_tokens = int(first["prompt_tokens"])
        tokens += int(rest["new_tokens"])

        ttfts.append(ttft)
        totals.append(total)
        if max_tokens > 1:
            itls.append((total - ttft) / (max_tokens - 1))

    wall = time.perf_counter() - started

    def stats(samples, unit):
        if not samples:
            return {"n": 0, "p50": 0.0, "p95": 0.0, "mean": 0.0, "unit": unit}
        measured = summarise(name, samples).summary()
        measured["unit"] = unit
        return measured

    metrics = {
        "ttft": stats(ttfts, "s"),
        "itl": stats(itls, "s"),
        "total": stats(totals, "s"),
    }

    memory = snapshot()
    metrics["peak_memory"] = {
        "n": 1, "p50": memory.peak_gb, "p95": memory.peak_gb,
        "mean": memory.peak_gb, "unit": "GB",
    }

    config = {
        "model": str(getattr(runtime, "model_path", "unknown")),
        "prompt_tokens": prompt_tokens,
        "max_tokens": max_tokens,
        "requests": requests,
        "warmup": warmup,
        "tokens": tokens,
        "wall_seconds": round(wall, 4),
        "tokens_per_second": round(tokens / wall, 3) if wall else 0.0,
    }

    environment = {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
    }

    return BenchmarkReport(
        name=name,
        config=config,
        metrics=metrics,
        environment=environment,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def compare_reports(a: BenchmarkReport, b: BenchmarkReport) -> dict:
    # Deltas between two runs, with a flag for mismatched configuration.
    keys = ("prompt_tokens", "max_tokens", "requests")
    mismatched = [
        key for key in keys
        if a.config.get(key) != b.config.get(key)
    ]

    deltas = {}
    for metric, stats in a.metrics.items():
        if metric not in b.metrics:
            continue
        before = stats.get("p50", 0.0)
        after = b.metrics[metric].get("p50", 0.0)
        if before:
            deltas[metric] = {
                "before": before,
                "after": after,
                "change_percent": (after - before) / before * 100.0,
            }

    return {
        "comparable": not mismatched,
        "mismatched_keys": mismatched,
        "deltas": deltas,
    }