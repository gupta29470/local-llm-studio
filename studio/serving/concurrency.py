from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx

def run_concurrent(generate, requests, *, workers: int = 1,
                   use_streams: bool = True) -> dict:
    # Serve a request list with `workers` threads in flight.
    if not requests:
        raise ValueError("requests must not be empty")
    if workers < 1:
        raise ValueError("workers must be >= 1")

    latencies: list[float] = []

    def one(request) -> None:
        if use_streams and workers > 1:
            # MLX's default stream is not safe across threads: concurrent
            # forwards on it fail with "Command buffer execution failed".
            # A stream per call keeps each thread's work on its own queue.
            with mx.stream(mx.new_stream(mx.gpu)):
                started = time.perf_counter()
                generate(request)
                latencies.append(time.perf_counter() - started)
            return

        started = time.perf_counter()
        generate(request)
        latencies.append(time.perf_counter() - started)

    started = time.perf_counter()
    if workers == 1:
        for request in requests:
            one(request)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, requests))
    wall = time.perf_counter() - started

    ordered = sorted(latencies)
    count = len(ordered)
    return {
        "workers": workers,
        "requests": count,
        "wall": wall,
        "throughput": count / wall if wall else 0.0,
        "mean_latency": sum(ordered) / count,
        "p50_latency": ordered[count // 2],
        "p95_latency": ordered[min(count - 1, int(0.95 * count))],
        "max_latency": ordered[-1],
        "in_flight": (count / wall) * (sum(ordered) / count) if wall else 0.0,
    }

def sweep(generate, requests, *, worker_counts=(1, 2, 4, 8)) -> list[dict]:
    # One row per worker count, in the order given.
    if not worker_counts:
        raise ValueError("worker_counts must not be empty")
    if any(count < 1 for count in worker_counts):
        raise ValueError("every worker count must be >= 1")

    rows = []
    for workers in worker_counts:
        rows.append(run_concurrent(generate, requests, workers=workers))
    return rows

def table(rows) -> str:
    # Fixed-width comparison of a sweep.
    if not rows:
        raise ValueError("nothing to tabulate")

    baseline = rows[0]["wall"]
    lines = [
        f"  {'workers':>7} {'wall':>8} {'req/s':>8} {'mean lat':>10} "
        f"{'p95 lat':>10} {'speedup':>8}",
    ]
    for row in rows:
        speedup = baseline / row["wall"] if row["wall"] else 0.0
        lines.append(
            f"  {row['workers']:>7} {row['wall']:>7.2f}s "
            f"{row['throughput']:>8.2f} "
            f"{row['mean_latency'] * 1e3:>9.0f}ms "
            f"{row['p95_latency'] * 1e3:>9.0f}ms "
            f"{speedup:>7.2f}x"
        )
    return chr(10).join(lines)