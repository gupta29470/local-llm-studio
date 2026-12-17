from __future__ import annotations

import time

import mlx.core as mx

DEFAULT_BYTES = 512 * 1024 * 1024

def measure_bandwidth(
    *,
    bytes_per_array: int = DEFAULT_BYTES,
    repeats: int = 5,
    dtype=mx.float32,
) -> dict:
    # Effective bandwidth for an add of two large arrays.
    if bytes_per_array < 1_000_000:
        raise ValueError("array too small to measure DRAM bandwidth")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    
    elements = bytes_per_array // dtype.size
    a = mx.ones((elements,), dtype=dtype)
    b = mx.ones((elements,), dtype=dtype)
    mx.eval(a, b)

    # Warm up: first pass allocates the output buffer.
    c = a + b
    mx.eval(c)
    del c

    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        out = a + b
        mx.eval(out)
        samples.append(time.perf_counter() - started)
        del out

    array_bytes = elements * dtype.size
    traffic = 3 * array_bytes

    samples.sort()
    best = samples[0]
    median = samples[len(samples) // 2]

    return {
        "array_bytes": array_bytes,
        "traffic_bytes": traffic,
        "repeats": repeats,
        "best_seconds": best,
        "median_seconds": median,
        "best_gb_per_second": traffic / best / 1e9,
        "median_gb_per_second": traffic / median / 1e9,
    }

def roofline(
    *,
    weight_bytes: float,
    bandwidth_gb_per_second: float,
) -> dict:
    # The decode floor implied by reading the weights once per token.
    if weight_bytes <= 0:
        raise ValueError("weight_bytes must be > 0")
    if bandwidth_gb_per_second <= 0:
        raise ValueError("bandwidth must be > 0")

    floor_seconds = weight_bytes / (bandwidth_gb_per_second * 1e9)
    return {
        "weight_bytes": weight_bytes,
        "bandwidth_gb_per_second": bandwidth_gb_per_second,
        "floor_seconds_per_token": floor_seconds,
        "ceiling_tokens_per_second": 1.0 / floor_seconds,
    }

def arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    # FLOP per byte, the x-axis of the roofline.
    if flops < 0:
        raise ValueError("flops must be >= 0")
    if bytes_moved <= 0:
        raise ValueError("bytes_moved must be > 0")
    return flops / bytes_moved