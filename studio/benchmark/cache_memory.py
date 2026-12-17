from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from studio.inference.cached import cache_bytes

def measure_cache_curve(engine, lengths, *, token_id: int = 1) -> list[dict]:
    # Cache size after prefilling each sequence length.
    if not lengths:
        raise ValueError("lengths must not be empty")

    rows = []
    for length in lengths:
        if length < 1:
            raise ValueError("lengths must be >= 1")
        
        ids = [token_id] * length
        cache = engine.new_cache()
        logits = engine.forward(ids, cache)
        mx.eval(logits)

        size = cache_bytes(cache)
        rows.append(
            {
                "tokens": length,
                "bytes": size,
                "mb": size / 1e6,
                "bytes_per_token": size / length,
            }
        )

    return rows

def concurrency_budget(
    *,
    total_bytes: float,
    weight_bytes: float,
    cache_bytes_per_request: float,
    reserve_fraction: float = 0.5,
) -> dict:
    # How many concurrent requests fit, given a cache per request.
    if total_bytes <= 0:
        raise ValueError("total_bytes must be > 0")
    if weight_bytes < 0:
        raise ValueError("weight_bytes must be >= 0")
    if cache_bytes_per_request <= 0:
        raise ValueError("cache_bytes_per_request must be > 0")
    if not 0.0 < reserve_fraction <= 1.0:
        raise ValueError("reserve_fraction must be in (0, 1]")

    available = total_bytes - weight_bytes
    if available <= 0:
        return {
            "available_bytes": 0.0,
            "theoretical": 0,
            "practical": 0,
        }

    theoretical = int(available // cache_bytes_per_request)
    usable = available * reserve_fraction
    practical = int(usable // cache_bytes_per_request)

    return {
        "available_bytes": available,
        "usable_bytes": usable,
        "theoretical": theoretical,
        "practical": practical,
        "cache_bytes_per_request": cache_bytes_per_request,
    }
