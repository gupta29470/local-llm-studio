from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

BYTES_PER_ELEMENT = {"fp32": 4, "fp16": 2, "bf16": 2}

@dataclass(frozen=True)
class MemorySnapshot:
    # The three numbers MLX reports, at one instant.

    active: int
    cache: int
    peak: int

    def __post_init__(self) -> None:
        for name in ("active", "cache", "peak"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
    
    @property
    def active_gb(self) -> float:
        return self.active / 1e9

    @property
    def cache_gb(self) -> float:
        return self.cache / 1e9

    @property
    def peak_gb(self) -> float:
        return self.peak / 1e9

    def summary(self) -> dict:
        return {
            "active": self.active,
            "cache": self.cache,
            "peak": self.peak,
            "active_gb": self.active_gb,
            "cache_gb": self.cache_gb,
            "peak_gb": self.peak_gb,
        }

def snapshot() -> MemorySnapshot:
    # Read the allocator's current numbers.
    return MemorySnapshot(
        active=mx.get_active_memory(),
        cache=mx.get_cache_memory(),
        peak=mx.get_peak_memory(),
    )

def kv_bytes_per_token(
    layers: int,
    kv_heads: int,
    head_dim: int,
    *,
    dtype: str = "bf16",
) -> int:
    # Bytes of KV cache consumed by one token.
    if layers < 1:
        raise ValueError("layers must be >= 1")
    if kv_heads < 1:
        raise ValueError("kv_heads must be >= 1")
    if head_dim < 1:
        raise ValueError("head_dim must be >= 1")
    if dtype not in BYTES_PER_ELEMENT:
        raise ValueError(f"unknown dtype {dtype!r}")

    return 2 * layers * kv_heads * head_dim * BYTES_PER_ELEMENT[dtype]

def kv_projection(context_lengths, *, bytes_per_token: int) -> list[dict]:
    # What each context length would cost in cache memory.
    if bytes_per_token < 1:
        raise ValueError("bytes_per_token must be >= 1")

    rows = []
    for length in context_lengths:
        if length < 0:
            raise ValueError("context lengths must be non-negative")
        total = length * bytes_per_token
        rows.append(
            {
                "tokens": int(length),
                "bytes": total,
                "gb": total / 1e9,
            }
        )
    return rows