from __future__ import annotations

from dataclasses import dataclass, field

@dataclass(frozen=True)
class StrategyResult:
    # One strategy's numbers on one workload.

    name: str
    requests: int
    prompt_tokens: int
    new_tokens: int
    ttft_seconds: tuple[float, ...]
    total_seconds: tuple[float, ...]
    memory_bytes: int
    hits: int = 0
    misses: int = 0

    def __post_init__(self) -> None:
        if self.requests < 1:
            raise ValueError("requests must be >= 1")
        if len(self.ttft_seconds) != self.requests:
            raise ValueError("one TTFT per request is required")
        if len(self.total_seconds) != self.requests:
            raise ValueError("one total per request is required")

    def _stats(self, samples) -> dict:
        ordered = sorted(samples)
        count = len(ordered)
        return {
            "mean": sum(ordered) / count,
            "p50": ordered[count // 2],
            "p95": ordered[min(count - 1, int(0.95 * count))],
            "max": ordered[-1],
        }

    @property
    def ttft(self) -> dict:
        return self._stats(self.ttft_seconds)

    @property
    def total(self) -> dict:
        return self._stats(self.total_seconds)

    @property
    def tokens_per_second(self) -> float:
        elapsed = sum(self.total_seconds)
        return self.new_tokens / elapsed if elapsed else 0.0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.requests if self.requests else 0.0

    def summary(self) -> dict:
        return {
            "name": self.name,
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "new_tokens": self.new_tokens,
            "ttft_mean": self.ttft["mean"],
            "ttft_p50": self.ttft["p50"],
            "ttft_p95": self.ttft["p95"],
            "total_mean": self.total["mean"],
            "tokens_per_second": self.tokens_per_second,
            "memory_mb": self.memory_bytes / 1e6,
            "hit_rate": self.hit_rate,
        }

def benchmark_uncached(engine, prompts, *, max_tokens: int = 8) -> StrategyResult:
    import time

    ttfts, totals = [], []
    prompt_tokens = 0
    for prompt in prompts:
        started = time.perf_counter()
        result = engine.generate(prompt, max_tokens=max_tokens,
                                 use_chat_template=False)
        ttfts.append(result["ttft"])
        totals.append(time.perf_counter() - started)
        prompt_tokens = result["prompt_tokens"]

    return StrategyResult(
        name="A uncached",
        requests=len(prompts),
        prompt_tokens=prompt_tokens,
        new_tokens=len(prompts) * max_tokens,
        ttft_seconds=tuple(ttfts),
        total_seconds=tuple(totals),
        memory_bytes=0,
    )

def benchmark_cached(engine, prompts, *, max_tokens: int = 8) -> StrategyResult:
    from studio.inference.cached import cache_bytes

    ttfts, totals = [], []
    memory = 0
    prompt_tokens = 0
    for prompt in prompts:
        result = engine.generate(prompt, max_tokens=max_tokens,
                                 use_chat_template=False)
        ttfts.append(result["ttft"])
        totals.append(result["total"])
        memory = max(memory, cache_bytes(result["cache"]))
        prompt_tokens = result["prompt_tokens"]

    return StrategyResult(
        name="B per-request cache",
        requests=len(prompts),
        prompt_tokens=prompt_tokens,
        new_tokens=len(prompts) * max_tokens,
        ttft_seconds=tuple(ttfts),
        total_seconds=tuple(totals),
        memory_bytes=memory,
    )

def benchmark_prefix(engine, prompts, *, max_tokens: int = 8,
                     system_prompt: str = "") -> StrategyResult:
    from studio.inference.prefix_cache import PrefixCache

    import time

    pool = PrefixCache(engine, max_entries=4)
    ttfts, totals = [], []
    prompt_tokens = 0
    for prompt in prompts:
        started = time.perf_counter()
        result = pool.generate(prompt, max_tokens=max_tokens,
                               prefix=system_prompt)
        ttfts.append(result["ttft"])
        totals.append(time.perf_counter() - started)
        prompt_tokens = result["prompt_tokens"]

    stats = pool.stats()
    return StrategyResult(
        name="C prefix reuse",
        requests=len(prompts),
        prompt_tokens=prompt_tokens,
        new_tokens=len(prompts) * max_tokens,
        ttft_seconds=tuple(ttfts),
        total_seconds=tuple(totals),
        memory_bytes=0,
        hits=stats["hits"],
        misses=stats["misses"],
    )

def format_table(results) -> str:
    # Fixed-width comparison of strategies.
    if not results:
        raise ValueError("nothing to compare")

    lines = [
        f"  {'strategy':<22} {'TTFT p50':>9} {'TTFT p95':>9} "
        f"{'tok/s':>7} {'hit':>5}",
    ]
    for result in results:
        lines.append(
            f"  {result.name:<22} "
            f"{result.ttft['p50'] * 1e3:>8.0f}ms "
            f"{result.ttft['p95'] * 1e3:>8.0f}ms "
            f"{result.tokens_per_second:>7.2f} "
            f"{result.hit_rate:>4.0%}"
        )
    return chr(10).join(lines)