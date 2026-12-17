from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx

@dataclass
class RuntimeStats:
    # Lifetime counters for one runtime.

    loads: int = 0
    unloads: int = 0
    requests: int = 0
    new_tokens: int = 0
    prompt_tokens: int = 0
    generate_seconds: float = 0.0
    load_seconds: float = 0.0

    def record(self, result: dict) -> None:
        # Fold one generation result into the counters.
        self.requests += 1
        self.new_tokens += int(result.get("new_tokens", 0))
        self.prompt_tokens += int(result.get("prompt_tokens", 0))
        self.generate_seconds += float(result.get("total", 0.0))

    @property
    def tokens_per_second(self) -> float:
        if self.generate_seconds <= 0:
            return 0.0
        return self.new_tokens / self.generate_seconds

    @property
    def tokens_per_request(self) -> float:
        if self.requests == 0:
            return 0.0
        return self.new_tokens / self.requests

    def summary(self) -> dict:
        return {
            "loads": self.loads,
            "unloads": self.unloads,
            "requests": self.requests,
            "new_tokens": self.new_tokens,
            "prompt_tokens": self.prompt_tokens,
            "generate_seconds": self.generate_seconds,
            "load_seconds": self.load_seconds,
            "tokens_per_second": self.tokens_per_second,
            "tokens_per_request": self.tokens_per_request,
        }


class ModelRuntime:
    # Owns a model for the lifetime of a process.

    def __init__(
        self,
        model_path: str | Path,
        adapter_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.stats = RuntimeStats()
        self._engine = None
        self._warm = False

    # --- state ------------------------------------------------------------
    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    @property
    def is_warm(self) -> bool:
        return self._warm

    @property
    def engine(self):
        # The engine, loading it first if this is the first use.
        if self._engine is None:
            self.load()
        return self._engine

    # --- lifecycle --------------------------------------------------------
    def load(self) -> float:
        if self._engine is not None:
            return 0.0
        
        from studio.inference.engine import InferenceEngine

        started = time.perf_counter()
        self._engine = InferenceEngine(self.model_path, self.adapter_path)
        elapsed = time.perf_counter() - started

        self.stats.loads += 1
        self.stats.load_seconds += elapsed
        self._warm = False
        return elapsed

    def unload(self) -> float:
        if self._engine is None:
            return 0.0

        started = time.perf_counter()
        self._engine = None
        self._warm = False
        mx.clear_cache()
        elapsed = time.perf_counter() - started

        self.stats.unloads += 1
        return elapsed

    def warmup(self) -> float:
        # Load if needed, then run one tiny generation.
        started = time.perf_counter()
        if self._engine is None:
            self.load()
        self._engine.generate("hi", max_tokens=1, use_chat_template=True)
        self._warm = True
        return time.perf_counter() - started

    # --- serving ----------------------------------------------------------
    def generate(
        self,
        prompt: str,
        max_tokens: int = 16,
        temperature: float = 0.0,
    ) -> dict:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

        result = self.engine.generate(
            prompt, max_tokens=max_tokens, temperature=temperature
        )
        self.stats.record(result)
        return result

    # --- telemetry --------------------------------------------------------
    def memory(self) -> dict:
        return {
            "active": mx.get_active_memory(),
            "cache": mx.get_cache_memory(),
            "peak": mx.get_peak_memory(),
        }

    def report(self) -> dict:
        payload = self.stats.summary()
        payload["loaded"] = self.is_loaded
        payload["warm"] = self.is_warm
        payload["memory"] = self.memory()
        return payload