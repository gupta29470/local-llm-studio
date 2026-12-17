from __future__ import annotations

from pathlib import Path

from studio.models.registry import ModelRegistry

class Studio:
    # The application: one model, one runtime, one place to call.

    def __init__(
        self,
        models_root: str | Path,
        adapter_path: str | Path | None = None,
    ) -> None:
        self.models_root = Path(models_root)
        self.registry = ModelRegistry(self.models_root)
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.selected: str | None = None
        self._engine = None
        self._pool = None
        self.requests = 0
        self.new_tokens = 0
        self.load_seconds = 0.0
    
    # --- models -----------------------------------------------------------
    def models(self) -> list:
        return [
            {
                "name": entry.name,
                "path": str(entry.path),
                "complete": entry.complete,
            }
            for entry in self.registry.entries()
        ]
    
    def select(self, name: str | None = None) -> str:
        if name is None:
            entry = self.registry.default()
            if entry is None:
                raise RuntimeError(
                    f"no complete model under {self.models_root}"
                )
        else:
            entry = self.registry.get(name)
        
        if not entry.complete:
            raise RuntimeError(f"{entry.name} is incomplete")
        
        if self.selected != entry.name:
            self._release()
        
        self.selected = entry.name
        self._model_path = entry.path
        return entry.name
    
    # --- lifecycle --------------------------------------------------------
    def load(self):
        if self._engine is not None:
            return self._engine

        if self.selected is None:
            self.select()
        
        import time

        from studio.inference.cached import CachedEngine
        from studio.inference.prefix_cache import PrefixCache

        started = time.perf_counter()
        self._engine = CachedEngine(self._model_path, self.adapter_path)
        self._engine.generate("warmup", max_tokens=1)
        self.load_seconds = time.perf_counter() - started

        self._pool = PrefixCache(self._engine, max_entries=4)
        return self._engine

    def unload(self) -> None:
        self._release()
    
    def _release(self) -> None:
        import mlx.core as mx

        self._engine = None
        self._pool = None
        self._pool = None
        mx.clear_cache()

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    @property
    def engine(self):
        # The resident engine, loading on first use.
        #
        # Exposed so a caller that needs sampling controls the facade does not
        # provide (lesson 49's playground) can drive the model directly instead
        # of duplicating the loading logic.
        if self._engine is None:
            self.load()
        return self._engine

    # --- generation -------------------------------------------------------
    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 32,
        temperature: float = 0.0,
        system_prompt: str = "",
    ) -> dict:
        from studio.inference.settings import GenerationSettings

        if not prompt:
            raise ValueError("prompt must not be empty")

        settings = GenerationSettings(
            max_tokens=max_tokens, temperature=temperature
        )

        if not self.loaded:
            self.load()

        result = self._pool.generate(
            prompt,
            max_tokens=settings.max_tokens,
            prefix=system_prompt or None,
        )

        self.requests += 1
        self.new_tokens += int(result["new_tokens"])

        return {
            "text": result["text"],
            "model": self.selected,
            "prompt_tokens": result["prompt_tokens"],
            "new_tokens": result["new_tokens"],
            "ttft": result["ttft"],
            "cached_tokens": result["cached_tokens"],
        }

    # --- telemetry --------------------------------------------------------
    def stats(self) -> dict:
        payload = {
            "model": self.selected,
            "loaded": self.loaded,
            "models_available": len(self.registry.entries()),
            "requests": self.requests,
            "new_tokens": self.new_tokens,
        }
        if self._engine is not None:
            from studio.benchmark.memory import snapshot

            memory = snapshot()
            payload["memory"] = {
                "active_gb": memory.active_gb,
                "peak_gb": memory.peak_gb,
                "cache_gb": memory.cache_gb,
            }
            payload["load_seconds"] = self.load_seconds
        if self._pool is not None:
            payload["prefix_cache"] = self._pool.stats()
        return payload