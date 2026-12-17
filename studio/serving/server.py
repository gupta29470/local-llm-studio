from __future__ import annotations

import time
from enum import Enum
from pathlib import Path

class ServerState(str, Enum):
    # Where the server is in its life.

    STARTING = "starting"
    LOADING = "loading"
    READY = "ready"
    DRAINING = "draining"
    STOPPED = "stopped"

class ModelServer:
    # Owns a model from load to shutdown.

    def __init__(
        self,
        model_path: str | Path,
        adapter_path: str | Path | None = None,
        loader=None,
    ) -> None:
        self.model_path = Path(model_path)
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self._loader = loader
        self._runtime = None
        self._state = ServerState.STOPPED
        self._in_flight = 0
        self.counters = {
            "accepted": 0,
            "refused": 0,
            "failed": 0,
            "swaps": 0,
        }
        self.last_error: str | None = None

    # --- state ------------------------------------------------------------
    @property
    def state(self) -> ServerState:
        return self._state
    
    @property
    def ready(self) -> bool:
        return self._state is ServerState.READY

    @property
    def runtime(self):
        if self._runtime is None:
            raise RuntimeError("server has no model; call start() first")
        return self._runtime

    # --- lifecycle --------------------------------------------------------
    def _make_runtime(self):
        if self._loader is not None:
            return self._loader(self.model_path, self.adapter_path)
        from studio.serving.runtime import ModelRuntime

        return ModelRuntime(self.model_path, self.adapter_path)

    def start(self) -> float:
        # Load and warm up. Returns seconds spent.
        if self._state is not ServerState.STOPPED:
            return 0.0

        started = time.perf_counter()
        self._state = ServerState.STARTING
        try:
            self._state = ServerState.LOADING
            runtime = self._make_runtime()
            runtime.load()
            runtime.warmup()
        except Exception as exc:
            self.last_error = str(exc)
            self._state = ServerState.STOPPED
            self._runtime = None
            raise

        self._runtime = runtime
        self._state = ServerState.READY
        return time.perf_counter() - started

    def swap_adapter(self, adapter_path: str | Path | None) -> float:
        # Reload with a different adapter. Returns seconds spent.
        if self._state is not ServerState.READY:
            raise RuntimeError(
                f"cannot swap while {self._state.value}; call start() first"
            )
        
        started = time.perf_counter()
        self._state = ServerState.LOADING
        try:
            self._runtime = None
            self.adapter_path = (
                Path(adapter_path) if adapter_path else None
            )
            runtime = self._make_runtime()
            runtime.load()
            runtime.warmup()
        except Exception as exc:
            self.last_error = str(exc)
            self._state = ServerState.STOPPED
            self._runtime = None
            raise

        self._runtime = runtime
        self._state = ServerState.READY
        self.counters["swaps"] += 1
        return time.perf_counter() - started
    
    def shutdown(self, timeout: float = 5.0) -> float:
        # Drain in-flight work, then release the model.
        if self._state is ServerState.STOPPED:
            return 0.0

        started = time.perf_counter()
        self._state = ServerState.DRAINING

        deadline = started + max(timeout, 0.0)
        while self._in_flight > 0 and time.perf_counter() < deadline:
            time.sleep(0.005)

        if self._runtime is not None:
            self._runtime.unload()
        self._runtime = None
        self._state = ServerState.STOPPED
        return time.perf_counter() - started

    # --- serving ----------------------------------------------------------
    def handle(
        self,
        prompt: str,
        max_tokens: int = 16,
        temperature: float = 0.0,
    ) -> dict:
        # Serve one request, or refuse if not ready.
        if self._state is not ServerState.READY:
            self.counters["refused"] += 1
            raise RuntimeError(
                f"server is {self._state.value}, not ready"
            )
        self._in_flight += 1
        try:
            result = self.runtime.generate(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception:
            self.counters["failed"] += 1
            raise
        else:
            self.counters["accepted"] += 1
            return result
        finally:
            self._in_flight -= 1

    # --- telemetry --------------------------------------------------------
    def status(self) -> dict:
        payload = {
            "state": self._state.value,
            "ready": self.ready,
            "adapter": str(self.adapter_path) if self.adapter_path else None,
            "in_flight": self._in_flight,
            **self.counters,
        }
        if self.last_error:
            payload["last_error"] = self.last_error
        return payload