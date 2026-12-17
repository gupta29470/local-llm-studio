from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

ENV_VAR = "MTL_CAPTURE_ENABLED"

def capture_available() -> bool:
    # Metal capture needs the variable set before the device exists.
    return os.environ.get(ENV_VAR, "") not in ("", "0")

@dataclass(frozen=True)
class CaptureResult:
    # What one capture produced.

    path: Path
    size_bytes: int
    seconds: float
    available: bool

    @property
    def size_gb(self) -> float:
        return self.size_bytes / 1e9

    def summary(self) -> dict:
        return {
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "size_gb": self.size_gb,
            "seconds": self.seconds,
            "available": self.available,
        }

def trace_size_bytes(path: str | Path) -> int:
    # Total size of a .gputrace directory tree.
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"no capture at {target}")
    if target.is_file():
        return target.stat().st_size
    
    total = 0
    for root, _, files in os.walk(target):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except FileNotFoundError:
                continue
    return total

def capture(path: str | Path, fn) -> CaptureResult:
    # Run fn while recording a Metal trace.
    if not capture_available():
        raise RuntimeError(
            f"{ENV_VAR}=1 must be set BEFORE mlx is imported; "
            "restart the process with it in the environment"
        )

    target = Path(path)
    if target.exists():
        raise FileExistsError(f"{target} already exists")

    target.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    mx.metal.start_capture(str(target))
    try:
        fn()
    finally:
        mx.metal.stop_capture()
    elapsed = time.perf_counter() - started

    if not target.exists():
        raise RuntimeError("capture produced no output")

    return CaptureResult(
        path=target,
        size_bytes=trace_size_bytes(target),
        seconds=elapsed,
        available=True,
    )

def remove_trace(path: str | Path) -> bool:
    # Delete a capture. Returns True if something was removed.
    target = Path(path)
    if not target.exists():
        return False
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    return True
