"""
Local LLM Studio — structured logging.

Every component writes through `log()`, which does three things:

    1. prints a human line to stdout
    2. appends a JSON line to logs/studio.log
    3. keeps the last N entries in memory for the /logs endpoint

The in-memory ring exists so the interface can show what the server is doing
without reading a file, and so a user reporting "it froze" can paste the tail.

Levels are ordered: debug < info < warn < error. The /logs endpoint filters.
"""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
LOG_FILE = LOG_DIR / "studio.log"
MAX_ENTRIES = 2000

_RING: deque = deque(maxlen=MAX_ENTRIES)
COUNT = {"debug": 0, "info": 0, "warn": 0, "error": 0}


def log(level: str, event: str, **fields) -> dict:
    # One structured entry, printed, stored, and remembered.
    entry = {
        "ts": datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "level": level,
        "event": event,
    }
    entry.update({k: v for k, v in fields.items() if v is not None})

    _RING.append(entry)
    COUNT[level] = COUNT.get(level, 0) + 1

    shown = " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)
    print(f"[{entry['ts']}] {level:<5} {event:<22} {shown}", flush=True)

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
    except Exception:
        # Logging must never break a request.
        pass

    return entry


def debug(event: str, **fields) -> dict:
    return log("debug", event, **fields)


def info(event: str, **fields) -> dict:
    return log("info", event, **fields)


def warn(event: str, **fields) -> dict:
    return log("warn", event, **fields)


def error(event: str, **fields) -> dict:
    return log("error", event, **fields)


def tail(limit: int = 200, level: str | None = None) -> list:
    entries = list(_RING)
    if level:
        order = ["debug", "info", "warn", "error"]
        minimum = order.index(level) if level in order else 0
        entries = [e for e in entries if order.index(e["level"]) >= minimum]
    return entries[-limit:]


def summary() -> dict:
    return {
        "entries": len(_RING),
        "counts": dict(COUNT),
        "file": str(LOG_FILE),
    }
