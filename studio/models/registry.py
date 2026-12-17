from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path

from studio.models.loader import kv_cache_bytes, read_spec

REQUIRED_FILES = ("config.json", "model.safetensors", "tokenizer.json")

@dataclass(frozen=True)
class ModelEntry:
    # One locally installed model.

    name: str
    path: Path
    spec: object
    weights_bytes: int
    missing: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return not self.missing

    @property
    def params(self) -> int:
        return self.spec.total_params

    @property
    def flops_per_token(self) -> int:
        return 2 * self.params

    def kv_bytes(self, seq_len: int) -> int:
        return kv_cache_bytes(self.spec, seq_len)


class ModelRegistry:
    # The set of models under one root directory.

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def entries(self) -> list[ModelEntry]:
        if not self.root.exists():
            return []
        
        found = []
        for child in sorted(self.root.iterdir()):
            if not child.is_dir() or not (child / "config.json").exists():
                continue
            missing = tuple(
                name for name in REQUIRED_FILES
                if not (child / name).exists()
            )
            weights = child / "model.safetensors"
            found.append(
                ModelEntry(
                    name=child.name,
                    path=child,
                    spec=read_spec(child),
                    weights_bytes=weights.stat().st_size if weights.exists() else 0,
                    missing=missing,
                )
            )
        return found

    def names(self) -> list[str]:
        return [entry.name for entry in self.entries()]

    def get(self, name: str) -> ModelEntry:
        entries = {entry.name: entry for entry in self.entries()}
        if name in entries:
            return entries[name]
        
        close = difflib.get_close_matches(name, list(entries), n=3)
        hint = f" did you mean {close}?" if close else ""
        raise KeyError(f"no model named {name!r} in {self.root}.{hint}")
    
    def default(self) -> ModelEntry:
        complete = [e for e in self.entries() if e.complete]
        if not complete:
            raise LookupError(f"no complete model in {self.root}")
        return max(complete, key=lambda e: (e.params, e.name))