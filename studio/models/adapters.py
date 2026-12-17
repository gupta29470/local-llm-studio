from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ADAPTER_FILE = "adapters.safetensors"
CONFIG_FILE = "adapter_config.json"
CARD_FILE = "adapter_card.json"
CARD_FORMAT = 1

def base_fingerprint(model_path: str | Path) -> str:
    # Cheap identity for a checkpoint: config bytes plus weight-file size.
    path = Path(model_path)
    digest = hashlib.sha256()
    digest.update((path / "config.json").read_bytes())
    weights = path / "model.safetensors"
    size = weights.stat().st_size if weights.exists() else 0
    digest.update(str(size).encode("utf-8"))
    return digest.hexdigest()[:16]

@dataclass(frozen=True)
class AdapterInfo:
    # One adapter on disk, plus whatever its card claims about it.

    name: str
    path: Path
    config: dict
    card: dict | None

    @property
    def rank(self) -> int:
        return int(self.config.get("rank", 0))
    
    @property
    def num_layers(self) -> int:
        return int(self.config.get("num_layers", 0))
    
    @property
    def trainable_params(self) -> int:
        return int(self.card.get("trainable_params", 0)) if self.card else 0

    @property
    def weights_bytes(self) -> int:
        weights = self.path / ADAPTER_FILE
        return weights.stat().st_size if weights.exists() else 0

    @property
    def base_fingerprint(self) -> str | None:
        return self.card.get("base_fingerprint") if self.card else None

def write_card(
    path: str | Path,
    *,
    base_path: str | Path,
    trainable_params: int,
) -> Path:
    # Record provenance next to the adapter files.
    target = Path(path)
    config = json.loads((target / CONFIG_FILE).read_text())
    card = {
        "name": target.name,
        "format": CARD_FORMAT,
        "base_fingerprint": base_fingerprint(base_path),
        "base_path": str(base_path),
        "rank": int(config.get("rank", 0)),
        "scale": float(config.get("scale", 0.0)),
        "num_layers": int(config.get("num_layers", 0)),
        "trainable_params": int(trainable_params),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (target / CARD_FILE).write_text(json.dumps(card, indent=2))
    return target / CARD_FILE

def adapter_info(path: str | Path) -> AdapterInfo:
    # Read one adapter directory.
    target = Path(path)
    config_file = target / CONFIG_FILE
    if not config_file.exists():
        raise ValueError(f"{target} has no {CONFIG_FILE}")
    config = json.loads(config_file.read_text())
    card_file = target / CARD_FILE
    card = json.loads(card_file.read_text()) if card_file.exists() else None
    return AdapterInfo(name=target.name, path=target, config=config, card=card)

def list_adapters(root: str | Path) -> list[AdapterInfo]:
    # Every adapter directory under root, sorted by name.
    base = Path(root)
    if not base.exists():
        return []
    found = []
    for child in sorted(base.iterdir()):
        if child.is_dir() and (child / CONFIG_FILE).exists():
            found.append(adapter_info(child))
    return found


def check_compatible(info: AdapterInfo, base_path: str | Path) -> list[str]:
    # Everything that would make loading this adapter wrong or unsafe.
    problems: list[str] = []

    if not (info.path / ADAPTER_FILE).exists():
        problems.append(f"missing {ADAPTER_FILE}")
    if info.card is None:
        problems.append(f"missing {CARD_FILE} (unknown provenance)")
    else:
        card_format = info.card.get("format")
        if card_format != CARD_FORMAT:
            problems.append(f"unsupported card format {card_format!r}")
        expected = base_fingerprint(base_path)
        if info.card.get("base_fingerprint") != expected:
            problems.append(
                f"base mismatch: adapter wants {info.card.get('base_fingerprint')}"
                f", local base is {expected}"
            )
    return problems