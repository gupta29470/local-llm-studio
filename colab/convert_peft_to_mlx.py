#!/usr/bin/env python3
"""Convert a PEFT LoRA adapter for Gemma 4 into the MLX adapter format.

The training notebook targets the last eight language layers (34-41) and the
same linear leaves that the local MLX trainer converts. PEFT stores tensors as
lora_A (rank, in) and lora_B (out, rank); MLX expects lora_a (in, rank) and
lora_b (rank, out). This script also maps PEFT's module path back to the MLX
path used by this repository.

PEFT multiplies each update by lora_alpha / r (or lora_alpha / sqrt(r) for
rsLoRA), while MLX's LoRA layer multiplies directly by its configured `scale`.
The exported MLX config therefore stores that ratio, not lora_alpha itself.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from safetensors.torch import load_file, save_file

DEFAULT_TARGET_LAYERS = list(range(34, 42))
LORA_KEY_RE = re.compile(
    r"(?:^|\.)layers\.(?P<layer>\d+)\.(?P<rest>.+?)"
    r"\.lora_(?P<which>[AB])(?:\.default)?\.weight$"
)


def convert_state_dict(
    state: dict,
    *,
    target_layers: list[int] | None = None,
) -> dict:
    target = set(target_layers) if target_layers else None
    converted = {}
    for key, tensor in state.items():
        match = LORA_KEY_RE.search(key)
        if match is None:
            continue
        layer = int(match.group("layer"))
        if target is not None and layer not in target:
            continue
        module = match.group("rest")
        which = match.group("which").lower()
        out_key = f"language_model.model.layers.{layer}.{module}.lora_{which}"
        # PEFT lora_A is (rank, in); MLX lora_a is (in, rank). Likewise B.
        converted[out_key] = tensor.T.contiguous()
    return converted


def _read_peft_config(peft_dir: Path) -> dict:
    path = peft_dir / "adapter_config.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def convert(
    peft_dir: str | Path,
    out_dir: str | Path,
    *,
    iters: int = 5000,
    max_seq_len: int = 8192,
    batch_size: int = 1,
    learning_rate: float = 1e-5,
    seed: int = 0,
) -> dict:
    peft_dir = Path(peft_dir)
    out_dir = Path(out_dir)
    weights_path = peft_dir / "adapter_model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"no PEFT weights at {weights_path}")

    peft_config = _read_peft_config(peft_dir)
    rank = int(peft_config.get("r", 8))
    alpha = float(peft_config.get("lora_alpha", 20))
    use_rslora = bool(peft_config.get("use_rslora", False))
    if rank < 1:
        raise ValueError(f"invalid LoRA rank: {rank}")
    scale = alpha / (math.sqrt(rank) if use_rslora else rank)
    target_layers = peft_config.get("layers_to_transform")
    if not isinstance(target_layers, list):
        target_layers = DEFAULT_TARGET_LAYERS
    target_layers = [int(layer) for layer in target_layers]

    state = load_file(str(weights_path))
    converted = convert_state_dict(state, target_layers=target_layers)
    if not converted:
        raise ValueError(
            "no PEFT LoRA keys matched the expected Gemma 4 pattern; "
            f"first keys: {list(state)[:5]}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(converted, str(out_dir / "adapters.safetensors"))
    config = {
        "rank": rank,
        "scale": scale,
        "dropout": 0.0,
        "num_layers": len(target_layers),
        "learning_rate": learning_rate,
        "iters": max(1, int(iters)),
        "batch_size": max(1, int(batch_size)),
        "max_seq_len": int(max_seq_len),
        "seed": int(seed),
        "lora_parameters": {
            "rank": rank,
            "scale": scale,
            "dropout": 0.0,
        },
        "fine_tune_type": "lora",
    }
    (out_dir / "adapter_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "keys": len(converted),
        "layers": sorted(target_layers),
        "rank": rank,
        "alpha": alpha,
        "scale": scale,
        "output": str(out_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peft-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--iters", type=int, default=5000)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    summary = convert(
        args.peft_dir,
        args.out_dir,
        iters=args.iters,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
