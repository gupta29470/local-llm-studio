from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

@dataclass(frozen=True)
class Variant:
    # One model variant with what it costs and what it scores.

    name: str
    bits: int
    group_size: int
    bytes: int
    loss: float
    perplexity: float
    accuracy: float
    tokens: int

    @property
    def gb(self) -> float:
        return self.bytes / 1e9

def model_bytes(model) -> int:
    # Resident size of the live model, including scales and norms.
    import mlx.utils

    total = 0
    for _, array in mlx.utils.tree_flatten(model.parameters()):
        total += array.nbytes
    return total

def build_variant(model_path, bits: int, *, group_size: int = 64):
    # Load the checkpoint and re-pack it at a new width.
    import mlx.nn as nn
    from mlx_lm import load
    from mlx_lm.utils import dequantize_model

    model, tokenizer = load(model_path)
    if bits > 0:
        model = dequantize_model(model)
        nn.quantize(model, group_size=group_size, bits=bits)
    mx.eval(model.parameters())
    return model, tokenizer

def evaluate_variant(name: str, bits: int, model, encoded, *,
                     group_size: int = 64) -> Variant:
    # Measure one variant on an already-encoded dataset.
    from studio.evaluation.metrics import evaluate

    report = evaluate(model, encoded)
    return Variant(
        name=name,
        bits=bits,
        group_size=group_size,
        bytes=model_bytes(model),
        loss=report["loss"],
        perplexity=report["perplexity"],
        accuracy=report["accuracy"],
        tokens=report["tokens"],
    )

def format_table(variants: list[Variant]) -> str:
    # A fixed-width comparison table.
    if not variants:
        raise ValueError("nothing to compare")

    best = min(variants, key=lambda v: v.loss)
    lines = [
        f"  {'variant':<20} {'GB':>7} {'loss':>8} {'ppl':>10} "
        f"{'acc':>8} {'delta':>8}",
    ]
    for variant in variants:
        delta = variant.loss - best.loss
        lines.append(
            f"  {variant.name:<20} {variant.gb:>7.2f} {variant.loss:>8.3f} "
            f"{variant.perplexity:>10.2f} {variant.accuracy:>8.4f} "
            f"{delta:>+8.3f}"
        )
    return chr(10).join(lines)

def recommend(variants: list[Variant], tolerance: float = 0.05) -> Variant:
    # The smallest variant whose loss is within tolerance of the best.
    if not variants:
        raise ValueError("nothing to recommend")
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")

    best_loss = min(variant.loss for variant in variants)
    threshold = best_loss * (1.0 + tolerance)
    candidates = [v for v in variants if v.loss <= threshold]
    return min(candidates, key=lambda v: v.bytes)