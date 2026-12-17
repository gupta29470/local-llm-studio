from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

VALID_BITS = (2, 4, 6, 8)
VALID_GROUPS = (16, 32, 64, 128)

@dataclass(frozen=True)
class QuantConfig:
    # Everything that decides memory and error.

    bits: int = 4
    group_size: int = 64

    def __post_init__(self) -> None:
        if self.bits not in VALID_BITS:
            raise ValueError(f"bits must be one of {VALID_BITS}, got {self.bits}")
        if self.group_size not in VALID_GROUPS:
            raise ValueError(
                f"group_size must be one of {VALID_GROUPS}, "
                f"got {self.group_size}"
            )

    @property
    def bytes_per_param(self) -> float:
        scale_overhead = 2 * 2 / self.group_size
        return self.bits / 8 + scale_overhead

def quantized_size_bytes(params: int, config: QuantConfig) -> int:
    # Exact size including scale and bias tensors.
    if params % config.group_size != 0:
        raise ValueError(
            f"{params} params do not divide by group size {config.group_size}"
        )
    groups = params // config.group_size
    return params * config.bits // 8 + groups * 4

def quantize_module(module, config: QuantConfig):
    # Replace nn.Linear layers with packed integer versions.
    def predicate(path, layer):
        return isinstance(layer, nn.Linear)
    
    nn.quantize(
        module,
        group_size=config.group_size,
        bits=config.bits,
        class_predicate=predicate,
    )
    return module

def roundtrip_report(weights, config: QuantConfig) -> dict:
    # Quantise then dequantise one matrix and measure what moved.
    source = mx.array(weights, dtype=mx.float32)
    packed, scales, biases = mx.quantize(
        source, group_size=config.group_size, bits=config.bits
    )
    restored = mx.dequantize(
        packed, scales, biases,
        group_size=config.group_size, bits=config.bits,
    )

    diff = mx.abs(restored - source)
    stored = packed.nbytes + scales.nbytes + biases.nbytes
    return {
        "bits": config.bits,
        "group_size": config.group_size,
        "bytes": stored,
        "float_bytes": source.nbytes,
        "max_abs_error": float(mx.max(diff).item()),
        "mean_rel_error": float(
            mx.mean(diff).item() / max(mx.mean(mx.abs(source)).item(), 1e-30)
        ),
    }
    
def quantization_report(model) -> dict:
    # What is packed and what is still float in a loaded model.
    import mlx.utils

    counts: dict[str, int] = {}
    for _, array in mlx.utils.tree_flatten(model.parameters()):
        key = str(array.dtype)
        counts[key] = counts.get(key, 0) + 1
    return counts