from __future__ import annotations

import mlx.core as mx

DTYPE_SPECS = {
    "fp32": {"dtype": mx.float32, "exponent_bits": 8, "mantissa_bits": 23},
    "fp16": {"dtype": mx.float16, "exponent_bits": 5, "mantissa_bits": 10},
    "bf16": {"dtype": mx.bfloat16, "exponent_bits": 8, "mantissa_bits": 7},
}

INT_BITS = {"int8": 8, "int4": 4}

def dtype_table() -> list[dict]:
    # Measured properties of every float format we care about.
    rows = []
    for name, spec in DTYPE_SPECS.items():
        info = mx.finfo(spec["dtype"])
        rows.append(
            {
                "name": name,
                "bits": info.bits,
                "exponent_bits": spec["exponent_bits"],
                "mantissa_bits": spec["mantissa_bits"],
                "max": float(info.max),
                "smallest_normal": float(info.smallest_normal),
                "eps": float(info.eps),
            }
        )
    return rows

def bytes_for(params: int, dtype: str) -> int:
    # Exact byte cost without scale overhead.
    if dtype in DTYPE_SPECS:
        return params * DTYPE_SPECS[dtype]["dtype"].size
    if dtype in INT_BITS:
        return params * INT_BITS[dtype] // 8
    raise ValueError(f"unknown dtype {dtype!r}")

def cast_report(values, dtype_name: str) -> dict:
    # What casting a tensor to a format actually costs.
    if dtype_name not in DTYPE_SPECS:
        raise ValueError(f"unknown float dtype {dtype_name!r}")

    source = mx.array(values, dtype=mx.float32)
    target = source.astype(DTYPE_SPECS[dtype_name]["dtype"])
    back = target.astype(mx.float32)

    diff = mx.abs(back - source)
    overflows = int(mx.sum(mx.isinf(target)).item())

    return {
        "dtype": dtype_name,
        "count": int(source.size),
        "max_abs_error": float(mx.max(diff).item()) if source.size else 0.0,
        "max_rel_error": float(
            mx.max(diff / mx.maximum(mx.abs(source), 1e-30)).item()
        ) if source.size else 0.0,
        "overflows": overflows,
        "max_representable": float(mx.finfo(DTYPE_SPECS[dtype_name]["dtype"]).max),
    }