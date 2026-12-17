from __future__ import annotations

QUANTIZABLE = ("KVCache", "QuantizedKVCache")
UNSUPPORTED = ("RotatingKVCache", "BatchRotatingKVCache")

def support_report(cache) -> dict:
    # Which entries could be quantized, by type.
    by_type: dict[str, dict] = {}
    for entry in cache:
        name = type(entry).__name__
        bucket = by_type.setdefault(
            name, {"entries": 0, "bytes": 0, "supported": name in QUANTIZABLE}
        )
        bucket["entries"] += 1
        bucket["bytes"] += getattr(entry, "nbytes", 0)

    supported_bytes = sum(
        bucket["bytes"] for bucket in by_type.values() if bucket["supported"]
    )
    total_bytes = sum(bucket["bytes"] for bucket in by_type.values())

    return {
        "by_type": by_type,
        "total_bytes": total_bytes,
        "supported_bytes": supported_bytes,
        "supported_fraction": (supported_bytes / total_bytes)
        if total_bytes
        else 0.0,
        "fully_supported": total_bytes > 0 and supported_bytes == total_bytes,
    }

def attempt_quantize(cache, *, bits: int = 8, group_size: int = 64) -> dict:
    # Try to quantize every entry, reporting what failed and why.
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")

    converted = []
    failures: list[dict] = []

    for index, entry in enumerate(cache):
        name = type(entry).__name__
        if name not in QUANTIZABLE:
            failures.append(
                {"index": index, "type": name, "error": "unsupported type"}
            )
            continue
        try:
            converted.append(
                entry.to_quantized(group_size=group_size, bits=bits)
            )
        except Exception as exc:
            failures.append(
                {"index": index, "type": name, "error": str(exc)[:80]}
            )

    return {
        "converted": converted,
        "failures": failures,
        "complete": not failures and len(converted) == len(cache),
    }

def projected_savings(
    *,
    total_bytes: int,
    supported_bytes: int,
    bits: int,
) -> dict:
    # What quantizing only the supported portion would save.
    if total_bytes <= 0:
        raise ValueError("total_bytes must be > 0")
    if not 0 <= supported_bytes <= total_bytes:
        raise ValueError("supported_bytes must be within total_bytes")
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")

    factor = bits / 16.0
    supported_after = int(supported_bytes * factor)
    after = total_bytes - supported_bytes + supported_after
    saved = total_bytes - after

    return {
        "total_bytes": total_bytes,
        "after_bytes": after,
        "saved_bytes": saved,
        "saved_fraction": saved / total_bytes,
        "ratio": total_bytes / after if after else 0.0,
        "if_fully_quantized": int(total_bytes * factor),
    }