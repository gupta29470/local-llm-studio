from __future__ import annotations

import time

import mlx.core as mx
from mlx_lm.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    make_prompt_cache,
)

def batch_cache(model, batch_size: int, left_padding=None) -> list:
    # One cache slot per request, matching the model's layer types.
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    if left_padding is None:
        padding = [0] * batch_size
    else:
        padding = list(left_padding)
        if len(padding) != batch_size:
            raise ValueError("left_padding must have one entry per row")
        if any(value < 0 for value in padding):
            raise ValueError("left_padding entries must be >= 0")

    template = make_prompt_cache(model)
    cache = []
    for entry in template:
        if type(entry).__name__ == "RotatingKVCache":
            cache.append(BatchRotatingKVCache(entry.max_size, list(padding)))
        else:
            cache.append(BatchKVCache(list(padding)))
    return cache

def generate_batched(
    engine,
    prompts,
    *,
    max_tokens: int = 8,
    use_chat_template: bool = True,
) -> dict:
    # Prefill and decode several prompts in one pass per step.
    if not prompts:
        raise ValueError("prompts must not be empty")
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")

    bos = engine.tokenizer.bos_token_id
    sequences = [
        engine.encode(engine.chat_prompt(p) if use_chat_template else p)
        for p in prompts
    ]
    width = max(len(seq) for seq in sequences)

    padded, left_padding = [], []
    for seq in sequences:
        pad = width - len(seq)
        padded.append([bos] * pad + seq)
        left_padding.append(pad)

    cache = batch_cache(engine.model, len(prompts), left_padding)
    
    started = time.perf_counter()
    logits = engine.model(mx.array(padded), cache=cache)
    mx.eval(logits)
    prefill = time.perf_counter() - started

    generated = [[int(mx.argmax(logits[row, -1]))] for row in range(len(prompts))]
    finished = [False] * len(prompts)

    step_times = []
    for _ in range(max_tokens - 1):
        if all(finished):
            break
        column = mx.array([[tokens[-1]] for tokens in generated])
        step_started = time.perf_counter()
        logits = engine.model(column, cache=cache)
        mx.eval(logits)
        step_times.append(time.perf_counter() - step_started)

        for row in range(len(prompts)):
            if finished[row]:
                continue
            token = int(mx.argmax(logits[row, -1]))
            if token == engine.tokenizer.eos_token_id:
                finished[row] = True
                continue
            generated[row].append(token)

    return {
        "batch_size": len(prompts),
        "prompt_tokens": [len(seq) for seq in sequences],
        "width": width,
        "prefill_seconds": prefill,
        "step_times": step_times,
        "generated": [engine.decode(tokens) for tokens in generated],
        "new_tokens": sum(len(tokens) for tokens in generated),
        "total": prefill + sum(step_times),
    }

def per_request_cost(result) -> dict:
    # What one request cost inside the batch.
    batch = result["batch_size"]
    total = result["total"]
    return {
        "batch_size": batch,
        "total": total,
        "per_request_total": total / batch,
        "per_request_prefill": result["prefill_seconds"] / batch,
        "step_ms": (sum(result["step_times"]) / len(result["step_times"]) * 1e3)
        if result["step_times"] else 0.0,
        "throughput": batch / total if total else 0.0,
    }