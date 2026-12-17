from __future__ import annotations

import time

def summarize_load(
    name: str,
    *,
    wall: float,
    requests: int,
    tokens: int,
    slots: int = 1,
) -> dict:
    # One comparable row for a load test.
    if wall <= 0:
        raise ValueError("wall must be > 0")
    if requests < 1:
        raise ValueError("requests must be >= 1")
    if tokens < 0:
        raise ValueError("tokens must be >= 0")
    if slots < 1:
        raise ValueError("slots must be >= 1")
    
    return {
        "name": name,
        "wall": wall,
        "requests": requests,
        "tokens": tokens,
        "slots": slots,
        "requests_per_second": requests / wall,
        "tokens_per_second": tokens / wall,
        "per_slot": (requests / wall) / slots,
    }


def run_sequential(engine, prompts, *, max_tokens: int = 4) -> dict:
    # One request at a time (lesson 42's baseline).
    if not prompts:
        raise ValueError("prompts must not be empty")

    started = time.perf_counter()
    tokens = 0
    for prompt in prompts:
        result = engine.generate(prompt, max_tokens=max_tokens)
        tokens += int(result["new_tokens"])

    return summarize_load(
        "sequential",
        wall=time.perf_counter() - started,
        requests=len(prompts),
        tokens=tokens,
        slots=1,
    )

def run_static(
    engine,
    prompts,
    *,
    max_tokens: int = 4,
    slots: int = 4,
) -> dict:
    # Fixed batches run to completion (lesson 44's batcher).
    from studio.inference.batching import generate_batched

    if not prompts:
        raise ValueError("prompts must not be empty")
    if slots < 1:
        raise ValueError("slots must be >= 1")

    started = time.perf_counter()
    tokens = 0
    for start in range(0, len(prompts), slots):
        chunk = prompts[start:start + slots]
        result = generate_batched(engine, chunk, max_tokens=max_tokens)
        tokens += int(result["new_tokens"])

    return summarize_load(
        "static",
        wall=time.perf_counter() - started,
        requests=len(prompts),
        tokens=tokens,
        slots=slots,
    )

def run_continuous(
    model,
    tokenizer,
    prompts,
    *,
    max_tokens: int = 4,
    slots: int = 4,
) -> dict:
    # Drive mlx-lm's continuous batcher over the same requests.
    from mlx_lm.generate import BatchGenerator

    if not prompts:
        raise ValueError("prompts must not be empty")
    if slots < 1:
        raise ValueError("slots must be >= 1")

    encoded = [
        tokenizer.encode(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
        )
        for prompt in prompts
    ]

    generator = BatchGenerator(
        model,
        max_tokens=max_tokens,
        completion_batch_size=slots,
        prefill_batch_size=slots,
    )

    started = time.perf_counter()
    generator.insert(encoded, max_tokens=[max_tokens] * len(encoded))
    tokens = 0
    while True:
        prompt_responses, generation_responses = generator.next()
        tokens += len(generation_responses)
        if not prompt_responses and not generation_responses:
            break

    return summarize_load(
        "continuous",
        wall=time.perf_counter() - started,
        requests=len(prompts),
        tokens=tokens,
        slots=slots,
    )

def format_rows(rows) -> str:
    # Fixed-width comparison of load results.
    if not rows:
        raise ValueError("nothing to compare")

    lines = [
        f"  {'server':<12} {'wall':>8} {'req/s':>8} {'tok/s':>8} "
        f"{'per slot':>9}",
    ]
    for row in rows:
        lines.append(
            f"  {row['name']:<12} {row['wall']:>7.2f}s "
            f"{row['requests_per_second']:>8.2f} "
            f"{row['tokens_per_second']:>8.1f} "
            f"{row['per_slot']:>9.2f}"
        )
    return chr(10).join(lines)