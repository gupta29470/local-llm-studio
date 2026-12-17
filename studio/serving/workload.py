from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    # One unit of work with a stable identity.

    id: int
    prompt: str
    max_tokens: int = 8

    def __post_init__(self) -> None:
        if self.id < 0:
            raise ValueError("id must be >= 0")
        if not self.prompt:
            raise ValueError("prompt must not be empty")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

def make_workload(
    count: int,
    *,
    system_prompt: str = "",
    questions=None,
    max_tokens: int = 8,
) -> list[Request]:
    # A repeatable batch of requests sharing an optional prefix.
    if count < 1:
        raise ValueError("count must be >= 1")
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")

    default_questions = [
        "What is your return policy?",
        "Do you ship internationally?",
        "Is the warranty included?",
        "How long does delivery take?",
        "Can I cancel an order?",
        "Do you accept cash on delivery?",
    ]

    if questions is None:
        pool = default_questions
    else:
        pool = list(questions)
        if not pool:
            raise ValueError("questions must not be empty")

    requests = []
    for index in range(count):
        question = pool[index % len(pool)]
        prompt = f"{system_prompt}{question}" if system_prompt else question
        requests.append(
            Request(id=index, prompt=prompt, max_tokens=max_tokens)
        )
    return requests

def summarize(
    lens: list[float],
    *,
    total_wall: float,
    generating_seconds: float | None = None,
    tokens: int = 0,
) -> dict:
    # The metrics every Phase 8 lesson reports.
    if not lens:
        raise ValueError("latencies must not be empty")
    if total_wall <= 0:
        raise ValueError("total_wall must be > 0")
    if any(value < 0 for value in lens):
        raise ValueError("latencies must be non-negative")

    ordered = sorted(lens)
    count = len(ordered)
    generating = (
        generating_seconds if generating_seconds is not None
        else sum(ordered)
    )

    return {
        "requests": count,
        "total_wall": total_wall,
        "generating_seconds": generating,
        "mean_latency": sum(ordered) / count,
        "p50_latency": ordered[count // 2],
        "p95_latency": ordered[min(count - 1, int(0.95 * count))],
        "max_latency": ordered[-1],
        "requests_per_second": count / total_wall,
        "tokens_per_second": tokens / generating if generating else 0.0,
        "concurrency": 1,
    }

    