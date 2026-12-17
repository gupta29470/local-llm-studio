from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

NEG_INF = -float("inf")

@dataclass(frozen=True)
class GenerationSettings:
    # Every knob that changes what comes out of the model.

    max_tokens: int = 64
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0
    seed: int | None = None
    stop: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")
        if self.temperature < 0.0:
            raise ValueError(
                f"temperature must be >= 0, got {self.temperature}"
            )
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1 or None, got {self.top_k}")
        if self.top_p is not None and not 0.0 < self.top_p <= 1.0:
            raise ValueError(
                f"top_p must be in (0, 1] or None, got {self.top_p}"
            )
        if self.repetition_penalty <= 0.0:
            raise ValueError(
                f"repetition_penalty must be > 0, got {self.repetition_penalty}"
            )
        if not isinstance(self.stop, tuple):
            raise ValueError("stop must be a tuple of strings")

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0

    @classmethod
    def precise(cls, max_tokens: int = 64) -> "GenerationSettings":
        return cls(max_tokens=max_tokens)

    @classmethod
    def creative(cls, max_tokens: int = 64) -> "GenerationSettings":
        return cls(
            max_tokens=max_tokens,
            temperature=0.8,
            top_p=0.95,
            repetition_penalty=1.1,
        )

    
def apply_repetition_penalty(
    logits: mx.array,
    recent_ids: tuple[int, ...] | list[int],
    penalty: float,
) -> mx.array:
    # Push down logits of tokens already used. 1.0 is a no-op.
    if penalty == 1.0 or len(recent_ids) == 0:
        return logits
    used = sorted(set(int(i) for i in recent_ids))
    index = mx.array(used)
    values = logits[index]
    adjusted = mx.where(values > 0, values / penalty, values * penalty)
    return logits.at[index].add(adjusted - values)

def filter_logits(
    logits: mx.array,
    top_k: int | None = None,
    top_p: float | None = None,
) -> mx.array:
    # Apply top-k and top-p to a 1-D logit vector, returning masked logits. 
    if top_k is None and top_p is None:
        return logits

    vocab = logits.shape[-1]
    order = mx.argsort(-logits)
    ranked = logits[order]

    keep = mx.ones(ranked.shape, dtype=mx.bool_)
    if top_k is not None:
        keep = keep & (mx.arange(vocab) < min(top_k, vocab))
    if top_p is not None:
        probs = mx.softmax(ranked, axis=-1)
        mass_before = mx.cumsum(probs, axis=-1) - probs
        keep = keep & (mass_before < top_p)

    masked = mx.where(keep, ranked, mx.array(NEG_INF))
    return mx.zeros_like(logits).at[order].add(masked)


def sample_token(
    logits: mx.array,
    settings: GenerationSettings,
    recent_ids: tuple[int, ...] | list[int] = (),
    key: mx.array | None = None,
) -> int:
    # One token id from a 1-D logit vector.
    if settings.repetition_penalty != 1.0:
        logits = apply_repetition_penalty(
            logits, recent_ids, settings.repetition_penalty
        )
    
    if settings.greedy:
        return int(mx.argmax(logits))
    
    scaled = logits / settings.temperature
    masked = filter_logits(scaled, settings.top_k, settings.top_p)
    probs = mx.softmax(masked, axis=-1)
    return int(mx.random.categorical(mx.log(probs), key=key))

