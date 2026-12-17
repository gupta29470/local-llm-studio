from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import mlx.core as mx

from studio.app import Studio
from studio.inference.settings import GenerationSettings, sample_token

@dataclass(frozen=True)
class PlaygroundConfig:
    # Everything a user can turn in the playground

    max_tokens: int = 16
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0
    seed: int | None = None
    system_prompt: str = ""

    def __post_init__(self) -> None:
        self.to_settings()

    def to_settings(self) -> GenerationSettings:
        return GenerationSettings(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            seed=self.seed,
        )

    def summary(self) -> dict:
        return asdict(self)

class Playground:
    # Generation controls on top of the studio's engine.

    def __init__(self, studio: Studio) -> None:
        self.studio = studio

    def run(self, prompt: str, config: PlaygroundConfig | None = None) -> dict:
        if not prompt:
            raise ValueError("prompt must not be empty")
        
        config = config or PlaygroundConfig()
        settings = config.to_settings()
        engine = self.studio.engine

        text = prompt
        if config.system_prompt:
            text = f"{config.system_prompt}{prompt}"

        ids = engine.encode(engine.chat_prompt(text))
        cache = engine.new_cache()

        started = time.perf_counter()
        logits = engine.forward(ids, cache)
        mx.eval(logits)
        ttft = time.perf_counter() - started

        # An unseeded run must be FRESH every time. Defaulting to key 0 made
        # "no seed" reproducible, which is the opposite of its meaning.
        seed = settings.seed if settings.seed is not None else int(
            time.time_ns() % (2 ** 31)
        )
        key = mx.random.key(seed)
        generated = []
        step_times = []

        for _ in range(config.max_tokens):
            key, subkey = mx.random.split(key)
            token = sample_token(
                logits[0, -1], settings, recent_ids=tuple(generated), key=subkey
            )
            if token == engine.tokenizer.eos_token_id:
                break
            generated.append(token)

            step_started = time.perf_counter()
            logits = engine.forward([token], cache)
            mx.eval(logits)
            step_times.append(time.perf_counter() - step_started)

        return {
            "text": engine.decode(generated),
            "config": config.summary(),
            "greedy": settings.greedy,
            "new_tokens": len(generated),
            "ttft": ttft,
            "step_times": tuple(step_times),
        }

    def compare(self, prompt: str, configs) -> list[dict]:
        if not configs:
            raise ValueError("configs must not be empty")
        return [self.run(prompt, config) for config in configs]



    