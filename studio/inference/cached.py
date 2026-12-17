from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from studio.models.loader import load_model

IGNORE = -100

class CachedEngine:
    # Token generation with a key/value cache.

    def __init__(
        self,
        model_path: str | Path,
        adapter_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.model, self.tokenizer = load_model(model_path, adapter_path)
        self.model.eval()

    # --- tokenisation -----------------------------------------------------
    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        ids = list(self.tokenizer.encode(text))
        if add_bos and (not ids or ids[0] != self.tokenizer.bos_token_id):
            ids = [self.tokenizer.bos_token_id] + ids
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    def chat_prompt(self, user_message: str) -> str:
        # The same builder the trainer uses. See studio/prompting.py for why
        # this must be one function rather than two that happen to agree.
        from studio.prompting import build_prompt

        return build_prompt(self.tokenizer, user_message)

    # --- inference --------------------------------------------------------
    def new_cache(self):
        return make_prompt_cache(self.model)

    def forward(self, ids, cache=None):
        inputs = mx.array([list(ids)])
        if cache is None:
            return self.model(inputs)
        return self.model(inputs, cache=cache)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 32,
        temperature: float = 0.0,
        use_chat_template: bool = True,
    ) -> dict:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        
        text = self.chat_prompt(prompt) if use_chat_template else prompt
        ids = self.encode(text)
        prompt_len = len(ids)
        cache = self.new_cache()

        started = time.perf_counter()
        logits = self.forward(ids, cache)
        mx.eval(logits)
        first = self._pick(logits[0, -1], temperature)
        ttft = time.perf_counter() - started

        generated = [first]
        step_times = []

        for _ in range(max_tokens - 1):
            step_started = time.perf_counter()
            logits = self.forward([generated[-1]], cache)
            mx.eval(logits)
            generated.append(self._pick(logits[0, -1], temperature))
            step_times.append(time.perf_counter() - step_started)
            if generated[-1] == self.tokenizer.eos_token_id:
                break

        total = ttft + sum(step_times)
        return {
            "text": self.decode(generated),
            "prompt_tokens": prompt_len,
            "new_tokens": len(generated),
            "ttft": ttft,
            "step_times": step_times,
            "total": total,
            "tokens_per_second": len(generated) / total if total else 0.0,
            "cache": cache,
        }

    def _pick(self, logits, temperature: float) -> int:
        if temperature <= 0.0:
            return int(mx.argmax(logits))
        probs = mx.softmax(logits / temperature, axis=-1)
        return int(mx.random.categorical(mx.log(probs)))


def cache_bytes(cache) -> int:
    # Total bytes held by a prompt cache list.
    total = 0
    for entry in cache:
        for name in ("keys", "values"):
            tensor = getattr(entry, name, None)
            if tensor is not None:
                total += tensor.nbytes
        state = getattr(entry, "state", None)
        if isinstance(state, (list, tuple)):
            for item in state:
                if hasattr(item, "nbytes"):
                    total += item.nbytes
    return total