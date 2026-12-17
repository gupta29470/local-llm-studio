from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx

from studio.models.loader import load_model


class InferenceEngine:
    # Tokens in, tokens out. No cache: every step re-runs the prefix.

    def __init__(
        self,
        model_path: str | Path,
        adapter_path: str | Path | None = None,
    ) -> None:
        self.model, self.tokenizer = load_model(model_path, adapter_path)
        self.model.eval()
        self.vocab_size = self.tokenizer.vocab_size

    # --- tokenisation -----------------------------------------------------
    def encode(self, text: str, add_bos: bool = True) -> list[int]:
        ids = list(self.tokenizer.encode(text))
        if add_bos and (not ids or ids[0] != self.tokenizer.bos_token_id):
            ids = [self.tokenizer.bos_token_id] + ids
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    def chat_prompt(self, user_message: str) -> str:
        # The instruct template. Without it the model degenerates.
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message}],
            add_generation_prompt=True,
            tokenize=False,
        )


    # --- inference --------------------------------------------------------
    def forward(self, ids: list[int]):
        # Returns logits (1, len(ids), vocab). Forces evaluation.
        inputs = mx.array([ids])
        logits = self.model(inputs)
        mx.eval(logits)
        return logits

    def next_token(self, ids: list[int], temperature: float = 0.0) -> int:
        logits = self.forward(ids)[0, -1]
        if temperature <= 0.0:
            return int(mx.argmax(logits))
        probs = mx.softmax(logits / temperature, axis=-1)
        return int(mx.random.categorical(mx.log(probs)))

    def generate(
        self,
        prompt: str,
        max_tokens: int = 32,
        temperature: float = 0.0,
        use_chat_template: bool = True,
    ) -> dict:
        text = self.chat_prompt(prompt) if use_chat_template else prompt
        ids = self.encode(text)
        prompt_tokens = len(ids)

        step_times: list[float] = []
        started = time.perf_counter()
        ttft = None
        for _ in range(max_tokens):
            step_started = time.perf_counter()
            ids.append(self.next_token(ids, temperature))
            step_times.append(time.perf_counter() - step_started)
            if ttft is None:
                ttft = time.perf_counter() - started
        total = time.perf_counter() - started

        return {
            "text": self.decode(ids[prompt_tokens:]),
            "prompt_tokens": prompt_tokens,
            "new_tokens": max_tokens,
            "ttft": ttft or 0.0,
            "total": total,
            "tokens_per_second": max_tokens / total if total else 0.0,
            "step_times": step_times,
        }
