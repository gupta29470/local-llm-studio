from __future__ import annotations

import time

import mlx.core as mx
from mlx_lm.models.cache import trim_prompt_cache


def clone_cache(cache):
    # Independent copy of a cache, so one entry serves many requests.
    return [type(entry).from_state(entry.state) for entry in cache]


_clone = clone_cache


class PrefixCache:
    # A small LRU pool of KV caches keyed by their exact prompt tokens.

    def __init__(self, engine, max_entries: int = 4) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.engine = engine
        self.max_entries = max_entries
        self._entries: list[dict] = []
        self.hits = 0
        self.misses = 0
        self.tokens_saved = 0

    # --- pool -------------------------------------------------------------
    def take(self, tokens, *, count: bool = True) -> tuple[object | None, int]:
        # Return a copy of the cache for the longest stored prefix of `tokens`.
        wanted = list(tokens)
        best_index = -1
        best_length = 0

        for index, entry in enumerate(self._entries):
            stored = entry["tokens"]
            if len(stored) <= len(wanted) and stored == wanted[: len(stored)]:
                if len(stored) > best_length:
                    best_index = index
                    best_length = len(stored)

        if best_index < 0:
            if count:
                self.misses += 1
            return None, 0

        entry = self._entries.pop(best_index)
        entry["used_at"] = time.time()
        self._entries.append(entry)

        if count:
            self.hits += 1
            self.tokens_saved += best_length

        return _clone(entry["cache"]), best_length

    def put(self, tokens, cache) -> None:
        # Store a cache under these tokens, evicting the oldest if full.
        # Invariant: `cache` holds exactly `tokens`, one position per token.
        stored = list(tokens)
        if not stored:
            return

        for index, entry in enumerate(self._entries):
            if entry["tokens"] == stored:
                self._entries.pop(index)
                break

        self._entries.append(
            {"tokens": stored, "cache": cache, "used_at": time.time()}
        )

        while len(self._entries) > self.max_entries:
            self._entries.sort(key=lambda entry: entry["used_at"])
            self._entries.pop(0)

    def record_reuse(self, *, hits: int = 0, misses: int = 0, tokens_saved: int = 0) -> None:
        """Add cache reuse measured by another path (the tool-agent prefix cache).

        The tool agent keeps its own warmed prefix KV cache. It is the same
        concept as this pool, so count its demonstrated reuse in the same
        session counters instead of reporting a misleading zero.
        """
        self.hits += max(0, int(hits))
        self.misses += max(0, int(misses))
        self.tokens_saved += max(0, int(tokens_saved))

    @property
    def size(self) -> int:
        return len(self._entries)

    def stats(self) -> dict:
        requests = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "requests": requests,
            "hit_rate": (self.hits / requests) if requests else 0.0,
            "tokens_saved": self.tokens_saved,
        }

    # --- generation -------------------------------------------------------
    def generate(
        self,
        prompt: str,
        max_tokens: int = 16,
        prefix: str | None = None,
    ) -> dict:
        # Generate, reusing a stored prefix when one matches.
        #
        # `prefix` is the shared part (a system prompt). On the first request it
        # is prefilled once and stored on its own; every later request then
        # prefills only its body.
        prefix_ids = self.engine.encode(prefix) if prefix else []
        ids = prefix_ids + self.engine.encode(prompt)

        learned = 0
        cache, matched = self.take(ids)
        if cache is None and prefix_ids:
            cache = self.engine.new_cache()
            warm = self.engine.forward(prefix_ids, cache)
            mx.eval(warm)
            learned = len(prefix_ids)
            self.put(prefix_ids, cache)
            cache, matched = self.take(ids, count=False)

        if cache is None:
            cache = self.engine.new_cache()
            matched = 0

        # An exact full match leaves nothing to prefill, and a forward needs at
        # least one token. Trim one token off the cache so that token is
        # recomputed: one step instead of the whole prompt. If the cache cannot
        # be trimmed (for example a full rotating window), trim returns 0 and
        # the cache is left unchanged, so start over instead of guessing.
        if matched >= len(ids):
            if trim_prompt_cache(cache, 1) == 1:
                matched = len(ids) - 1
            else:
                cache = self.engine.new_cache()
                matched = 0

        # `held` is the exact token sequence whose keys and values are in
        # `cache`. It is updated alongside every forward call, so the key we
        # store always matches the cache's real length.
        held = ids[:matched]
        fresh = ids[matched:]

        started = time.perf_counter()
        logits = self.engine.forward(fresh, cache)
        mx.eval(logits)
        held.extend(fresh)
        ttft = time.perf_counter() - started

        first = int(mx.argmax(logits[0, -1]))
        generated = [first]
        for _ in range(max_tokens - 1):
            logits = self.engine.forward([generated[-1]], cache)
            mx.eval(logits)
            held.append(generated[-1])
            token = int(mx.argmax(logits[0, -1]))
            if token == self.engine.tokenizer.eos_token_id:
                break
            generated.append(token)

        # The pool is keyed by prompt tokens, so store the cache under the prompt
        # alone: trim the generated tokens back out first. If the cache cannot be
        # trimmed, store it under the longer sequence it actually holds. Either
        # way the key matches the cache's real length.
        extra = len(held) - len(ids)
        if extra > 0 and trim_prompt_cache(cache, extra) == extra:
            held = held[: len(ids)]
        self.put(held, cache)

        return {
            "text": self.engine.decode(generated),
            "prompt_tokens": len(ids),
            "prefilled_tokens": len(fresh) + learned,
            "learned_tokens": learned,
            "cached_tokens": matched,
            "ttft": ttft,
            "new_tokens": len(generated),
        }
