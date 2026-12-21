"""PrefixCache must give the same text as a cold generation, and its stored
cache must always hold exactly the tokens its key names.

The engine here is a deterministic fake, but the caches are real mlx_lm
caches. The fake's next-token choice depends on the sum of every key in the
cache and on the cache offset, so a cache that is missing a token, or has the
wrong length, changes the output.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx  # noqa: E402
from mlx_lm.models.cache import KVCache, RotatingKVCache  # noqa: E402

from studio.inference.prefix_cache import PrefixCache  # noqa: E402

VOCAB = 17
EOS = 0


class FakeEngine:
    def __init__(self, cache_type=KVCache, cache_args=()):
        self.tokenizer = SimpleNamespace(eos_token_id=EOS)
        self._cache_type = cache_type
        self._cache_args = cache_args

    def encode(self, text: str) -> list[int]:
        # Never produces EOS (0), so EOS is only reached through the model.
        return [1 + (ord(c) % (VOCAB - 2)) for c in text]

    def decode(self, ids) -> str:
        return " ".join(str(i) for i in ids)

    def new_cache(self):
        return [self._cache_type(*self._cache_args)]

    def forward(self, ids, cache):
        n = len(ids)
        k = mx.array(list(ids), dtype=mx.float32).reshape(1, 1, n, 1)
        keys, _ = cache[0].update_and_fetch(k, k)
        total = int(mx.sum(keys).item())
        nxt = (total + 3 * cache[0].offset) % VOCAB
        row = [0.0] * VOCAB
        row[nxt] = 1.0
        return mx.array([[row] * n])


def cold(engine, ids, max_tokens):
    """Reference greedy generation with no pool and no reuse."""
    cache = engine.new_cache()
    logits = engine.forward(ids, cache)
    out = [int(mx.argmax(logits[0, -1]))]
    while len(out) < max_tokens:
        logits = engine.forward([out[-1]], cache)
        token = int(mx.argmax(logits[0, -1]))
        if token == engine.tokenizer.eos_token_id:
            break
        out.append(token)
    return out


class PrefixCacheCorrectness(unittest.TestCase):
    def assertSameAsCold(self, engine, result, prompt, max_tokens, prefix=None):
        ids = engine.encode(prefix or "") + engine.encode(prompt)
        expected = engine.decode(cold(engine, ids, max_tokens))
        self.assertEqual(result["text"], expected)

    def assertPoolInvariant(self, pool):
        # Each stored cache must hold exactly as many positions as its key.
        for entry in pool._entries:
            offset = entry["cache"][0].offset
            self.assertEqual(
                offset,
                len(entry["tokens"]),
                f"cache holds {offset} positions but key has {len(entry['tokens'])}",
            )

    def test_follow_up_with_longer_prompt_matches_cold(self):
        engine = FakeEngine()
        pool = PrefixCache(engine)
        base = "hello there"
        pool.generate(base, max_tokens=5)

        follow_up = base + " friend, how are you"
        result = pool.generate(follow_up, max_tokens=5)

        self.assertGreater(result["cached_tokens"], 0)
        self.assertSameAsCold(engine, result, follow_up, 5)
        self.assertPoolInvariant(pool)

    def test_repeated_prompt_hits_and_matches_cold(self):
        engine = FakeEngine()
        pool = PrefixCache(engine)
        first = pool.generate("repeat me", max_tokens=6)
        second = pool.generate("repeat me", max_tokens=6)

        self.assertEqual(second["text"], first["text"])
        self.assertEqual(second["cached_tokens"], len(engine.encode("repeat me")) - 1)
        self.assertSameAsCold(engine, second, "repeat me", 6)
        self.assertPoolInvariant(pool)

    def test_many_requests_stay_consistent(self):
        engine = FakeEngine()
        pool = PrefixCache(engine, max_entries=3)
        prompts = [
            "alpha", "alpha beta", "alpha beta gamma", "alpha",
            "delta", "delta epsilon", "alpha beta", "zeta eta theta",
        ]
        early_stops = 0
        for prompt in prompts:
            result = pool.generate(prompt, max_tokens=8)
            self.assertSameAsCold(engine, result, prompt, 8)
            if result["new_tokens"] < 8:
                early_stops += 1
            self.assertPoolInvariant(pool)
        self.assertGreater(early_stops, 0, "EOS path was not exercised")

    def test_shared_system_prefix_matches_cold(self):
        engine = FakeEngine()
        pool = PrefixCache(engine)
        system = "you are helpful. "
        first = pool.generate("question one", max_tokens=5, prefix=system)
        second = pool.generate("question two", max_tokens=5, prefix=system)

        self.assertSameAsCold(engine, first, "question one", 5, prefix=system)
        self.assertSameAsCold(engine, second, "question two", 5, prefix=system)
        self.assertGreater(second["cached_tokens"], 0)
        self.assertPoolInvariant(pool)

    def test_untrimmable_rotating_cache_falls_back_to_full_prefill(self):
        # A full rotating window cannot be trimmed, so an exact repeat must
        # re-prefill from scratch rather than feed the last token in twice.
        engine = FakeEngine(RotatingKVCache, (4,))
        pool = PrefixCache(engine)
        prompt = "longer than window"
        pool.generate(prompt, max_tokens=4)
        second = pool.generate(prompt, max_tokens=4)

        self.assertEqual(second["cached_tokens"], 0)
        self.assertSameAsCold(engine, second, prompt, 4)


if __name__ == "__main__":
    unittest.main()
