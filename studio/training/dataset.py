from __future__ import annotations

import json
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path

BASE_URL = (
    "https://huggingface.co/datasets/rescommons/Full-Ecom-Chatbot-Dataset"
    "/resolve/main/data"
)
FILES = ("train-00000-of-00001.parquet", "test-00000-of-00001.parquet")

PROMPT_KEYS = ("prompt", "question", "instruction", "input", "query", "user")
RESPONSE_KEYS = ("response", "answer", "output", "reply", "assistant", "label")
INTENT_KEYS = ("intent", "category", "domain", "task", "type", "label")


@dataclass(frozen=True)
class DatasetAudit:
    # What the file actually contains, as opposed to what its card claims.

    rows: int
    columns: tuple
    nulls: dict
    duplicate_prompts: int
    duplicate_pairs: int
    prompt_chars: dict
    response_chars: dict
    intents: dict = field(default_factory=dict)
    response_types: dict = field(default_factory=dict)
    domains: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)

    @property
    def duplicate_rate(self) -> float:
        return self.duplicate_pairs / self.rows if self.rows else 0.0

    def as_dict(self) -> dict:
        return {
            "rows": self.rows,
            "columns": list(self.columns),
            "nulls": self.nulls,
            "duplicate_prompts": self.duplicate_prompts,
            "duplicate_pairs": self.duplicate_pairs,
            "duplicate_rate": round(self.duplicate_rate, 4),
            "prompt_chars": self.prompt_chars,
            "response_chars": self.response_chars,
            "intents": self.intents,
            "response_types": self.response_types,
            "domains": self.domains,
            "quality": self.quality,
        }


def download(target, *, force: bool = False) -> list:
    # Fetch the parquet files, skipping ones already present.
    base = Path(target)
    base.mkdir(parents=True, exist_ok=True)
    written = []

    for name in FILES:
        path = base / name.replace("-00000-of-00001", "")
        if path.exists() and path.stat().st_size > 0 and not force:
            written.append(path)
            continue
        url = f"{BASE_URL}/{name}"
        with urllib.request.urlopen(url, timeout=600) as response:
            data = response.read()
        if len(data) < 1024:
            raise RuntimeError(f"{name}: response too small ({len(data)} bytes)")
        path.write_bytes(data)
        written.append(path)

    return written


def load_rows(path) -> tuple:
    # Rows plus column names, without assuming a schema.
    import pyarrow.parquet as pq

    table = pq.read_table(str(path))
    return table.to_pylist(), tuple(table.column_names)


def _percentiles(values: list) -> dict:
    if not values:
        return {"mean": 0, "p50": 0, "p95": 0, "max": 0}
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(len(ordered) * q))]
    return {
        "mean": round(sum(ordered) / len(ordered), 1),
        "p50": pick(0.50),
        "p95": pick(0.95),
        "max": ordered[-1],
        "min": ordered[0],
    }


def _find_key(columns, candidates) -> str | None:
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def audit(rows, columns) -> DatasetAudit:
    # Everything a trainer should know before it starts.
    prompt_key = _find_key(columns, PROMPT_KEYS)
    response_key = _find_key(columns, RESPONSE_KEYS)
    intent_key = _find_key(columns, INTENT_KEYS)

    nulls = {}
    for column in columns:
        nulls[column] = sum(1 for row in rows if row.get(column) in (None, ""))

    prompts, pairs = [], []
    prompt_chars, response_chars = [], []

    for row in rows:
        prompt = str(row.get(prompt_key) or "").strip() if prompt_key else ""
        response = str(row.get(response_key) or "").strip() if response_key else ""
        if not prompt:
            continue
        prompts.append(prompt)
        pairs.append((prompt, response))
        prompt_chars.append(len(prompt))
        response_chars.append(len(response))

    intents = {}
    if intent_key:
        for row in rows:
            value = str(row.get(intent_key) or "unknown")
            intents[value] = intents.get(value, 0) + 1
        intents = dict(sorted(intents.items(), key=lambda kv: -kv[1])[:20])

    def tally(key):
        counts = {}
        if key:
            for row in rows:
                value = str(row.get(key) or "unknown")
                counts[value] = counts.get(value, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1])[:12])

    quality_values = [
        float(row["quality_score"]) for row in rows
        if isinstance(row.get("quality_score"), (int, float))
    ]

    return DatasetAudit(
        rows=len(rows),
        columns=tuple(columns),
        nulls=nulls,
        duplicate_prompts=len(prompts) - len(set(prompts)),
        duplicate_pairs=len(pairs) - len(set(pairs)),
        prompt_chars=_percentiles(prompt_chars),
        response_chars=_percentiles(response_chars),
        intents=intents,
        response_types=tally("response_type"),
        domains=tally("domain"),
        quality=_percentiles(quality_values) if quality_values else {},
    )


def to_training_examples(
    rows,
    columns,
    *,
    max_chars: int = 2048,
    response_types: tuple = ("text",),
    min_quality: float | None = None,
    language: str | None = "en",
) -> list:
    # (prompt, response) pairs the trainer can use, deduplicated.
    #
    # Three filters matter on this dataset:
    #   response_type  21% of rows are tool-call JSON. Training a chat model on
    #                  them teaches it to emit JSON for ordinary questions.
    #   quality_score  rows run 0.80-1.00; the tail is worth dropping.
    #   language       0.3% is hi-en, which would teach code-switching.
    prompt_key = _find_key(columns, PROMPT_KEYS)
    response_key = _find_key(columns, RESPONSE_KEYS)
    if prompt_key is None or response_key is None:
        raise ValueError(
            f"cannot find prompt/response columns; saw {list(columns)}"
        )

    has_type = "response_type" in columns
    has_quality = "quality_score" in columns
    has_language = "language" in columns

    seen = set()
    examples = []
    for row in rows:
        prompt = str(row.get(prompt_key) or "").strip()
        response = str(row.get(response_key) or "").strip()
        if not prompt or not response:
            continue
        if has_type and response_types and row.get("response_type") not in response_types:
            continue
        if has_quality and min_quality is not None:
            score = row.get("quality_score")
            if not isinstance(score, (int, float)) or score < min_quality:
                continue
        if has_language and language and not str(row.get("language") or "").startswith(language):
            continue
        if len(prompt) + len(response) > max_chars:
            continue
        key = (prompt, response)
        if key in seen:
            continue
        seen.add(key)
        examples.append({"prompt": prompt, "response": response})
    return examples


def split_examples(examples, *, eval_share: int = 10) -> tuple:
    # Deterministic split by prompt hash, so ordering cannot bias either side.
    train, evaluation = [], []
    for example in examples:
        bucket = zlib.crc32(example["prompt"].encode("utf-8")) % 100
        record = dict(example, split="eval" if bucket < eval_share else "train")
        (evaluation if bucket < eval_share else train).append(record)
    return train, evaluation


def write_jsonl(examples, path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + chr(10))
    return target


def read_jsonl(path) -> list:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows
