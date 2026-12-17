from __future__ import annotations

import hashlib
import json
import random
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

MIN_RESPONSE_CHARS = 2
MAX_PROMPT_CHARS = 8000
MAX_RESPONSE_CHARS = 8000

# Written as chr() so this code block survives being copied out of a docstring
# without escape characters being doubled.
NEWLINE = chr(10)
NUL = chr(0)

@dataclass(frozen=True)
class TrainingExample:
    # One supervised pair: what the user said, what the model should say.

    prompt: str
    response: str
    intent: str = ""

    @property
    def key(self) -> str:
        # Stable identity for dedupe and leakage checks.
        payload = f"{self.prompt}{NUL}{self.response}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

@dataclass(frozen=True)
class ConversationExample:
    # A native Gemma chat history, including tool calls and tool responses.
    # The legacy prompt/response pair cannot represent tool declarations or
    # tool results, so these rows keep the full message history.

    messages: tuple
    tools: tuple
    intent: str = ""
    workflow_id: str = ""
    source_id: str = ""
    split: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        payload = json.dumps(
            {"messages": self.messages, "tools": self.tools},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def prompt(self) -> str:
        # Summary-only view; the encoder uses the full message history.
        return NEWLINE.join(
            str(message.get("content", ""))
            for message in self.messages
            if message.get("role") == "user"
        )

    @property
    def response(self) -> str:
        # Summary-only view; tool-call tokens are not included.
        return NEWLINE.join(
            str(message.get("content", ""))
            for message in self.messages
            if message.get("role") == "assistant" and message.get("content")
        )


def _is_tool_conversation(raw: dict) -> bool:
    messages = raw.get("messages")
    if not isinstance(messages, list):
        return False
    if raw.get("tools"):
        return True
    return any(
        isinstance(message, dict)
        and (message.get("tool_calls") or message.get("tool_responses"))
        for message in messages
    )


def parse_example(raw: dict) -> TrainingExample | ConversationExample:
    # Accept {"prompt","response"}, legacy {"messages":[...]}, or a native
    # tool conversation with tools/tool_calls/tool_responses.
    intent = str(raw.get("intent", ""))

    if _is_tool_conversation(raw):
        messages = raw.get("messages")
        tools = raw.get("tools") or []
        if not isinstance(messages, list) or not messages:
            raise ValueError("tool conversation needs a non-empty messages list")
        if not isinstance(tools, list):
            raise ValueError("tools must be a list")
        if any(not isinstance(message, dict) for message in messages):
            raise ValueError("every message must be an object")
        metadata = raw.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        return ConversationExample(
            messages=tuple(deepcopy(message) for message in messages),
            tools=tuple(deepcopy(tool) for tool in tools),
            intent=str(raw.get("intent") or metadata.get("intent", "")),
            workflow_id=str(raw.get("workflow_id", "")),
            source_id=str(raw.get("id", "")),
            split=str(raw.get("split", "")),
            metadata=deepcopy(metadata),
        )

    if "messages" in raw:
        messages = raw["messages"]
        assistants = [m for m in messages if m.get("role") == "assistant"]
        if not assistants:
            raise ValueError("messages has no assistant turn")
        response = str(assistants[-1].get("content", ""))
        prompt = NEWLINE.join(
            str(m.get("content", ""))
            for m in messages
            if m.get("role") == "user"
        )
        return TrainingExample(prompt=prompt, response=response, intent=intent)

    if "prompt" in raw and "response" in raw:
        return TrainingExample(
            prompt=str(raw["prompt"]),
            response=str(raw["response"]),
            intent=intent,
        )

    raise ValueError(
        "example needs either prompt/response or messages, got "
        f"{sorted(raw)}"
    )


def load_jsonl(path: str | Path) -> list[TrainingExample | ConversationExample]:
    # One JSON object per line; blank lines ignored.
    examples = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
        examples.append(parse_example(raw))
    return examples


def validate(examples: list[TrainingExample | ConversationExample]) -> list[tuple[int, str]]:
    # Every problem found, with the index that caused it.
    problems: list[tuple[int, str]] = []
    seen: dict[str, int] = {}

    for index, example in enumerate(examples):
        if isinstance(example, ConversationExample):
            if not example.messages:
                problems.append((index, "tool conversation has no messages"))
            if not example.tools:
                problems.append((index, "tool conversation has no tool declarations"))
            roles = [message.get("role") for message in example.messages]
            if "user" not in roles:
                problems.append((index, "tool conversation has no user turn"))
            if "assistant" not in roles:
                problems.append((index, "tool conversation has no assistant turn"))
            if not any(
                message.get("role") == "assistant"
                and (message.get("content") or message.get("tool_calls"))
                for message in example.messages
            ):
                problems.append((index, "tool conversation has no assistant output"))
            for message in example.messages:
                calls = message.get("tool_calls") or []
                responses = message.get("tool_responses") or []
                if calls and len(calls) != len(responses):
                    problems.append((index, "tool_calls and tool_responses lengths differ"))
                if calls and responses and len(calls) == len(responses):
                    call_names = [
                        call.get("function", {}).get("name")
                        for call in calls
                    ]
                    response_names = [
                        response.get("name")
                        for response in responses
                    ]
                    if call_names != response_names:
                        problems.append((index, "tool call and response names differ"))
                if responses and not calls:
                    problems.append((index, "tool responses without tool calls"))
            if example.key in seen:
                problems.append((index, f"duplicate of example {seen[example.key]}"))
            else:
                seen[example.key] = index
            continue

        if not example.prompt.strip():
            problems.append((index, "empty prompt"))
        if len(example.response.strip()) < MIN_RESPONSE_CHARS:
            problems.append((index, "empty or one-character response"))
        if example.response.strip() == example.prompt.strip():
            problems.append((index, "response equals prompt (teaches copying)"))
        if len(example.prompt) > MAX_PROMPT_CHARS:
            problems.append((index, f"prompt longer than {MAX_PROMPT_CHARS}"))
        if len(example.response) > MAX_RESPONSE_CHARS:
            problems.append((index, f"response longer than {MAX_RESPONSE_CHARS}"))
        if example.key in seen:
            problems.append((index, f"duplicate of example {seen[example.key]}"))
        else:
            seen[example.key] = index

    return problems


def dedupe(examples: list[TrainingExample | ConversationExample]) -> list[TrainingExample | ConversationExample]:
    # Keep the first occurrence of each unique pair.
    seen: set[str] = set()
    unique = []
    for example in examples:
        if example.key in seen:
            continue
        seen.add(example.key)
        unique.append(example)
    return unique


def split(
    examples: list[TrainingExample | ConversationExample],
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 0,
) ->  dict[str, list[TrainingExample | ConversationExample]]:
    # Shuffle deterministically, then slice. Remainder goes to test.
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must sum to less than 1")
    
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    n_val = int(total * val_frac)
    n_test = int(total * test_frac)
    n_train = total - n_val - n_test

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }

def stats(examples: list[TrainingExample | ConversationExample]) -> dict:
    # Counts, intent distribution and length percentiles.
    if not examples:
        return {
            "count": 0,
            "intents": {},
            "prompt_chars": {},
            "response_chars": {},
            "kinds": {},
            "tool_calls": 0,
            "tool_responses": 0,
            "messages": 0,
        }

    intents: dict[str, int] = {}
    prompt_lengths: list[int] = []
    response_lengths: list[int] = []
    kinds: dict[str, int] = {}
    tool_calls = 0
    tool_responses = 0
    messages = 0

    for example in examples:
        intents[example.intent or "(none)"] = intents.get(
            example.intent or "(none)", 0
        ) + 1
        if isinstance(example, ConversationExample):
            kinds["tool_conversation"] = kinds.get("tool_conversation", 0) + 1
            prompt_lengths.append(
                sum(
                    len(str(message.get("content", "")))
                    for message in example.messages
                    if message.get("role") == "user"
                )
            )
            response_lengths.append(
                sum(
                    len(str(message.get("content", "")))
                    for message in example.messages
                    if message.get("role") == "assistant"
                )
            )
            messages += len(example.messages)
            for message in example.messages:
                tool_calls += len(message.get("tool_calls") or [])
                tool_responses += len(message.get("tool_responses") or [])
        else:
            kinds["prompt_response"] = kinds.get("prompt_response", 0) + 1
            prompt_lengths.append(len(example.prompt))
            response_lengths.append(len(example.response))

    def percentiles(values: list[int]) -> dict[str, int]:
        if not values:
            return {"min": 0, "p50": 0, "p95": 0, "max": 0}
        ordered = sorted(values)

        def pick(p: float) -> int:
            index = min(int(round((p / 100.0) * (len(ordered) - 1))),
                        len(ordered) - 1)
            return ordered[index]

        return {"min": ordered[0], "p50": pick(50), "p95": pick(95),
                "max": ordered[-1]}

    return {
        "count": len(examples),
        "intents": intents,
        "prompt_chars": percentiles(prompt_lengths),
        "response_chars": percentiles(response_lengths),
        "kinds": kinds,
        "tool_calls": tool_calls,
        "tool_responses": tool_responses,
        "messages": messages,
    }
