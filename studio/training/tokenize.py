from __future__ import annotations

from studio.prompting import build_conversation_prompt, build_prompt
from studio.training.datasets import ConversationExample

IGNORE_INDEX = -100

_MARKER_CACHE: dict[int, tuple[object, dict]] = {}


class SequenceTooLong(ValueError):
    # A tool conversation must not be silently cropped: its prompt includes
    # the system instruction, tool declarations, and possibly several turns.
    pass


def _marker_ids(tokenizer) -> dict:
    cached = _MARKER_CACHE.get(id(tokenizer))
    if cached is not None and cached[0] is tokenizer:
        return cached[1]

    special = {
        "turn_start": "<|turn>",
        "turn_end": "<turn|>",
        "tool_call_start": "<|tool_call>",
        "tool_call_end": "<tool_call|>",
        "tool_response_start": "<|tool_response>",
        "tool_response_end": "<tool_response|>",
    }
    markers = {}
    for name, token in special.items():
        token_id = tokenizer.convert_tokens_to_ids(token)
        if not isinstance(token_id, int) or token_id < 0:
            raise ValueError(f"tokenizer has no {token} token")
        markers[name] = token_id

    role_ids = {}
    for role in ("system", "user", "model"):
        ids = tokenizer.encode(role, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(
                f"role {role!r} must tokenize to one token, got {ids}"
            )
        role_ids[ids[0]] = role
    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    if len(newline_ids) != 1:
        raise ValueError(
            f"newline must tokenize to one token, got {newline_ids}"
        )
    markers["roles"] = role_ids
    markers["newline"] = newline_ids[0]
    _MARKER_CACHE[id(tokenizer)] = (tokenizer, markers)
    return markers


def _supervised_mask(tokenizer, ids: list[int]) -> list[bool]:
    # Gemma renders tool calls and tool responses inside the model turn.
    # Only the assistant-generated spans are targets; tool responses are
    # observations the model receives but must not learn to emit.
    markers = _marker_ids(tokenizer)
    role_ids = markers["roles"]
    newline = markers["newline"]
    turn_start = markers["turn_start"]
    turn_end = markers["turn_end"]
    response_start = markers["tool_response_start"]
    response_end = markers["tool_response_end"]

    supervised = [False] * len(ids)
    pending_role = False
    model_turn_pending = False
    in_model_turn = False
    in_tool_response = False

    for index, token in enumerate(ids):
        if token == turn_start:
            pending_role = True
            model_turn_pending = False
            in_model_turn = False
            in_tool_response = False
            continue
        if pending_role:
            role = role_ids.get(token)
            if role is None:
                raise ValueError(
                    "could not identify the role after a <|turn> token"
                )
            model_turn_pending = role == "model"
            pending_role = False
            continue
        if token == newline and model_turn_pending:
            in_model_turn = True
            model_turn_pending = False
            continue
        if token == turn_end:
            if in_model_turn:
                supervised[index] = True
            in_model_turn = False
            in_tool_response = False
            continue
        if token == response_start:
            if in_model_turn:
                in_tool_response = True
            continue
        if token == response_end:
            in_tool_response = False
            continue
        if in_model_turn and not in_tool_response:
            supervised[index] = True
    return supervised

def encode_example(
    tokenizer,
    example,
    max_seq_len: int | None = None,
    add_eos: bool = True,
) -> dict:
    # One text pair -> input ids plus labels with the prompt masked out.
    # Same function the server uses, so training and inference cannot drift.
    prompt_text = build_prompt(tokenizer, example.prompt)

    response_text = example.response
    if add_eos:
        response_text = response_text + tokenizer.eos_token
    
    full_text = prompt_text + response_text
    prompt_ids = list(tokenizer.encode(prompt_text))
    full_ids = list(tokenizer.encode(full_text))

    if full_ids[: len(prompt_ids)] != prompt_ids:
        # A merge crossed the boundary; encode the pieces separately instead.
        prompt_ids = list(tokenizer.encode(prompt_text))
        full_ids = prompt_ids + list(tokenizer.encode(response_text))

    prompt_tokens = len(prompt_ids)

    # NEXT-TOKEN PREDICTION, not reconstruction.
    #
    # The input is the sequence minus its last token, and the label at position
    # t is the token at t+1. Without this shift the model is trained to emit the
    # token it was just handed — an identity task. That scores a near-zero loss
    # (copying is easy) and produces a model that cannot generate anything:
    # it was never asked to predict, only to repeat.
    #
    # The first supervised position is the last prompt token, which must predict
    # the first response token. Everything before it stays masked.
    inputs = full_ids[:-1]
    labels = [IGNORE_INDEX] * (prompt_tokens - 1) + full_ids[prompt_tokens:]

    if max_seq_len is not None and len(inputs) > max_seq_len:
        excess = len(inputs) - max_seq_len
        if excess >= prompt_tokens - 1:
            raise ValueError(
                "response alone is longer than max_seq_len "
                f"({len(inputs) - (prompt_tokens - 1)} > {max_seq_len})"
            )
        inputs = inputs[excess:]
        labels = labels[excess:]
        prompt_tokens -= excess

    return {
        "input_ids": inputs,
        "labels": labels,
        "prompt_tokens": prompt_tokens,
    }

def encode_dataset(tokenizer, examples, max_seq_len: int | None = None) -> list[dict]:
    # Encode every example, dropping any that cannot be represented.
    # Use encode_dataset_report when the skip list matters to the caller.
    encoded, _ = encode_dataset_report(
        tokenizer, examples, max_seq_len=max_seq_len
    )
    return encoded



def encode_conversation_example(
    tokenizer,
    example: ConversationExample,
    max_seq_len: int | None = None,
) -> dict:
    # Encode a native Gemma tool conversation and supervise assistant tokens
    # (including tool-call blocks) while masking tool responses and context.
    for message in example.messages:
        calls = message.get("tool_calls") or []
        responses = message.get("tool_responses") or []
        if calls and len(calls) != len(responses):
            raise ValueError("tool_calls and tool_responses lengths differ")
        if responses and not calls:
            raise ValueError("tool responses without tool calls")

    messages = [dict(message) for message in example.messages]
    tools = [dict(tool) for tool in example.tools]
    rendered = build_conversation_prompt(
        tokenizer,
        messages,
        tools if tools else None,
        add_generation_prompt=False,
    )
    ids = list(tokenizer.encode(rendered))
    supervised = _supervised_mask(tokenizer, ids)
    if not any(supervised):
        raise ValueError("tool conversation has no assistant-generated tokens")

    inputs = ids[:-1]
    labels = [IGNORE_INDEX] * len(inputs)
    for index in range(1, len(ids)):
        if supervised[index]:
            labels[index - 1] = ids[index]

    if max_seq_len is not None and len(inputs) > max_seq_len:
        raise SequenceTooLong(
            f"tool conversation needs {len(inputs)} tokens "
            f"(rendered {len(ids)}), above max_seq_len {max_seq_len}"
        )

    first_supervised = next(
        index for index, value in enumerate(supervised) if value
    )
    return {
        "input_ids": inputs,
        "labels": labels,
        "prompt_tokens": first_supervised,
        "supervised_tokens": sum(supervised),
        "full_length": len(ids),
    }


def _example_identifier(example) -> str:
    source_id = getattr(example, "source_id", "")
    if source_id:
        return str(source_id)
    return str(getattr(example, "key", ""))[:16]


def encode_dataset_report(tokenizer, examples, max_seq_len: int | None = None):
    # Encode every example and report anything that could not be represented.
    # The legacy path keeps its historical "drop on ValueError" behavior, but
    # callers now receive the skip list instead of losing it silently.
    encoded = []
    skipped = []
    for index, example in enumerate(examples):
        kind = (
            "tool_conversation"
            if isinstance(example, ConversationExample)
            else "prompt_response"
        )
        try:
            if isinstance(example, ConversationExample):
                item = encode_conversation_example(
                    tokenizer, example, max_seq_len=max_seq_len
                )
            else:
                item = encode_example(
                    tokenizer, example, max_seq_len=max_seq_len
                )
            encoded.append(item)
        except ValueError as exc:
            skipped.append(
                {
                    "index": index,
                    "id": _example_identifier(example),
                    "kind": kind,
                    "reason": str(exc),
                }
            )
    return encoded, skipped


def pad_batch(encoded: list[dict], pad_token_id: int) -> tuple[list, list]:
    # Rectangular batch: pad input ids, mask padded labels.
    if not encoded:
        raise ValueError("cannot pad an empty batch")
    width = max(len(item["input_ids"]) for item in encoded)
    input_ids = []
    labels = []
    for item in encoded:
        gap = width - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * gap)
        labels.append(item["labels"] + [IGNORE_INDEX] * gap)
    return input_ids, labels

def padding_waste(encoded: list[dict]) -> float:
    # Fraction of batch slots that are padding.
    if not encoded:
        return 0.0
    lengths = [len(item["input_ids"]) for item in encoded]
    slots = len(lengths) * max(lengths)
    if slots == 0:
        return 0.0
    return 1.0 - sum(lengths) / slots
