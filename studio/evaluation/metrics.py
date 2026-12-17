from __future__ import annotations

import math

import mlx.core as mx

IGNORE_INDEX = -100

def token_metrics(logits, targets) -> dict:
    # Loss, perplexity and token accuracy over unmasked positions.
    vocab = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab)
    flat_targets = targets.reshape(-1)

    log_probs = flat_logits - mx.logsumexp(flat_logits, axis=-1, keepdims=True)
    safe = mx.maximum(flat_targets, 0)
    picked = mx.take_along_axis(log_probs, safe[:, None], axis=-1).squeeze(-1)

    mask = (flat_targets != IGNORE_INDEX).astype(mx.float32)
    tokens = float(mask.sum())
    if tokens == 0:
        raise ValueError("no unmasked tokens to evaluate")

    loss = float(-(picked * mask).sum() / tokens)
    correct = (flat_logits.argmax(axis=-1) == flat_targets).astype(mx.float32)
    accuracy = float((correct * mask).sum() / tokens)

    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "accuracy": accuracy,
        "tokens": int(tokens),
    }

def evaluate(model, encoded, batch_size: int = 1) -> dict:
    # Aggregate metrics over encoded examples.
    if not encoded:
        raise ValueError("nothing to evaluate")

    total_loss = 0.0
    total_correct = 0.0
    total_tokens = 0.0
    examples = 0

    for start in range(0, len(encoded), batch_size):
        batch = encoded[start:start + batch_size]
        width = max(len(item["input_ids"]) for item in batch)
        inputs = mx.array([
            item["input_ids"] + [0] * (width - len(item["input_ids"]))
            for item in batch
        ])
        targets = mx.array([
            item["labels"] + [IGNORE_INDEX] * (width - len(item["labels"]))
            for item in batch
        ])

        logits = model(inputs)
        metrics = token_metrics(logits, targets)
        total_loss += metrics["loss"] * metrics["tokens"]
        total_correct += metrics["accuracy"] * metrics["tokens"]
        total_tokens += metrics["tokens"]
        examples += len(batch)

    loss = total_loss / total_tokens
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "accuracy": total_correct / total_tokens,
        "tokens": int(total_tokens),
        "examples": examples,
    }

def compare(base: dict, tuned: dict) -> dict:
    # Deltas with the direction named, so a reader cannot invert them.
    delta_loss = tuned["loss"] - base["loss"]
    delta_accuracy = tuned["accuracy"] - base["accuracy"]
    return {
        "delta_loss": delta_loss,
        "delta_accuracy": delta_accuracy,
        "loss_reduction": (base["loss"] - tuned["loss"]) / base["loss"],
        "improved_loss": delta_loss < 0,
        "improved_accuracy": delta_accuracy > 0,
    }