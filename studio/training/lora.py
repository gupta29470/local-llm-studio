from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm.lora import linear_to_lora_layers

IGNORE_INDEX = -100

@dataclass(frozen=True)
class LoraConfig:
    rank: int = 8
    scale: float = 20.0
    dropout: float = 0.0
    num_layers: int = 8
    learning_rate: float = 1e-5
    iters: int = 60
    batch_size: int = 1
    max_seq_len: int = 128
    seed: int = 0

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError("rank must be >= 1")
        if self.scale <= 0:
            raise ValueError("scale must be > 0")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.iters < 1:
            raise ValueError("iters must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")

    @property
    def effective_learning_rate(self) -> float:
        return self.learning_rate * (self.scale / self.rank)

def count_parameters(tree) -> int:
    # Sum element counts across a nested parameter tree.
    if isinstance(tree, dict):
        return sum(count_parameters(value) for value in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(count_parameters(value) for value in tree)
    return tree.size

def apply_lora(model, config: LoraConfig) -> int:
    # Wrap decoder projections and return the trainable parameter count.
    #
    # The base MUST be frozen first: MLX has no requires_grad, so
    # value_and_grad differentiates every tensor that is not explicitly frozen.
    # Without this, norms and layer scalars are trained too and the result is a
    # partial full fine-tune that cannot be reproduced from the adapter alone.
    model.freeze()
    linear_to_lora_layers(
        model,
        num_layers=config.num_layers,
        config={
            "rank": config.rank,
            "scale": config.scale,
            "dropout": config.dropout,
        },
    )
    model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
    return count_parameters(model.trainable_parameters())

def _cross_entropy(logits, targets) -> mx.array:
    # Cross-entropy over unmasked positions only.
    vocab = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab)
    flat_targets = targets.reshape(-1)

    log_probs = flat_logits - mx.logsumexp(flat_logits, axis=-1, keepdims=True)
    safe = mx.maximum(flat_targets, 0)
    picked = mx.take_along_axis(log_probs, safe[:, None], axis=-1).squeeze(-1)
    mask = (flat_targets != IGNORE_INDEX).astype(mx.float32)
    return -(picked * mask).sum() / mx.maximum(mask.sum(), 1.0)


def _masked_loss(model, inputs, targets) -> mx.array:
    # The signature value_and_grad expects: (model, inputs, targets).
    return _cross_entropy(model(inputs), targets)

def train_lora(model, encoded, config: LoraConfig, log_every: int = 0, on_step=None) -> list[float]:
    # A plain training loop: shuffle, batch, step, record.
    optimizer = optim.AdamW(learning_rate=config.effective_learning_rate)
    loss_and_grad = nn.value_and_grad(model, _masked_loss)

    rng = random.Random(config.seed)
    order = list(range(len(encoded)))
    history: list[float] = []

    for step in range(config.iters):
        if step % max(1, len(order) // config.batch_size) == 0:
            rng.shuffle(order)

        batch = [
            encoded[order[(step * config.batch_size + i) % len(order)]]
            for i in range(config.batch_size)
        ]

        width = max(len(item["input_ids"]) for item in batch)
        inputs = mx.array([
            item["input_ids"] + [0] * (width - len(item["input_ids"]))
            for item in batch
        ])
        targets = mx.array([
            item["labels"] + [IGNORE_INDEX] * (width - len(item["labels"]))
            for item in batch
        ])

        loss, grads = loss_and_grad(model, inputs, targets)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)

        history.append(max(0.0, float(loss)))
        if log_every and (step % log_every == 0 or step == config.iters - 1):
            print(f"    step {step:>4}  loss {max(0.0, float(loss)):.4f}")
        if on_step is not None and on_step(step, max(0.0, float(loss))):
            break

    return history

def save_adapter(model, path: str | Path, config: LoraConfig) -> Path:
    # Write only the trainable tensors, plus the config that produced them.
    from mlx.utils import tree_flatten

    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    adapter_leaves = ("lora_a", "lora_b")
    weights = {
        name: array
        for name, array in tree_flatten(model.trainable_parameters())
        if name.rsplit(".", 1)[-1] in adapter_leaves
    }
    if not weights:
        raise ValueError("model has no LoRA layers; call apply_lora first")
    mx.save_safetensors(str(target / "adapters.safetensors"), weights)

    payload = asdict(config)
    payload["lora_parameters"] = {
        "rank": config.rank,
        "scale": config.scale,
        "dropout": config.dropout,
    }
    payload["fine_tune_type"] = "lora"
    (target / "adapter_config.json").write_text(json.dumps(payload, indent=2))
    return target


def load_adapter(model, path: str | Path):
    # Re-apply LoRA and load the saved tensors into the base model.
    target = Path(path)
    raw = json.loads((target / "adapter_config.json").read_text())
    fields = set(LoraConfig.__dataclass_fields__)
    config = LoraConfig(**{key: value for key, value in raw.items() if key in fields})
    apply_lora(model, config)
    model.load_weights(str(target / "adapters.safetensors"), strict=False)
    return model, config