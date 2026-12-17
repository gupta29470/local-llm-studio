from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from platform import architecture

@dataclass(frozen=True)
class ModelSpec:
    # Everything knowable about a checkpoint without loading the weights.

    path: str
    model_type: str
    architecture: str
    n_layers: int
    hidden_size: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab_size: int
    intermediate_size: int
    context_length: int
    quantization_bits: int | None
    tie_word_embeddings: bool

    @property
    def attention_params(self) -> int:
        q = self.hidden_size * (self.n_heads * self.head_dim)
        k = self.hidden_size * (self.n_kv_heads * self.head_dim)
        v = self.hidden_size * (self.n_kv_heads * self.head_dim)
        o = (self.n_heads * self.head_dim) * self.hidden_size
        return q + 2 * k + o

    @property
    def mlp_params(self) -> int:
        return 3 * self.hidden_size * self.intermediate_size

    @property
    def norm_params(self) -> int:
        # input, post_attention, pre_feedforward, post_feedforward, + q/k norm
        return 4 * self.hidden_size + 2 * self.head_dim
    
    @property
    def body_params(self) -> int:
        return self.n_layers * (
            self.attention_params + self.mlp_params + self.norm_params
        )
    
    @property
    def embedding_params(self) -> int:
        return self.vocab_size * self.hidden_size
    
    @property
    def total_params(self) -> int:
        head = 0 if self.tie_word_embeddings else self.embedding_params
        return self.body_params + self.embedding_params + head

def read_raw_config(model_path: str | Path) -> dict:
    # The config exactly as stored, for fields ModelSpec does not model.
    return json.loads((Path(model_path) / "config.json").read_text())


def read_spec(model_path: str | Path) -> ModelSpec:
    # Read config.json and derive the shape of the model.
    path = Path(model_path)
    raw = read_raw_config(path)
    text = raw.get("text_config", raw)

    hidden = text["hidden_size"]
    heads = text["num_attention_heads"]
    head_dim = text.get("head_dim") or hidden // heads
    quant = raw.get("quantization") or {}

    return ModelSpec(
        path=str(path),
        architecture=(raw.get("architectures") or ["unknown"])[0],
        model_type=text.get("model_type", "unknown"),
        n_layers=text["num_hidden_layers"],
        hidden_size=hidden,
        n_heads=heads,
        n_kv_heads=text.get("num_key_value_heads", heads),
        head_dim=head_dim,
        vocab_size=text["vocab_size"],
        intermediate_size=text["intermediate_size"],
        context_length=text.get("max_position_embeddings", 0),
        quantization_bits=quant.get("bits"),
        tie_word_embeddings=bool(
            text.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))
        ),
    )

def parameter_breakdown(spec: ModelSpec) -> dict[str, int]:
    # Where the parameters are, per component. Excludes vision/audio towers.
    per_layer = {
        "attention": spec.attention_params,
        "mlp": spec.mlp_params,
        "norms": spec.norm_params,
    }
    breakdown = {
        name: count * spec.n_layers for name, count in per_layer.items()
    }
    breakdown["embeddings"] = spec.embedding_params
    return breakdown

def kv_cache_bytes(spec: ModelSpec, seq_len: int, itemsize: int = 2) -> int:
    # Bytes of K and V for every layer at a given context length.
    return (
        2 * spec.n_layers * spec.n_kv_heads * spec.head_dim * seq_len * itemsize
    )

def load_model(
    model_path: str | Path,
    adapter_path: str | Path | None = None,
    lazy: bool = False,
):
    # Imported here so config-only callers never pay the mlx import cost.
    from mlx_lm import load as _mlx_load

    return _mlx_load(
        str(model_path),
        adapter_path=str(adapter_path) if adapter_path else None,
        lazy=lazy,
    )

def parameter_bytes(model) -> int:
    # Actual bytes held by the loaded parameters (quantised arrays included).
    from mlx.utils import tree_flatten

    total = 0
    for _, array in tree_flatten(model.parameters()):
        total += array.nbytes
    return total