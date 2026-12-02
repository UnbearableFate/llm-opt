"""Dense decoder-only models (H00 section 4.1) built from transformers ``Llama*`` classes.

RMSNorm, RoPE, SwiGLU, no bias, full multi-head attention (kv heads = heads), head dim 64,
vocabulary 32000, input embedding tied to the LM head. The model only produces logits: the
cross-entropy is computed outside by the Runner (never the model's built-in ``labels``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from physopt.models.spec import ModelAdapter

VOCAB_SIZE = 32000


@dataclass(frozen=True)
class DenseSpec:
    name: str
    layers: int
    hidden: int
    ffn: int
    heads: int
    vocab: int = VOCAB_SIZE
    head_dim: int = 64
    max_positions: int = 2048

    def formula_params(self) -> int:
        """``V*d + L*(4*d*d + 3*d*d_ff + 2*d) + d``, the closed form for the tied-embedding model."""
        d, f, L, V = self.hidden, self.ffn, self.layers, self.vocab
        return V * d + L * (4 * d * d + 3 * d * f + 2 * d) + d


DENSE_SPECS: dict[str, DenseSpec] = {
    "dense_42m": DenseSpec("dense_42m", 8, 512, 1376, 8),
    "dense_110m": DenseSpec("dense_110m", 12, 768, 2048, 12),
    "dense_350m": DenseSpec("dense_350m", 24, 1024, 2816, 16),
    "dense_1p3b": DenseSpec("dense_1p3b", 24, 2048, 5504, 32),
    # CPU-test configuration (not a research model): head dim 16.
    "tiny": DenseSpec("tiny", 2, 64, 128, 4, vocab=512, head_dim=16, max_positions=128),
    # CPU checks on the real 32k-token data (E-1): tiny body, full vocabulary
    "tiny32k": DenseSpec("tiny32k", 2, 64, 128, 4, head_dim=16, max_positions=1024),
}


def llama_config(spec: DenseSpec | str, attn_implementation: str = "sdpa") -> LlamaConfig:
    if isinstance(spec, str):
        spec = dense_spec(spec)
    assert spec.hidden == spec.heads * spec.head_dim, "head_dim must equal hidden / heads"
    return LlamaConfig(
        vocab_size=spec.vocab,
        hidden_size=spec.hidden,
        intermediate_size=spec.ffn,
        num_hidden_layers=spec.layers,
        num_attention_heads=spec.heads,
        num_key_value_heads=spec.heads,  # MHA
        head_dim=spec.head_dim,
        hidden_act="silu",
        max_position_embeddings=spec.max_positions,
        rms_norm_eps=1e-5,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=True,
        attention_dropout=0.0,
        use_cache=False,
        attn_implementation=attn_implementation,
    )


def dense_spec(name: str) -> DenseSpec:
    try:
        return DENSE_SPECS[name]
    except KeyError:
        raise KeyError(f"unknown dense model {name!r}; known: {sorted(DENSE_SPECS)}") from None


def count_dense_params(spec: DenseSpec | str) -> int:
    """Exact unique-parameter count from the real module structure (built on the meta device)."""
    with torch.device("meta"):
        model = LlamaForCausalLM(llama_config(spec))
    return ModelAdapter(model).num_parameters()


def build_dense(
    name: DenseSpec | str,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    attn_implementation: str = "sdpa",
) -> ModelAdapter:
    """Randomly initialised Dense model, wrapped in a :class:`ModelAdapter`.

    Initialisation is a pure function of ``seed`` (every rank builds the same weights; DDP also
    broadcasts rank 0's on construction). The global RNG is left untouched.
    """
    spec = name if isinstance(name, DenseSpec) else dense_spec(name)
    cfg = llama_config(spec, attn_implementation)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = LlamaForCausalLM(cfg)
    model = model.to(device=device, dtype=dtype)
    adapter = ModelAdapter(model)
    expected = spec.formula_params()
    assert adapter.num_parameters() == expected, (
        f"{spec.name}: {adapter.num_parameters():,} unique parameters, formula says {expected:,}"
    )
    return adapter


def describe_dense(name: str) -> str:
    """Exact unique-parameter count of a Dense configuration."""
    spec = dense_spec(name)
    return f"{name}: {count_dense_params(spec):,} unique parameters (formula {spec.formula_params():,})"
