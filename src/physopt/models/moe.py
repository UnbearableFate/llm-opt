"""Common-hypotheses MoE (H00 section 4.1, H01 section 3): HF-compatible, expert-explicit.

Conventions are the Dense ones (RMSNorm, RoPE, SwiGLU, no bias, MHA, head dim 64, vocab 32000, tied
embeddings, no dropout); parameter names follow ``LlamaForCausalLM`` so a MoE model with no MoE
layer is a Dense Llama (tested). MoE layers are the 0-based **odd** layers (1, 3, 5, 7 of M67; plan.md
section 4); layer 0 is Dense. Every MoE layer has ``num_experts`` experts (8) with ``top_k`` (2)
experts per token, no shared expert, no token dropping (no capacity limit). Each expert's
``gate_proj / up_proj / down_proj`` is its own 2-D ``Parameter`` (nothing is packed) and the router is
its own ``nn.Linear``.

``routing_policy``
    ``hash``         the expert pair of a token is a pure function of ``(document key, layer, seed)``
                     (split-mix64 of the key, taken modulo C(E, k)); the weights are fixed
                     (``hash_weights``, default ``1/k`` each); the router is NOT evaluated and gets no
                     gradient (it stays in the model so that the parameter inventory is the same under
                     both policies; DDP needs ``find_unused_parameters=True``).
    ``learned_top2`` ``softmax`` router over all experts, top-k, weights renormalised over the chosen
                     experts (= softmax over the chosen logits). Auxiliary terms (load balance and
                     router z-loss) are defined in :func:`balance_and_z` and injected by
                     :class:`MoELogitsModule` (their denominator is documented there).

Routing exposure (H00 section 6.2): a MoE layer reports per-expert token counts ``n_e`` only from a
formal TRAIN forward (``current_mode() is TRAIN``) of a bound recorder, counting **valid (loss_mask = 1)
positions only**; ``recompute`` (activation-checkpoint re-forward), ``probe`` and ``eval`` forwards never
report, and no ordinary Python attribute is written by a layer forward at all.

The model never imports the Runner: it talks to a :class:`RoutingRecorder` (the recipe binds one that
forwards to ``runner.stats.add`` / ``runner.current_microbatch``).
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from physopt.models.spec import ModelAdapter, ModelMode, current_mode, model_mode

VOCAB_SIZE = 32000
ROUTING_POLICIES = ("hash", "learned_top2")
EPS = 1e-12


# ---------------------------------------------------------------------------------------------
# sizes
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MoESpec:
    """``layers / hidden / dense FFN / expert FFN`` of H00 section 4.1 (head dim 64, 8 experts, top-2)."""

    name: str
    layers: int
    hidden: int
    ffn: int
    expert_ffn: int
    heads: int
    vocab: int = VOCAB_SIZE
    head_dim: int = 64
    max_positions: int = 2048
    experts: int = 8
    top_k: int = 2

    def moe_layers(self) -> list[int]:
        return list(range(1, self.layers, 2))

    def formula_params(self) -> int:
        d, f, fe, L, V = self.hidden, self.ffn, self.expert_ffn, self.layers, self.vocab
        n_moe = len(self.moe_layers())
        n_dense = L - n_moe
        base = (
            V * d + L * (4 * d * d + 2 * d) + d
        )  # tied embedding, attention, 2 norms/layer, final norm
        return base + n_dense * 3 * d * f + n_moe * (d * self.experts + self.experts * 3 * d * fe)

    def formula_active_params(self) -> int:
        """Per-token active parameters: full (tied) embedding, attention, dense FFN, norms, and per MoE
        layer the router plus ``top_k`` experts. This is a parameter count, not token FLOPs."""
        d, f, fe, L, V = self.hidden, self.ffn, self.expert_ffn, self.layers, self.vocab
        n_moe = len(self.moe_layers())
        n_dense = L - n_moe
        base = V * d + L * (4 * d * d + 2 * d) + d
        return base + n_dense * 3 * d * f + n_moe * (d * self.experts + self.top_k * 3 * d * fe)


MOE_SPECS: dict[str, MoESpec] = {
    "moe_m67": MoESpec("moe_m67", 8, 512, 1376, 688, 8),
    "moe_m195": MoESpec("moe_m195", 12, 768, 2048, 1024, 12),
    "moe_m653": MoESpec("moe_m653", 24, 1024, 2816, 1408, 16),
    "moe_m1182": MoESpec("moe_m1182", 20, 1536, 4096, 2048, 24),
    # CPU-test configuration (not a research model): head dim 16, 4 layers so that 2 are MoE.
    "tiny": MoESpec("tiny", 4, 64, 128, 64, 4, vocab=512, head_dim=16, max_positions=128),
}
_ALIASES = {"m67": "moe_m67", "m195": "moe_m195", "m653": "moe_m653", "m1182": "moe_m1182"}


def moe_spec(name: str) -> MoESpec:
    name = _ALIASES.get(name, name)
    try:
        return MOE_SPECS[name]
    except KeyError:
        raise KeyError(f"unknown MoE model {name!r}; known: {sorted(MOE_SPECS)}") from None


# ---------------------------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------------------------
class MoEConfig(PretrainedConfig):
    """``model_type = physopt_moe``. ``moe_layers`` (0-based) is derived from the stride rule unless given."""

    model_type = "physopt_moe"

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        hidden_size: int = 512,
        intermediate_size: int = 1376,
        expert_intermediate_size: int = 688,
        num_hidden_layers: int = 8,
        num_attention_heads: int = 8,
        head_dim: int = 64,
        num_experts: int = 8,
        num_experts_per_tok: int = 2,
        moe_layers: list[int] | None = None,
        routing_policy: str = "hash",
        hash_weights: list[float] | None = None,
        hash_seed: int = 0,
        aux_loss_coef: float = 0.01,
        z_loss_coef: float = 0.001,
        max_position_embeddings: int = 2048,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
        initializer_range: float = 0.02,
        activation_checkpointing: bool = False,
        tie_word_embeddings: bool = True,
        **kwargs: Any,
    ) -> None:
        if routing_policy not in ROUTING_POLICIES:
            raise ValueError(
                f"routing_policy must be one of {ROUTING_POLICIES}, got {routing_policy!r}"
            )
        if hidden_size != num_attention_heads * head_dim:
            raise ValueError("hidden_size must equal num_attention_heads * head_dim (full MHA)")
        if not 1 <= num_experts_per_tok <= num_experts:
            raise ValueError("need 1 <= num_experts_per_tok <= num_experts")
        if hash_weights is not None and len(hash_weights) != num_experts_per_tok:
            raise ValueError("hash_weights must have num_experts_per_tok entries")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.expert_intermediate_size = expert_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_layers = (
            list(range(1, num_hidden_layers, 2))
            if moe_layers is None
            else [int(i) for i in moe_layers]
        )
        self.routing_policy = routing_policy
        self.hash_weights = None if hash_weights is None else [float(w) for w in hash_weights]
        self.hash_seed = int(hash_seed)
        self.aux_loss_coef = float(aux_loss_coef)
        self.z_loss_coef = float(z_loss_coef)
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.initializer_range = initializer_range
        self.activation_checkpointing = bool(activation_checkpointing)
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)


def moe_config(spec: MoESpec | str, **overrides: Any) -> MoEConfig:
    if isinstance(spec, str):
        spec = moe_spec(spec)
    cfg: dict[str, Any] = {
        "vocab_size": spec.vocab,
        "hidden_size": spec.hidden,
        "intermediate_size": spec.ffn,
        "expert_intermediate_size": spec.expert_ffn,
        "num_hidden_layers": spec.layers,
        "num_attention_heads": spec.heads,
        "head_dim": spec.head_dim,
        "num_experts": spec.experts,
        "num_experts_per_tok": spec.top_k,
        "max_position_embeddings": spec.max_positions,
    }
    cfg.update(overrides)
    return MoEConfig(**cfg)


# ---------------------------------------------------------------------------------------------
# hash routing
# ---------------------------------------------------------------------------------------------
_MASK64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    """The split-mix64 finaliser on Python integers (exact, platform independent)."""
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def hash_slot(key: int, layer: int, seed: int) -> int:
    """64-bit hash of (document key, layer, seed): the layer and seed enter before the key."""
    return splitmix64(
        (int(key) & _MASK64) ^ splitmix64(((int(seed) & _MASK64) << 20) ^ (int(layer) + 1))
    )


def expert_combinations(num_experts: int, top_k: int) -> torch.Tensor:
    """All ``C(E, k)`` expert subsets in lexicographic order, ``[C, k]`` int64."""
    return torch.tensor(list(itertools.combinations(range(num_experts), top_k)), dtype=torch.int64)


_PAIR_MEMO: dict[tuple[int, int, int, int], int] = {}  # pure function of its key: no mode state


def hash_combo_index(keys: torch.Tensor, layer: int, seed: int, n_combos: int) -> torch.Tensor:
    """``[T]`` int64 index into :func:`expert_combinations` for every token key (device of ``keys``)."""
    uniq, inverse = torch.unique(keys.reshape(-1), return_inverse=True)
    values = []
    for k in uniq.tolist():
        memo_key = (int(k), layer, seed, n_combos)
        v = _PAIR_MEMO.get(memo_key)
        if v is None:
            if len(_PAIR_MEMO) > 2_000_000:
                _PAIR_MEMO.clear()
            v = _PAIR_MEMO[memo_key] = hash_slot(k, layer, seed) % n_combos
        values.append(v)
    table = torch.tensor(values, dtype=torch.int64, device=keys.device)
    return table[inverse]


# ---------------------------------------------------------------------------------------------
# recorder protocol and routing info
# ---------------------------------------------------------------------------------------------
class RoutingRecorder(Protocol):
    """What a MoE layer needs from the surrounding trainer. The recipe binds one that talks to the Runner."""

    telemetry: bool

    def add(self, key: str, value: torch.Tensor) -> None:
        """Add to a per-step statistic that is summed over microbatches and ranks (``runner.stats.add``)."""

    def valid_mask(self, shape: tuple[int, int], device: torch.device) -> torch.Tensor | None:
        """``[B*L]`` bool, True at counted (``loss_mask == 1``) positions; None = no formal microbatch."""

    def doc_keys(self, shape: tuple[int, int], device: torch.device) -> torch.Tensor | None:
        """``[B*L]`` int64 per-token document keys of the current microbatch, or None."""


class AuxCollector:
    """Collects the differentiable auxiliary scalar of every MoE layer of one forward."""

    def __init__(self, keep: bool = True) -> None:
        self.keep = keep
        self.terms: list[torch.Tensor] = []

    def add(self, value: torch.Tensor) -> None:
        if self.keep:
            self.terms.append(value)

    def total(self) -> torch.Tensor:
        return torch.stack(self.terms).sum()


@dataclass
class RoutingInfo:
    """Everything a layer needs, resolved once per forward (explicit, so recompute sees the same)."""

    mode: ModelMode
    keys: torch.Tensor | None  # [B*L] int64, hash policy
    valid: torch.Tensor | None  # [B*L] bool
    recorder: RoutingRecorder | None
    aux: AuxCollector | None


_EXPLICIT_KEYS: contextvars.ContextVar[torch.Tensor | None] = contextvars.ContextVar(
    "physopt_routing_keys", default=None
)


@contextlib.contextmanager
def routing_keys(keys: torch.Tensor) -> Iterator[None]:
    """Explicit per-token document keys ``[B, L]`` (or ``[B*L]``) for forwards outside a Runner microbatch
    (evaluation, probes). Inside a Runner training microbatch the recorder supplies them."""
    token = _EXPLICIT_KEYS.set(keys)
    try:
        yield
    finally:
        _EXPLICIT_KEYS.reset(token)


_AUX_COLLECTOR: contextvars.ContextVar[AuxCollector | None] = contextvars.ContextVar(
    "physopt_aux_collector", default=None
)


@contextlib.contextmanager
def aux_collection(collector: AuxCollector | None) -> Iterator[None]:
    token = _AUX_COLLECTOR.set(collector)
    try:
        yield
    finally:
        _AUX_COLLECTOR.reset(token)


# ---------------------------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Llama RMSNorm; computed in at least FP32 (FP64 stays FP64)."""

    def __init__(self, hidden: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = torch.promote_types(x.dtype, torch.float32)
        h = x.to(dt)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * h.to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rope_tables(
    length: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split-half rotary tables ``[L, head_dim]`` (HF Llama convention), computed in >= FP32."""
    dt = torch.promote_types(dtype, torch.float32)
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.int64).to(dt) / head_dim)
    )
    freqs = torch.arange(length, device=device).to(dt)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


class MoEAttention(nn.Module):
    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        d = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, length, _ = x.shape
        shape = (b, length, self.num_heads, self.head_dim)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        cos_, sin_ = cos.to(q.dtype)[None, None], sin.to(q.dtype)[None, None]
        q = q * cos_ + rotate_half(q) * sin_
        k = k * cos_ + rotate_half(k) * sin_
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(b, length, -1))


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, inner: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inner, bias=False)
        self.up_proj = nn.Linear(hidden, inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def balance_and_z(
    logits: torch.Tensor, chosen: torch.Tensor, valid: torch.Tensor | None, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Auxiliary terms of one MoE layer on one microbatch, over the **valid** tokens only.

    ``balance = E * sum_e f_e * P_e`` with ``f_e`` the fraction of the ``k * n`` routing slots sent to
    expert e (no gradient) and ``P_e`` the mean softmax probability of e (1.0 when perfectly balanced);
    ``z = mean_t logsumexp(logits_t)^2``. ``n`` = number of valid tokens of the microbatch (clamped to 1
    so that an empty microbatch yields finite zeros). The weighting across microbatches (denominator)
    is applied by :class:`MoELogitsModule`.
    """
    mask = (
        torch.ones(logits.shape[0], device=logits.device, dtype=logits.dtype)
        if valid is None
        else valid.to(logits.dtype)
    )
    n = mask.sum().clamp(min=1.0)
    probs = torch.softmax(logits, dim=-1)
    onehot = F.one_hot(chosen, num_experts).sum(1).to(logits.dtype)  # [T, E] slots per token
    f = (onehot * mask[:, None]).sum(0) / (n * chosen.shape[1])
    p = (probs * mask[:, None]).sum(0) / n
    balance = num_experts * (f.detach() * p).sum()
    z = ((torch.logsumexp(logits, dim=-1) ** 2) * mask).sum() / n
    return balance, z


class MoEFeedForward(nn.Module):
    """``num_experts`` independent SwiGLU experts, top-k per token, no shared expert, no dropping."""

    def __init__(self, config: MoEConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.policy = config.routing_policy
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.hash_seed = config.hash_seed
        self.aux_coef = config.aux_loss_coef
        self.z_coef = config.z_loss_coef
        w = config.hash_weights or [1.0 / self.top_k] * self.top_k
        self.hash_weights = tuple(float(x) for x in w)
        self.router = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                SwiGLU(config.hidden_size, config.expert_intermediate_size)
                for _ in range(config.num_experts)
            ]
        )
        self.stat_prefix = f"moe/L{layer_idx}"

    # ---- routing --------------------------------------------------------------------------
    def router_logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """Router logits in at least FP32 (autocast off); FP64 models stay FP64."""
        dt = torch.promote_types(tokens.dtype, torch.float32)
        with torch.autocast(tokens.device.type, enabled=False):
            return F.linear(tokens.to(dt), self.router.weight.to(dt))

    def route(
        self, tokens: torch.Tensor, info: RoutingInfo
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``(chosen [T,k], weights [T,k], router logits or None)``."""
        if self.policy == "hash":
            if info.keys is None:
                raise ValueError(
                    "routing_policy='hash' needs per-token document keys: run inside a Runner training "
                    "microbatch, or wrap the forward in physopt.models.moe.routing_keys(keys)"
                )
            combos = expert_combinations(self.num_experts, self.top_k).to(tokens.device)
            idx = hash_combo_index(info.keys, self.layer_idx, self.hash_seed, combos.shape[0])
            chosen = combos[idx]
            w = torch.tensor(self.hash_weights, dtype=torch.float32, device=tokens.device)
            weights = w[None, :].expand(chosen.shape[0], -1)
            logits = None
            if (
                info.recorder is not None
                and info.recorder.telemetry
                and info.mode is ModelMode.TRAIN
            ):
                with torch.no_grad():
                    logits = self.router_logits(tokens)  # diagnostics only; carries no gradient
            return chosen, weights, logits
        logits = self.router_logits(tokens)
        probs = torch.softmax(logits, dim=-1)
        top_p, chosen = probs.topk(self.top_k, dim=-1)
        weights = top_p / top_p.sum(dim=-1, keepdim=True)
        return chosen, weights, logits

    # ---- dispatch -------------------------------------------------------------------------
    def dispatch(
        self, tokens: torch.Tensor, chosen: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        k = chosen.shape[1]
        flat = chosen.reshape(-1)
        order = flat.argsort(stable=True)
        counts = torch.bincount(
            flat, minlength=self.num_experts
        ).tolist()  # one host sync per layer
        token_of_slot = order // k
        weight_of_slot = weights.reshape(-1).index_select(0, order)
        out = torch.zeros_like(tokens)
        start = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue  # an expert with no token is not run: its parameters get no gradient
            rows = token_of_slot[start : start + n]
            h = self.experts[e](tokens.index_select(0, rows))
            w = weight_of_slot[start : start + n, None].to(out.dtype)
            out.index_add_(0, rows, h.to(out.dtype) * w)
            start += n
        return out

    def forward(self, x: torch.Tensor, info: RoutingInfo) -> torch.Tensor:
        b, length, d = x.shape
        tokens = x.reshape(-1, d)
        chosen, weights, logits = self.route(tokens, info)
        out = self.dispatch(tokens, chosen, weights)
        self._report(chosen, logits, info)
        return out.reshape(b, length, d)

    # ---- counts, telemetry, auxiliary terms -------------------------------------------------
    def _report(self, chosen: torch.Tensor, logits: torch.Tensor | None, info: RoutingInfo) -> None:
        rec = info.recorder
        if rec is not None and info.mode is ModelMode.TRAIN:
            valid = info.valid
            onehot = F.one_hot(chosen, self.num_experts).sum(1)  # [T, E] slots per token
            if valid is not None:
                onehot = onehot * valid[:, None].to(onehot.dtype)
            rec.add(f"{self.stat_prefix}/n_e", onehot.sum(0))
            if rec.telemetry and logits is not None:
                lg = logits.detach()
                probs = torch.softmax(lg, dim=-1)
                ent = -(probs * probs.clamp(min=EPS).log()).sum(-1)
                if valid is not None:
                    ent = ent * valid.to(ent.dtype)
                rec.add(f"{self.stat_prefix}/entropy_sum", ent.sum())
        if info.aux is not None and self.policy == "learned_top2" and logits is not None:
            balance, z = balance_and_z(logits, chosen, info.valid, self.num_experts)
            info.aux.add(self.aux_coef * balance + self.z_coef * z)


class MoEDecoderLayer(nn.Module):
    def __init__(self, config: MoEConfig, layer_idx: int) -> None:
        super().__init__()
        self.is_moe = layer_idx in config.moe_layers
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = MoEAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp: nn.Module = (
            MoEFeedForward(config, layer_idx)
            if self.is_moe
            else SwiGLU(config.hidden_size, config.intermediate_size)
        )

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, info: RoutingInfo
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        h = self.post_attention_layernorm(x)
        h = self.mlp(h, info) if self.is_moe else self.mlp(h)
        return x + h


class MoEModel(nn.Module):
    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [MoEDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)


class MoEForCausalLM(PreTrainedModel):
    """HF-compatible MoE language model; ``forward`` returns logits only (CE is computed outside)."""

    config_class = MoEConfig
    base_model_prefix = "model"
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}  # noqa: RUF012 - HF class attribute

    def __init__(self, config: MoEConfig) -> None:
        super().__init__(config)
        self.model = MoEModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._recorder: RoutingRecorder | None = (
            None  # plain attribute: set by the recipe, never by a forward
        )
        self.post_init()

    # ---- HF plumbing ----------------------------------------------------------------------
    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, value: nn.Module) -> None:
        self.lm_head = value

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    # ---- recorder -------------------------------------------------------------------------
    def set_recorder(self, recorder: RoutingRecorder | None) -> None:
        self._recorder = recorder

    # ---- forward --------------------------------------------------------------------------
    def routing_info(self, input_ids: torch.Tensor) -> RoutingInfo:
        mode = current_mode()
        rec = self._recorder
        b, length = input_ids.shape
        valid = keys = None
        if mode is ModelMode.TRAIN and rec is not None:
            valid = rec.valid_mask((b, length), input_ids.device)
        if self.config.routing_policy == "hash":
            explicit = _EXPLICIT_KEYS.get()
            if explicit is not None:
                keys = explicit.reshape(-1).to(input_ids.device, torch.int64)
                if keys.numel() != b * length:
                    raise ValueError(
                        f"routing_keys has {keys.numel()} entries, forward has {b * length} tokens"
                    )
            elif rec is not None:
                keys = rec.doc_keys((b, length), input_ids.device)
        return RoutingInfo(
            mode, keys, valid, rec if mode is ModelMode.TRAIN else None, _AUX_COLLECTOR.get()
        )

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **_: Any) -> CausalLMOutput:
        cfg = self.config
        info = self.routing_info(input_ids)
        x = self.model.embed_tokens(input_ids)
        cos, sin = rope_tables(input_ids.shape[1], cfg.head_dim, cfg.rope_theta, x.device, x.dtype)
        for layer in self.model.layers:
            x = self._run_layer(layer, x, cos, sin, info)
        x = self.model.norm(x)
        return CausalLMOutput(logits=self.lm_head(x))

    def _run_layer(
        self,
        layer: MoEDecoderLayer,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        info: RoutingInfo,
    ) -> torch.Tensor:
        if not (self.config.activation_checkpointing and self.training and torch.is_grad_enabled()):
            return layer(x, cos, sin, info)
        calls = {"n": 0}

        def run(h: torch.Tensor) -> torch.Tensor:
            calls["n"] += 1
            if calls["n"] == 1:
                return layer(h, cos, sin, info)
            # re-forward during backward: the same autograd graph (an auxiliary term is recomputed iff
            # the first pass had one, so the saved-tensor count matches), nothing reported or collected
            again = dataclasses.replace(
                info,
                mode=ModelMode.RECOMPUTE,
                recorder=None,
                aux=None if info.aux is None else AuxCollector(keep=False),
            )
            with model_mode(ModelMode.RECOMPUTE):
                return layer(h, cos, sin, again)

        return checkpoint(run, x, use_reentrant=False)


# ---------------------------------------------------------------------------------------------
# auxiliary-loss injection
# ---------------------------------------------------------------------------------------------
class _AuxGrad(torch.autograd.Function):
    """Identity on ``logits``; in backward the scalar ``aux`` receives the gradient ``scale``."""

    @staticmethod
    def forward(
        ctx: Any, logits: torch.Tensor, aux: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(scale)
        return logits.view_as(logits)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        (scale,) = ctx.saved_tensors
        return grad, scale.to(grad.dtype).reshape(()), None


class AuxScale(Protocol):
    def __call__(
        self, valid: torch.Tensor | None, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor: ...


class MoELogitsModule(nn.Module):
    """``input_ids -> logits`` for DDP; adds the ``learned_top2`` auxiliary gradient.

    Objective of a step (``N`` = global valid-token count, the CE denominator; ``W`` = ranks)::

        J = sum_mb S_mb / N  +  sum_mb (n_mb / N) * aux_mb,    aux_mb = sum_layers (a * balance + b * z)

    where ``balance`` / ``z`` (:func:`balance_and_z`) are computed per microbatch over its ``n_mb`` valid
    tokens. The auxiliary denominator is therefore ``N`` (the same global valid tokens as the CE) with
    microbatch-local statistics inside each term: the objective is invariant to the number of ranks ``W``
    but not to ``microbatch_size`` (the Runner scales every microbatch by ``W / N``; the auxiliary
    gradient is scaled by ``W * n_mb / N`` here). An empty microbatch has ``n_mb = 0`` and contributes
    nothing. The logged loss is the CE alone.
    """

    def __init__(self, model: MoEForCausalLM, aux_scale: AuxScale | None = None) -> None:
        super().__init__()
        self.model = model
        self._aux_scale = aux_scale  # set by the recipe once a Runner exists

    def bind_aux_scale(self, fn: AuxScale | None) -> None:
        self._aux_scale = fn

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        cfg = self.model.config
        wants_aux = (
            current_mode() is ModelMode.TRAIN
            and cfg.routing_policy == "learned_top2"
            and (cfg.aux_loss_coef > 0 or cfg.z_loss_coef > 0)
            and self._aux_scale is not None
        )
        collector = AuxCollector() if wants_aux else None
        with aux_collection(collector):
            logits = self.model(input_ids).logits
        if collector is None or not collector.terms:
            return logits
        valid = self.model.routing_info(input_ids).valid
        scale = self._aux_scale(
            valid, logits.device, torch.promote_types(logits.dtype, torch.float32)
        )  # type: ignore[misc]
        return _AuxGrad.apply(logits, collector.total(), scale)


# ---------------------------------------------------------------------------------------------
# adapter, builders, accounting
# ---------------------------------------------------------------------------------------------
def classify_moe(name: str) -> tuple[int | None, str, int | None]:
    """``(layer, role, expert)`` of a ``MoEForCausalLM`` parameter path."""
    import re

    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    layer = int(m.group(1)) if m else None
    if "embed_tokens" in name:
        return layer, "embedding", None
    if "lm_head" in name:
        return layer, "lm_head", None
    expert_m = re.search(r"\.experts\.(\d+)\.(gate|up|down)_proj", name)
    if expert_m:
        return layer, f"expert_{expert_m.group(2)}", int(expert_m.group(1))
    if ".router." in name:
        return layer, "router", None
    for needle, role in (
        ("q_proj", "attn_q"),
        ("k_proj", "attn_k"),
        ("v_proj", "attn_v"),
        ("o_proj", "attn_o"),
        ("gate_proj", "mlp_gate"),
        ("up_proj", "mlp_up"),
        ("down_proj", "mlp_down"),
        ("layernorm", "norm"),
    ):
        if needle in name:
            return layer, role, None
    if name.endswith("norm.weight"):
        return layer, "norm", None
    return layer, "other", None


class MoEAdapter(ModelAdapter):
    """``ModelAdapter`` for :class:`MoEForCausalLM`: roles with expert index, and the aux-loss logits module."""

    def __init__(self, model: MoEForCausalLM) -> None:
        super().__init__(model, classify_moe)
        self._logits = MoELogitsModule(model)

    @property
    def config(self) -> MoEConfig:
        return self.model.config  # type: ignore[return-value]

    def logits_module(self) -> nn.Module:
        return self._logits

    def moe_layer_indices(self) -> list[int]:
        return list(self.config.moe_layers)

    def layout(self) -> str:
        """The printed layer map (plan.md section 4: 0-based odd layers are MoE)."""
        kinds = [
            "MoE" if i in self.config.moe_layers else "Dense"
            for i in range(self.config.num_hidden_layers)
        ]
        return ", ".join(f"{i}:{k}" for i, k in enumerate(kinds))


def build_moe(
    name: MoESpec | str,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    **config_overrides: Any,
) -> MoEAdapter:
    """Randomly initialised MoE (init is a pure function of ``seed``; the global RNG is untouched)."""
    spec = name if isinstance(name, MoESpec) else moe_spec(name)
    cfg = moe_config(spec, **config_overrides)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = MoEForCausalLM(cfg)
    model = model.to(device=device, dtype=dtype)
    adapter = MoEAdapter(model)
    if not config_overrides:
        expected = spec.formula_params()
        got = adapter.num_parameters()
        assert got == expected, f"{spec.name}: {got:,} unique parameters, formula says {expected:,}"
    return adapter


def count_moe_params(spec: MoESpec | str) -> dict[str, int]:
    """Exact counts from the real module structure on the meta device.

    ``total``: unique parameters (tied embedding once). ``active``: per-token active parameters (full
    embedding once, all attention / norm / dense FFN parameters, and per MoE layer the router plus
    ``top_k`` experts). ``expert`` / ``router`` / ``embedding``: sub-totals.
    """
    spec = spec if isinstance(spec, MoESpec) else moe_spec(spec)
    with torch.device("meta"):
        model = MoEForCausalLM(moe_config(spec))
    adapter = MoEAdapter(model)
    total = adapter.num_parameters()
    expert = sum(p.numel() for s, p in zip(adapter.specs, adapter.params) if s.expert is not None)
    router = sum(p.numel() for s, p in zip(adapter.specs, adapter.params) if s.role == "router")
    embedding = sum(
        p.numel() for s, p in zip(adapter.specs, adapter.params) if s.role == "embedding"
    )
    active = total - expert + expert * spec.top_k // spec.experts
    return {
        "total": total,
        "active": active,
        "expert": expert,
        "router": router,
        "embedding": embedding,
    }


def measure_forward_flops(adapter: MoEAdapter, batch: int = 1, seq: int = 128) -> int:
    """Forward FLOPs of one ``[batch, seq]`` pass measured with ``torch.utils.flop_counter``.

    Convention: matmul-family ops only (what the counter knows); attention runs on the ``MATH`` SDPA backend
    so that the score and value products are counted as full ``S x S`` matmuls (``4 * B * H * S^2 * Dh`` per
    layer; a causal kernel does about half). With top-k and no token dropping the expert FLOPs do not depend
    on the routing; the router matmul is counted only when it is evaluated (``learned_top2``, not ``hash``).
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode

    p = adapter.params[0]
    ids = torch.zeros(batch, seq, dtype=torch.long, device=p.device)
    keys = torch.arange(batch * seq, device=p.device) // max(1, seq // 4)
    with (
        torch.no_grad(),
        FlopCounterMode(display=False) as fc,
        model_mode(ModelMode.EVAL),
        sdpa_kernel(SDPBackend.MATH),
    ):
        if adapter.config.routing_policy == "hash":
            with routing_keys(keys):
                adapter.model(ids)
        else:
            adapter.model(ids)
    return int(fc.get_total_flops())


def closed_form_forward_flops(spec: MoESpec, batch: int, seq: int, routing_policy: str) -> int:
    """The matmul FLOPs :func:`measure_forward_flops` must give (a check, and the formula used in the reports)."""
    t, d = batch * seq, spec.hidden
    n_moe = len(spec.moe_layers())
    n_dense = spec.layers - n_moe
    ffn = lambda f: 2 * t * d * f * 3
    attn = spec.layers * (2 * t * d * d * 4 + 4 * batch * spec.heads * seq * seq * spec.head_dim)
    router = n_moe * 2 * t * d * spec.experts if routing_policy == "learned_top2" else 0
    return (
        attn
        + n_dense * ffn(spec.ffn)
        + n_moe * spec.top_k * ffn(spec.expert_ffn)
        + router
        + 2 * t * d * spec.vocab
    )


def describe_moe(name: str, *, flops_seq: int | None = 128) -> str:
    spec = moe_spec(name)
    c = count_moe_params(spec)
    lines = [
        (
            f"{spec.name}: layers={spec.layers} hidden={spec.hidden} dense_ffn={spec.ffn}"
            f" expert_ffn={spec.expert_ffn} experts={spec.experts} top_k={spec.top_k} heads={spec.heads}"
        ),
        f"  MoE layers (0-based): {spec.moe_layers()}  (odd layers; layer 0 is Dense)",
        f"  total unique parameters : {c['total']:,}  (formula {spec.formula_params():,})",
        (
            f"  active per token        : {c['active']:,}  (formula {spec.formula_active_params():,};"
            " full tied embedding + attention + dense FFN + norms + router + top_k experts per MoE layer)"
        ),
        f"  of which experts {c['expert']:,}, routers {c['router']:,}, embedding {c['embedding']:,}",
    ]
    if flops_seq:
        for policy in ROUTING_POLICIES:
            flops = measure_forward_flops(build_moe(spec, routing_policy=policy), 1, flops_seq)
            lines.append(
                f"  measured forward FLOPs, {policy} (1x{flops_seq} tokens, torch FlopCounterMode, MATH sdpa):"
                f" {flops:,} ({flops / flops_seq / 1e6:.2f} MFLOP/token)"
            )
    return "\n".join(lines)
