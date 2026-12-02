"""``ParameterSpec`` / ``ModelAdapter`` and the model-mode context (H00 section 3.2).

Every *unique* parameter (by ``Parameter`` identity) gets a stable logical name, its shared aliases,
layer / role / shape and a slot for the optimizer layer's owner. A tied embedding / lm_head appears
exactly once, with the second name recorded as an alias.

The mode context (``train / probe / recompute / eval``) is readable anywhere via
:func:`current_mode`; model code that keeps Python-side counters (MoE routing exposure, loss-free
bias) must consult it instead of ``module.training``: only a formal ``TRAIN`` forward may commit
statistics (H00 section 6.2).
"""

from __future__ import annotations

import contextlib
import contextvars
import enum
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


class ModelMode(str, enum.Enum):
    TRAIN = "train"
    PROBE = "probe"
    RECOMPUTE = "recompute"
    EVAL = "eval"


# Outside any context the model is in EVAL: the safe default, nothing is counted or committed.
_MODE: contextvars.ContextVar[ModelMode] = contextvars.ContextVar(
    "physopt_model_mode", default=ModelMode.EVAL
)


def current_mode() -> ModelMode:
    return _MODE.get()


@contextlib.contextmanager
def model_mode(mode: ModelMode | str) -> Iterator[ModelMode]:
    mode = ModelMode(mode)
    token = _MODE.set(mode)
    try:
        yield mode
    finally:
        _MODE.reset(token)


@dataclass
class ParameterSpec:
    """Stable semantic identity of one unique parameter."""

    name: str  # logical name = the first (canonical) module path
    aliases: tuple[str, ...]  # other module paths that point at the same Parameter
    layer: int | None  # 0-based transformer layer, None for embeddings / final norm
    role: str  # embedding | attn_q | attn_k | attn_v | attn_o | mlp_gate | mlp_up | mlp_down | norm | ...
    shape: tuple[int, ...]
    is_matrix: bool  # exactly two dimensions
    expert: int | None = None  # reserved for MoE adapters
    owner: int | None = None  # filled by the optimizer layer (None = replicated / not assigned)

    def identity(self) -> tuple[str, tuple[int, ...]]:
        return (self.name, self.shape)


_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_ROLE_RULES: tuple[tuple[str, str], ...] = (
    ("embed_tokens", "embedding"),
    ("lm_head", "lm_head"),
    ("q_proj", "attn_q"),
    ("k_proj", "attn_k"),
    ("v_proj", "attn_v"),
    ("o_proj", "attn_o"),
    ("gate_proj", "mlp_gate"),
    ("up_proj", "mlp_up"),
    ("down_proj", "mlp_down"),
    ("input_layernorm", "norm"),
    ("post_attention_layernorm", "norm"),
    ("norm", "norm"),
)


def default_classify(name: str) -> tuple[int | None, str, int | None]:
    """(layer, role, expert) from a Llama-style module path."""
    m = _LAYER_RE.search(name)
    layer = int(m.group(1)) if m else None
    role = "other"
    for needle, r in _ROLE_RULES:
        if needle in name:
            role = r
            break
    return layer, role, None


class _LogitsModule(nn.Module):
    """``input_ids -> logits`` view of the wrapped model; DDP wraps this, not the HF model."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids, use_cache=False)
        return out.logits if hasattr(out, "logits") else out


class ModelAdapter:
    """Lists unique parameters (deduplicated by identity) with their :class:`ParameterSpec`."""

    def __init__(
        self,
        model: nn.Module,
        classify: Callable[[str], tuple[int | None, str, int | None]] = default_classify,
    ) -> None:
        self.model = model
        by_id: dict[int, int] = {}
        self.specs: list[ParameterSpec] = []
        self.params: list[nn.Parameter] = []
        for name, p in model.named_parameters(remove_duplicate=False):
            idx = by_id.get(id(p))
            if idx is not None:
                spec = self.specs[idx]
                spec.aliases = (*spec.aliases, name)
                continue
            layer, role, expert = classify(name)
            by_id[id(p)] = len(self.specs)
            self.specs.append(
                ParameterSpec(
                    name=name,
                    aliases=(),
                    layer=layer,
                    role=role,
                    shape=tuple(p.shape),
                    is_matrix=p.ndim == 2,
                    expert=expert,
                )
            )
            self.params.append(p)
        self._index = {s.name: i for i, s in enumerate(self.specs)}

    # ---- parameters -------------------------------------------------------------------
    def named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [(s.name, p) for s, p in zip(self.specs, self.params, strict=True)]

    def parameter(self, name: str) -> nn.Parameter:
        return self.params[self._index[name]]

    def spec(self, name: str) -> ParameterSpec:
        return self.specs[self._index[name]]

    def names(self) -> list[str]:
        return [s.name for s in self.specs]

    def num_parameters(self) -> int:
        """Exact parameter count over *unique* parameters."""
        return sum(p.numel() for p in self.params)

    def shared_map(self) -> dict[str, list[str]]:
        """canonical name -> aliases, only for parameters that are shared."""
        return {s.name: list(s.aliases) for s in self.specs if s.aliases}

    def schema(self) -> list[dict[str, Any]]:
        """Ordered (name, shape) list: the identity a checkpoint is verified against."""
        return [{"name": s.name, "shape": list(s.shape)} for s in self.specs]

    # ---- buffers ----------------------------------------------------------------------
    def named_buffers(self) -> list[tuple[str, torch.Tensor]]:
        return list(self.model.named_buffers())

    # ---- forward ----------------------------------------------------------------------
    def logits_module(self) -> nn.Module:
        """The module DDP wraps. Subclasses with their own forward override this."""
        return _LogitsModule(self.model)

    @staticmethod
    def mode(mode: ModelMode | str):
        return model_mode(mode)

    # ---- owners -----------------------------------------------------------------------
    def set_owners(self, owners: dict[str, int]) -> None:
        unknown = set(owners) - set(self._index)
        if unknown:
            raise KeyError(f"unknown parameters in owner map: {sorted(unknown)}")
        for n, o in owners.items():
            self.spec(n).owner = o

    def describe(self) -> str:
        lines = [f"{len(self.specs)} unique parameters, {self.num_parameters():,} elements"]
        for s in self.specs:
            alias = f"  (= {', '.join(s.aliases)})" if s.aliases else ""
            lines.append(
                f"  {s.name:60s} {s.shape!s:18s} layer={s.layer} role={s.role}"
                f" matrix={s.is_matrix}{alias}"
            )
        return "\n".join(lines)


@dataclass
class ParamGroupSpec:
    """A named optimizer group over unique parameter names (used for decay / clip grouping)."""

    name: str
    params: list[str]
    weight_decay: float
    clip_norm: float | None = None
    lr_scale: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)


def decay_groups(
    adapter: ModelAdapter,
    weight_decay: float,
    rule: str = "ndim_lt_2",
    no_decay_names: Sequence[str] = (),
) -> list[ParamGroupSpec]:
    """Partition the unique parameters into decay / no-decay groups.

    ``rule``: ``none`` (everything decays), ``ndim_lt_2`` (vectors such as norm scales do not
    decay; matrices and embeddings do) or ``ndim_lt_2_and_embedding``. ``no_decay_names`` adds
    substring matches. The partition is exact: every unique parameter is in exactly one group.
    """
    if rule not in {"none", "ndim_lt_2", "ndim_lt_2_and_embedding"}:
        raise ValueError(f"unknown decay rule {rule!r}")
    decay: list[str] = []
    no_decay: list[str] = []
    for spec, p in zip(adapter.specs, adapter.params, strict=True):
        skip = False
        if rule in {"ndim_lt_2", "ndim_lt_2_and_embedding"} and p.ndim < 2:
            skip = True
        if rule == "ndim_lt_2_and_embedding" and spec.role in {"embedding", "lm_head"}:
            skip = True
        if any(s in spec.name for s in no_decay_names):
            skip = True
        (no_decay if skip else decay).append(spec.name)
    groups = []
    if decay:
        groups.append(ParamGroupSpec("decay", decay, weight_decay))
    if no_decay:
        groups.append(ParamGroupSpec("no_decay", no_decay, 0.0))
    return groups
