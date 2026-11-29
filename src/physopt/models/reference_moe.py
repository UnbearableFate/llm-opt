"""Adapter for the vendored muon-moe-routing model (``reference_reproduction``).

The model, tier configuration, partitions and ``update_biases`` are used **as they are** from
``vendor/muon-moe-routing/code/tfg`` (commit 7c5c66a, MIT License, Copyright (c) 2026 Marcos Hernanz
Anton; https://github.com/marcoshernanz/muon-moe-routing). No vendor file is modified, nothing is copied:
this module only wraps it.

What the adapter adds around the unchanged ``tfg.model.LanguageModel``:

* :class:`ReferenceAdapter` (``ModelAdapter``): parameter roles from tfg ``optim.group_of`` semantics
  (``router / experts / shared / attention / dense / tables / norms``; tfg's single ``tables_and_norms``
  group is split by dimensionality), expert index and block layer, de-duplicated by ``Parameter`` identity
  (the head is untied, so there are no aliases); ``logits_module()`` calls the tfg model on token ids.
* Routing counts by a forward hook on each ``router`` linear: the hook sees the router logits, repeats the
  model's own selection ``topk(sigmoid(logits) + router_bias)`` and reports the per-expert slot counts over
  **valid** positions through ``runner.stats.add`` (TRAIN mode only; tfg's own recompute is skipped by a
  per-forward epoch, see ``_ReferenceLogits``). Nothing is copied or monkey-patched in the vendor code.
* Vendor Python-attribute caches (``router_logits``, ``expert_outputs``, ``residual`` ...) are never written:
  a forward pre-hook clears the ``training`` flag of every ``MixtureOfExperts`` / ``DecoderBlock`` on each call
  (the only thing those flags gate is the cache writes, the balance loss and the ``expert_load`` buffer),
  including tfg's own recompute inside backward. The numbers are bit-identical (tested).
* :func:`clip_units` / :class:`ReferenceClipHook`: tfg clips each **optimizer's** parameters at its own
  threshold (``train.py`` ``clip_norms[kind]``); a clip unit therefore spans several weight-decay groups,
  which the Runner's ``per_group`` policy (one clip per optimizer parameter group) cannot express, so the
  hook reproduces it exactly with ``torch.nn.utils.clip_grad_norm_`` per unit; :class:`ReferenceClipModule`
  runs it as the last module so that all other modules still see pre-clip gradients.
* :func:`reference_param_groups`: tfg's optimizer parameter groups (decay split, router group, LR ratios)
  as ``ParamGroupSpec`` s.
"""

from __future__ import annotations

import dataclasses
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from physopt.models.spec import ModelAdapter, ModelMode, ParamGroupSpec, current_mode

VENDOR_CODE = Path(__file__).resolve().parents[3] / "vendor" / "muon-moe-routing" / "code"
VENDOR_COMMIT = "7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d"


def tfg() -> Any:
    """The vendored ``tfg`` package with ``model`` / ``optim`` / ``tier`` imported (the vendor directory is put
    on ``sys.path`` if ``tfg`` is not importable yet; ``tfg.train`` / ``tfg.data`` are never imported)."""
    try:
        import tfg as pkg
    except ModuleNotFoundError:
        if not VENDOR_CODE.is_dir():
            raise ModuleNotFoundError(
                f"vendored tfg code not found at {VENDOR_CODE}: run `git submodule update --init vendor/muon-moe-routing`"
            ) from None
        sys.path.insert(0, str(VENDOR_CODE))
        import tfg as pkg
    import tfg.model
    import tfg.optim
    import tfg.tier

    return pkg


# ---------------------------------------------------------------------------------------------
# roles
# ---------------------------------------------------------------------------------------------
_BLOCK_RE = re.compile(r"(?:^|\.)blocks\.(\d+)\.")
_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")


def tfg_group_of(name: str, ndim: int) -> str:
    """tfg ``optim.group_of`` re-stated on a name and a dimensionality (checked against the vendor function)."""
    if ndim < 2 or name.startswith(("embed_tokens.", "lm_head.")):
        return "tables_and_norms"
    for group, marker in (
        ("router", ".router."),
        ("experts", ".experts."),
        ("shared", ".shared_expert."),
        ("attention", ".attn."),
        ("dense", ".ffn."),
    ):
        if marker in name:
            return group
    raise ValueError(f"no parameter group for {name}")


def reference_role(name: str, ndim: int) -> str:
    group = tfg_group_of(name, ndim)
    if group == "tables_and_norms":
        return "norms" if ndim < 2 else "tables"
    return group


def make_classifier(model: nn.Module):
    ndims = {n: p.ndim for n, p in model.named_parameters()}

    def classify(name: str) -> tuple[int | None, str, int | None]:
        m = _BLOCK_RE.search(name)
        layer = int(m.group(1)) if m else None
        e = _EXPERT_RE.search(name)
        return layer, reference_role(name, ndims[name]), int(e.group(1)) if e else None

    return classify


# ---------------------------------------------------------------------------------------------
# the logits module and the counting hooks
# ---------------------------------------------------------------------------------------------
class _ReferenceLogits(nn.Module):
    """``input_ids -> logits`` over the unchanged tfg model (tfg's forward takes ``tokens`` positionally)."""

    def __init__(self, adapter: ReferenceAdapter) -> None:
        super().__init__()
        self.model = adapter.model
        self._adapter = [adapter]  # list: keep the adapter out of the module tree

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # one epoch per outermost forward; tfg's recompute re-runs inside backward, within the same epoch
        self._adapter[0].forward_epoch += 1
        return self.model(input_ids)


class ReferenceAdapter(ModelAdapter):
    def __init__(self, model: nn.Module, tier: Any) -> None:
        super().__init__(model, make_classifier(model))
        self.tier = tier
        self.forward_epoch = 0
        self._counted: dict[int, int] = {}  # mixture index -> epoch already reported
        self._recorder: Any = None
        self._hooks: list[Any] = []
        self._logits = _ReferenceLogits(self)
        self._hold_vendor_stores_off()

    # ---- structure ------------------------------------------------------------------------
    def mixtures(self) -> list[tuple[int, Any]]:
        """``[(block index, MixtureOfExperts)]`` in block order."""
        mod = tfg().model
        return [
            (i, b.ffn)
            for i, b in enumerate(self.model.decoder.blocks)
            if isinstance(b.ffn, mod.MixtureOfExperts)
        ]

    def logits_module(self) -> nn.Module:
        return self._logits

    def _hold_vendor_stores_off(self) -> None:
        """Keep ``training`` cleared on every ``MixtureOfExperts`` / ``DecoderBlock`` whenever it runs.

        tfg writes ``expert_load``, ``router_logits``, ``expert_outputs``, ``router_input_units``, ``balance`` and
        ``residual`` only when ``self.training`` is set; those are plain Python attributes / buffers that a probe,
        an evaluation or a recompute forward must not touch (H00 section 6.2), and the counts this recipe needs
        come from the router hooks. ``model.train()`` (the Runner calls it every step) sets the flags again, so a
        forward pre-hook clears them on each call, including tfg's own activation re-forward inside backward.
        Nothing else in the vendor code reads these flags (``Decoder.training`` alone gates its recompute);
        outputs are bit-identical (tested).
        """
        mod = tfg().model

        def clear(module: nn.Module, _args: tuple) -> None:
            module.training = False

        for m in self.model.modules():
            if isinstance(m, (mod.MixtureOfExperts, mod.DecoderBlock)):
                m.register_forward_pre_hook(clear)

    # ---- counting hooks ---------------------------------------------------------------------
    def bind(self, recorder: Any) -> None:
        """Attach ``recorder`` (a :class:`~physopt.recipes.routing.RunnerRecorder`) and the router hooks."""
        self.unbind()
        self._recorder = recorder
        for idx, (layer, mixture) in enumerate(self.mixtures()):
            self._hooks.append(
                mixture.router.register_forward_hook(self._make_hook(idx, layer, mixture))
            )

    def unbind(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self._recorder = None
        self._counted = {}

    def _make_hook(self, idx: int, layer: int, mixture: Any):
        prefix = f"moe/L{layer}"

        def hook(_module: nn.Module, _args: tuple, logits: torch.Tensor) -> None:
            rec = self._recorder
            if rec is None or current_mode() is not ModelMode.TRAIN:
                return
            if self._counted.get(idx) == self.forward_epoch:
                return  # tfg's activation recompute (inside backward): already reported by this forward
            self._counted[idx] = self.forward_epoch
            with torch.no_grad():
                lg = logits.detach()
                scores = torch.sigmoid(lg)
                chosen = (scores + mixture.router_bias).topk(mixture.num_active, dim=-1).indices
                valid = rec.valid_mask((lg.shape[0], 1), lg.device)
                onehot = torch.nn.functional.one_hot(chosen, lg.shape[-1]).sum(1)
                if valid is not None:
                    onehot = onehot * valid[:, None].to(onehot.dtype)
                rec.add(f"{prefix}/n_e", onehot.sum(0))
                if rec.telemetry:
                    probs = scores / scores.sum(dim=-1, keepdim=True)
                    ent = -(probs * probs.clamp(min=1e-12).log()).sum(-1)
                    if valid is not None:
                        ent = ent * valid.to(ent.dtype)
                    rec.add(f"{prefix}/entropy_sum", ent.sum())

        return hook

    def clear_vendor_caches(self) -> None:
        """Drop the tfg telemetry stores (only written if a caller runs the model in train mode itself)."""
        for _, m in self.mixtures():
            m.router_logits = m.expert_outputs = m.router_input_units = m.balance = None
        for b in self.model.decoder.blocks:
            b.residual = None


def build_reference(
    tier: Any,
    *,
    vocab_size: int | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    recompute: int = 0,
) -> ReferenceAdapter:
    """Randomly initialised tfg ``LanguageModel`` at ``tier`` (a ``tfg.tier.Tier`` or its name).

    tfg's own forward casts router inputs to FP32, so only FP32 parameters work (the vendor contract: FP32
    master weights, bf16 autocast on CUDA). ``balance_loss`` is not supported: the Runner has no hook for a
    second loss term, and the reference recipe runs with the balancer's bias alone (tfg default
    ``BALANCE_LOSS = 0``).
    """
    pkg = tfg()
    t = pkg.tier.TIERS[tier] if isinstance(tier, str) else tier
    vocab = (
        16_384 if vocab_size is None else vocab_size
    )  # tfg.data.VOCAB_SIZE (importing tfg.data needs tiktoken)
    if dtype != torch.float32:
        raise ValueError("the vendored model supports FP32 parameters only")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = pkg.model.LanguageModel(vocab, t, recompute=recompute, balance_loss=False)
    model = model.to(device=device, dtype=dtype)
    return ReferenceAdapter(model, t)


# ---------------------------------------------------------------------------------------------
# optimizer groups and clip units (tfg optim.py / train.py semantics)
# ---------------------------------------------------------------------------------------------
GROUPS = ("router", "experts", "shared", "attention", "dense", "tables_and_norms")


def partition_of(name: str) -> dict[str, str]:
    """tfg ``PARTITIONS[name]``: tfg group -> optimizer kind (``adamw`` / ``muon`` / ``momentum``)."""
    parts = tfg().optim.PARTITIONS
    if name not in parts:
        raise KeyError(f"unknown partition {name!r}; tfg has {sorted(parts)}")
    return dict(parts[name])


def _group_names(adapter: ModelAdapter) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {g: [] for g in GROUPS}
    for spec in adapter.specs:
        out[tfg_group_of(spec.name, len(spec.shape))].append(spec.name)
    return out


@dataclasses.dataclass
class ClipUnit:
    name: str  # the optimizer kind
    params: list[str]  # logical parameter names
    clip_norm: float


def reference_param_groups(
    adapter: ModelAdapter,
    partition: str = "adamw",
    *,
    weight_decay: float = 0.1,
    adamw_lr: float = 1e-3,
    muon_lr: float = 1e-3,
    router_lr_multiplier: float = 1.0,
    adamw_clip: float = 1.0,
    muon_clip: float = 1.0,
) -> list[ParamGroupSpec]:
    """tfg's optimizer parameter groups for ``partition``, as ``ParamGroupSpec`` s.

    Group split (``tfg.optim.build``): AdamW keeps matrices (decayed) and vectors (not decayed) apart; Muon and
    the momentum control decay every matrix; the routers form their own group on whichever optimizer the
    partition gives them, at that optimizer's rate times ``router_lr_multiplier``. ``lr_scale`` is relative
    to the Runner's base ``lr`` (= ``adamw_lr``). ``clip_norm`` is the threshold of the group's **optimizer**
    (tfg clips per optimizer, i.e. across all of its groups: see :func:`clip_units`); ``extra['clip_unit']``
    names it. Under the Runner's ``per_group`` policy the clip would be per *group*, which is not tfg's rule;
    use :class:`ReferenceClipHook` (done by ``build_reference_runner``).
    """
    if router_lr_multiplier <= 0:
        raise ValueError("router_lr_multiplier must be positive")
    kinds = partition_of(partition)
    groups = _group_names(adapter)
    shape = {s.name: len(s.shape) for s in adapter.specs}
    rate = {"adamw": adamw_lr, "muon": muon_lr, "momentum": muon_lr}
    clip = {"adamw": adamw_clip, "muon": muon_clip, "momentum": muon_clip}
    out: list[ParamGroupSpec] = []

    def add(
        name: str, params: list[str], wd: float, kind: str, mult: float, tfg_groups: list[str]
    ) -> None:
        if not params:
            return
        out.append(
            ParamGroupSpec(
                name,
                params,
                wd,
                clip_norm=clip[kind],
                lr_scale=rate[kind] * mult / adamw_lr,
                extra={
                    "optimizer": kind,
                    "clip_unit": kind,
                    "tfg_groups": tfg_groups,
                    "lr_multiplier": mult,
                },
            )
        )

    for kind in ("adamw", "muon", "momentum"):
        member = [g for g in GROUPS if kinds[g] == kind and g != "router"]
        names = [n for g in member for n in groups[g]]
        if kind == "adamw":
            add(
                "adamw/matrices",
                [n for n in names if shape[n] >= 2],
                weight_decay,
                kind,
                1.0,
                member,
            )
            add("adamw/vectors", [n for n in names if shape[n] < 2], 0.0, kind, 1.0, member)
        else:
            add(f"{kind}/matrices", names, weight_decay, kind, 1.0, member)
        if kinds["router"] == kind:
            add(
                f"{kind}/router",
                groups["router"],
                weight_decay,
                kind,
                router_lr_multiplier,
                ["router"],
            )
    return out


def clip_units(
    adapter: ModelAdapter,
    partition: str = "adamw",
    *,
    adamw_clip: float = 1.0,
    muon_clip: float = 1.0,
) -> list[ClipUnit]:
    """The sets tfg clips jointly: every parameter of one optimizer (``adamw``, ``muon``, ``momentum``), in the
    order of ``tfg.optim.parameters(optimizer)`` (matrices, vectors, router group), so that the norm is summed
    in tfg's order and the clip is bit-identical."""
    units: dict[str, ClipUnit] = {}
    for g in reference_param_groups(adapter, partition, adamw_clip=adamw_clip, muon_clip=muon_clip):
        kind = g.extra["clip_unit"]
        unit = units.setdefault(
            kind, ClipUnit(kind, [], g.clip_norm if g.clip_norm is not None else 1.0)
        )
        unit.params.extend(g.params)
    return list(units.values())


class ReferenceClipHook:
    """tfg's clipping: every optimizer's parameters are clipped at that optimizer's own threshold.

    ``torch.nn.utils.clip_grad_norm_`` per :class:`ClipUnit`, i.e. the very call ``tfg.train.train_step`` makes.
    Registered by ``build_reference_runner`` (as :class:`ReferenceClipModule`, last) with the Runner's own clipping off
    (``clip_norm=None``). ``last_norms`` holds the pre-clip norm of every unit of the last step.
    """

    def __init__(self, adapter: ModelAdapter, units: Sequence[ClipUnit]) -> None:
        self.units = list(units)
        self._params = [[adapter.parameter(n) for n in u.params] for u in self.units]
        self.last_norms: dict[str, float] = {}

    def __call__(self, runner: Any, ctx: Any) -> None:
        norms = {}
        for unit, params in zip(self.units, self._params, strict=True):
            norms[unit.name] = float(torch.nn.utils.clip_grad_norm_(params, unit.clip_norm))
        self.last_norms = norms


class ReferenceClipModule:
    """Runs :class:`ReferenceClipHook` as a ``ResearchModule`` registered **last**.

    ``Runner`` calls post-backward hooks, then every module's ``after_backward`` in order, then checks
    finiteness and clips itself. Registering the clip as the last module's ``after_backward`` means that every
    other module (``extra_modules`` included) sees the **pre-clip** gradients, exactly as in the common recipe
    where the Runner clips after all modules; and the clip still precedes the optimizer step. No state.
    """

    name = "reference_clip"

    def __init__(self, hook: ReferenceClipHook) -> None:
        self.hook = hook

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if state:
            raise ValueError("ReferenceClipModule has no state to load")

    def rank_state_dict(self) -> dict[str, Any]:
        return {}

    def load_rank_state_dict(self, state: dict[str, Any]) -> None:
        return None

    def after_backward(self, runner: Any, ctx: Any) -> None:
        self.hook(runner, ctx)

    def after_commit(self, runner: Any, ctx: Any) -> None:
        return None
