"""``reference_reproduction`` recipe: the vendored muon-moe-routing model, tfg's routing and tfg's clipping.

Differences to ``common_hypotheses`` are tabulated in ``README.md``. In short:

* model: tfg ``LanguageModel`` (32 experts, top-4, shared expert, dense first block only, untied head,
  vocab 16384, QK norm, attention output gate, sigmoid scores + loss-free bias), adapted not rewritten;
* routing balance: **loss-free bias**, moved by :class:`LossFreeBiasModule` after every successful step from
  the step's global (all microbatches, all ranks) expert counts with tfg's own ``update_biases``;
* clipping (explicit): **per optimizer**, each optimizer's parameters clipped at its own threshold
  (:class:`~physopt.models.reference_moe.ReferenceClipHook`); the Runner's own clipping is off.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import torch

from physopt.models.reference_moe import (
    VENDOR_COMMIT,
    ClipUnit,
    ReferenceAdapter,
    ReferenceClipHook,
    ReferenceClipModule,
    clip_units,
    reference_param_groups,
    tfg,
)
from physopt.models.spec import ParamGroupSpec
from physopt.recipes.routing import RoutingStatsModule, RunnerRecorder
from physopt.runtime.data import SequenceSource
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner, RunnerConfig, StepContext

RECIPE_NAME = "reference_reproduction"
CLIP_RULE = {
    "policy": "per_optimizer",
    "clip_norm": 1.0,
    "scope": "each optimizer's parameters, own norm",
}


class LossFreeBiasModule(RoutingStatsModule):
    """Loss-free balancing as a recipe component (not a research method).

    ``after_commit`` of a successful step: for every mixture, ``expert_load`` (the vendor buffer ``update_biases``
    reads) is set to the step's global count ``n_e`` and the vendor ``update_biases(rate)`` runs:
    ``router_bias += rate * sign(mean_load - n_e)``. Rejected steps, shadow steps (rolled back with the model
    buffers), probe / eval forwards never update. ``router_bias`` is a persistent model buffer, so it is saved
    and verified with the checkpoint's buffers and is replicated (every rank applies the same reduced counts);
    this module's own state is the exposure table and the update counter.
    """

    name = "moe_routing"  # the same name as the common recipe's module: one routing module per run

    def __init__(
        self,
        adapter: ReferenceAdapter,
        *,
        balanced: bool = True,
        balancer_multiplier: float = 1.0,
        telemetry: bool = True,
        telemetry_every: int = 1,
        clip_hook: ReferenceClipHook | None = None,
    ) -> None:
        mixtures = adapter.mixtures()
        super().__init__(
            [layer for layer, _ in mixtures],
            adapter.tier.num_experts,
            adapter.tier.num_active_experts,
            telemetry=telemetry,
            telemetry_every=telemetry_every,
        )
        self.adapter = adapter
        self.balanced = balanced
        self.rate = tfg().model.BIAS_UPDATE_RATE * balancer_multiplier
        self.clip_hook = clip_hook
        self.bias_updates = torch.zeros((), dtype=torch.int64)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {**super().state_dict(), "bias_updates": self.bias_updates.clone()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        state = dict(state)
        self.bias_updates = state.pop("bias_updates").detach().clone().to(torch.int64).cpu()
        super().load_state_dict(state)

    def on_commit(self, runner: Runner, ctx: StepContext, counts: torch.Tensor) -> None:
        if self.balanced:
            with torch.no_grad():
                for i, (_, mixture) in enumerate(self.adapter.mixtures()):
                    mixture.expert_load.copy_(counts[i].to(torch.long))
                    mixture.update_biases(self.rate)
            self.bias_updates += 1
        if self.telemetry:
            for i, (layer, mixture) in enumerate(self.adapter.mixtures()):
                b = mixture.router_bias
                self.last_metrics[f"moe/L{layer}/bias_span"] = float(b.max() - b.min())
        if self.clip_hook is not None:
            for kind, norm in self.clip_hook.last_norms.items():
                unit = next(u for u in self.clip_hook.units if u.name == kind)
                self.last_metrics[f"clip/{kind}/grad_norm"] = norm
                self.last_metrics[f"clip/{kind}/coef"] = min(1.0, unit.clip_norm / (norm + 1e-6))


def reference_runner_config(**overrides: Any) -> RunnerConfig:
    """``RunnerConfig`` for the reference recipe: the Runner's own clipping off (the clip hook does it per
    optimizer), AdamW (0.9, 0.95) and weight decay 0.1 as in tfg, ``find_unused_parameters`` for experts that
    get no token on a rank."""
    base: dict[str, Any] = {
        "clip_policy": "global",
        "clip_norm": None,
        "find_unused_parameters": True,
        "betas": (0.9, 0.95),
        "weight_decay": 0.1,
    }
    base.update(overrides)
    cfg = RunnerConfig(**base)
    if cfg.clip_norm is not None:
        raise ValueError(
            "reference_reproduction clips per optimizer through ReferenceClipHook: clip_norm must be None"
        )
    return cfg


def recipe_identity(
    adapter: ReferenceAdapter,
    config: RunnerConfig,
    partition: str,
    units: Sequence[ClipUnit],
    balanced: bool,
    balancer_multiplier: float,
    bias_rate: float,
) -> dict[str, Any]:
    """What makes two runs of this recipe comparable (the counterpart of the common recipe's identity)."""
    return {
        "recipe": RECIPE_NAME,
        "vendor_commit": VENDOR_COMMIT,
        "tier": adapter.tier.name,
        "partition": partition,
        "moe_layers": [layer for layer, _ in adapter.mixtures()],
        "clip": {
            "policy": CLIP_RULE["policy"],
            "units": {u.name: {"clip_norm": u.clip_norm, "n_params": len(u.params)} for u in units},
        },
        "balancer": {
            "loss_free_bias": balanced,
            "multiplier": balancer_multiplier,
            "rate": bias_rate,
        },
        "find_unused_parameters": config.find_unused_parameters,
    }


def build_reference_runner(
    adapter: ReferenceAdapter,
    source: SequenceSource,
    config: RunnerConfig,
    env: DistEnv | None = None,
    *,
    partition: str = "adamw",
    optimizer: torch.optim.Optimizer | None = None,
    group_specs: list[ParamGroupSpec] | None = None,
    units: Sequence[ClipUnit] | None = None,
    adamw_clip: float = 1.0,
    muon_clip: float = 1.0,
    muon_lr: float | None = None,
    router_lr_multiplier: float = 1.0,
    balanced: bool = True,
    balancer_multiplier: float = 1.0,
    telemetry: bool = True,
    telemetry_every: int = 1,
    event_sink: Callable[[str, dict[str, Any]], None] | None = None,
    extra_modules: Sequence[Any] = (),
) -> tuple[Runner, LossFreeBiasModule, ReferenceClipHook]:
    """Runner + loss-free bias module + counting hooks + per-optimizer clip, wired.

    With ``optimizer=None`` the Runner's AdamW is built over tfg's parameter groups (valid for the ``adamw``
    partition; a partition with Muon / momentum groups needs the optimizer layer's optimizer, passed in).
    ``config.lr`` is the AdamW peak rate; ``muon_lr`` (default: the same) is the peak rate of the Muon / momentum
    kinds (tfg tunes it separately), applied as ``lr_scale = muon_lr / config.lr`` on those groups. The clip runs
    as the **last** module's ``after_backward`` (``ReferenceClipModule``), so ``extra_modules`` see pre-clip
    gradients as in the common recipe.

    The optimizer layer's composite optimizer has its own groups: pass them as ``group_specs`` (the Runner and the
    checkpoint match groups to ``optimizer.param_groups`` one to one) together with the clip ``units`` that mirror
    tfg's "every optimizer's parameters, own threshold" rule for them (default: tfg's units of ``partition``).
    Without ``group_specs`` the tfg groups of ``partition`` are used.
    """
    if optimizer is None and partition != "adamw":
        raise NotImplementedError(
            f"partition {partition!r} trains groups with Muon/momentum: pass the optimizer layer's optimizer"
        )
    groups = group_specs or reference_param_groups(
        adapter,
        partition,
        weight_decay=config.weight_decay,
        adamw_lr=config.lr,
        muon_lr=config.lr if muon_lr is None else muon_lr,
        router_lr_multiplier=router_lr_multiplier,
        adamw_clip=adamw_clip,
        muon_clip=muon_clip,
    )
    units = list(
        units
        if units is not None
        else clip_units(adapter, partition, adamw_clip=adamw_clip, muon_clip=muon_clip)
    )
    clip_hook = ReferenceClipHook(adapter, units)
    cfg = dataclasses.replace(config, clip_norm=None, clip_policy="global")
    module = LossFreeBiasModule(
        adapter,
        balanced=balanced,
        balancer_multiplier=balancer_multiplier,
        telemetry=telemetry,
        telemetry_every=telemetry_every,
        clip_hook=clip_hook,
    )
    runner = Runner(
        adapter,
        source,
        cfg,
        env,
        optimizer=optimizer,
        group_specs=groups,
        modules=[module, *extra_modules, ReferenceClipModule(clip_hook)],
        event_sink=event_sink,
    )
    adapter.bind(RunnerRecorder(runner, telemetry=telemetry))
    ident = recipe_identity(
        adapter, cfg, partition, units, balanced, balancer_multiplier, module.rate
    )
    runner.recipe_identity = ident  # type: ignore[attr-defined]
    runner.emit("recipe_identity", **ident)
    return runner, module, clip_hook


__all__ = [
    "CLIP_RULE",
    "RECIPE_NAME",
    "LossFreeBiasModule",
    "build_reference_runner",
    "recipe_identity",
    "reference_runner_config",
]
