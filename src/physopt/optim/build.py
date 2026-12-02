"""Build the Runner's optimizer from an :class:`OptimizerPlan` (the expanded RunSpec section).

``build_optimizer(adapter, plan, env)`` partitions the unique parameters (``grouping``), assigns
owners for the matrix optimizer (``owners``: rank 0 computes, everyone gets the same table),
constructs ``torch.optim.AdamW`` for the rest and the EO class for the matrices, each with *exactly*
the configuration in the plan, and wraps them in a :class:`CompositeOptimizer`. The result is checked
with ``check_param_partition`` (every unique parameter in exactly one group).

A research optimizer of kind ``all`` (``h08_rowcol``) takes every parameter itself: there is no
matrix / AdamW split and no owner table; ``plan.matrix`` is its research section and the spec's lr,
betas, eps and weight decay are its constructor arguments (``h08_rowcol.merge_config``).

Learning rates: the Runner owns the schedule ``lr(t)`` and sets every group to ``lr(t) * lr_scale``.
``lr_scale = group base LR / plan.reference_lr`` (``RunnerConfig.lr``); a group whose base LR equals
the reference gets exactly ``1.0`` (so it follows the schedule bit for bit).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from physopt.models.spec import ModelAdapter
from physopt.optim import grouping, registry
from physopt.optim.composite import CompositeOptimizer, SubOptimizer
from physopt.optim.owners import build_owner_table
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import check_param_partition


@dataclass(frozen=True)
class OptimizerPlan:
    """Everything needed to build the optimizer; all hyper-parameters are explicit.

    ``matrix_name`` is a registered matrix optimizer (``muon_eo_stock`` ...) or ``None`` for plain
    AdamW on every parameter (``adamw_torch``). ``matrix`` is that class's complete constructor
    configuration (see ``eo_adapter.config_keys``); ``adamw`` is ``{lr, betas, eps, weight_decay}``.
    """

    adamw: Mapping[str, Any]
    reference_lr: float
    matrix_name: str | None = None
    matrix: Mapping[str, Any] | None = None
    decay_rule: str = "ndim_lt_2"
    no_decay_names: tuple[str, ...] = ()
    clip_norm: float | None = None
    roles: Mapping[str, str] = field(default_factory=dict)
    owner_rule: str = "round_robin"
    guard_nonfinite: bool = True

    @property
    def name(self) -> str:
        """The registry name of the run's optimizer: the matrix optimizer if there is one."""
        return self.matrix_name or registry.ADAMW

    def problems(self) -> list[str]:
        """Configuration problems that need no model (empty = acceptable)."""
        out: list[str] = []
        if self.reference_lr <= 0:
            out.append("reference_lr must be > 0")
        out += registry.adamw_check(self.adamw)
        if self.matrix_name is None:
            if self.matrix:
                out.append("matrix configuration given but no matrix optimizer is named")
            if self.roles:
                out.append(
                    "role overrides need a matrix optimizer (adamw_torch has one group kind)"
                )
        else:
            try:
                if registry.is_all_params(self.matrix_name):
                    if self.roles:
                        out.append(f"{self.matrix_name} updates every parameter: no role overrides")
                    out += registry.check_config(self.matrix_name, self.matrix or {})
                elif not registry.is_matrix(self.matrix_name):
                    out.append(f"{self.matrix_name!r} is not a matrix optimizer")
                else:
                    out += registry.check_config(self.matrix_name, self.matrix or {})
            except registry.OptimizerConfigError as exc:
                out.append(str(exc))
        return out


def plan_from_spec(
    optimizer: Any, *, clip_norm: float | None, guard_nonfinite: bool = True
) -> OptimizerPlan:
    """``OptimizerSpec`` (RunSpec section ``optimizer``) -> :class:`OptimizerPlan`."""
    name = optimizer.name
    matrix = dict(optimizer.matrix) if optimizer.matrix is not None else None
    if name == registry.LEGACY_ADAMW:
        name = registry.ADAMW
    return OptimizerPlan(
        adamw={
            "lr": optimizer.lr,
            "betas": tuple(optimizer.betas),
            "eps": optimizer.eps,
            "weight_decay": optimizer.weight_decay,
        },
        reference_lr=optimizer.lr,
        matrix_name=None if name == registry.ADAMW else name,
        matrix=matrix,
        decay_rule=optimizer.decay_rule,
        no_decay_names=tuple(optimizer.no_decay_names),
        clip_norm=clip_norm,
        roles=dict(optimizer.roles or {}),
        owner_rule=optimizer.owner_rule,
        guard_nonfinite=guard_nonfinite,
    )


def build_optimizer(adapter: ModelAdapter, plan: OptimizerPlan, env: DistEnv) -> CompositeOptimizer:
    """Collective (the owner table is decided on rank 0 and broadcast)."""
    problems = plan.problems()
    if problems:
        raise registry.OptimizerConfigError("; ".join(problems))
    if plan.matrix_name is not None and registry.is_all_params(plan.matrix_name):
        return _build_all_params(adapter, plan, env)

    if plan.matrix_name is None:
        matrix_names: list[str] = []
        adamw_names = adapter.names()
    else:
        matrix_names, adamw_names = grouping.partition(adapter, plan.roles)
        if not matrix_names:
            raise grouping.GroupingError(
                f"{plan.matrix_name} was requested but no parameter is assigned to it"
            )

    parts: list[SubOptimizer] = []
    owners = None
    ref = plan.reference_lr

    if plan.matrix_name is not None:
        cfg = registry.normalise_config(plan.matrix_name, plan.matrix or {})
        items = [(n, adapter.spec(n).shape[0] * adapter.spec(n).shape[1]) for n in matrix_names]
        owners = build_owner_table(items, env, plan.owner_rule)
        adapter.set_owners(dict(owners.table))
        group = {
            "params": [adapter.parameter(n) for n in matrix_names],
            "lr": cfg["lr"],
            "lr_scale": cfg["lr"] / ref,
            "weight_decay": cfg["weight_decay"],
            "clip_norm": plan.clip_norm,
            "group_name": "matrix",
        }
        matrix_opt = registry.construct(plan.matrix_name, [group], cfg)
        attach = getattr(matrix_opt, "attach_names", None)
        if attach is not None:  # research optimizers that report per layer / role
            attach({id(adapter.parameter(n)): (n, adapter.spec(n).role) for n in matrix_names})
        parts.append(SubOptimizer(plan.matrix_name, "matrix", matrix_opt, cfg))

    if adamw_names:
        cfg = registry.normalise_config(registry.ADAMW, plan.adamw)
        groups = [
            {
                "params": [adapter.parameter(n) for n in gs.params],
                "lr": cfg["lr"],
                "lr_scale": cfg["lr"] / ref,
                "weight_decay": gs.weight_decay,
                "clip_norm": plan.clip_norm,
                "group_name": gs.name,
            }
            for gs in grouping.adamw_decay_groups(
                adapter, adamw_names, cfg["weight_decay"], plan.decay_rule, plan.no_decay_names
            )
        ]
        parts.append(
            SubOptimizer(
                registry.ADAMW, "adamw", registry.construct(registry.ADAMW, groups, cfg), cfg
            )
        )

    comp = CompositeOptimizer(
        parts,
        env,
        param_names={id(p): n for n, p in adapter.named_parameters()},
        owners=owners,
        roles=plan.roles,
        guard_nonfinite=plan.guard_nonfinite,
    )
    check_param_partition(adapter, [comp])  # type: ignore[list-item]
    _check_weight_decay_once(comp)
    return comp


def _build_all_params(
    adapter: ModelAdapter, plan: OptimizerPlan, env: DistEnv
) -> CompositeOptimizer:
    """One replicated research optimizer over every unique parameter, decay / no-decay groups from
    the framework's ``decay_rule`` (the same split AdamW gets)."""
    from physopt.optim import h08_rowcol

    assert plan.matrix_name == registry.H08_ROWCOL
    names = adapter.names()
    cfg = h08_rowcol.merge_config(
        registry.normalise_config(registry.ADAMW, plan.adamw), plan.matrix or {}
    )
    history = h08_rowcol.resolve_selected(names, cfg["history"])
    ref = plan.reference_lr
    groups = [
        {
            "params": [adapter.parameter(n) for n in gs.params],
            "lr": cfg["lr"],
            "lr_scale": cfg["lr"] / ref,
            "weight_decay": gs.weight_decay,
            "clip_norm": plan.clip_norm,
            "group_name": gs.name,
        }
        for gs in grouping.adamw_decay_groups(
            adapter, names, cfg["weight_decay"], plan.decay_rule, plan.no_decay_names
        )
    ]
    named = adapter.named_parameters()
    opt = h08_rowcol.H08RowCol(
        groups,
        cfg,
        names={id(p): n for n, p in named},
        indices={id(p): i for i, (_, p) in enumerate(named)},
        history=history,
    )
    comp = CompositeOptimizer(
        [SubOptimizer(plan.matrix_name, "replicated", opt, cfg)],
        env,
        param_names={id(p): n for n, p in named},
        owners=None,
        roles=plan.roles,
        guard_nonfinite=plan.guard_nonfinite,
    )
    check_param_partition(adapter, [comp])  # type: ignore[list-item]
    _check_weight_decay_once(comp)
    return comp


def _check_weight_decay_once(comp: CompositeOptimizer) -> None:
    """Weight decay is applied by the optimizer that owns the parameter and by nobody else: a
    parameter in two sub-optimizers would be decayed twice (and updated twice)."""
    seen: set[int] = set()
    for part in comp.parts:
        for p in part.params:
            if id(p) in seen:
                raise ValueError("a parameter is held by two sub-optimizers (double decay)")
            seen.add(id(p))


def count_by_kind(adapter: ModelAdapter, plan: OptimizerPlan) -> dict[str, int]:
    """Parameter counts (elements) per optimizer kind, for reporting."""
    if plan.matrix_name is None or registry.is_all_params(plan.matrix_name):
        return {"matrix": 0, "adamw": adapter.num_parameters()}
    m, a = grouping.partition(adapter, plan.roles)
    size = {s.name: s for s in adapter.specs}
    nelem = {n: int(torch.Size(size[n].shape).numel()) for n in size}
    return {"matrix": sum(nelem[n] for n in m), "adamw": sum(nelem[n] for n in a)}
