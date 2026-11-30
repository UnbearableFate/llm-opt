"""Build model, optimizer and Runner of a :class:`RunSpec` for its recipe (T-0008).

``run_training`` calls these and nothing else about recipes:

``build_adapter``       Dense -> ``build_dense``; common MoE -> ``build_moe`` (routing options from ``spec.model``);
                        reference -> ``build_reference`` (tfg tier).
``build_optimizer_for`` ``adamw`` (legacy: the Runner's own AdamW) -> ``None``; every registered name -> the
                        optimizer layer's composite optimizer (reference: roles from ``reference.partition``).
``build_runner``        Dense -> ``Runner``; common MoE -> ``build_common_runner`` (routing module, exact
                        per-document keys for hash routing); reference -> ``build_reference_runner`` (loss-free bias
                        module, per-optimizer clipping).

The hash-routing document keys come from the data's own boundaries (``dataset_spans`` of the
``fixed_tokens`` dataset, EOS id of the pinned tokenizer); there is no sequence-level fallback (RunSpec
validation rejects hash routing on data without boundaries).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from physopt.experiments import models as registry_models
from physopt.experiments.runspec import RunSpec
from physopt.models.dense import build_dense
from physopt.models.spec import ModelAdapter
from physopt.optim import registry
from physopt.optim.build import build_optimizer, plan_from_spec
from physopt.optim.composite import CompositeOptimizer
from physopt.recipes.routing import RoutingStatsModule
from physopt.runtime.data import SequenceSource
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner, RunnerConfig

EventSink = Callable[[str, dict[str, Any]], None]


@dataclass
class Assembly:
    runner: Runner
    optimizer: CompositeOptimizer | None
    routing: RoutingStatsModule | None  # the MoE recipes' routing module (None for Dense)
    identity: dict[str, Any] | None  # recipe identity (MoE recipes)
    counts: dict[str, int]  # {"total": unique parameters, "active": per-token active parameters}


def _torch_dtype(spec: RunSpec) -> torch.dtype:
    return torch.float64 if spec.model.precision == "fp64" else torch.float32


def build_adapter(spec: RunSpec, *, seed: int, device: torch.device | str) -> ModelAdapter:
    info = registry_models.model_info(spec.model.name)
    assert info is not None, spec.model.name  # validated by RunSpec
    dtype = _torch_dtype(spec)
    if info.kind == registry_models.DENSE:
        return build_dense(spec.model.name, seed=seed, dtype=dtype, device=device)
    if info.kind == registry_models.MOE:
        from physopt.models.moe import build_moe

        m = spec.model
        overrides: dict[str, Any] = {"routing_policy": m.routing_policy}
        if m.routing_policy == "hash":
            overrides["hash_seed"] = m.hash_seed
            if m.hash_weights is not None:
                overrides["hash_weights"] = list(m.hash_weights)
        else:
            overrides.update(aux_loss_coef=m.aux_loss_coef, z_loss_coef=m.z_loss_coef)
        moe_spec = registry_models.MOE_MODELS[spec.model.name]
        adapter = build_moe(moe_spec, seed=seed, dtype=dtype, device=device, **overrides)
        got = adapter.num_parameters()
        assert got == moe_spec.formula_params(), (spec.model.name, got, moe_spec.formula_params())
        return adapter
    from physopt.models.reference_moe import build_reference

    return build_reference(
        registry_models.reference_tier(spec.model.name),
        vocab_size=info.vocab,
        seed=seed,
        dtype=dtype,
        device=device,
    )


def parameter_counts(adapter: ModelAdapter, spec: RunSpec) -> dict[str, int]:
    """Unique and active parameters of the built model (active = what one token uses)."""
    info = registry_models.model_info(spec.model.name)
    assert info is not None
    total = adapter.num_parameters()
    if info.kind == registry_models.DENSE:
        return {"total": total, "active": total}
    expected = registry_models.parameter_counts(spec.model.name)
    if expected["total"] != total:
        raise AssertionError(
            f"{spec.model.name}: built {total:,} parameters, counted {expected['total']:,}"
        )
    return expected


def reference_roles(partition: str) -> dict[str, str]:
    """Matrix / AdamW per reference role, from the tfg partition (groups on ``muon`` go to the matrix optimizer)."""
    from physopt.models.reference_moe import partition_of

    kinds = partition_of(partition)
    group_roles = {
        "router": "router",
        "experts": "experts",
        "shared": "shared",
        "attention": "attention",
        "dense": "dense",
    }
    return {role: ("matrix" if kinds[g] == "muon" else "adamw") for g, role in group_roles.items()}


def build_optimizer_for(
    spec: RunSpec, adapter: ModelAdapter, env: DistEnv
) -> CompositeOptimizer | None:
    """Collective. ``None`` for the legacy name ``adamw`` (the Runner builds its own AdamW)."""
    o = spec.optimizer
    if o.name == registry.LEGACY_ADAMW:
        return None
    plan = plan_from_spec(o, clip_norm=o.clip_norm)
    info = registry_models.model_info(spec.model.name)
    if info is not None and info.kind == registry_models.REFERENCE and plan.matrix_name is not None:
        assert spec.reference.partition is not None
        plan = dataclasses.replace(plan, roles=reference_roles(spec.reference.partition))
    return build_optimizer(adapter, plan, env)


def _hash_doc_key_fn(source: SequenceSource) -> Any:
    from physopt.data.tokenizer import EOS_ID
    from physopt.recipes.common_hypotheses import dataset_spans, make_doc_key_fn

    dataset = getattr(source, "dataset", None)
    if dataset is None:
        raise ValueError(
            "hash routing needs a data source with document boundaries (fixed_tokens); "
            f"{type(source).__name__} has none and there is no sequence-level fallback"
        )
    return make_doc_key_fn(eos_id=EOS_ID, spanned=dataset_spans(dataset))


def _composite_units(
    spec: RunSpec, adapter: ModelAdapter, optimizer: CompositeOptimizer
) -> list[Any]:
    """tfg clips every optimizer's parameters at that optimizer's own threshold: the composite has two."""
    from physopt.models.reference_moe import ClipUnit

    r = spec.reference
    by_id = {id(p): n for n, p in adapter.named_parameters()}
    units = []
    for part in optimizer.parts:
        names = [by_id[id(p)] for p in part.params]
        if part.kind == "adamw":
            units.append(ClipUnit("adamw", names, float(r.adamw_clip)))  # type: ignore[arg-type]
        else:
            units.append(ClipUnit("matrix", names, float(r.muon_clip)))  # type: ignore[arg-type]
    return units


def build_runner(
    spec: RunSpec,
    env: DistEnv,
    adapter: ModelAdapter,
    source: SequenceSource,
    optimizer: CompositeOptimizer | None,
    config: RunnerConfig,
    *,
    event_sink: EventSink | None = None,
) -> Assembly:
    info = registry_models.model_info(spec.model.name)
    assert info is not None
    counts = parameter_counts(adapter, spec)
    group_specs = optimizer.group_specs if optimizer is not None else None
    telemetry = spec.runtime.routing_telemetry
    every = spec.runtime.telemetry_every

    if info.kind == registry_models.DENSE:
        runner = Runner(
            adapter,
            source,
            config,
            env,
            optimizer=optimizer,
            group_specs=group_specs,
            event_sink=event_sink,
        )
        return Assembly(runner, optimizer, None, None, counts)

    if info.kind == registry_models.MOE:
        from physopt.recipes.common_hypotheses import build_common_runner

        runner, routing = build_common_runner(
            adapter,  # type: ignore[arg-type]
            source,
            config,
            env,
            telemetry=telemetry,
            telemetry_every=every,
            doc_key_fn=_hash_doc_key_fn(source) if spec.model.routing_policy == "hash" else None,
            expect_aux_microbatch_size=spec.model.aux_microbatch_size,
            event_sink=event_sink,
            optimizer=optimizer,
            group_specs=group_specs,
        )
        return Assembly(runner, optimizer, routing, runner.recipe_identity, counts)  # type: ignore[attr-defined]

    from physopt.recipes.reference_reproduction import build_reference_runner

    r = spec.reference
    runner, routing, _clip = build_reference_runner(
        adapter,  # type: ignore[arg-type]
        source,
        config,
        env,
        partition=r.partition,  # type: ignore[arg-type]
        optimizer=optimizer,
        group_specs=group_specs,
        units=_composite_units(spec, adapter, optimizer) if optimizer is not None else None,
        adamw_clip=float(r.adamw_clip),  # type: ignore[arg-type]
        muon_clip=float(r.muon_clip) if r.muon_clip is not None else 1.0,
        router_lr_multiplier=float(r.router_lr_multiplier),  # type: ignore[arg-type]
        balanced=bool(r.balanced),
        balancer_multiplier=float(r.balancer_multiplier),  # type: ignore[arg-type]
        telemetry=telemetry,
        telemetry_every=every,
        event_sink=event_sink,
    )
    return Assembly(runner, optimizer, routing, runner.recipe_identity, counts)  # type: ignore[attr-defined]
