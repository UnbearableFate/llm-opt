"""Run a :class:`RunSpec` to its end point and leave the evidence pack behind.

``run_training`` is the one training loop the CLI (``physopt run`` / ``smoke``) and the experiments
use; it contains no optimisation logic: it builds the model, source and :class:`Runner` (Dense, the
common MoE or the reference recipe: ``physopt.experiments.assemble``), steps the Runner, enforces
the resource limits, checkpoints, and records metrics / events / cost.
Normal stops (all recorded as ``exit_reason``): ``steps_reached``, ``target_reached``,
``max_main_tokens``, ``max_wall_hours``, ``max_gpu_hours``, ``stop_after_steps``.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch

from physopt.data.runtime_source import FixedTokenSource, MixedFixedTokenSource
from physopt.experiments import assemble
from physopt.experiments import models as model_registry
from physopt.experiments.evidence import RunDir, new_run_id, write_summary
from physopt.experiments.ledger import RunLedger, platform_name, runs_root, utc_now
from physopt.experiments.runspec import RunSpec
from physopt.runtime.checkpoint import (
    collect_provenance,
    find_latest,
    is_complete,
    load_checkpoint,
    read_manifest,
    save_checkpoint,
    tensor_digest,
)
from physopt.runtime.clock import cpu_peak_rss_bytes, cuda_peaks
from physopt.runtime.data import SequenceSource, SyntheticSource
from physopt.runtime.dist import DistEnv, apply_determinism, decide_on_rank0
from physopt.runtime.runner import NonFiniteStepError, RunnerConfig

SourceFactory = Callable[[RunSpec, int], SequenceSource]


def _synthetic_source(spec: RunSpec, vocab: int) -> SequenceSource:
    d = spec.data
    return SyntheticSource(
        vocab_size=vocab,
        sequence_length=d.sequence_length,
        global_batch_sequences=d.global_batch_sequences,
        num_sequences=d.num_sequences,
        seed=spec.data_seed,
        min_valid_fraction=d.min_valid_fraction,
    )


def _fixed_tokens_source(spec: RunSpec, vocab: int) -> SequenceSource:
    """The pinned fixed-token data stream (T-0003) through its runtime adapter (E-1)."""
    from physopt.data.runtime_source import open_fixed_tokens

    d = spec.data
    return open_fixed_tokens(
        domain=d.domain,
        split=d.split,
        sequence_length=d.sequence_length,
        seed=spec.data_seed,
        global_batch=d.global_batch_sequences,
        manifest=d.manifest,
        vocab_size=vocab,
    )


def _mixed_fixed_tokens_source(spec: RunSpec, vocab: int) -> SequenceSource:
    from physopt.data.runtime_source import open_mixed_fixed_tokens

    d = spec.data
    return open_mixed_fixed_tokens(
        split=d.split,
        sequence_length=d.sequence_length,
        seed=spec.data_seed,
        global_batch=d.global_batch_sequences,
        manifest=d.manifest,
        vocab_size=vocab,
    )


def _tfg_shard_source(spec: RunSpec, vocab: int) -> SequenceSource:
    """The reference recipe's pre-tokenised shards (read-only copy, pinned revision; directory and revision are
    part of the RunSpec digest and of the source fingerprint)."""
    from physopt.recipes.reference_data import VOCAB_SIZE, TfgShardSource

    d = spec.data
    if vocab != VOCAB_SIZE:
        raise ValueError(f"tfg shards hold {VOCAB_SIZE}-token ids; the model vocabulary is {vocab}")
    assert d.shard_dir is not None  # validated by RunSpec
    return TfgShardSource(
        d.shard_dir,
        d.split,
        sequence_length=d.sequence_length,
        global_batch_sequences=d.global_batch_sequences,
        seed=spec.data_seed,
        revision=d.revision,
    )


SOURCE_FACTORIES: dict[str, SourceFactory] = {
    "synthetic": _synthetic_source,
    "fixed_tokens": _fixed_tokens_source,
    "mixed_fixed_tokens": _mixed_fixed_tokens_source,
    "tfg_shards": _tfg_shard_source,
}


def register_source(kind: str, factory: SourceFactory) -> None:
    """``factory(spec, vocab_size) -> SequenceSource``; how real data plugs in."""
    SOURCE_FACTORIES[kind] = factory


def runner_config(spec: RunSpec) -> RunnerConfig:
    o, rt = spec.optimizer, spec.runtime
    autocast = rt.autocast if spec.model.precision == "fp32_params_bf16_autocast" else "none"
    return RunnerConfig(
        microbatch_size=rt.microbatch_size,
        lr=o.lr,
        target_tokens=spec.target_main_tokens,
        warmup_fraction=o.warmup_fraction,
        min_lr_ratio=o.min_lr_ratio,
        betas=tuple(o.betas),  # type: ignore[arg-type]
        eps=o.eps,
        weight_decay=o.weight_decay,
        decay_rule=o.decay_rule,
        no_decay_names=tuple(o.no_decay_names),
        clip_policy=o.clip_policy,
        clip_norm=o.clip_norm,
        nonfinite_policy=rt.nonfinite_policy,
        find_unused_parameters=rt.find_unused_parameters,
        autocast=autocast,
        track_update_norm=rt.track_update_norm,
        timing=rt.timing,
        domain_loss_weights=spec.data.domain_loss_weights,
    )


def gpu_cards(env: DistEnv) -> int:
    """Cards this launch occupies: one per rank on CUDA, none on CPU. GPU seconds are
    ``cards x actual seconds``."""
    return env.world_size if env.device.type == "cuda" else 0


def seed_rank(seed: int, rank: int) -> None:
    """Rank-private generators (python / numpy / torch); model init has its own fixed seed."""
    import random

    s = seed * 1009 + rank
    random.seed(s)
    np.random.seed(s % (2**32))
    torch.manual_seed(s)


def initial_parameter_digest(adapter) -> str:
    digest = sha256()
    for spec, param in zip(adapter.specs, adapter.params, strict=True):
        digest.update(f"{spec.name}:{tensor_digest(param)}\n".encode())
    return digest.hexdigest()


@dataclass
class RunOutcome:
    run_id: str
    run_dir: Path
    exit_reason: str
    ok: bool
    clock: dict[str, Any]
    checkpoint: Path | None
    wall_seconds: float
    gpu_seconds: float


def _resolve_resume(path: str | Path) -> Path:
    p = Path(path)
    if is_complete(p):
        return p
    for sub in (p / "checkpoints", p):
        if sub.is_dir():
            latest = find_latest(sub)
            if latest is not None:
                return latest
    raise FileNotFoundError(f"{p} is neither a complete checkpoint nor holds one")


def run_training(
    spec: RunSpec,
    env: DistEnv,
    *,
    root: str | Path | None = None,
    ledger: RunLedger | None = None,
    resume: str | Path | None = None,
    stop_after_steps: int | None = None,
    run_id: str | None = None,
    init_seed_offset: int = 0,
    record_inputs: bool = False,
) -> RunOutcome:
    """Train ``spec`` on this rank group. Collective: every rank calls it with the same arguments.

    ``stop_after_steps`` stops normally after that many successful steps (the final checkpoint is
    then the interruption point for a later ``resume``); it is a control of this invocation, not
    part of the RunSpec. ``init_seed_offset`` perturbs only the model initialisation (used by the
    smoke test to show that a resumed run does not depend on its own initial weights).
    """
    t_begin = time.perf_counter()
    rt, res = spec.runtime, spec.resources
    if rt.backend == "single" and env.is_distributed:
        raise ValueError(f"launched with {env.world_size} ranks but runtime.backend is 'single'")
    n_gpus = gpu_cards(env)
    if n_gpus > res.max_gpus:
        raise ValueError(
            f"{n_gpus} GPUs requested by the launch, resources.max_gpus is {res.max_gpus}"
        )

    determinism = apply_determinism(rt.deterministic)
    seed_rank(spec.experiment.seed, env.rank)

    dtype = torch.float64 if spec.model.precision == "fp64" else torch.float32
    info = model_registry.model_info(spec.model.name)
    assert info is not None  # validated by RunSpec
    adapter = assemble.build_adapter(
        spec, seed=spec.experiment.seed + init_seed_offset, device=env.device
    )
    initial_digest = initial_parameter_digest(adapter) if record_inputs else None
    source = SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    p = spec.protocol
    exposure = None
    if p.track_domain_exposure:
        if not isinstance(source, (FixedTokenSource, MixedFixedTokenSource)):
            raise ValueError("domain exposure tracking requires packed fixed-token data")
        exposure = source.exposure

    provenance = decide_on_rank0(collect_provenance, env)
    digest = spec.digest()
    root_dir = Path(root) if root else runs_root()
    run_id = run_id or decide_on_rank0(lambda: new_run_id(spec.experiment.tag, digest), env)
    run_path = root_dir / run_id

    def make_dir() -> str:
        run_path.mkdir(parents=True, exist_ok=False)
        return str(run_path)

    decide_on_rank0(make_dir, env)
    run = RunDir(run_path, writer=env.is_main)
    ledger = ledger or RunLedger()
    platform = platform_name(env.device.type)

    # the legacy name ``adamw`` is AdamW built by the Runner itself; every registered name goes
    # through the optimizer layer (composite optimizer, owner update + broadcast). The recipe
    # (Dense / common MoE / reference) decides the Runner, its modules and hooks (``assemble``).
    optimizer = assemble.build_optimizer_for(spec, adapter, env)
    assembled = assemble.build_runner(
        spec, env, adapter, source, optimizer, runner_config(spec), event_sink=run.event
    )
    runner, routing = assembled.runner, assembled.routing
    run.step_getter = lambda: runner.clock.successful_steps

    resumed_from: str | None = None
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "experiment_tag": spec.experiment.tag,
        "matched_baseline": spec.experiment.matched_baseline,
        "spec": spec.to_dict(),
        "spec_digest": digest,
        "spec_files": list(spec.source_files),
        "provenance": provenance,
        "platform": platform,
        "world_size": env.world_size,
        "topology": env.describe(),
        "determinism": determinism,
        "precision": {
            "params": str(dtype),
            "autocast": runner._autocast_dtype and str(runner._autocast_dtype),
        },
        "optimizer": (
            optimizer.describe() if optimizer is not None else {"name": "adamw", "kind": "runner"}
        ),
        "model": {
            "name": spec.model.name,
            "kind": info.kind,
            "unique_parameters": adapter.num_parameters(),
            "total_parameters": assembled.counts["total"],
            "active_parameters": assembled.counts["active"],
            "shared": adapter.shared_map(),
        },
        "recipe": assembled.identity or {"recipe": spec.experiment.recipe, "kind": info.kind},
        "data": {
            "kind": spec.data.kind,
            "fingerprint": getattr(source, "fingerprint", lambda: None)(),
        },
        "started_utc": utc_now(),
        "max_trials_note": "recorded, not enforced by the runtime",
        "lr_horizon": {
            "target_main_tokens": spec.target_main_tokens,
            "source": "protocol.target_main_tokens",
            "max_main_tokens": res.max_main_tokens,
            # a cap below the horizon ends the run before the LR schedule does
            "truncated_by_cap": spec.target_main_tokens > res.max_main_tokens,
        },
        "stop_after_steps": stop_after_steps,
        "resumed_from": None,
    }
    if record_inputs:
        manifest["initial_parameter_digest"] = initial_digest
    exit_reason = "error"
    ok = False
    last_ckpt: Path | None = None
    ckpt_steps: set[int] = set()
    # Budgets are cumulative over the logical run: what earlier invocations (up to the checkpoint
    # we resume from) already spent counts, and this invocation is measured from entry, so model
    # build, DDP construction and checkpoint loading are charged too.
    prior_wall, prior_gpu = 0.0, 0.0
    checkpoint_steps = set(p.checkpoint_steps)

    def exposure_report() -> dict[str, Any]:
        assert exposure is not None
        by_domain = {}
        total_exposed = 0
        weights = spec.data.domain_loss_weights
        for domain, counts in exposure().items():
            weight = weights[domain] if weights else 1.0
            committed = counts["tokens_per_batch"] * runner.clock.successful_steps
            total_exposed += counts["exposed_tokens"]
            by_domain[domain] = {
                **counts,
                "committed_tokens": committed,
                "loss_weight": weight,
                "cumulative_loss_weight": weight * runner.clock.successful_steps,
                "weighted_committed_tokens": weight * committed,
            }
        report = {
            "by_domain_id": by_domain,
            "nominal_minus_valid_tokens": total_exposed - runner.clock.consumed_tokens,
        }
        if weights:
            report["text_minus_code_committed_tokens"] = (
                by_domain[0]["committed_tokens"] - by_domain[1]["committed_tokens"]
            )
        return report

    try:
        if resume is not None:
            ckpt = _resolve_resume(resume)
            resumed_from = str(ckpt)
            manifest["resumed_from"] = resumed_from
            load_checkpoint(runner, ckpt, mode=rt.resume_mode, expected_runspec_digest=digest)
            if rt.resume_mode == "resume":
                usage = read_manifest(ckpt).get("extra", {}).get("usage") or {}
                prior_wall = float(usage.get("wall_seconds", 0.0))
                prior_gpu = float(usage.get("gpu_seconds", 0.0))
        run.write_json("manifest.json", manifest)
        if env.is_main:
            ledger.start(
                run_id=run_id,
                commit=provenance["code"]["commit"],
                dirty=provenance["code"]["dirty"],
                spec_digest=digest,
                experiment=spec.experiment.tag,
                matched_baseline=spec.experiment.matched_baseline,
                resources=dataclasses.asdict(res),
                platform=platform,
                world_size=env.world_size,
                n_gpus=n_gpus,
                evidence_dir=str(run_path),
                resumed_from=resumed_from,
            )

        def spent() -> tuple[float, float]:
            """Cumulative (wall seconds, GPU seconds) of the logical run so far."""
            dt = time.perf_counter() - t_begin
            return prior_wall + dt, prior_gpu + n_gpus * dt

        def flush_observer() -> None:
            """Research optimizers with an offline observer: the rows of every update committed so
            far go to ``<run dir>/observer`` (rank 0 writes, the others only drop their buffer)."""
            if optimizer is not None:
                optimizer.flush_observer(run_path if env.is_main else None, clock.successful_steps)

        def checkpoint(tag: str) -> Path:
            step = runner.clock.successful_steps
            flush_observer()
            wall_total, gpu_total = spent()
            path = save_checkpoint(
                runner,
                run.checkpoints / f"step-{step:06d}",
                runspec=spec.to_dict(),
                runspec_digest=digest,
                provenance=provenance,
                extra={
                    "tag": tag,
                    "run_id": run_id,
                    "usage": {"wall_seconds": wall_total, "gpu_seconds": gpu_total},
                    **({"domain_exposure": exposure_report()} if exposure else {}),
                },
            )
            ckpt_steps.add(step)
            return path

        wall_limit = res.max_wall_hours * 3600.0
        gpu_limit = res.max_gpu_hours * 3600.0
        clock = runner.clock
        consecutive_rejects = 0
        exit_reason = ""
        while not exit_reason:
            # ---- stop conditions: every rank decides identically ------------------------------
            wall_total, gpu_total = spent()
            if p.steps is not None and clock.successful_steps >= p.steps:
                exit_reason = "steps_reached"
            elif clock.committed_main_tokens >= spec.target_main_tokens:
                exit_reason = "target_reached"
            elif clock.committed_main_tokens >= res.max_main_tokens:
                exit_reason = "max_main_tokens"
            elif stop_after_steps is not None and clock.successful_steps >= stop_after_steps:
                exit_reason = "stop_after_steps"
            elif env.any_flag(wall_total >= wall_limit):
                exit_reason = "max_wall_hours"
            elif env.any_flag(gpu_total >= gpu_limit):
                exit_reason = "max_gpu_hours"
            elif consecutive_rejects >= p.max_consecutive_rejections:
                exit_reason = "too_many_rejections"
            if exit_reason:
                break

            if routing is not None:
                routing.pop_attempt_check()  # nothing unread may be taken for this attempt's check
            try:
                result = runner.train_step()
            except NonFiniteStepError:
                # ``fail_run``: the attempt was counted and checked before it was found non-finite; its row is
                # written before the run ends (the error is handled below, the run still fails)
                if routing is not None and run.writer:
                    check = routing.pop_attempt_check()
                    run.metric(
                        {
                            "step": clock.successful_steps,
                            "accepted": False,
                            "reason": "nonfinite",
                            "n_tokens": check["n_tokens"] if check else None,
                            "sampled": False,
                            "routing_check": check,
                            **({"routing": None} if spec.runtime.routing_telemetry else {}),
                        }
                    )
                raise
            consecutive_rejects = 0 if result.accepted else consecutive_rejects + 1
            if optimizer is not None:
                for event in optimizer.drain_events():  # refreshes / mode changes of h08_rowcol
                    run.event("optimizer_refresh", event)
            index = clock.successful_steps + clock.rejected_steps
            if run.writer:
                sampled = record_inputs or not result.accepted or index % p.log_every == 0
                record: dict[str, Any] = {}
                if sampled:
                    step_time = sum(result.times.values())
                    record = {
                        "step": clock.successful_steps,
                        "accepted": result.accepted,
                        "reason": result.reason,
                        "loss": result.loss,
                        "lr": result.lr,
                        "n_tokens": result.n_tokens,
                        "grad_norm": result.grad_norm,
                        "update_norm": result.update_norm,
                        "clip_coef": result.clip_coef,
                        "clipped": result.clipped,
                        "group_grad_norms": result.group_grad_norms,
                        "clock": clock.as_dict(),
                        "times": result.times,
                        "tokens_per_s": (result.n_tokens / step_time) if step_time > 0 else None,
                        "mem": {**cuda_peaks(env.device), "cpu_peak_rss": cpu_peak_rss_bytes()},
                        "wall_s": time.perf_counter() - t_begin,
                    }
                    if optimizer is not None:
                        state = optimizer.metrics()
                        if state:  # persistent-state bytes and modes of a research optimizer
                            record["optimizer_state"] = state
                    if result.domain_tokens:
                        record["domain_tokens"] = result.domain_tokens
                        record["domain_mean_nll"] = result.domain_mean_nll
                    if record_inputs:
                        record["sample_ids"] = list(result.sample_ids)
                    if exposure:
                        record["domain_exposure"] = exposure_report()
                if routing is not None:
                    # MoE recipes record their routing evidence at *every* step, sampled or not. The
                    # sum_e n_e == k*N check is the attempt's own (an executed step that fails it raises):
                    # a step rejected for a non-finite gradient was counted and checked, so it has one;
                    # a step without a valid token never reached it (null). The telemetry is the
                    # committed step's, null for a rejected step (never the previous step's numbers).
                    if not sampled:
                        # a compact row: what identifies the step, plus its routing evidence
                        record = {
                            "step": clock.successful_steps,
                            "accepted": result.accepted,
                            "reason": result.reason,
                            "n_tokens": result.n_tokens,
                        }
                    record["sampled"] = sampled
                    record["routing_check"] = routing.pop_attempt_check()
                    if spec.runtime.routing_telemetry:
                        record["routing"] = routing.metrics() if result.accepted else None
                if record:
                    run.metric(record)
            if result.accepted and clock.successful_steps in checkpoint_steps:
                last_ckpt = checkpoint("scheduled")
            elif (
                p.checkpoint_every
                and result.accepted
                and clock.successful_steps % p.checkpoint_every == 0
            ):
                last_ckpt = checkpoint("periodic")
        flush_observer()
        if p.final_checkpoint and clock.successful_steps not in ckpt_steps:
            last_ckpt = checkpoint("final")
        ok = True
    except NonFiniteStepError as exc:
        exit_reason = "nonfinite_fail_run"
        run.event("run_failed", {"reason": str(exc)})
    except BaseException as exc:
        exit_reason = f"error: {type(exc).__name__}: {exc}"
        run.event("run_error", {"reason": exit_reason})
        raise
    finally:
        wall = time.perf_counter() - t_begin
        gpu_seconds = n_gpus * wall  # cards x actual seconds of this invocation, setup included
        peaks = (
            env.all_gather_object(
                {"rank": env.rank, **cuda_peaks(env.device), "cpu_peak_rss": cpu_peak_rss_bytes()}
            )
            if not exit_reason.startswith("error")
            else [{"rank": env.rank}]
        )
        cost = {
            "wall_seconds": wall,
            "gpu_seconds": gpu_seconds,
            "prior_wall_seconds": prior_wall,
            "prior_gpu_seconds": prior_gpu,
            "cumulative_wall_seconds": prior_wall + wall,
            "cumulative_gpu_seconds": prior_gpu + gpu_seconds,
            "n_gpus": n_gpus,
            "platform": platform,
            "tokens": runner.clock.as_dict(),
            "work": {
                "forward_passes": runner.cost.forward_passes,
                "backward_passes": runner.cost.backward_passes,
                "microbatches": runner.cost.microbatches,
                "dummy_microbatches": runner.cost.dummy_microbatches,
                "forward_tokens_rank": runner.cost.forward_tokens,
                "shadow_tokens_rank": runner.cost.shadow_tokens,
                "shadow_microbatches": runner.cost.shadow_microbatches,
            },
            "time_s": dict(runner.cost.time_s),
            "peaks": peaks,
        }
        manifest.update(
            status="finished" if ok else "failed",
            exit_reason=exit_reason,
            ended_utc=utc_now(),
            final_clock=runner.clock.as_dict(),
            final_checkpoint=str(last_ckpt) if last_ckpt else None,
        )
        if exposure:
            manifest["domain_exposure"] = exposure_report()
        if optimizer is not None and optimizer.metrics():
            manifest["optimizer_final_state"] = optimizer.metrics()
        run.write_json("cost.json", cost)
        run.write_json("manifest.json", manifest)
        run.close()
        write_summary(run, manifest, cost)
        if env.is_main:
            ledger.end(
                run_id,
                exit_reason=exit_reason,
                wall_seconds=wall,
                gpu_seconds=gpu_seconds,
                cumulative_wall_seconds=prior_wall + wall,
                cumulative_gpu_seconds=prior_gpu + gpu_seconds,
                n_gpus=n_gpus,
                successful_steps=runner.clock.successful_steps,
                committed_main_tokens=runner.clock.committed_main_tokens,
            )
    return RunOutcome(
        run_id, run_path, exit_reason, ok, runner.clock.as_dict(), last_ckpt, wall, gpu_seconds
    )


def run_smoke(
    spec: RunSpec,
    env: DistEnv,
    *,
    root: str | Path | None = None,
    ledger: RunLedger | None = None,
) -> dict[str, Any]:
    """A few steps, one save, one resume in a fresh Runner (with a different initial model), a few
    more steps; then check that both evidence packs are complete. Not a scientific pilot."""
    if not spec.protocol.final_checkpoint:
        raise ValueError("smoke needs protocol.final_checkpoint: true")
    steps = spec.protocol.steps or 10
    half = max(1, steps // 2)
    first = run_training(spec, env, root=root, ledger=ledger, stop_after_steps=half)
    if first.checkpoint is None:
        raise RuntimeError("first smoke leg wrote no checkpoint")
    second = run_training(
        spec, env, root=root, ledger=ledger, resume=first.checkpoint, init_seed_offset=1
    )
    problems: list[str] = []
    if env.is_main:
        for name, out in (("first", first), ("second", second)):
            for miss in RunDir(out.run_dir, writer=False).missing_evidence():
                problems.append(f"{name} leg: missing {miss}")
            if not out.ok:
                problems.append(f"{name} leg ended with {out.exit_reason}")
    problems = decide_on_rank0(lambda: problems, env)
    return {
        "ok": not problems,
        "problems": problems,
        "first": dataclasses.asdict(first)
        | {"run_dir": str(first.run_dir), "checkpoint": str(first.checkpoint)},
        "second": dataclasses.asdict(second)
        | {"run_dir": str(second.run_dir), "checkpoint": str(second.checkpoint)},
    }
