"""Single-device P1 fork grids built from verified training checkpoints.

For a checkpoint produced by the stock driver::

    report = run_fork_grid(
        [ForkPair(checkpoint)],
        [
            ForkArm("reference", 20),
            ForkArm("control", 40, CostMatch("gradient_calls", reference="reference")),
        ],
        root="runs/my-grid",
    )

Each arm restores the parent's model, optimizer, recipe state, clock, schedule, cursor and
RNG, then runs its own setup. A custom prefix recipe supplies its normal Runner assembly
via ForkPair.build_runner. Declare the arm's intervention through setup (for example, hooks
or new method modules) and optionally step. Register long-lived tensors and extra derivative
counters when they live outside the Runner's state. Extra forwards, repeated exposure and
matvecs belong in the work counters even when they contribute no additional reverse sweep.

Call and wall matches stop at step boundaries. The final wall measurement includes restore,
steps, probes and checkpoint save. An indivisible step or a save can cause an overshoot.
State matches use peak observed live tensor storage (optimizer plus method state); call
ForkContext.measure_state at intermediate persistent allocations inside a custom step.
For unequal horizons, the report verifies the shared main-batch order and gives the unpaired
tail lengths. Use the same output root and ledger to include earlier attempts in the report.
Several fork seeds drawn from one checkpoint still share one prefix and initialization.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from physopt.experiments import assemble, models
from physopt.experiments.driver import SOURCE_FACTORIES, gpu_cards, runner_config, seed_rank
from physopt.experiments.evidence import RunDir, new_run_id, read_jsonl, write_summary
from physopt.experiments.ledger import RunLedger, platform_name
from physopt.experiments.runspec import RunSpec
from physopt.runtime.checkpoint import (
    collect_provenance,
    file_digest,
    load_checkpoint,
    read_manifest,
    save_checkpoint,
)
from physopt.runtime.clock import capture_rng, cpu_peak_rss_bytes, cuda_peaks, rng_digests
from physopt.runtime.dist import DistEnv, apply_determinism
from physopt.runtime.runner import Runner, StepResult

Metric = Literal["gradient_calls", "wall_seconds", "persistent_bytes"]
BuildRunner = Callable[[RunSpec, DistEnv, RunDir], Runner]


@dataclass(frozen=True)
class ForkPair:
    checkpoint: Path
    seed: int | None = None  # None continues the checkpoint RNG; a seed reseeds each arm equally
    build_runner: BuildRunner | None = None  # for prefix recipes with their own Runner assembly


@dataclass(frozen=True)
class CostMatch:
    metric: Metric
    reference: str | None = None  # earlier arm in this pair
    budget: int | float | None = None  # fixed budget, instead of deriving it from a reference
    tolerance: int | float = 0  # absolute, in the metric's units

    def __post_init__(self) -> None:
        if self.metric not in ("gradient_calls", "wall_seconds", "persistent_bytes"):
            raise ValueError(f"unknown cost metric {self.metric!r}")
        if (self.reference is None) == (self.budget is None):
            raise ValueError("give one of reference or budget")
        for value in (self.budget, self.tolerance):
            if value is None:
                continue
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError("budget and tolerance must be finite and nonnegative")
            if self.metric != "wall_seconds" and not isinstance(value, int):
                raise ValueError(f"{self.metric} budgets and tolerances must be integers")


@dataclass(frozen=True)
class ForkArm:
    name: str
    steps: int  # maximum post-fork successful main steps
    match: CostMatch | None = None
    setup: Callable[[ForkContext], None] | None = None
    step: Callable[[ForkContext], StepResult] | None = None


def _persistent_bytes(values: Sequence[Any], exclude: Sequence[torch.Tensor]) -> int:
    """Count unique live tensor storage, including optimizer state held on CPU."""

    def storage_key(tensor: torch.Tensor) -> tuple[str, int]:
        return str(tensor.device), tensor.untyped_storage().data_ptr()

    storages = {storage_key(t) for t in exclude}

    def size(value: Any) -> int:
        if isinstance(value, torch.Tensor):
            key = storage_key(value)
            if key in storages:
                return 0
            storages.add(key)
            return value.untyped_storage().nbytes()
        if isinstance(value, Mapping):
            return sum(size(v) for v in value.values())
        if isinstance(value, (tuple, list)):
            return sum(size(v) for v in value)
        return 0

    return size(values)


class ForkContext:
    """Connect an arm's actual work counters and persistent tensors to its evidence.

    Register cumulative counters before doing work. T-0035 ProbeCost can be registered
    as `lambda: asdict(probe.cost)`. Matchable derivative work is the sum of actual
    reverse/derivative passes. Report matvecs and forwards separately to avoid double counting.
    """

    def __init__(self, runner: Runner, seed: int, budget: float | None, evidence: RunDir) -> None:
        self.runner = runner
        self.seed = seed
        self.budget = budget
        self.evidence = evidence
        self._work: dict[str, Callable[[], Mapping[str, int | float]]] = {}
        self._state: dict[str, Callable[[], Any]] = {}
        self.state_peak = 0
        self.state_final = 0

    def track_work(self, name: str, counters: Callable[[], Mapping[str, int | float]]) -> None:
        if name in self._work:
            raise ValueError(f"work meter {name!r} is already registered")
        self._work[name] = counters

    def track_state(self, name: str, tensors: Callable[[], Any]) -> None:
        if name in self._state:
            raise ValueError(f"state meter {name!r} is already registered")
        self._state[name] = tensors

    def measure_state(self) -> int:
        """Sample persistent state after an allocation/change inside an arm's step."""
        runner = self.runner
        live = [runner.optimizer.state_dict()["state"]]
        for module in runner.modules:
            live.extend((module.state_dict(), module.rank_state_dict()))
        live.extend(get() for get in self._state.values())
        model = runner.adapter.params + [tensor for _, tensor in runner.adapter.named_buffers()]
        self.state_final = _persistent_bytes(live, model)
        self.state_peak = max(self.state_peak, self.state_final)
        return self.state_final

    def work(self) -> tuple[int, dict[str, Any]]:
        base = asdict(self.runner.cost)
        extras = {name: dict(get()) for name, get in self._work.items()}
        calls = base["backward_passes"]
        for counters in extras.values():
            for key in ("gradient_passes", "hvp_passes"):
                count = counters.get(key, 0)
                if type(count) is not int or count < 0:
                    raise ValueError(f"{key} must be a nonnegative measured integer")
                calls += count
        return calls, {"runner": base, "extra": extras}


def _build_runner(spec: RunSpec, env: DistEnv, evidence: RunDir) -> Runner:
    info = models.model_info(spec.model.name)
    assert info is not None
    adapter = assemble.build_adapter(spec, seed=spec.experiment.seed, device=env.device)
    source = SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    optimizer = assemble.build_optimizer_for(spec, adapter, env)
    return assemble.build_runner(
        spec, env, adapter, source, optimizer, runner_config(spec), event_sink=evidence.event
    ).runner


class _Parent:
    def __init__(self, pair: ForkPair):
        self.path = Path(pair.checkpoint).resolve()
        self.digest = file_digest(self.path / "manifest.json")
        self.manifest = read_manifest(self.path)
        if self.manifest["runspec"] is None:
            raise ValueError(f"checkpoint has no RunSpec at {self.path}")
        self.spec = RunSpec.from_dict(self.manifest["runspec"])
        if self.spec.digest() != self.manifest["runspec_digest"]:
            raise ValueError(f"checkpoint RunSpec digest differs at {self.path}")
        self.seed = self.spec.experiment.seed if pair.seed is None else pair.seed
        self.reseed = pair.seed is not None
        self.build = pair.build_runner or _build_runner

    def unchanged(self) -> bool:
        files = {"manifest.json": self.digest}
        files.update({name: item["blake2b"] for name, item in self.manifest["files"].items()})
        try:
            return all(file_digest(self.path / name) == digest for name, digest in files.items())
        except OSError:
            return False


def _match_result(
    match: CostMatch | None, budget: float | None, costs: dict[str, Any], status: str
) -> dict[str, Any] | None:
    if match is None:
        return None
    actual = costs.get(match.metric)
    residual = None if budget is None or actual is None else actual - budget
    if status != "finished" or residual is None:
        verdict = "unverified"
    elif abs(residual) <= match.tolerance and not (
        match.metric == "persistent_bytes" and residual > 0
    ):
        verdict = "matched"
    else:
        verdict = "mismatch"
    return {
        **asdict(match),
        "budget": budget,
        "actual": actual,
        "residual": residual,
        "status": verdict,
    }


def _run_arm(
    arm: ForkArm,
    parent: _Parent,
    budget: float | None,
    *,
    reference_run_id: str | None,
    trial: str,
    prefix: list[dict[str, Any]],
    env: DistEnv,
    root: Path,
    ledger: RunLedger,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    spec = parent.spec
    run_id = new_run_id("fork", spec.digest())
    run_path = root / run_id
    run_path.mkdir()
    n_gpus = gpu_cards(env)

    def wall() -> float:
        if env.device.type == "cuda":
            torch.cuda.synchronize(env.device)
        return time.perf_counter() - started

    started = time.perf_counter()
    identity = {
        "run_id": run_id,
        "fork_grid": str(root),
        "grid_trial": trial,
        "prefix_receipts": prefix,
        "reference_run_id": reference_run_id,
        "arm": arm.name,
        "seed": parent.seed,
        "parent": str(parent.path),
        "parent_digest": parent.digest,
        "spec_digest": spec.digest(),
        "data_seed": spec.data_seed,
        "rng_policy": "reseed" if parent.reseed else "inherit",
        "experiment_tag": spec.experiment.tag,
        "matched_baseline": spec.experiment.matched_baseline,
        "requested_steps": arm.steps,
        "arm_callbacks": {
            role: f"{type(fn).__module__}.{type(fn).__qualname__}"
            if not hasattr(fn, "__qualname__")
            else f"{fn.__module__}.{fn.__qualname__}"
            for role, fn in (("setup", arm.setup), ("step", arm.step))
            if fn is not None
        },
        "match": _match_result(arm.match, budget, {}, "running"),
        "evidence_dir": str(run_path),
        "platform": platform_name(env.device.type),
        "world_size": env.world_size,
        "n_gpus": n_gpus,
        "resources": asdict(spec.resources),
        **provenance["code"],
    }
    ledger.start(**identity)
    evidence = RunDir(run_path, writer=True)
    evidence.write_json("manifest.json", {**identity, "status": "running", "spec": spec.to_dict()})
    context = None
    start_state = None
    initial_bytes = None
    checkpoint = None
    main_attempts = 0
    last_main_loss = None
    costs: dict[str, Any] = {
        "gradient_calls": None,
        "persistent_bytes": None,
        "wall_seconds": None,
        "committed_main_tokens": None,
    }
    reason = "steps_reached"
    status = "failed"
    try:
        if arm.match and budget is None:
            reason = "reference_unavailable"
            status = "blocked"
            costs.update(gradient_calls=0, committed_main_tokens=0)
        else:
            if env.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(env.device)
            runner = parent.build(spec, env, evidence)
            evidence.step_getter = lambda: runner.clock.successful_steps
            load_checkpoint(
                runner, parent.path, mode="resume", expected_runspec_digest=spec.digest()
            )
            if parent.reseed:
                seed_rank(parent.seed, env.rank)
            start_state = {
                "rng": rng_digests(capture_rng(env.device)),
                "data_cursor": runner.source.state_dict(),
            }
            context = ForkContext(runner, parent.seed, budget, evidence)
            initial_bytes = context.measure_state()
            if arm.setup:
                arm.setup(context)
            context.measure_state()
            consecutive_rejections = 0
            while True:
                elapsed = wall()
                steps = runner.clock.successful_steps - parent.manifest["clock"]["successful_steps"]
                tokens = (
                    runner.clock.committed_main_tokens
                    - parent.manifest["clock"]["committed_main_tokens"]
                )
                if (
                    arm.match
                    and arm.match.metric == "persistent_bytes"
                    and context.state_peak > budget
                ):
                    reason = "persistent_budget_exceeded"
                    break
                if elapsed >= spec.resources.max_wall_hours * 3600:
                    reason = "max_wall_hours"
                    break
                if n_gpus * elapsed >= spec.resources.max_gpu_hours * 3600:
                    reason = "max_gpu_hours"
                    break
                if arm.match and arm.match.metric == "wall_seconds" and elapsed >= budget:
                    reason = "wall_budget_reached"
                    break
                if (
                    arm.match
                    and arm.match.metric == "gradient_calls"
                    and context.work()[0] >= budget
                ):
                    reason = "gradient_budget_reached"
                    break
                if steps >= arm.steps:
                    break
                if tokens >= spec.resources.max_main_tokens:
                    reason = "max_main_tokens"
                    break
                before = (runner.clock.successful_steps, runner.clock.rejected_steps)
                result = arm.step(context) if arm.step else runner.train_step()
                after = (runner.clock.successful_steps, runner.clock.rejected_steps)
                if result.shadow or after != (
                    before[0] + result.accepted,
                    before[1] + (not result.accepted),
                ):
                    raise ValueError(
                        "the arm step must execute and return one main training attempt"
                    )
                consecutive_rejections = 0 if result.accepted else consecutive_rejections + 1
                ids = [int(i) for i in result.sample_ids]
                main_attempts += 1
                if result.accepted and math.isfinite(result.loss):
                    last_main_loss = result.loss
                evidence.metric(
                    {
                        **asdict(result),
                        "metric": "main_step",
                        "sample_ids": ids,
                        "clock": runner.clock.as_dict(),
                        "wall_s": time.perf_counter() - started,
                    }
                )
                context.measure_state()
                if consecutive_rejections >= spec.protocol.max_consecutive_rejections:
                    reason = "too_many_rejections"
                    break

            if reason in {
                "steps_reached",
                "wall_budget_reached",
                "gradient_budget_reached",
                "persistent_budget_exceeded",
            }:
                if spec.protocol.final_checkpoint and main_attempts:
                    checkpoint = save_checkpoint(
                        runner,
                        evidence.checkpoints / "final",
                        runspec=spec.to_dict(),
                        runspec_digest=spec.digest(),
                        provenance=provenance,
                        extra={
                            "run_id": run_id,
                            "fork_parent": str(parent.path),
                            "fork_arm": arm.name,
                            "fork_seed": parent.seed,
                        },
                    )
                status = "finished"
    except BaseException as exc:  # keep the failed attempt and its measured costs
        reason = f"{type(exc).__name__}: {exc}"
        if not isinstance(exc, Exception):
            raise
    finally:
        if context is not None:
            runner = context.runner
            costs["clock"] = runner.clock.as_dict()
            initial = parent.manifest["clock"]
            costs["clock_delta"] = {
                key: value - initial[key] for key, value in costs["clock"].items()
            }
            costs["committed_main_tokens"] = costs["clock_delta"]["committed_main_tokens"]
            costs["peaks"] = [
                {
                    "rank": env.rank,
                    **cuda_peaks(env.device),
                    "cpu_peak_rss": cpu_peak_rss_bytes(),
                }
            ]
            try:
                costs["gradient_calls"], costs["work"] = context.work()
                costs["time_s"] = costs["work"]["runner"]["time_s"]
                context.measure_state()
                costs.update(
                    persistent_bytes=context.state_peak,
                    final_persistent_bytes=context.state_final,
                    inherited_persistent_bytes=initial_bytes,
                    persistent_delta_bytes=context.state_final - initial_bytes
                    if initial_bytes is not None
                    else None,
                )
            except Exception as exc:  # noqa: BLE001 - user meters must not erase an attempted run
                status = "failed"
                reason = f"{reason}; cost measurement failed: {type(exc).__name__}: {exc}"
                evidence.event("cost_error", {"reason": reason})
        costs["wall_seconds"] = wall()
        costs["gpu_seconds"] = n_gpus * costs["wall_seconds"]
        costs["n_gpus"] = n_gpus
        usage = parent.manifest.get("extra", {}).get("usage") or {}
        from_start = {
            field: usage[field] + costs[field] if field in usage else None
            for field in ("wall_seconds", "gpu_seconds")
        }
        from_start["committed_main_tokens"] = costs.get("clock", {}).get("committed_main_tokens")
        row = {
            **identity,
            "status": status,
            "exit_reason": reason,
            "initial_state": start_state,
            "main_attempts_observed": main_attempts,
            "last_main_loss": last_main_loss,
            "from_start": from_start,
            **costs,
            "match": _match_result(arm.match, budget, costs, status),
            "final_checkpoint": str(checkpoint) if checkpoint else None,
        }
        evidence.event("fork_finished", {"status": status, "reason": reason})
        evidence.write_json("cost.json", costs)
        manifest = {
            **row,
            "spec": spec.to_dict(),
            "provenance": provenance,
            "final_clock": costs.get("clock"),
            "resumed_from": str(parent.path),
            "lr_horizon": {
                "target_main_tokens": parent.manifest["schedule"]["target_tokens"],
                "max_main_tokens": spec.resources.max_main_tokens,
            },
        }
        evidence.write_json("manifest.json", manifest)
        evidence.close()
        ledger.end(run_id, **{k: v for k, v in row.items() if k != "run_id"})
        write_summary(evidence, manifest, costs)
    return row


_TOTAL_FIELDS = ("gradient_calls", "wall_seconds", "gpu_seconds", "committed_main_tokens")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.is_file() else {}


def _prefix_receipts(
    path: Path, checkpoint: dict[str, Any], runs: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Use actual invocation costs where present, or the measured cost at a saved checkpoint."""
    extra = checkpoint.get("extra", {})
    run_id = extra.get("run_id")
    entry = runs.get(run_id, {})
    directory = Path(entry.get("evidence_dir") or path.parent.parent)
    run_manifest = _read_json(directory / "manifest.json")
    is_invocation = run_id is not None and run_manifest.get("run_id") == run_id
    cost = _read_json(directory / "cost.json") if is_invocation else {}
    prior = extra.get("fork_parent")
    if (
        not prior
        and checkpoint.get("runspec", {}).get("runtime", {}).get("resume_mode") == "resume"
    ):
        prior = entry.get("resumed_from") or (
            run_manifest.get("resumed_from") if is_invocation else None
        )
    previous = read_manifest(prior) if prior and Path(prior).is_dir() else None
    usage = extra.get("usage") or {}
    prior_usage = (previous.get("extra", {}).get("usage") or {}) if previous else {}
    clock = cost.get("tokens") or checkpoint["clock"]
    prior_tokens = previous["clock"]["committed_main_tokens"] if previous else 0
    work = cost.get("work", {})
    calls = cost.get("gradient_calls", work.get("backward_passes"))
    if calls is None:
        calls = checkpoint.get("cost_at_save", {}).get("microbatches")

    def spent(field: str) -> float | None:
        if field in cost:
            return cost[field]
        if entry.get(field) is not None:
            return entry[field]
        if field not in usage or (prior and field not in prior_usage):
            return None
        return usage[field] - prior_usage.get(field, 0)

    receipt = {
        "prefix_id": run_id or f"checkpoint:{file_digest(path / 'manifest.json')}",
        "checkpoint": str(path),
        "scope": "invocation" if cost or entry.get("ended_utc") else "checkpoint",
        "gradient_calls": calls,
        "wall_seconds": spent("wall_seconds"),
        "gpu_seconds": spent("gpu_seconds"),
        "committed_main_tokens": (
            cost["committed_main_tokens"]
            if "committed_main_tokens" in cost
            else clock["committed_main_tokens"] - prior_tokens
            if not prior or previous
            else None
        ),
    }
    receipts = [receipt]
    if previous:
        receipts.extend(_prefix_receipts(Path(prior), previous, runs))
    elif prior:
        receipts.append(
            {"prefix_id": f"missing:{prior}", "checkpoint": str(prior), "scope": "missing"}
        )
    return receipts


def _pair_attempts(rows: list[dict[str, Any]]) -> None:
    """Compare all observed main batches, using the longest trace to cover unequal horizons."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["grid_trial"],
            row["parent"],
            row["parent_digest"],
            row["seed"],
            row["rng_policy"],
        )
        groups.setdefault(key, []).append(row)
    for group in groups.values():
        traces = {}
        for row in group:
            path = Path(row["evidence_dir"]) / "metrics.jsonl"
            traces[row["run_id"]] = (
                [
                    (item["sample_ids"], item["n_tokens"])
                    for item in read_jsonl(path)
                    if item.get("metric") == "main_step"
                ]
                if path.is_file()
                else []
            )
        anchor = max(
            group, key=lambda row: (row["status"] == "finished", len(traces[row["run_id"]]))
        )
        anchor_trace = traces[anchor["run_id"]]
        anchor_comparisons = []
        for row in group:
            if row is anchor:
                continue
            trace = traces[row["run_id"]]
            overlap = min(len(anchor_trace), len(trace))
            different_at = next(
                (i for i, (a, b) in enumerate(zip(anchor_trace, trace), 1) if a != b), None
            )
            start = row.get("initial_state")
            rng_and_cursor = (
                None
                if not start or not anchor.get("initial_state")
                else (start == anchor["initial_state"])
            )
            if rng_and_cursor is False or different_at is not None:
                verdict = "mismatch"
            elif overlap == 0 or row["status"] != "finished" or anchor["status"] != "finished":
                verdict = "unverified"
            else:
                verdict = "matched" if len(trace) == len(anchor_trace) else "matched_prefix"
            row["pairing"] = {
                "status": verdict,
                "compared_with": anchor["run_id"],
                "rng_and_cursor_equal": rng_and_cursor,
                "overlap_main_attempts": overlap,
                "unpaired_main_attempts": len(trace) - overlap,
                "reference_unpaired_main_attempts": len(anchor_trace) - overlap,
                "first_different_main_attempt": different_at,
            }
            anchor_comparisons.append(row["pairing"])
        verdicts = {item["status"] for item in anchor_comparisons}
        anchor["pairing"] = {
            "status": next(
                (
                    verdict
                    for verdict in ("mismatch", "matched_prefix", "matched")
                    if verdict in verdicts
                ),
                "unverified",
            ),
            "comparisons": anchor_comparisons,
        }


def _totals(rows: list[dict[str, Any]]) -> dict[str, dict[str, int | float]]:
    return {
        field: {
            "known": sum(row[field] for row in rows if row.get(field) is not None),
            "unmeasured": sum(row.get(field) is None for row in rows),
        }
        for field in _TOTAL_FIELDS
    }


def _report(
    root: Path, ledger: RunLedger, trial: str, parent_checks: dict[str, bool]
) -> dict[str, Any]:
    attempts = []
    prefixes = {}
    for entry in ledger.runs().values():
        if entry.get("fork_grid") != str(root):
            continue
        row = {**entry, "status": entry.get("status", "interrupted")}
        attempts.append(row)
        for receipt in row.pop("prefix_receipts"):
            key = receipt["prefix_id"]

            # A single trajectory can provide several checkpoints. Keep actual invocation
            # costs when known, otherwise keep its furthest measured checkpoint.
            def extent(item: dict[str, Any]) -> tuple[bool, int]:
                return item["scope"] == "invocation", item.get("committed_main_tokens") or 0

            if key not in prefixes or extent(receipt) >= extent(prefixes[key]):
                prefixes[key] = receipt
    _pair_attempts(attempts)
    current = [row for row in attempts if row["grid_trial"] == trial]
    shared_prefix = list(prefixes.values())
    ok = all(parent_checks.values()) and all(
        row["status"] == "finished"
        and row["pairing"]["status"] in {"matched", "matched_prefix"}
        and (row["match"] is None or row["match"]["status"] == "matched")
        for row in current
    )
    result = {
        "ok": ok,
        "grid_trial": trial,
        "parent_unchanged": parent_checks,
        "shared_prefix": shared_prefix,
        "attempts": attempts,
        "totals": {
            "shared_prefix": _totals(shared_prefix),
            "post_fork": _totals(attempts),
            "combined": _totals(shared_prefix + attempts),
        },
    }
    part = root / f".{trial}.json"
    part.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    part.replace(root / "summary.json")

    def cell(value: Any) -> str:
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    table = [
        "# P1 fork grid",
        "",
        (
            "| Arm | Seed | Checkpoint | Attempt | Status | Main tokens | Derivative calls | Wall (s) "
            "| Peak persistent bytes | Pairing | Match metric | Budget | Actual | Residual | Match |"
        ),
        "|---|---|---|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---|",
    ]
    for row in attempts:
        match = row["match"] or {}
        columns = (
            row["arm"],
            row["seed"],
            Path(row["parent"]).name,
            row["run_id"],
            f"{row['status']} ({row.get('exit_reason', 'no end record')})",
            *(
                row.get(key)
                for key in (
                    "committed_main_tokens",
                    "gradient_calls",
                    "wall_seconds",
                    "persistent_bytes",
                )
            ),
            row["pairing"]["status"],
            *(match.get(key) for key in ("metric", "budget", "actual", "residual", "status")),
        )
        table.append("| " + " | ".join(map(cell, columns)) + " |")
    table.extend(
        [
            "",
            "| Scope | Main tokens | Derivative calls | Wall (s) | GPU (s) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for scope, totals in result["totals"].items():
        columns = [scope]
        for field in ("committed_main_tokens", "gradient_calls", "wall_seconds", "gpu_seconds"):
            item = totals[field]
            value = cell(item["known"])
            columns.append(
                f"{value} (+ {item['unmeasured']} unmeasured)" if item["unmeasured"] else value
            )
        table.append("| " + " | ".join(columns) + " |")
    part = root / f".{trial}.md"
    part.write_text("\n".join(table) + "\n")
    part.replace(root / "summary.md")
    return result


def run_fork_grid(
    pairs: Sequence[ForkPair],
    arms: Sequence[ForkArm],
    *,
    root: str | Path,
    ledger: RunLedger | None = None,
    env: DistEnv | None = None,
) -> dict[str, Any]:
    """Execute the same ordered arms for each checkpoint/seed pair and write a cumulative report."""
    env = env or DistEnv()
    if env.is_distributed:
        raise ValueError("the P1 fork grid uses a single rank")
    if not pairs or len(arms) < 2:
        raise ValueError("provide at least one checkpoint/seed pair and two arms")
    seen = set()
    for arm in arms:
        if not arm.name or arm.name in seen or type(arm.steps) is not int or arm.steps < 1:
            raise ValueError(
                "arm names must be unique/nonempty and steps must be positive integers"
            )
        if arm.match and arm.match.reference is not None and arm.match.reference not in seen:
            raise ValueError(f"{arm.name}: cost match must refer to an earlier arm")
        seen.add(arm.name)

    parents = [_Parent(pair) for pair in pairs]
    if len({(p.path, p.seed, p.reseed) for p in parents}) != len(parents):
        raise ValueError("duplicate checkpoint/seed pairs in one invocation")
    for parent in parents:
        if parent.manifest["world_size"] != 1:
            raise ValueError(f"{parent.path}: parent checkpoint must have a single rank")
        if parent.spec.runtime.device not in ("auto", env.device.type):
            raise ValueError(
                f"{parent.path}: checkpoint RunSpec requests {parent.spec.runtime.device}"
            )
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    ledger = ledger or RunLedger()
    runs = ledger.runs()
    trial = new_run_id("grid", parents[0].spec.digest())
    provenance = collect_provenance()
    checks = {}
    for parent in parents:
        apply_determinism(parent.spec.runtime.deterministic)
        prefix = _prefix_receipts(parent.path, parent.manifest, runs)
        by_arm = {}
        for arm in arms:
            budget = arm.match.budget if arm.match else None
            ref = None
            if arm.match and arm.match.reference:
                ref = by_arm[arm.match.reference]
                if ref["status"] == "finished":
                    budget = ref[arm.match.metric]
            by_arm[arm.name] = _run_arm(
                arm,
                parent,
                budget,
                reference_run_id=ref["run_id"] if ref else None,
                trial=trial,
                prefix=prefix,
                env=env,
                root=root,
                ledger=ledger,
                provenance=provenance,
            )
        checks[str(parent.path)] = parent.unchanged()
    return _report(root, ledger, trial, checks)
