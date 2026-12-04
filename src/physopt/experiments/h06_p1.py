"""Run or summarize the H06-P1 counterdiabatic training forks."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path

import torch

from physopt.data.dataset import SequenceDataset, iter_eval_batches
from physopt.experiments import assemble, models
from physopt.experiments.driver import SOURCE_FACTORIES, runner_config, seed_rank
from physopt.experiments.evidence import RunDir, new_run_id, read_jsonl
from physopt.experiments.h06_p1_runner import ARMS, ForkMethod, ForkRunner, ForkSpec, digest
from physopt.experiments.ledger import RunLedger, platform_name
from physopt.experiments.runspec import CONFIGS_DIR, RunSpec, load_runspec
from physopt.models.spec import ModelMode, model_mode
from physopt.runtime.checkpoint import (
    collect_provenance,
    file_digest,
    load_checkpoint,
    read_manifest,
    save_checkpoint,
)
from physopt.runtime.clock import Timer, capture_rng, cuda_peaks, rng_digests
from physopt.runtime.dist import DistEnv, apply_determinism
from physopt.runtime.runner import Runner, masked_sum, token_nll

R4 = CONFIGS_DIR / "p1_prefix" / "r4_v2.yaml"  # data v2 (RQ-0004)
Eval = Callable[[Runner], tuple[float, float]]


def make_runner(spec: RunSpec, env: DistEnv) -> ForkRunner:
    apply_determinism(spec.runtime.deterministic)
    seed_rank(spec.experiment.seed, env.rank)
    adapter = assemble.build_adapter(spec, seed=spec.experiment.seed, device=env.device)
    source = SOURCE_FACTORIES[spec.data.kind](spec, models.model_info(spec.model.name).vocab)
    optimizer = assemble.build_optimizer_for(spec, adapter, env)
    return ForkRunner(
        adapter,
        source,
        runner_config(spec),
        env,
        optimizer=optimizer,
        group_specs=optimizer.group_specs if optimizer is not None else None,
    )


def make_evaluator(
    spec: RunSpec,
    *,
    rows: tuple[int, int] | None = None,
    charge: Callable[[int], None] | None = None,
) -> Eval:
    datasets = [
        SequenceDataset.open(
            domain=domain,
            split="dev",
            seq_len=spec.data.sequence_length,
            manifest=spec.data.manifest,
        )
        for domain in ("text", "code")
    ]

    @torch.no_grad()
    def evaluate(runner: Runner) -> tuple[float, float]:
        model = runner.adapter.logits_module()
        device = runner.env.device
        was_training = runner.adapter.model.training
        runner.adapter.model.eval()
        means = []
        try:
            with model_mode(ModelMode.EVAL):
                limits = rows if rows is not None else [d.n_sequences for d in datasets]
                for dataset, limit in zip(datasets, limits, strict=True):
                    loss, tokens = 0.0, 0
                    for batch in iter_eval_batches(
                        dataset,
                        limit,
                        spec.runtime.microbatch_size,
                    ):
                        size = int(batch["loss_mask"].sum())
                        if charge is not None:
                            charge(size)
                        x = torch.from_numpy(batch["input_ids"]).to(device, dtype=torch.long)
                        y = torch.from_numpy(batch["targets"]).to(device, dtype=torch.long)
                        mask = torch.from_numpy(batch["loss_mask"]).to(device)
                        with runner._autocast():
                            logits = model(x)
                        loss += float(masked_sum(token_nll(logits, y), mask))
                        tokens += size
                        del logits
                    means.append(loss / tokens)
        finally:
            runner.adapter.model.train(was_training)
        return means[0], means[1]

    return evaluate


def fork_step_state(runner: ForkRunner, result) -> dict:
    return {
        "sample_ids": list(result.sample_ids),
        "accepted": result.accepted,
        "clock": runner.clock.as_dict(),
        "cursor": runner.source.state_dict(),
        "rng": rng_digests(capture_rng(runner.env.device)),
    }


@dataclass(frozen=True)
class ForkAudit:
    parent_spec: RunSpec
    charge_train: Callable[[], None]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def log_eval(path: Path, row: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")


def control_reference(root: Path, expected: dict, fork: ForkSpec, stop: int) -> tuple[dict, dict]:
    meta = read_json(root / "manifest.json")
    result = read_json(root / "result.json")
    ctrl = ForkSpec(**meta["config"])
    if ctrl.arm != "ctrl" or replace(ctrl, arm=fork.arm, extra_rule=fork.extra_rule) != fork:
        raise ValueError("extra requires the corresponding ctrl configuration")
    for key in ("seed", "parent_fingerprint", "data_fingerprint", "platform", "lock_hash"):
        if meta[key] != expected[key]:
            raise ValueError(f"control reference has different {key}")
    rows = indexed_steps(read_jsonl(root / "metrics.jsonl"))
    if (
        result["status"] not in ("complete", "paused")
        or max(rows, default=0) < stop
        or not fork.refresh_steps().intersection(range(1, stop + 1))
        <= {t for t, row in rows.items() if row["refresh"] is not None}
    ):
        raise ValueError("the control reference needs committed records through --stop-at-step")
    return rows, {
        "path": str(root),
        "run_id": meta["run_id"],
        "config_digest": meta["config_digest"],
        "sample_sequence_digest": result["sample_sequence_digest"],
        "cost_digest": control_cost_digest(rows, stop),
    }


def control_cost_digest(rows: dict[int, dict], stop: int) -> str:
    return digest(
        [
            [row["sample_ids_digest"], row["probe_tokens"], row["refresh"], row["times_s"]]
            for row in (rows[t] for t in range(1, stop + 1))
        ]
    )


def indexed_steps(rows: list[dict]) -> dict[int, dict]:
    if [r["step"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("sample log has missing, out-of-order or duplicate steps")
    return {r["step"]: r for r in rows}


def prepare_resume(
    saved: dict,
    donor: Path,
    out: Path,
    identity: dict,
    fork: ForkSpec,
    step: int,
    reference: dict[int, dict] | None,
) -> tuple[list[dict], list[dict]]:
    previous = ForkSpec(**saved["config"])
    for key in ("parent_fingerprint", "data_fingerprint", "seed", "lock_hash"):
        if saved[key] != identity[key]:
            raise ValueError(f"resume checkpoint has different {key}")
    if previous != fork:
        pre_refresh = min(fork.refresh_steps(), default=fork.steps + 1)
        prev_refresh = min(previous.refresh_steps(), default=previous.steps + 1)
        same_prefix = all(
            getattr(previous, key) == getattr(fork, key)
            for key in (
                "width",
                "steps",
                "lr",
                "warmup_fraction",
                "min_lr_ratio",
                "block",
                "ema_decay",
                "eval_every",
            )
        )
        if donor == out or not (
            same_prefix and fork.width == 0.1 and step < min(pre_refresh, prev_refresh)
        ):
            raise ValueError(
                "different-arm/config resume needs a separate output and a common pre-refresh state"
            )
    elif reference is not None and saved["control_cost_digest"] != control_cost_digest(
        reference, step
    ):
        raise ValueError("the recorded control reference changed after the first refresh")
    steps = read_jsonl(donor / "metrics.jsonl")
    evals = read_jsonl(donor / "eval.jsonl")
    if donor == out and any(row["step"] > step for row in (*steps, *evals)):
        raise ValueError("output continues past the resume checkpoint; use a new --out")
    steps = [row for row in steps if row["step"] <= step]
    evals = [row for row in evals if row["step"] <= step]
    if donor == out:
        if len(steps) == step - 1:
            steps.append(saved["history"]["steps"][-1])
    elif len(steps) != step or not evals:
        steps, evals = saved["history"]["steps"], saved["history"]["evals"]
    if (
        len(indexed_steps(steps)) != step
        or not evals
        or evals[0]["step"] != 0
        or digest([row["sample_ids_digest"] for row in steps])
        != saved["counters"]["sample_sequence_digest"]
    ):
        raise ValueError("resume history disagrees with the checkpoint")
    return steps, evals


def outcome(steps: list[dict], evals: list[dict], wall: float) -> dict:
    matched_control_s = sum(row.get("reference_overhead_s", 0.0) for row in steps)
    timers: dict[str, float] = {}
    for row in steps:
        for field, value in row["times_s"].items():
            timers[field] = timers.get(field, 0.0) + value
    timers["eval"] = sum(row["times_s"]["eval"] for row in evals)
    extra_s = timers.get("extra_updates", 0.0)
    return {
        "steps": len(steps),
        "committed_main_tokens": sum(sum(row["main_domain_tokens"]) for row in steps),
        "probe_tokens": sum(row["probe_tokens"] for row in steps),
        "extra_tokens": sum(row["extra_tokens"] for row in steps),
        "control_units": sum(row["refresh"]["units"] for row in steps if row["refresh"]),
        "extra_units": sum(row["extra_updates"] for row in steps),
        "ctrl_overhead_over_extra": matched_control_s / extra_s if extra_s else None,
        "sample_sequence_digest": digest([row["sample_ids_digest"] for row in steps]),
        "derivative_products": sum(row["refresh"]["products"] for row in steps if row["refresh"]),
        "peaks": {
            key: max((row["peaks"][key] for row in [*steps, *evals]), default=0)
            for key in ("max_allocated", "max_reserved")
        },
        "times_s": timers,
        "wall_seconds": wall,
        "initial_eval": evals[0] if evals else None,
        "final_eval": evals[-1] if evals else None,
    }


def run_fork(
    fork: ForkSpec,
    parent: Path,
    out: Path,
    *,
    stop: int | None = None,
    resume: Path | None = None,
    control: Path | None = None,
    ledger: RunLedger | None = None,
    evaluator: Eval | None = None,
    audit: ForkAudit | None = None,
) -> dict:
    stop = fork.steps if stop is None else stop
    if not 1 <= stop <= fork.steps:
        raise ValueError("stop step must fall within the fork")
    parent, out = parent.resolve(), out.resolve()
    resume = resume.resolve() if resume else None
    pm = read_manifest(parent)
    parent_spec = RunSpec.from_dict(pm["runspec"])
    parent_clock = pm["clock"]
    parent_fingerprint = file_digest(parent / "manifest.json")
    if audit is not None and (resume is not None or parent_spec.digest() != audit.parent_spec.digest()):
        raise ValueError("audited histories require a fresh fork of the designated R4")
    if not fork.smoke:
        canonical = load_runspec(R4)
        if audit is not None:
            canonical = replace(
                canonical,
                experiment=replace(canonical.experiment, seed=audit.parent_spec.experiment.seed),
                data=replace(canonical.data, seed=audit.parent_spec.data.seed),
            )
        if parent_spec.digest() != canonical.digest():
            raise ValueError("expected the canonical R4 RunSpec")
        if (
            parent_clock["successful_steps"] != parent_spec.protocol.steps
            or parent_clock["committed_main_tokens"] != 6103 * 16384
        ):
            raise ValueError("expected a finished R4 prefix")
        if fork.steps != 3051 or fork.probe_rows_per_domain != 2:
            raise ValueError("changing the formal fork or probe length requires smoke mode")
    if pm["world_size"] != 1:
        raise ValueError("H06-P1 requires a single-rank parent")
    if (fork.arm == "extra") != (control is not None):
        raise ValueError("only the extra arm takes, and requires, --match-control")

    env = DistEnv(device=torch.device(parent_spec.runtime.device))
    batch_tokens = parent_spec.data.global_batch_sequences * parent_spec.data.sequence_length
    seed = parent_spec.experiment.seed
    lock = Path("uv.lock")
    provenance = collect_provenance()
    config = asdict(fork)
    identity = {
        "arm": fork.arm,
        "seed": seed,
        "parent": str(parent),
        "parent_fingerprint": parent_fingerprint,
        "data_fingerprint": pm["data_fingerprint"],
        "config": config,
        "config_digest": digest(config),
        "lock_hash": file_digest(lock),
        "lock_hash_algorithm": "blake2b",
        "platform": platform_name(env.device.type),
        **provenance["code"],
    }
    if control is not None:
        reference, identity["control_reference"] = control_reference(
            control.resolve(),
            identity,
            fork,
            stop,
        )
    else:
        reference = None
    if resume is None:
        out.mkdir(parents=True, exist_ok=False)
    else:
        out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(
            fork,
            parent_spec,
            parent_clock,
            batch_tokens,
            parent,
            out,
            stop,
            resume,
            reference,
            identity,
            provenance,
            env,
            ledger or RunLedger(),
            evaluator,
            audit,
        )


def _run(
    fork,
    parent_spec,
    parent_clock,
    batch_tokens,
    parent,
    out,
    stop,
    resume,
    reference,
    identity,
    provenance,
    env,
    ledger,
    evaluator,
    audit,
) -> dict:
    started = time.perf_counter()
    start_step = 0
    prior_wall = 0.0
    steps, evals = [], []
    in_place = resume is not None and resume.parent.parent == out
    if resume is not None:
        checkpoint = read_manifest(resume)
        start_step = checkpoint["clock"]["successful_steps"] - parent_clock["successful_steps"]
        if not 0 < start_step < stop:
            raise ValueError("resume checkpoint must precede the requested stop step")
        steps, evals = prepare_resume(
            checkpoint["extra"]["h06_p1"],
            resume.parent.parent,
            out,
            identity,
            fork,
            start_step,
            reference,
        )
        prior_wall = steps[-1]["wall_seconds"]
    if not in_place and (out / "manifest.json").exists():
        raise ValueError("use an empty --out when starting a run or branching into a new directory")

    snapshots = out / "blocks"
    snapshots.mkdir(exist_ok=in_place)
    if resume is not None and not in_place:
        for source in (resume.parent.parent / "blocks").glob("step-*.pt"):
            if int(source.stem.split("-")[1]) <= start_step:
                shutil.copyfile(source, snapshots / source.name)
    run = RunDir(out, writer=True)
    eval_path = out / "eval.jsonl"
    if not in_place:
        for row in steps:
            run.metric(row)
        for row in evals:
            log_eval(eval_path, row)
    elif len(read_jsonl(out / "metrics.jsonl")) < len(steps):
        run.metric(steps[-1])

    run_id = new_run_id(f"h06-p1-{fork.arm}", identity["config_digest"])
    metadata = {
        **identity,
        "run_id": run_id,
        "resumed_from": str(resume) if resume else None,
        "evidence_dir": str(out),
        "n_gpus": int(env.device.type == "cuda"),
    }
    run.write_json("manifest.json", {**metadata, "status": "running"})
    ledger.start(**metadata)
    status = "failed"
    reason = None

    def wall() -> float:
        return prior_wall + time.perf_counter() - started

    try:
        runner = make_runner(parent_spec, env)
        run.step_getter = lambda: runner.fork_step
        runner.event_sink = run.event
        method = ForkMethod(runner, fork, identity["seed"], snapshots, reference)
        if resume is not None:
            runner.modules = [method]
        load_checkpoint(runner, resume or parent, expected_runspec_digest=parent_spec.digest())
        runner.modules = [method]
        runner.start_fork(
            fork,
            parent_clock["successful_steps"],
            parent_clock["committed_main_tokens"],
            batch_tokens,
        )
        evaluator = evaluator or make_evaluator(parent_spec)

        def reset_peaks() -> None:
            if env.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(env.device)

        def evaluate(step: int, lam: float) -> None:
            timer = Timer(env.device)
            reset_peaks()
            val_a, val_b = evaluator(runner)
            row = {
                "step": step,
                "tokens": step * batch_tokens,
                "lambda": lam,
                "V_A": val_a,
                "V_B": val_b,
                "V_end": 0.2 * val_a + 0.8 * val_b,
                "V_lambda": (1 - lam) * val_a + lam * val_b,
                "times_s": {"eval": timer.lap()},
                "wall_seconds": wall(),
                "peaks": cuda_peaks(env.device),
            }
            log_eval(eval_path, row)
            evals.append(row)

        if start_step == 0:
            evaluate(0, fork.lam(1))
        for t in range(start_step + 1, stop + 1):
            timer = Timer(env.device)
            reset_peaks()
            if audit is not None:
                audit.charge_train()
            result = runner.train_step()
            train_seconds = timer.lap()
            train_peaks = cuda_peaks(env.device)
            if not result.accepted or runner.fork_step != t or result.n_tokens != batch_tokens:
                raise RuntimeError(f"main step {t} rejected or has an unexpected token count")
            if t % fork.eval_every == 0 or t == fork.steps:
                evaluate(t, fork.lam(t))
            row = {
                **method.record,
                "lr": result.lr,
                "loss": result.loss,
                "domain_means": result.domain_mean_nll,
                "main_domain_tokens": result.domain_tokens,
                "grad_norm": result.grad_norm,
                "clip_coefficient": result.clip_coef,
                "wall_seconds": wall(),
                "peaks": train_peaks,
                "times_s": {
                    **method.times,
                    "main": max(0.0, train_seconds - sum(method.times.values())),
                    "eval": evals[-1]["times_s"]["eval"] if evals[-1]["step"] == t else 0.0,
                    "checkpoint": 0.0,
                },
            }
            if reference is not None:
                ctrl_row = reference[t]
                row["reference_overhead_s"] = sum(
                    ctrl_row["times_s"][key] for key in ("h", "ggn", "solve", "displacement")
                )
            if audit is not None:
                row.update(fork_step_state(runner, result))
            if t == stop or t in fork.checkpoint_steps:
                history = [*steps, row]
                timer.reset()
                save_checkpoint(
                    runner,
                    run.checkpoints / f"step-{t:06d}",
                    runspec=parent_spec.to_dict(),
                    runspec_digest=parent_spec.digest(),
                    provenance=provenance,
                    extra={
                        "h06_p1": {
                            **identity,
                            "history": {"steps": history, "evals": evals},
                            "counters": outcome(history, evals, row["wall_seconds"]),
                            "control_cost_digest": (
                                control_cost_digest(reference, t) if reference is not None else None
                            ),
                        }
                    },
                )
                row["times_s"]["checkpoint"] = timer.lap()
                row["wall_seconds"] = wall()
            run.metric(row)
            steps.append(row)
        status = "complete" if stop == fork.steps else "paused"
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        total = outcome(steps, evals, wall())
        active_seconds = time.perf_counter() - started
        result = {**metadata, **total, "status": status, "reason": reason}
        run.write_json("result.json", result)
        run.write_json("manifest.json", {**metadata, "status": status})
        run.close()
        ledger.end(
            run_id,
            **total,
            status={"complete": "finished", "paused": "paused", "failed": "failed"}[status],
            reason=reason,
            active_wall_seconds=active_seconds,
            gpu_seconds=metadata["n_gpus"] * active_seconds,
        )
    return result


def target_metrics(evals: list[dict], target: float) -> tuple[float, float | None]:
    area = 0.0
    reached = None
    for left, right in pairwise(evals):
        dt = right["wall_seconds"] - left["wall_seconds"]
        a, b = left["V_end"] - target, right["V_end"] - target
        if a <= 0 and b <= 0 and reached is None:
            reached = right["wall_seconds"]
        if min(a, b) >= 0:
            area += dt * (a + b) / 2
        elif max(a, b) > 0:
            area += dt * max(a, b) ** 2 / (2 * abs(a - b))
    return area, reached


def summarize(roots: list[Path], target: float) -> dict:
    if not math.isfinite(target):
        raise ValueError("V_target must be finite")
    rows = {}
    paired_digests = set()
    reference_digest = None
    control_digest = None
    for root in roots:
        result = read_json(root / "result.json")
        arm = result["arm"]
        if arm in rows or result["status"] != "complete":
            raise ValueError("summary requires one completed run of each arm")
        steps = indexed_steps(read_jsonl(root / "metrics.jsonl"))
        stream = digest([r["sample_ids_digest"] for r in steps.values()])
        if stream != result["sample_sequence_digest"] or len(steps) != result["steps"]:
            raise ValueError(f"step log and result disagree for {arm}")
        evals = read_jsonl(root / "eval.jsonl")
        spec = ForkSpec(**result["config"])
        paired_digests.add(
            (
                stream,
                result["seed"],
                result["parent_fingerprint"],
                result["platform"],
                result["lock_hash"],
                spec.lr,
                spec.warmup_fraction,
                spec.min_lr_ratio,
                spec.eval_every,
            )
        )
        if arm == "ctrl":
            control_digest = control_cost_digest(steps, spec.steps)
        elif arm == "extra":
            reference_digest = result["control_reference"]["cost_digest"]
        cadence = sorted({0, spec.steps, *range(spec.eval_every, spec.steps, spec.eval_every)})
        if [row["step"] for row in evals] != cadence:
            raise ValueError(f"incomplete or mismatched evaluation cadence for {arm}")
        area, reached = target_metrics(evals, target)
        final = evals[-1]
        rows[arm] = {
            **{k: final[k] for k in ("V_end", "V_A", "V_B")},
            "F_A": final["V_A"] - evals[0]["V_A"],
            "excess_loss_integral": area,
            "time_to_target_s": reached,
            **{
                k: result[k]
                for k in (
                    "control_units",
                    "extra_units",
                    "ctrl_overhead_over_extra",
                    "wall_seconds",
                    "times_s",
                    "peaks",
                )
            },
        }
    if set(rows) != set(ARMS) or len(paired_digests) != 1:
        raise ValueError(
            "expected five paired arms with identical sample streams and base schedules"
        )
    if (
        reference_digest != control_digest
        or rows["extra"]["extra_units"] != rows["ctrl"]["control_units"]
    ):
        raise ValueError("extra was not matched to the selected control run")
    return {
        "V_target": target,
        "sample_sequence_digest": next(iter(paired_digests))[0],
        "arms": {arm: rows[arm] for arm in ARMS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    for name in ("config", "parent", "out"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--stop-at-step", type=int)
    run.add_argument("--resume", type=Path)
    run.add_argument("--match-control", type=Path)
    report = sub.add_parser("summary")
    report.add_argument("runs", type=Path, nargs=len(ARMS))
    report.add_argument("--target", type=float, required=True)
    args = parser.parse_args()
    if args.command == "run":
        result = run_fork(
            ForkSpec.load(args.config),
            args.parent,
            args.out,
            stop=args.stop_at_step,
            resume=args.resume,
            control=args.match_control,
        )
        print(json.dumps(result, indent=2))
    else:
        result = summarize(args.runs, args.target)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
