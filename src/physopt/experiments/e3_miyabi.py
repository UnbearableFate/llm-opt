"""Run one E-0014 arm, freeze calibration, or summarize checked evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Mapping
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist

from physopt.experiments import assemble, driver, models
from physopt.experiments.e3_protocol import (
    PROFILES,
    ROOT,
    Plan,
    arms,
    check_data,
    check_topology,
    collect_rank,
    make_plan,
    pbs_hosts,
    require,
    runspec,
    software_key,
)
from physopt.experiments.e3_report import (
    LOAD_ERRORS,
    PAIR_FAMILIES,
    artifact,
    build_calibration,
    check_frozen,
    compatible,
    file_digest,
    load_arm,
    pair_differences,
    publish,
    read_json,
    summarize,
    validate_trace,
)
from physopt.runtime.clock import capture_rng, cuda_peaks, rng_digests
from physopt.runtime.dist import (
    DistEnv,
    apply_determinism,
    decide_on_rank0,
    detect_topology,
    init_dist,
)


class ReverseMicrobatches:
    """Change only the order of intact W1 microbatches, preserving the source and its cursor."""

    def __init__(self, source, microbatch_size: int):
        self.source = source
        self.microbatch_size = microbatch_size

    def __getattr__(self, name):
        return getattr(self.source, name)

    def next_global_batch(self) -> list[int]:
        ids = self.source.next_global_batch()
        size = self.microbatch_size
        starts = range(0, len(ids), size)
        return [sample_id for start in reversed(starts) for sample_id in ids[start : start + size]]


def digest_state(value) -> str:
    """Hash names, dtype, shape and raw tensor bytes, rejecting non-finite state."""
    digest = hashlib.blake2b(digest_size=32)

    def visit(node):
        if isinstance(node, torch.Tensor):
            t = node.detach().to("cpu").contiguous()
            if t.is_floating_point() or t.is_complex():
                require(
                    bool(torch.isfinite(t).all()), "non-finite tensor in model or optimizer state"
                )
            visit([str(t.dtype), list(t.shape), t.numel() * t.element_size()])
            digest.update(t.reshape(-1).view(torch.uint8).numpy())
        elif isinstance(node, Mapping):
            digest.update(b"{")
            for key in sorted(node):
                visit(key)
                visit(node[key])
            digest.update(b"}")
        elif isinstance(node, (tuple, list)):
            digest.update(b"[")
            for item in node:
                visit(item)
            digest.update(b"]")
        else:
            digest.update(json.dumps(node, allow_nan=False).encode() + b"\0")

    visit(value)
    return digest.hexdigest()


def parameters(adapter) -> dict[str, torch.Tensor]:
    return {name: p.detach().to("cpu", copy=True) for name, p in adapter.named_parameters()}


def parameter_difference(reference: dict, current: dict) -> dict:
    require(
        reference.keys() == current.keys() and bool(current), "parameter snapshots differ in layout"
    )
    max_abs = 0.0
    squared_delta, squared_norm = [], []
    for name, value in current.items():
        baseline = reference[name]
        require(
            baseline.shape == value.shape and baseline.dtype == value.dtype,
            f"parameter layout: {name}",
        )
        delta = value.to(torch.float64) - baseline
        max_abs = max(max_abs, float(delta.abs().max()))
        squared_delta.append(float(torch.linalg.vector_norm(delta)) ** 2)
        squared_norm.append(float(torch.linalg.vector_norm(baseline, dtype=torch.float64)) ** 2)
    norm = math.sqrt(math.fsum(squared_norm))
    require(norm > 0 and math.isfinite(norm), "invalid W1 parameter norm")
    return {"max_abs": max_abs, "rel_l2": math.sqrt(math.fsum(squared_delta)) / norm}


class PairObservation:
    def __init__(self, adapter, optimizer):
        self.names = {id(p): name for name, p in adapter.named_parameters()}
        self.optimizer = optimizer
        self.owners = dict(optimizer.owners.table) if optimizer.owners is not None else {}
        self.matrix_state_expected: set[str] = set()
        self.microbatch_ids: list[list[int]] = []

    def after_backward(self, runner, ctx) -> None:
        self.microbatch_ids = [mb.sample_ids for mb in ctx.microbatches]
        self.matrix_state_expected.update(
            name for name in self.owners if runner.adapter.parameter(name).grad is not None
        )

    def optimizer_states(self) -> tuple[dict, dict]:
        private, replicated = {}, {}
        # Read the optimizer's actual entries, including any misplaced matrix entry.
        for part in self.optimizer.parts:
            dest = private if part.kind == "matrix" else replicated
            dest.update({self.names[id(p)]: state for p, state in part.opt.state.items() if state})
        return private, replicated

    def rank_step(self, runner, row: dict, params: dict) -> dict:
        env = runner.env
        private, replicated = self.optimizer_states()
        return {
            "rank": env.rank,
            "microbatch_ids": self.microbatch_ids,
            "clock": row["clock"],
            "loss": row["loss"],
            "lr": row["lr"],
            "parameter_digest": digest_state(params),
            "matrix_state_expected": sorted(self.matrix_state_expected),
            "private_state": {name: digest_state(state) for name, state in private.items()},
            "replicated_optimizer_digest": digest_state(replicated),
            "optimizer_sync_seconds": self.optimizer.last_step["communication"],
            "source_cursor_digest": digest_state(runner.source.state_dict()),
            "rng": rng_digests(capture_rng(env.device)),
        }


def snapshot_difference(path: Path, digest: str, baseline_digest: str, params: dict) -> dict:
    require(file_digest(path) == digest, f"W1 parameter snapshot changed: {path.name}")
    baseline = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    require(
        digest_state(baseline) == baseline_digest,
        f"W1 parameter snapshot differs from trace: {path.name}",
    )
    return parameter_difference(baseline, params)


def device_sync(env: DistEnv) -> None:
    if env.device.type == "cuda":
        torch.cuda.synchronize(env.device)


def doctor_probe(env: DistEnv) -> dict:
    import datasets
    import tokenizers
    import transformers

    from physopt.models.reference_moe import tfg
    from physopt.optim.eo_adapter import eo_class

    vendor = (ROOT / "vendor/muon-moe-routing/code").resolve()
    require(
        Path(tfg().__file__).resolve().is_relative_to(vendor),
        "tfg import did not use the vendor pin",
    )
    require(eo_class("muon_eo_stock").__name__ == "Muon", "EO Muon failed import")
    probe = torch.tensor([[1.0], [2.0]], device=env.device) @ torch.tensor(
        [[2.0]], device=env.device
    )
    return {
        "imports": [pkg.__name__ for pkg in (torch, transformers, tokenizers, datasets)]
        + ["eo.Muon", "tfg"],
        "device_probe": probe.flatten().tolist(),
    }


def train(
    plan: Plan,
    env: DistEnv,
    trace: dict,
    out: Path,
    reference_dir: Path | None,
    frozen: Path | None,
):
    start = time.perf_counter()
    spec = runspec(plan)
    determinism = apply_determinism(spec.runtime.deterministic)
    driver.seed_rank(plan.seed, env.rank)
    info = models.model_info(spec.model.name)
    adapter = assemble.build_adapter(spec, seed=plan.seed, device=env.device)
    source = driver.SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    if plan.config.get("order") == "reverse":
        source = ReverseMicrobatches(source, spec.runtime.microbatch_size)
    optimizer = assemble.build_optimizer_for(spec, adapter, env)
    assembled = assemble.build_runner(
        spec, env, adapter, source, optimizer, driver.runner_config(spec)
    )
    runner = assembled.runner
    observation = PairObservation(adapter, optimizer)
    trace.update(
        runspec=spec.to_dict(),
        determinism=determinism,
        source_fingerprint=source.fingerprint(),
        steps=[],
    )
    reference = None
    if plan.kind == "pair":
        runner.add_post_backward_hook(observation.after_backward)
        initial_digests = env.all_gather_object(digest_state(dict(adapter.named_parameters())))
        require(len(set(initial_digests)) == 1, "ranks did not start from identical parameters")
        trace.update(
            owners=observation.owners,
            initial_parameter_digest=initial_digests[0],
            matrix_precision=next(
                (part.opt.fp32_matmul_prec for part in optimizer.parts if part.kind == "matrix"),
                None,
            ),
        )
        if plan.role == "reference":
            (out / "parameters").mkdir()
            trace["snapshots"] = []
        else:
            require(
                reference_dir is not None, "this arm requires the original W1 reference directory"
            )
            ref_plan = make_plan(f"{plan.pair}_w1", plan.seed, plan.profile)
            reference, ref_digest = decide_on_rank0(lambda: load_arm(reference_dir, ref_plan), env)
            compatible(reference, trace)
            trace["reference_digest"] = ref_digest
            if plan.role == "distributed":
                require(
                    frozen is not None, "W2 requires a frozen W1 calibration before its first step"
                )

                def verify_calibration():
                    certificate = read_json(frozen)
                    require(
                        build_calibration(
                            plan.pair, plan.seed, plan.profile, frozen.parent.joinpath
                        )
                        == certificate,
                        "calibration does not reproduce from independent W1s",
                    )
                    return certificate, file_digest(frozen)

                certificate, digest = decide_on_rank0(verify_calibration, env)
                check_frozen(certificate, plan, reference, ref_digest)
                trace.update(limits=certificate["limits"], calibration_digest=digest)

    wall_limit = spec.resources.max_wall_hours * 3600
    if plan.device == "cuda":
        wall_limit = min(wall_limit, spec.resources.max_gpu_hours * 3600 / plan.world)
    for step in range(1, plan.steps + 1):
        require(
            not env.any_flag(time.perf_counter() - start >= wall_limit),
            "arm wall-time budget exhausted",
        )
        if step == plan.warmup + 1 and plan.kind == "timing":
            device_sync(env)
            torch.cuda.reset_peak_memory_stats(env.device)
            measured_start = time.perf_counter()
        result = runner.train_step()
        require(result.accepted and not result.shadow, f"step {step} rejected: {result.reason}")
        row = {
            "step": step,
            "accepted": result.accepted,
            "n_tokens": result.n_tokens,
            "sample_ids": result.sample_ids,
            "loss": result.loss,
            "grad_norm": result.grad_norm,
            "lr": result.lr,
            "clock": runner.clock.as_dict(),
        }
        if plan.kind == "pair":
            if plan.role == "reverse":
                size = spec.runtime.microbatch_size
                ids = row["sample_ids"]
                row["sample_ids"] = [
                    sample_id
                    for start_id in reversed(range(0, len(ids), size))
                    for sample_id in ids[start_id : start_id + size]
                ]
            params = parameters(adapter)
            row["rank_states"] = env.all_gather_object(observation.rank_step(runner, row, params))
            if plan.role == "reference":
                path = out / "parameters" / f"{step:03d}.pt"
                torch.save(params, path)
                trace["snapshots"].append(file_digest(path))
            else:
                path = reference_dir / "parameters" / f"{step:03d}.pt"
                baseline = reference["steps"][step - 1]["rank_states"][0]["parameter_digest"]
                row["parameter_difference"] = decide_on_rank0(
                    partial(
                        snapshot_difference,
                        path,
                        reference["snapshots"][step - 1],
                        baseline,
                        params,
                    ),
                    env,
                )
        trace["steps"].append(row)

    if plan.kind == "timing":
        device_sync(env)
        trace.update(
            measured_seconds=time.perf_counter() - measured_start, peaks=cuda_peaks(env.device)
        )
        digest_state(dict(adapter.named_parameters()))
        digest_state(observation.optimizer_states())
        trace["state_finite"] = True
    elif plan.role == "distributed":
        trace["observed_differences"] = pair_differences(reference, trace, ref_digest)
    if assembled.routing is not None:
        trace["final_routing_check"] = assembled.routing.pop_attempt_check()


def run_arm(plan: Plan, out: Path, reference: Path | None, frozen: Path | None) -> None:
    require(Path.cwd() == ROOT, "run-arm must start in the worktree root")
    if plan.role in ("repeat", "reverse", "distributed"):
        require(
            reference is not None and reference.is_dir(), "missing original W1 reference directory"
        )
    if plan.role == "distributed":
        require(
            frozen is not None and frozen.is_file(),
            "W2 requires a frozen W1 calibration before launch",
        )
    else:
        require(frozen is None, "only W2 consumes a calibration file")
    launcher, _, world, _ = detect_topology(os.environ)
    require(world == plan.world, f"{plan.arm} needs W={plan.world}, launcher supplied W={world}")
    allocation = pbs_hosts()
    if plan.profile == "miyabi":
        require(
            os.environ.get("PBS_JOBID")
            and len(allocation) == plan.world
            and launcher == ("mpirun" if world == 2 else "single"),
            "wrong PBS allocation or launcher",
        )
    env = init_dist(plan.device, timeout_s=120)
    claimed = False
    try:
        decide_on_rank0(
            lambda: publish(out / "started.json", {"arm": plan.arm, "seed": plan.seed}), env
        )
        claimed = True
        actual_backend = dist.get_backend() if dist.is_initialized() else None
        ranks = env.all_gather_object(collect_rank(env, actual_backend, env.sum_int(env.rank + 1)))
        check_topology(plan, ranks, allocation)
        trace = {
            "schema": 1,
            "arm": plan.arm,
            "seed": plan.seed,
            "profile": plan.profile,
            "commit": ranks[0]["doctor"]["repo"]["commit"],
            "ranks": ranks,
            "allocation": allocation,
            "pbs_job_id": os.environ.get("PBS_JOBID"),
            "data_manifest_fingerprint": check_data(),
        }
        if os.environ.get("SR_COMMIT"):
            require(
                os.environ["SR_COMMIT"] == trace["commit"],
                "actual commit differs from registered commit",
            )
        require(
            all(
                rank["doctor"]["repo"]["commit"] == trace["commit"]
                and software_key(rank) == software_key(ranks[0])
                for rank in ranks
            ),
            "ranks disagree on source or software",
        )
        if plan.kind == "doctor":
            trace.update(doctor_probe(env))
        else:
            train(plan, env, trace, out, reference, frozen)
        metrics = validate_trace(plan, trace)

        def finish():
            trace_path = out / "trace.json"
            publish(trace_path, trace)
            artifacts = [artifact(plan, trace_path)]
            if frozen:
                artifacts.append(artifact(plan, frozen))
            manifest = {
                "status": "complete",
                "commit": trace["commit"],
                "arm": plan.arm,
                "seed": plan.seed,
                "split": plan.split,
                "config": plan.config,
                "metrics": metrics,
                "artifacts": artifacts,
                "environment": {
                    "lock_blob": ranks[0]["lock_blob"],
                    "python_prefix": ranks[0]["python_prefix"],
                    "torch": ranks[0]["doctor"]["torch"]["version"],
                    "cuda": ranks[0]["doctor"]["torch"]["cuda_version"],
                },
            }
            for key in ("attempt_id", "spec_digest"):
                if value := os.environ.get("SR_" + key.upper()):
                    manifest[key] = value
            publish(out / "manifest.json", manifest)

        decide_on_rank0(finish, env)
    except Exception as exc:
        if env.is_main and claimed:
            publish(
                out / "failure.json", {"arm": plan.arm, "reason": f"{type(exc).__name__}: {exc}"}
            )
        raise
    finally:
        env.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run-arm")
    run.add_argument("--arm", choices=arms(), required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--reference", type=Path)
    run.add_argument("--calibration", type=Path)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--pair", choices=PAIR_FAMILIES, required=True)
    freeze.add_argument("--root", type=Path, required=True)
    summary = commands.add_parser("summarize")
    summary.add_argument("--root", type=Path, required=True)
    summary.add_argument("--out", type=Path, required=True)
    for command in (run, freeze, summary):
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--profile", choices=PROFILES, default="miyabi")
    args = parser.parse_args(argv)
    try:
        if args.command == "run-arm":
            plan = make_plan(args.arm, args.seed, args.profile)
            run_arm(plan, args.out, args.reference, args.calibration)
        elif args.command == "freeze":
            certificate = build_calibration(args.pair, args.seed, args.profile, args.root.joinpath)
            publish(args.root / f"{args.pair}-calibration.json", certificate)
        else:
            report = summarize(args.root, args.seed, args.profile)
            publish(args.out, report)
            return 0 if report["pass"] else 1
    except (*LOAD_ERRORS, RuntimeError) as exc:
        print(f"E-3: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
