"""Replay both H06-P1 arms, then measure persistence under a common training mix."""

from __future__ import annotations

import argparse
import math
import signal
import time
from dataclasses import asdict, dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path

import torch

from physopt.experiments.evidence import RunDir, read_jsonl
from physopt.experiments.h06_p1 import (
    R4,
    fork_step_state,
    indexed_steps,
    log_eval,
    make_runner,
    read_json,
)
from physopt.experiments.h06_p1_evidence import verify_data
from physopt.experiments.h06_p1_runner import ForkMethod, ForkRunner, ForkSpec, digest
from physopt.experiments.h06_persistence_score import (
    DOMAINS,
    GUARD,
    DevScorer,
    paired_interval,
    weighted_mean,
)
from physopt.experiments.runspec import RunSpec, load_runspec
from physopt.runtime.checkpoint import (
    collect_provenance,
    file_digest,
    load_checkpoint,
    load_rank_state,
    read_manifest,
    save_checkpoint,
)
from physopt.runtime.dist import DistEnv

ARMS = ("slow", "fast")
LENGTH = 1024
DOMAIN_TOKENS = (8192, 8192)
BATCH_TOKENS = sum(DOMAIN_TOKENS)
TENSORS, ADAM_STATES = 310, 74
RNGS = {"python", "numpy", "torch_cpu", "torch_cuda"}
PAYLOADS = {"dcp/.metadata", "dcp/__0_0.distcp", "rank-0000/state.pt"}
CONFIG_TOL = 1e-12
NLL_TOL = 1e-5

# Arm fingerprints come from T-0085/miyabi-checkpoints.b2 and the T-0053 source logs.
# The reduced smoke reads the earlier T-0053 L4 step-32 checkpoints and step-33/34 logs.
INPUTS = {
    "formal": {
        "slow": {
            "state": "ef161989bd18aff596e1d892007a6f3c",
            "metrics.jsonl": "58e5d488eeb05b67222d52067ab5fcfb",
            "eval.jsonl": "37bc3ccfa6931a2adf87105dd02250d2",
            "events.jsonl": "a343d0a6b0daf3913ccc4bc23cbc270d",
            "manifest.json": "ddbb071b1919dbd08e59525d8ffd0163",
        },
        "fast": {
            "state": "08708a098e2baebb3df942c10543fba4",
            "metrics.jsonl": "5c46df7f416abd812fbfac86f57558a6",
            "eval.jsonl": "c6b57555169f8e0d2bce02d604981202",
            "events.jsonl": "620dde07c9b29448a4e18a56bbf4592d",
            "manifest.json": "0a8f1d78dc242a2082d6305414abf9ca",
        },
    },
    "smoke-l4": {
        "slow": {
            "state": "24087e6a654f4677bfffab4665285009",
            "checkpoint": "bda92198a9dcb6a8245f8c2f2f1e7fbd",
            "metrics.jsonl": "e223b4f3ae8668130c13d7dbd07983cd",
            "events.jsonl": "10a0dfb9c780e1d5643c2619bd3a7624",
            "manifest.json": "689181df670292e81896c3866ab30108",
        },
        "fast": {
            "state": "397f2557b3983cf3ac0208e907e03e1f",
            "checkpoint": "c87128b461b9fe114eb158ac9b77254d",
            "metrics.jsonl": "b7d0d9de2c06c79ea72525c96a6c9f03",
            "events.jsonl": "6f69d15c96929c9c4a2fcb92e7f5fb7a",
            "manifest.json": "7329b8c816002cff2c8c535227aa131a",
        },
    },
}


@dataclass(frozen=True)
class Plan:
    origin: int
    start: int
    replay_end: int
    continuation_scores: tuple[int, ...]
    dev_rows: tuple[int, int]
    train_cap: int
    score_cap: int

    @property
    def stop(self) -> int:
        return self.continuation_scores[-1]

    def validate_budget(self) -> None:
        steps = (self.replay_end, *self.continuation_scores)
        if not self.start < self.replay_end or any(x >= y for x, y in pairwise(steps)):
            raise ValueError("invalid replay or continuation steps")
        if 2 * (self.stop - self.start) * BATCH_TOKENS > self.train_cap:
            raise ValueError("plan exceeds the training token budget")
        if 2 * len(steps) * sum(self.dev_rows) * LENGTH > self.score_cap:
            raise ValueError("plan exceeds the scoring token budget")


PLANS = {
    "formal": Plan(6103, 1344, 1525, (1557, 1781), (980, 978), 14_319_616, 12_029_952),
    "smoke-l4": Plan(100, 32, 33, (34,), (8, 8), 65_536, 98_304),
}


@dataclass
class Usage:
    plan: Plan
    train_tokens: int = 0
    score_tokens: int = 0

    def train(self) -> None:
        if self.train_tokens + BATCH_TOKENS > self.plan.train_cap:
            raise ValueError("training token budget exhausted")
        self.train_tokens += BATCH_TOKENS

    def score(self, tokens: int) -> None:
        if self.score_tokens + tokens > self.plan.score_cap:
            raise ValueError("scoring token budget exhausted")
        self.score_tokens += tokens


@dataclass(frozen=True)
class Donor:
    checkpoint: Path
    manifest: dict
    spec: RunSpec
    fork: ForkSpec
    metrics: dict[int, dict]
    historical_nll: tuple[float, float] | None
    historical_endpoint: dict | None = None


class CommonMix(ForkSpec):
    def lam(self, step: int) -> float:
        return 0.5


def check_clock(clock: dict, cursor: dict, plan: Plan, step: int) -> None:
    update = plan.origin + step
    tokens = update * BATCH_TOKENS
    counters = {
        "successful_steps": update,
        "consumed_tokens": tokens,
        "committed_main_tokens": tokens,
        "param_version": update,
        "rejected_steps": 0,
        "shadow_steps": 0,
        "macro_steps": 0,
    }
    if any(clock[k] != v for k, v in counters.items()):
        raise ValueError(f"step {step}: unexpected global counters {clock}")
    expected = [(i, "train", 0, 8 * update, 8, LENGTH) for i in range(2)]
    fields = ("domain_id", "split", "epoch", "position", "quota", "seq_len")
    if (
        cursor["step"] != update
        or cursor["global_batch"] != 16
        or [tuple(c[k] for k in fields) for c in cursor["components"]] != expected
    ):
        raise ValueError(f"step {step}: unexpected rank cursor {cursor}")


def check_step(row: dict, reference: dict, step: int, weight: float, *, seed: int = 0) -> None:
    expected = {
        "step": step,
        "seed": seed,
        "sample_ids_digest": reference["sample_ids_digest"],
        "main_domain_tokens": list(DOMAIN_TOKENS),
        "probe_tokens": 0,
        "extra_updates": 0,
        "extra_tokens": 0,
        "delta_norm": 0.0,
        "delta_norm_raw": 0.0,
        "refresh": None,
    }
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"step {step}: {key} expected {value}, got {row[key]}")
    for key, value in (("lr", reference["lr"]), ("lambda", weight)):
        if not math.isclose(row[key], value, abs_tol=CONFIG_TOL, rel_tol=0):
            raise ValueError(f"step {step}: {key} expected {value}, got {row[key]}")


def check_checkpoint(manifest: dict, arm: str, plan: Plan, step: int) -> None:
    if manifest["world_size"] != 1 or manifest["extra"]["h06_p1"]["arm"] != arm:
        raise ValueError(f"unexpected checkpoint arm/topology for {arm}")
    if set(manifest["files"]) != PAYLOADS or len(manifest["tensors"]) != TENSORS:
        raise ValueError(f"{arm}: unexpected checkpoint payload or tensor count")
    rank = manifest["rank_state"]["0"]
    if set(rank["rng"]) != RNGS or not all(rank["rng"].values()):
        raise ValueError(f"{arm}: expected all four RNG digests")
    check_clock(manifest["clock"], rank["data_cursor"], plan, step)


def read_donor(source: Path, mode: str, arm: str, *, verify_payload: bool) -> Donor:
    plan = PLANS[mode]
    pins = INPUTS[mode][arm]
    root = source / arm
    checkpoint = root / "checkpoints" / f"step-{plan.start:06d}"
    for name, expected in pins.items():
        if name.endswith((".jsonl", ".json")) and file_digest(root / name) != expected:
            raise ValueError(f"{arm}: historical {name} digest differs")
    if mode == "formal":
        table = Path("research/work/T-0085/miyabi-checkpoints.b2")
        published = {
            path: value for value, path in (line.split() for line in table.read_text().splitlines())
        }
        base = f"T-0053/formal/{arm}/checkpoints/{checkpoint.name}"
        expected_manifest = published[f"{base}/manifest.json"]
    else:
        expected_manifest = pins["checkpoint"]
    if file_digest(checkpoint / "manifest.json") != expected_manifest:
        raise ValueError(f"{arm}: source checkpoint manifest digest differs")
    manifest = read_manifest(checkpoint)
    check_checkpoint(manifest, arm, plan, plan.start)
    if manifest["state_digest"] != pins["state"]:
        raise ValueError(f"{arm}: source state digest differs")
    for name, entry in manifest["files"].items():
        if mode == "formal" and published[f"{base}/{name}"] != entry["blake2b"]:
            raise ValueError(f"{arm}: {name} differs from the published hash table")
        path = checkpoint / name
        if path.stat().st_size != entry["size"] or (
            verify_payload and file_digest(path) != entry["blake2b"]
        ):
            raise ValueError(f"{arm}: invalid checkpoint payload {name}")
    run_meta = read_json(root / "manifest.json")
    saved = manifest["extra"]["h06_p1"]
    for key in ("arm", "seed", "parent_fingerprint", "data_fingerprint", "config", "lock_hash"):
        if saved[key] != run_meta[key]:
            raise ValueError(f"{arm}: {key} differs between the source run and its checkpoint")
    if saved["lock_hash"] != file_digest(Path("uv.lock")):
        raise ValueError(f"{arm}: source lock differs from the current lock")
    spec, fork = RunSpec.from_dict(manifest["runspec"]), ForkSpec(**saved["config"])
    if (
        saved["seed"] != 0
        or spec.experiment.seed != 0
        or fork.arm != arm
        or spec.runtime.device != "cuda"
        or spec.data.sequence_length != LENGTH
        or spec.data.global_batch_sequences != 16
        or spec.runtime.microbatch_size != 8
        or fork.smoke != (mode == "smoke-l4")
        or fork.steps != (96 if fork.smoke else 3051)
        or fork.lr != 0.0006
        or (mode == "formal" and spec.digest() != load_runspec(R4).digest())
    ):
        raise ValueError(f"{arm}: invalid source RunSpec or fork configuration")
    events = read_jsonl(root / "events.jsonl")
    if not any(
        e["event"] == "resume_verification"
        and e["step"] == plan.origin
        and e["mode"] == "resume"
        and e["ok"]
        and e["tensors_checked"] == TENSORS
        and not e["mismatches"]
        for e in events
    ) or not any(
        e["event"] == "checkpoint_save"
        and e["step"] == plan.start
        and e["state_digest"] == pins["state"]
        and e["successful_steps"] == plan.origin + plan.start
        for e in events
    ):
        raise ValueError(f"{arm}: historical restore or checkpoint event missing")
    metrics = indexed_steps(read_jsonl(root / "metrics.jsonl"))
    if (
        digest([metrics[s]["sample_ids_digest"] for s in range(1, plan.start + 1)])
        != (saved["counters"]["sample_sequence_digest"])
    ):
        raise ValueError(f"{arm}: historical sample order differs")
    for step in range(plan.start + 1, plan.stop + 1):
        row = metrics[step]
        check_step(row, row, step, fork.lam(step))
    nll = None
    if mode == "formal":
        (reference,) = [r for r in read_jsonl(root / "eval.jsonl") if r["step"] == plan.replay_end]
        nll = (reference["V_A"], reference["V_B"])
    return Donor(checkpoint, manifest, spec, fork, metrics, nll)


def inputs(source: Path, mode: str, *, verify_payload: bool = False) -> dict[str, Donor]:
    PLANS[mode].validate_budget()
    donors = {arm: read_donor(source, mode, arm, verify_payload=verify_payload) for arm in ARMS}
    slow, fast = [donors[arm].manifest for arm in ARMS]
    if (
        slow["state_digest"] == fast["state_digest"]
        or slow["rank_state"]["0"]["data_cursor"] != fast["rank_state"]["0"]["data_cursor"]
        or slow["rank_state"]["0"]["rng"] != fast["rank_state"]["0"]["rng"]
        or slow["runspec_digest"] != fast["runspec_digest"]
        or slow["extra"]["h06_p1"]["parent_fingerprint"]
        != fast["extra"]["h06_p1"]["parent_fingerprint"]
    ):
        raise ValueError("expected distinct arms descended from the same R4 and training stream")
    problems = verify_data(Path(donors["slow"].spec.data.manifest))
    if problems:
        raise ValueError(f"could not verify v2 train/dev data: {problems}")
    return donors


@torch.no_grad()
def check_adam_state(runner: ForkRunner) -> int:
    state = runner.optimizer.state_dict()["state"]
    if len(state) != ADAM_STATES:
        raise ValueError(f"expected {ADAM_STATES} AdamW states, found {len(state)}")
    finite = {}
    values = [*runner.adapter.params, *(b for _, b in runner.adapter.named_buffers())]
    counters = []
    for slots in state.values():
        if set(slots) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("unexpected AdamW slot layout")
        counters.append(slots["step"])
        values.extend((slots["exp_avg"], slots["exp_avg_sq"]))
    for counter in counters:
        if counter.item() != runner.clock.successful_steps:
            raise ValueError("AdamW counter differs from the global clock")
    for value in values:
        finite.setdefault(value.device, []).append(torch.isfinite(value).all())
    if not all(bool(torch.stack(checks).all()) for checks in finite.values()):
        raise ValueError("nonfinite model or optimizer state")
    return len(state)


def restore(
    donor: Donor,
    checkpoint: Path,
    plan: Plan,
    step: int,
    run: RunDir,
    device: torch.device,
    *,
    common_mix: bool = False,
) -> tuple[ForkRunner, ForkMethod]:
    manifest = read_manifest(checkpoint)
    arm = donor.fork.arm
    check_checkpoint(manifest, arm, plan, step)
    runner = make_runner(donor.spec, DistEnv(device=device))
    run.step_getter = lambda: runner.clock.successful_steps
    runner.event_sink = run.event
    snapshots = run.path / "blocks"
    snapshots.mkdir(exist_ok=True)
    method = ForkMethod(runner, donor.fork, donor.spec.experiment.seed, snapshots)
    runner.modules = [method]
    restored = load_checkpoint(runner, checkpoint, expected_runspec_digest=donor.spec.digest())
    (saved_module,) = load_rank_state(checkpoint, 0)["modules"]
    live_module = method.rank_state_dict()
    if (
        restored["tensors_checked"] != TENSORS
        or set(saved_module) != set(live_module)
        or any(saved_module[k] != live_module[k] for k in ("cache_step", "ema"))
        or not torch.equal(saved_module["generator"], live_module["generator"])
        or method.direction is not None
        or method.cache_step is not None
        or not math.isfinite(method.ema)
    ):
        raise ValueError(f"{arm}: incomplete or invalid H06 module restore")
    count = check_adam_state(runner)
    fork = CommonMix(**asdict(donor.fork)) if common_mix else donor.fork
    saved_schedule = runner.schedule.to_tensors()
    runner.start_fork(fork, plan.origin, plan.origin * BATCH_TOKENS, BATCH_TOKENS)
    if any(
        not torch.equal(value, saved_schedule[k])
        for k, value in runner.schedule.to_tensors().items()
    ):
        raise ValueError(f"{arm}: branch schedule differs from saved state")
    run.event(
        "restore_audit",
        {
            "arm": arm,
            "branch_step": step,
            "path": str(checkpoint),
            "manifest_digest": file_digest(checkpoint / "manifest.json"),
            "state_digest": manifest["state_digest"],
            "adam_states": count,
            "module_rank_fields": sorted(live_module),
            "clock": runner.clock.as_dict(),
            **manifest["rank_state"]["0"],
            **restored,
        },
    )
    return runner, method


def check_pair_step(slow: dict, fast: dict, step: int, *, common_mix: bool = True) -> None:
    fields = ("sample_ids_digest", "main_domain_tokens", "lr", "clock", "cursor", "rng")
    if common_mix:
        fields += ("lambda",)
    for key in fields:
        if slow[key] != fast[key]:
            raise ValueError(f"step {step}: paired state differs in {key}")


def check_history_step(row: dict, original: dict, step: int, *, replay: bool) -> None:
    fields = ("sample_ids", "accepted", "clock", "cursor", "rng")
    if replay:
        fields += ("ema", "delta_lambda")
    for key in fields:
        if row[key] != original[key]:
            raise ValueError(f"step {step}: original trajectory differs in {key}")


def check_replay_endpoint(
    saved: dict, original: dict, checkpoint: Path, original_checkpoint: Path
) -> None:
    for key in ("state_digest", "clock", "schedule", "data_fingerprint", "runspec_digest"):
        if saved[key] != original[key]:
            raise ValueError(f"replay endpoint differs from the original in {key}")
    private = []
    for manifest, path in ((saved, checkpoint), (original, original_checkpoint)):
        rank_path = path / "rank-0000" / "state.pt"
        if file_digest(rank_path) != manifest["rank_state"]["0"]["state_blake2b"]:
            raise ValueError("replay or original rank-private payload digest differs")
        (module,) = load_rank_state(path, 0)["modules"]
        private.append(module)
    saved_module, original_module = private
    a, b = (m["rank_state"]["0"] for m in (saved, original))
    if (
        (a["rng"], a["data_cursor"]) != (b["rng"], b["data_cursor"])
        or saved_module["cache_step"] != original_module["cache_step"]
        or saved_module["ema"] != original_module["ema"]
        or not torch.equal(saved_module["generator"], original_module["generator"])
    ):
        raise ValueError("replay endpoint rank-private state differs from the original")


def run_stage(
    donor: Donor,
    plan: Plan,
    out: Path,
    device: torch.device,
    usage: Usage,
    scorer: DevScorer,
    provenance: dict,
    *,
    replay: bool,
    peer: dict | None = None,
) -> dict:
    arm = donor.fork.arm
    start, stop = (plan.start, plan.replay_end) if replay else (plan.replay_end, plan.stop)
    stage_name = "replay" if replay else "continue"
    arm_dir = out / arm / stage_name
    checkpoint = out / arm / "replay" / "checkpoints" / f"step-{plan.replay_end:06d}"
    if not replay:
        gate = read_json(out / "gate.json")
        if not gate["continuation_allowed"] or gate["accepted_arms"] != list(ARMS):
            raise ValueError("common continuation is gated on both accepted replays")
        if file_digest(checkpoint / "manifest.json") != gate["endpoints"][arm]["manifest_digest"]:
            raise ValueError(f"{arm}: accepted checkpoint changed before continuation")
    run = RunDir(arm_dir, writer=True)
    scores, recorded = {}, {}
    endpoint = None
    try:
        runner, method = restore(
            donor,
            donor.checkpoint if replay else checkpoint,
            plan,
            start,
            run,
            device,
            common_mix=not replay,
        )
        for step in range(start + 1, stop + 1):
            weight = runner.config.domain_loss_weights[1]
            previous = runner.clock.as_dict()
            usage.train()
            result = runner.train_step()
            row = {
                **method.record,
                "step": runner.fork_step,
                "lambda": weight,
                "sample_ids_digest": digest(result.sample_ids),
                "lr": result.lr,
                "main_domain_tokens": list(result.domain_tokens),
                **fork_step_state(runner, result),
                "times_s": result.times,
            }
            run.metric(row)
            if not result.accepted or result.n_tokens != BATCH_TOKENS:
                raise ValueError(f"{arm} step {step} rejected or wrong token count")
            check_step(
                row,
                donor.metrics[step],
                step,
                donor.metrics[step]["lambda"] if replay else 0.5,
                seed=donor.spec.experiment.seed,
            )
            if donor.historical_endpoint is not None:
                check_history_step(row, donor.metrics[step], step, replay=replay)
            check_clock(row["clock"], row["cursor"], plan, step)
            if row["clock"]["cumulative_decay"] != previous["cumulative_decay"] + (
                result.lr * runner.config.weight_decay
            ):
                raise ValueError(f"{arm} step {step}: unexpected cumulative decay")
            if peer is not None:
                check_pair_step(peer[step], row, step)
            recorded[step] = row
            if step in ((stop,) if replay else plan.continuation_scores):
                check_adam_state(runner)
                scores[step] = scorer(runner, arm, step, usage.score)
                run.event(
                    "score_audit",
                    {"arm": arm, "branch_step": step, "q08": weighted_mean(scores[step])},
                )
        if replay:
            expected = donor.historical_nll
            if expected is not None:
                observed = [scores[stop][d]["mean_nll"] for d in DOMAINS]
                delta = [a - b for a, b in zip(observed, expected, strict=True)]
                run.event(
                    "historical_nll_audit",
                    {
                        "expected": expected,
                        "observed": observed,
                        "delta": delta,
                        "tolerance": NLL_TOL,
                    },
                )
                if any(abs(x) > NLL_TOL for x in delta):
                    raise ValueError(f"{arm}: historical step {stop} NLL differs: {delta}")
            save_checkpoint(
                runner,
                checkpoint,
                runspec=donor.spec.to_dict(),
                runspec_digest=donor.spec.digest(),
                provenance=provenance,
                extra={
                    "h06_p1": {
                        "arm": arm,
                        "config": asdict(donor.fork),
                        "parent_fingerprint": donor.manifest["extra"]["h06_p1"][
                            "parent_fingerprint"
                        ],
                        "donor_state_digest": donor.manifest["state_digest"],
                    },
                    "h06_persistence": {"origin": plan.origin, "branch_step": stop},
                },
            )
            # Reverify both saved endpoints before opening the continuation gate.
            run.step_getter = lambda: plan.origin + stop
            del runner, method
            runner, method = restore(donor, checkpoint, plan, stop, run, device)
            saved = read_manifest(checkpoint)
            if donor.historical_endpoint is not None:
                check_replay_endpoint(
                    saved,
                    donor.historical_endpoint,
                    checkpoint,
                    donor.checkpoint.with_name(checkpoint.name),
                )
            rank = saved["rank_state"]["0"]
            if (rank["data_cursor"], rank["rng"]) != (
                recorded[stop]["cursor"],
                recorded[stop]["rng"],
            ):
                raise ValueError(f"{arm}: evaluation/checkpoint changed the training input state")
            endpoint = {
                "path": str(checkpoint),
                "manifest_digest": file_digest(checkpoint / "manifest.json"),
                "state_digest": saved["state_digest"],
            }
        return {"steps": recorded, "scores": scores, "endpoint": endpoint}
    finally:
        run.step_getter = lambda: 0
        run.close()


def run_pair(donors: dict[str, Donor], out: Path, plan: Plan, mode: str, stage) -> dict:
    gate = {"accepted_arms": [], "continuation_allowed": False}
    endpoints = {}
    try:
        for arm in ARMS:
            gate["checking_arm"] = arm
            replay = stage(donors[arm], replay=True)
            gate["accepted_arms"].append(arm)
            endpoints[arm] = replay["steps"][plan.replay_end]
            gate.setdefault("endpoints", {})[arm] = replay["endpoint"]
        slow, fast = (endpoints[arm] for arm in ARMS)
        check_pair_step(slow, fast, plan.replay_end, common_mix=False)
        if gate["endpoints"]["slow"]["state_digest"] == gate["endpoints"]["fast"]["state_digest"]:
            raise ValueError("paired replay checkpoints unexpectedly share the same state")
        gate["continuation_allowed"] = True
        gate.pop("checking_arm")
    finally:
        log_eval(out / "gate.json", gate)
    a = stage(donors["slow"], replay=False)
    b = stage(donors["fast"], replay=False, peer=a["steps"])
    scores = {}
    for step in plan.continuation_scores:
        left, right = a["scores"][step], b["scores"][step]
        scores[step - plan.replay_end] = {
            **paired_interval(left, right, bootstrap=step == plan.stop),
            "branch_step": step,
            "q08": {"slow": weighted_mean(left), "fast": weighted_mean(right)},
        }
    primary = scores[plan.stop - plan.replay_end]
    return {
        "scores_by_continuation_step": scores,
        "lower_bound_required": GUARD,
        "quote_rebuilds": mode == "formal" and primary["interval"][0] > GUARD,
        "scope": "fixed-parent v2 development groups" if mode == "formal" else "L4 smoke only",
    }


def launch(source: Path, out: Path, mode: str) -> dict:
    started = time.perf_counter()
    source, out = source.resolve(), out.resolve()
    if out.is_relative_to(source):
        raise ValueError("output must be outside the source run tree")
    out.mkdir(parents=True, exist_ok=False)
    plan = PLANS[mode]
    usage = Usage(plan)
    summary = {"mode": mode, "status": "failed", "source": str(source), "plan": asdict(plan)}
    try:
        donors = inputs(source, mode)
        device = torch.device("cuda:0")
        if torch.cuda.device_count() != 1:
            raise ValueError("expose exactly one CUDA device")
        gpu = torch.cuda.get_device_name(device)
        if (mode == "smoke-l4" and gpu != "NVIDIA L4") or (mode == "formal" and "GH200" not in gpu):
            raise ValueError(f"unexpected GPU for {mode}: {gpu}")
        expected_torch = donors["slow"].manifest["provenance"]["env"]["torch"]["version"]
        if torch.__version__ != expected_torch:
            raise ValueError(f"expected torch {expected_torch}, got {torch.__version__}")
        torch.cuda.set_device(device)
        provenance = collect_provenance()
        summary.update(gpu=gpu, provenance=provenance)
        scorer = DevScorer(donors["slow"].spec, plan.dev_rows, out / "scores.jsonl")
        stage = partial(
            run_stage,
            plan=plan,
            out=out,
            device=device,
            usage=usage,
            scorer=scorer,
            provenance=provenance,
        )
        summary.update(run_pair(donors, out, plan, mode, stage))
        if usage.train_tokens != 2 * (plan.stop - plan.start) * BATCH_TOKENS or (
            usage.score_tokens
            != 2 * (1 + len(plan.continuation_scores)) * sum(plan.dev_rows) * LENGTH
        ):
            raise ValueError("wrong total of training or scoring tokens")
        summary["status"] = "complete"
    except BaseException as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary.update(
            train_tokens=usage.train_tokens,
            score_tokens=usage.score_tokens,
            wall_seconds=time.perf_counter() - started,
        )
        log_eval(out / "result.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=PLANS, required=True)
    parser.add_argument("--source", type=Path, required=True, help="T-0053 formal or smoke_l4 root")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path, help="new output directory")
    destination.add_argument("--preflight", action="store_true", help="verify inputs on CPU")
    args = parser.parse_args()
    if args.preflight:
        donors = inputs(args.source.resolve(), args.mode, verify_payload=True)
        for arm, donor in donors.items():
            print(arm, donor.checkpoint, donor.manifest["state_digest"], donor.historical_nll)
        return

    def terminate(_signum, _frame) -> None:
        raise TimeoutError("wall-time wrapper sent SIGTERM")

    signal.signal(signal.SIGTERM, terminate)
    launch(args.source, args.out, args.mode)


if __name__ == "__main__":
    main()
