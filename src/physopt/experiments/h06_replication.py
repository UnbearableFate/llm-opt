"""D-0094 stage A: an independent R4 parent, original histories, and paired inheritance."""

from __future__ import annotations

import argparse
import json
import math
import signal
import statistics
import time
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import torch

from physopt.data.manifest import fingerprint, load_manifest
from physopt.experiments import assemble, models
from physopt.experiments.driver import SOURCE_FACTORIES, initial_parameter_digest, run_training
from physopt.experiments.evidence import read_jsonl
from physopt.experiments.h06_dev_groups import development_group_counts
from physopt.experiments.h06_p1 import (
    R4,
    ForkAudit,
    indexed_steps,
    make_evaluator,
    read_json,
    run_fork,
)
from physopt.experiments.h06_p1_evidence import arm_spec, load_frozen, verify_data
from physopt.experiments.h06_p1_runner import ForkSchedule, ForkSpec, digest
from physopt.experiments.h06_persistence import (
    ADAM_STATES,
    ARMS,
    BATCH_TOKENS,
    CONFIG_TOL,
    DOMAIN_TOKENS,
    LENGTH,
    NLL_TOL,
    PAYLOADS,
    TENSORS,
    Donor,
    Plan,
    Usage,
    check_checkpoint,
    check_clock,
    check_history_step,
    check_pair_step,
    check_replay_endpoint,
    check_step,
    run_pair,
    run_stage,
)
from physopt.experiments.h06_persistence_score import (
    DOMAINS,
    GUARD,
    DevScorer,
    paired_interval,
    weighted_mean,
)
from physopt.experiments.ledger import RunLedger
from physopt.experiments.runspec import RunSpec, load_runspec
from physopt.runtime.checkpoint import collect_provenance, file_digest, read_manifest
from physopt.runtime.clock import CosineSchedule
from physopt.runtime.dist import DistEnv

PARENTS = {i: (700100 + i, 710100 + i) for i in range(1, 6)}
ROOT = Path("research/work/h06-replication")
FROZEN = Path("research/work/T-0052/frozen.json")
N_FIRST_BATCHES = 3


@dataclass(frozen=True)
class StageA:
    replay: Plan
    branch_steps: int
    eval_every: int
    total_tokens_cap: int

    @property
    def original_scores(self) -> tuple[int, ...]:
        return tuple(range(0, self.replay.stop + 1, self.eval_every))

    @property
    def train_tokens(self) -> int:
        p = self.replay
        return (p.origin + 2 * p.stop + 2 * (p.stop - p.start)) * BATCH_TOKENS

    @property
    def score_tokens(self) -> int:
        p = self.replay
        return (
            2
            * (len(self.original_scores) + 1 + len(p.continuation_scores))
            * sum(p.dev_rows)
            * LENGTH
        )

    def validate(self) -> None:
        p = self.replay
        p.validate_budget()
        if (
            not N_FIRST_BATCHES <= p.origin
            or not 0 < p.start < p.replay_end <= p.stop <= self.branch_steps
        ):
            raise ValueError("invalid prefix or branch clocks")
        if p.replay_end not in self.original_scores:
            raise ValueError("the original must score the replay endpoint")
        if self.train_tokens != p.train_cap or self.score_tokens != p.score_cap:
            raise ValueError("stage A training/scoring budget omits work or exceeds its envelope")
        if self.train_tokens + self.score_tokens > self.total_tokens_cap:
            raise ValueError("stage A combined token budget exceeded")


PLANS = {
    "formal": StageA(
        Plan(6103, 1344, 1525, (1557, 1781), (980, 978), 172_670_976, 36_089_856),
        3051,
        305,
        208_760_832,
    ),
    "smoke-l4": StageA(
        Plan(4, 5, 6, (7, 10), (8, 8), 557_056, 294_912),
        16,
        2,
        2_000_000,
    ),
}


def specs(parent: int, mode: str) -> tuple[RunSpec, dict[str, ForkSpec]]:
    init_seed, data_seed = PARENTS[parent]
    r4 = load_runspec(R4)
    r4 = replace(
        r4, experiment=replace(r4.experiment, seed=init_seed), data=replace(r4.data, seed=data_seed)
    )
    plan = PLANS[mode]
    frozen = load_frozen(FROZEN)
    forks = {
        arm: replace(
            arm_spec(arm, frozen),
            steps=plan.branch_steps,
            eval_every=plan.eval_every,
            checkpoint_steps=[plan.replay.start, plan.replay.replay_end],
            smoke=mode == "smoke-l4",
        )
        for arm in ARMS
    }
    return r4, forks


def train_source(spec: RunSpec):
    return SOURCE_FACTORIES[spec.data.kind](spec, models.model_info(spec.model.name).vocab)


def known_answer(parent: int) -> dict:
    spec, _ = specs(parent, "formal")
    model = assemble.build_adapter(spec, seed=spec.experiment.seed, device="cpu")
    source = train_source(spec)
    return {
        "parent": parent,
        "init_seed": spec.experiment.seed,
        "data_seed": spec.data_seed,
        "initial_parameter_digest": initial_parameter_digest(model),
        "first_batches": [source.next_global_batch() for _ in range(N_FIRST_BATCHES)],
        "source_digest": source.fingerprint(),
        "r4_digest": spec.digest(),
        "v2_digest": fingerprint(load_manifest(spec.data.manifest)),
    }


def verify_known_answer(observed: dict, expected: dict, *, run_arch: str) -> None:
    if run_arch not in ("x86_64", "aarch64"):
        raise ValueError(f"unexpected prefix initialization architecture: {run_arch}")
    fields = expected.keys()
    # Use the architecture of the run even when its archive is audited on another host.
    if run_arch == "aarch64":
        fields = fields - {"initial_parameter_digest"}
    for key in fields:
        if observed[key] != expected[key]:
            raise ValueError(f"parent {observed['parent']}: known answer differs in {key}")


def write_json(path: Path, value: dict | list) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def checkpoint_at(root: Path, step: int) -> Path:
    return root / "checkpoints" / f"step-{step:06d}"


def manifest_entry(path: Path, *, payloads: bool) -> dict:
    manifest = read_manifest(path)
    if (
        manifest["world_size"] != 1
        or len(manifest["tensors"]) != TENSORS
        or set(manifest["files"]) != PAYLOADS
        or manifest["rank_state"]["0"]["state_blake2b"]
        != manifest["files"]["rank-0000/state.pt"]["blake2b"]
    ):
        raise ValueError(f"{path}: incomplete single-rank checkpoint")
    for name, expected in manifest["files"].items():
        file = path / name
        if file.stat().st_size != expected["size"] or (
            payloads and file_digest(file) != expected["blake2b"]
        ):
            raise ValueError(f"{path}: invalid checkpoint payload {name}")
    return manifest


def require_event(events: list[dict], kind: str, **expected) -> None:
    matched = [
        row
        for row in events
        if row["event"] == kind and all(row.get(key) == value for key, value in expected.items())
    ]
    if len(matched) != 1:
        raise ValueError(f"expected one {kind} event for {expected}")


def check_save(events: list[dict], path: Path, manifest: dict, step: int) -> None:
    require_event(
        events,
        "checkpoint_save",
        path=str(path),
        step=step,
        successful_steps=manifest["clock"]["successful_steps"],
        state_digest=manifest["state_digest"],
    )


def check_resume(events: list[dict], path: Path, step: int) -> None:
    require_event(
        events,
        "resume_verification",
        path=str(path),
        step=step,
        mode="resume",
        ok=True,
        tensors_checked=TENSORS,
        mismatches=[],
    )


def meta_files(plan: StageA) -> list[Path]:
    p = plan.replay
    return [
        Path("inputs.json"),
        *(
            Path("prefix") / n
            for n in ("manifest.json", "metrics.jsonl", "events.jsonl", "cost.json")
        ),
        checkpoint_at(Path("prefix"), p.origin) / "manifest.json",
        *(
            Path("original") / arm / n
            for arm in ARMS
            for n in ("manifest.json", "result.json", "metrics.jsonl", "events.jsonl", "eval.jsonl")
        ),
        *(
            checkpoint_at(Path("original") / arm, step) / "manifest.json"
            for arm in ARMS
            for step in (p.start, p.replay_end, p.stop)
        ),
    ]


def sealed_files(root: Path, paths: list[Path]) -> dict:
    return {p.as_posix(): file_digest(root / p) for p in paths}


def check_decay(row: dict, previous: dict, rate: float, spec: RunSpec) -> None:
    if (
        row["clock"]["cumulative_decay"]
        != previous["cumulative_decay"] + rate * spec.optimizer.weight_decay
    ):
        raise ValueError(f"step {row['step']}: cumulative weight decay differs")


def read_original(root: Path, parent: int, mode: str, *, payloads: bool) -> dict[str, Donor]:
    plan = PLANS[mode]
    p = plan.replay
    inputs = read_json(root / "inputs.json")
    spec, forks = specs(parent, mode)
    known = inputs["known_answer"]
    if (
        inputs["parent"] != parent
        or inputs["mode"] != mode
        or RunSpec.from_dict(inputs["r4"]).digest() != spec.digest()
        or inputs["forks"] != {arm: asdict(fork) for arm, fork in forks.items()}
        or inputs["lock_hash"] != file_digest(Path("uv.lock"))
    ):
        raise ValueError("wrong parent, mode, lock, or configuration")
    run_arch = inputs["provenance"]["env"]["cpu"]["arch"]
    verify_known_answer(
        known, read_json(ROOT / "known_answers.json")[parent - 1], run_arch=run_arch
    )
    recorded_root = Path(inputs["root"])
    prefix = root / "prefix"
    path = checkpoint_at(prefix, p.origin)
    recorded_parent = checkpoint_at(recorded_root / "prefix", p.origin)
    pm = manifest_entry(path, payloads=payloads)
    prefix_meta = read_json(prefix / "manifest.json")
    source = train_source(spec)
    if (
        pm["runspec_digest"] != spec.digest()
        or pm["provenance"]["code"] != inputs["code"]
        or pm["provenance"]["env"]["cpu"]["arch"] != run_arch
        or pm["data_fingerprint"] != source.fingerprint()
        or pm["data_fingerprint"] != known["source_digest"]
        or prefix_meta["initial_parameter_digest"] != known["initial_parameter_digest"]
        or prefix_meta["spec_digest"] != spec.digest()
        or prefix_meta["resumed_from"] is not None
        or prefix_meta["exit_reason"]
        != ("steps_reached" if mode == "formal" else "stop_after_steps")
        or prefix_meta["final_clock"] != pm["clock"]
        or pm["extra"]["run_id"] != prefix_meta["run_id"]
    ):
        raise ValueError("R4 checkpoint disagrees with the recorded parent")
    check_clock(pm["clock"], pm["rank_state"]["0"]["data_cursor"], p, 0)
    check_save(read_jsonl(prefix / "events.jsonl"), recorded_parent, pm, p.origin)
    prefix_rows = indexed_steps(read_jsonl(prefix / "metrics.jsonl"))
    cost = read_json(prefix / "cost.json")
    if (
        len(prefix_rows) != p.origin
        or prefix_rows[p.origin]["clock"] != pm["clock"]
        or cost["work"]["forward_tokens_rank"] != p.origin * BATCH_TOKENS
        or cost["tokens"] != pm["clock"]
    ):
        raise ValueError("R4 prefix has missing steps or unaccounted tokens")
    prefix_lr = CosineSchedule(
        spec.optimizer.lr,
        spec.target_main_tokens,
        spec.optimizer.warmup_fraction,
        spec.optimizer.min_lr_ratio,
    )
    previous = {"cumulative_decay": 0.0}
    for step, row in prefix_rows.items():
        rate = prefix_lr.lr((step - 1) * BATCH_TOKENS)
        if (
            row["accepted"] is not True
            or row["n_tokens"] != BATCH_TOKENS
            or row["domain_tokens"] != list(DOMAIN_TOKENS)
            or row["sample_ids"] != source.global_batch_at(step - 1)
            or not math.isclose(row["lr"], rate, abs_tol=CONFIG_TOL, rel_tol=0)
        ):
            raise ValueError(f"R4 step {step}: unexpected original input")
        check_decay(row, previous, row["lr"], spec)
        previous = row["clock"]

    parent_hash = file_digest(path / "manifest.json")
    donors = {}
    for arm, fork in forks.items():
        run = root / "original" / arm
        recorded_run = recorded_root / "original" / arm
        meta = read_json(run / "manifest.json")
        result = read_json(run / "result.json")
        identity = {
            "arm": arm,
            "seed": spec.experiment.seed,
            "parent": str(recorded_parent),
            "parent_fingerprint": parent_hash,
            "config": asdict(fork),
            "config_digest": digest(asdict(fork)),
            "data_fingerprint": pm["data_fingerprint"],
            "lock_hash": inputs["lock_hash"],
            **inputs["code"],
        }
        if any(meta[k] != v or result[k] != v for k, v in identity.items()) or (
            meta["status"] != "paused"
            or result["status"] != "paused"
            or meta["run_id"] != result["run_id"]
            or meta["resumed_from"] is not None
            or meta["evidence_dir"] != str(recorded_run)
        ):
            raise ValueError(f"{arm}: wrong original parent, arm identity, or provenance")
        rows = indexed_steps(read_jsonl(run / "metrics.jsonl"))
        if len(rows) != p.stop or result["committed_main_tokens"] != p.stop * BATCH_TOKENS:
            raise ValueError(f"{arm}: incomplete original steps")
        original_order = [row["sample_ids_digest"] for row in rows.values()]
        if result["sample_sequence_digest"] != digest(original_order):
            raise ValueError(f"{arm}: original sample sequence digest differs")
        schedule = ForkSchedule(
            fork.lr,
            fork.steps * BATCH_TOKENS,
            fork.warmup_fraction,
            fork.min_lr_ratio,
            p.origin * BATCH_TOKENS,
        )
        previous = pm["clock"]
        for step, row in rows.items():
            rate = schedule.lr((p.origin + step - 1) * BATCH_TOKENS)
            ids = source.global_batch_at(p.origin + step - 1)
            check_step(
                row,
                {"sample_ids_digest": digest(ids), "lr": rate},
                step,
                fork.lam(step),
                seed=spec.experiment.seed,
            )
            if (
                row["sample_ids"] != ids
                or row["accepted"] is not True
                or row["cursor"]["seed"] != spec.data_seed
                or row["delta_lambda"] != fork.delta(step)
            ):
                raise ValueError(f"{arm} step {step}: wrong input, seed, or schedule")
            check_clock(row["clock"], row["cursor"], p, step)
            check_decay(row, previous, row["lr"], spec)
            if arm != ARMS[0]:
                peer = donors[ARMS[0]].metrics[step]
                check_pair_step(peer, row, step, common_mix=False)
            previous = row["clock"]

        scores = read_jsonl(run / "eval.jsonl")
        if [r["step"] for r in scores] != list(plan.original_scores):
            raise ValueError(f"{arm}: wrong original evaluation sequence")
        for row in scores:
            nll = (row["V_A"], row["V_B"])
            if (
                not all(math.isfinite(x) and x >= 0 for x in nll)
                or row["tokens"] != row["step"] * BATCH_TOKENS
                or row["lambda"] != fork.lam(max(1, row["step"]))
                or row["V_end"] != 0.2 * nll[0] + 0.8 * nll[1]
            ):
                raise ValueError(f"{arm}: invalid original score")
        events = read_jsonl(run / "events.jsonl")
        check_resume(events, recorded_parent, p.origin)
        saved = {}
        for step in (p.start, p.replay_end, p.stop):
            checkpoint = checkpoint_at(run, step)
            manifest = manifest_entry(checkpoint, payloads=payloads)
            check_checkpoint(manifest, arm, p, step)
            check_save(events, checkpoint_at(recorded_run, step), manifest, step)
            extra = manifest["extra"]["h06_p1"]
            rank = manifest["rank_state"]["0"]
            if (
                any(extra[k] != v for k, v in identity.items())
                or manifest["runspec_digest"] != spec.digest()
                or manifest["data_fingerprint"] != pm["data_fingerprint"]
                or manifest["provenance"]["code"] != inputs["code"]
                or manifest["provenance"]["env"]["cpu"]["arch"] != run_arch
                or manifest["clock"] != rows[step]["clock"]
                or (rank["data_cursor"], rank["rng"]) != (rows[step]["cursor"], rows[step]["rng"])
                or extra["counters"]["sample_sequence_digest"] != digest(original_order[:step])
                or extra["history"]["evals"] != [r for r in scores if r["step"] <= step]
            ):
                raise ValueError(f"{arm}: checkpoint not bound to original step {step}")
            saved[step] = manifest
        at_replay = next(r for r in scores if r["step"] == p.replay_end)
        donors[arm] = Donor(
            checkpoint_at(run, p.start),
            saved[p.start],
            spec,
            fork,
            rows,
            (at_replay["V_A"], at_replay["V_B"]),
            saved[p.replay_end],
        )
    if donors["slow"].manifest["state_digest"] == donors["fast"].manifest["state_digest"]:
        raise ValueError("original arms share the same checkpoint state")
    return donors


def inheritance(scores: dict[tuple[str, int], dict], plan: Plan) -> dict:
    contrasts = {}
    for step in plan.continuation_scores:
        a, b = (scores[arm, step] for arm in ARMS)
        contrasts[str(step - plan.replay_end)] = {
            **paired_interval(a, b, bootstrap=step == plan.stop),
            "branch_step": step,
            "q08": {"slow": weighted_mean(a), "fast": weighted_mean(b)},
        }
    return contrasts


def read_scores(path: Path, plan: Plan) -> dict:
    records = read_jsonl(path)
    expected = [
        (arm, step, domain)
        for steps in ((plan.replay_end,), plan.continuation_scores)
        for arm in ARMS
        for step in steps
        for domain in DOMAINS
    ]
    if [(r["arm"], r["step"], r["domain"]) for r in records] != expected:
        raise ValueError("missing, duplicate or out-of-order replay/continuation scores")
    expected_groups = development_group_counts(dict(zip(DOMAINS, plan.dev_rows, strict=True)))
    scores = {}
    for row in records:
        tokens = plan.dev_rows[DOMAINS.index(row["domain"])] * LENGTH
        groups = row["groups"].values()
        if (
            row["tokens"] != tokens
            or row["rows"] * LENGTH != tokens
            or any(
                not math.isfinite(loss) or loss < 0 or type(n) is not int or n <= 0
                for loss, n in groups
            )
            or {name: n for name, (_, n) in row["groups"].items()} != expected_groups[row["domain"]]
            or not math.isclose(
                sum(loss for loss, _ in groups), row["nll_sum"], abs_tol=1e-6 * tokens, rel_tol=0
            )
            or row["mean_nll"] != row["nll_sum"] / tokens
        ):
            raise ValueError("invalid grouped score or scoring token count")
        scores.setdefault((row["arm"], row["step"]), {})[row["domain"]] = row
    for domain in DOMAINS:
        if len({score[domain]["input_digest"] for score in scores.values()}) != 1:
            raise ValueError("development scoring inputs differ across stages")
    return scores


def gate_passes(interval: list[float]) -> bool:
    low, high = interval
    if not (math.isfinite(low) and math.isfinite(high) and low <= high):
        raise ValueError("invalid inheritance interval")
    return low > GUARD


def check_contrasts(computed: dict, recorded: dict) -> None:
    if computed.keys() != recorded.keys():
        raise ValueError("reported progression differs from the raw scores")
    for step, value in computed.items():
        saved = recorded[step]
        for key in ("branch_step", "domains", "draws", "pcg64_seed"):
            if value.get(key) != saved.get(key):
                raise ValueError(f"continuation +{step}: reported {key} differs")
        actual = [
            value["fast_minus_slow"],
            *(value["q08"][arm] for arm in ARMS),
            *value.get("interval", ()),
        ]
        expected = [
            saved["fast_minus_slow"],
            *(saved["q08"][arm] for arm in ARMS),
            *saved.get("interval", ()),
        ]
        if not all(
            math.isclose(a, b, abs_tol=1e-12, rel_tol=0)
            for a, b in zip(actual, expected, strict=True)
        ):
            raise ValueError(f"continuation +{step}: reported contrast differs from the raw scores")


def audit_run(root: Path, parent: int, mode: str) -> dict:
    plan = PLANS[mode]
    p = plan.replay
    plan.validate()
    inputs = read_json(root / "inputs.json")
    original = read_json(root / "history.json")
    if original != {
        "parent": parent,
        "mode": mode,
        "files": sealed_files(root, meta_files(plan)),
    }:
        raise ValueError("sealed original history differs")
    donors = read_original(root, parent, mode, payloads=True)
    runner_result = read_json(root / "result.json")
    if (
        runner_result["status"] != "complete"
        or runner_result["parent"] != parent
        or runner_result["mode"] != mode
        or runner_result["history_digest"] != file_digest(root / "history.json")
        or (runner_result["train_tokens"], runner_result["score_tokens"])
        != (plan.train_tokens, plan.score_tokens)
    ):
        raise ValueError(
            "stage A result is incomplete or disagrees with the sealed history or budget"
        )

    replay_root = root / "inheritance"
    recorded_root = Path(inputs["root"])
    gate = read_json(replay_root / "gate.json")
    if (
        not gate["continuation_allowed"]
        or gate["accepted_arms"] != list(ARMS)
        or set(gate["endpoints"]) != set(ARMS)
    ):
        raise ValueError("both independent replays must pass before continuation")
    scores = read_scores(replay_root / "scores.jsonl", p)
    audited_paths = [
        Path(n)
        for n in (
            "history.json",
            "result.json",
            "inheritance/gate.json",
            "inheritance/scores.jsonl",
        )
    ]
    primary_traces = {}
    nll_audit = {}
    for arm, donor in donors.items():
        donor_path = checkpoint_at(recorded_root / "original" / arm, p.start)
        endpoint = checkpoint_at(replay_root / arm / "replay", p.replay_end)
        recorded_endpoint = checkpoint_at(
            recorded_root / "inheritance" / arm / "replay", p.replay_end
        )
        manifest = manifest_entry(endpoint, payloads=True)
        manifest_hash = file_digest(endpoint / "manifest.json")
        check_checkpoint(manifest, arm, p, p.replay_end)
        check_replay_endpoint(
            manifest, donor.historical_endpoint, endpoint, donor.checkpoint.with_name(endpoint.name)
        )
        if gate["endpoints"][arm] != {
            "path": str(recorded_endpoint),
            "manifest_digest": manifest_hash,
            "state_digest": manifest["state_digest"],
        } or manifest["extra"]["h06_p1"] != {
            "arm": arm,
            "config": asdict(donor.fork),
            "parent_fingerprint": donor.manifest["extra"]["h06_p1"]["parent_fingerprint"],
            "donor_state_digest": donor.manifest["state_digest"],
        }:
            raise ValueError(f"{arm}: replay endpoint not bound to its original")
        audited_paths.append(endpoint.relative_to(root) / "manifest.json")
        observed = [scores[arm, p.replay_end][domain]["mean_nll"] for domain in DOMAINS]
        delta = [a - b for a, b in zip(observed, donor.historical_nll, strict=True)]
        if any(abs(x) > NLL_TOL for x in delta):
            raise ValueError(f"{arm}: original/replay development NLL mismatch")
        nll_audit[arm] = {"original": donor.historical_nll, "replay": observed, "delta": delta}
        for stage, start, stop, restored in (
            ("replay", p.start, p.replay_end, donor_path),
            ("continue", p.replay_end, p.stop, recorded_endpoint),
        ):
            directory = replay_root / arm / stage
            events = read_jsonl(directory / "events.jsonl")
            check_resume(events, restored, p.origin + start)
            require_event(
                events,
                "restore_audit",
                arm=arm,
                branch_step=start,
                path=str(restored),
                ok=True,
                adam_states=ADAM_STATES,
                state_digest=(donor.manifest if stage == "replay" else manifest)["state_digest"],
                manifest_digest=file_digest(donor.checkpoint / "manifest.json")
                if stage == "replay"
                else manifest_hash,
            )
            if stage == "replay":
                check_save(events, recorded_endpoint, manifest, p.origin + stop)
                check_resume(events, recorded_endpoint, p.origin + stop)
                require_event(
                    events,
                    "historical_nll_audit",
                    step=p.origin + stop,
                    expected=list(donor.historical_nll),
                    observed=observed,
                    delta=delta,
                    tolerance=NLL_TOL,
                )
            rows = read_jsonl(directory / "metrics.jsonl")
            if [row["step"] for row in rows] != list(range(start + 1, stop + 1)):
                raise ValueError(f"{arm} {stage}: missing, duplicate or out-of-order steps")
            for row in rows:
                step = row["step"]
                reference = donor.metrics[step]
                check_step(
                    row,
                    reference,
                    step,
                    reference["lambda"] if stage == "replay" else 0.5,
                    seed=donor.spec.experiment.seed,
                )
                check_history_step(row, reference, step, replay=stage == "replay")
            if stage == "continue":
                primary_traces[arm] = rows
            audited_paths.extend(
                directory.relative_to(root) / name for name in ("events.jsonl", "metrics.jsonl")
            )
    for slow, fast in zip(*(primary_traces[arm] for arm in ARMS), strict=True):
        check_pair_step(slow, fast, slow["step"])

    contrasts = inheritance(scores, p)
    check_contrasts(contrasts, runner_result["scores_by_continuation_step"])
    primary = contrasts[str(p.stop - p.replay_end)]
    if runner_result["parent_passes"] != (mode == "formal" and gate_passes(primary["interval"])):
        raise ValueError("reported inheritance disagrees with the raw scores")
    return {
        "status": "complete",
        "mode": mode,
        "parent": parent,
        "code": inputs["code"],
        "init_digest": inputs["known_answer"]["initial_parameter_digest"],
        "prefix_state_digest": read_manifest(checkpoint_at(root / "prefix", p.origin))[
            "state_digest"
        ],
        "source_digest": inputs["known_answer"]["source_digest"],
        "first_batches": inputs["known_answer"]["first_batches"],
        "first_audit_digest": inputs["first_audit_digest"],
        "lock_hash": inputs["lock_hash"],
        "history_digest": file_digest(root / "history.json"),
        "train_tokens": plan.train_tokens,
        "score_tokens": plan.score_tokens,
        "nll_audit": nll_audit,
        "contrasts": contrasts,
        "parent_passes": mode == "formal" and gate_passes(primary["interval"]),
        "files": sealed_files(root, audited_paths),
    }


def first_receipt(path: Path, checksum: str, code: dict) -> str:
    if file_digest(path) != checksum:
        raise ValueError("reviewed first-parent audit digest differs")
    data = read_json(path)
    if (
        (data["parent"], data["mode"], data["status"]) != (1, "formal", "complete")
        or data["code"] != code
        or data["lock_hash"] != file_digest(Path("uv.lock"))
        or (data["train_tokens"], data["score_tokens"])
        != (PLANS["formal"].train_tokens, PLANS["formal"].score_tokens)
        or not data["history_digest"]
        or not data["files"]
    ):
        raise ValueError("expected an audited formal first parent at this commit and lock")
    return checksum


def launch(
    root: Path, parent: int, mode: str, *, first_audit: Path | None, first_digest: str | None
) -> None:
    started = time.perf_counter()
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    plan = PLANS[mode]
    p = plan.replay
    plan.validate()
    usage = Usage(p)
    summary = {"status": "failed", "mode": mode, "parent": parent}
    try:
        # Preflight verifies the train and dev bytes against the same v2 data manifest as E-0021.
        spec, forks = specs(parent, mode)
        provenance = collect_provenance()
        code = provenance["code"]
        if mode == "formal" and (not code["commit"] or code["dirty"]):
            raise ValueError("formal stage A requires a clean committed checkout")
        if mode == "formal" and parent != 1:
            if first_audit is None or first_digest is None:
                raise ValueError(
                    "later parents require the reviewed first-parent audit and its digest"
                )
            first_receipt(first_audit, first_digest, code)
        elif first_audit is not None or first_digest is not None:
            raise ValueError("first-parent audit only applies to later formal parents")
        if problems := verify_data(Path(spec.data.manifest)):
            raise ValueError(f"could not verify v2 train/dev data: {problems}")
        known = known_answer(parent)
        verify_known_answer(
            known,
            read_json(ROOT / "known_answers.json")[parent - 1],
            run_arch=provenance["env"]["cpu"]["arch"],
        )
        if torch.cuda.device_count() != 1:
            raise ValueError("expose exactly one CUDA device")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        gpu = torch.cuda.get_device_name(device)
        if not (gpu == "NVIDIA L4" if mode == "smoke-l4" else "GH200" in gpu):
            raise ValueError(f"unexpected GPU for {mode}: {gpu}")
        write_json(
            root / "inputs.json",
            {
                "parent": parent,
                "mode": mode,
                "code": code,
                "root": str(root),
                "gpu": gpu,
                "lock_hash": file_digest(Path("uv.lock")),
                "first_audit_digest": first_digest,
                "known_answer": known,
                "r4": spec.to_dict(),
                "forks": {name: asdict(fork) for name, fork in forks.items()},
                "plan": asdict(plan),
                "provenance": provenance,
            },
        )
        ledger = RunLedger(root / "ledger.jsonl")
        # Reserve the prefix allowance before letting the original R4 loop run. Its actual work
        # and terminal state are independently verified against cost.json and the raw metrics.
        for _ in range(p.origin):
            usage.train()
        trained = run_training(
            spec,
            DistEnv(device=device),
            root=root,
            run_id="prefix",
            ledger=ledger,
            stop_after_steps=p.origin,
            record_inputs=True,
        )
        if not trained.ok or trained.checkpoint != checkpoint_at(root / "prefix", p.origin):
            raise ValueError("R4 prefix did not finish at the required checkpoint")
        meta = read_json(trained.run_dir / "manifest.json")
        if meta["initial_parameter_digest"] != known["initial_parameter_digest"]:
            raise ValueError("actual initial weights disagree with the preflight model")
        with (trained.run_dir / "metrics.jsonl").open() as handle:
            if [json.loads(next(handle))["sample_ids"] for _ in range(N_FIRST_BATCHES)] != known[
                "first_batches"
            ]:
                raise ValueError("actual first training batches disagree with preflight")

        evaluator = make_evaluator(spec, rows=p.dev_rows, charge=usage.score)
        for arm, fork in forks.items():
            run_fork(
                fork,
                trained.checkpoint,
                root / "original" / arm,
                stop=p.stop,
                evaluator=evaluator,
                ledger=ledger,
                audit=ForkAudit(spec, usage.train),
            )

        # Seal real originals before any replay is started. The audit rechecks this same file list.
        write_json(
            root / "history.json",
            {"parent": parent, "mode": mode, "files": sealed_files(root, meta_files(plan))},
        )
        history_digest = file_digest(root / "history.json")
        donors = read_original(root, parent, mode, payloads=False)
        inherited = root / "inheritance"
        inherited.mkdir()
        scorer = DevScorer(spec, p.dev_rows, inherited / "scores.jsonl")
        stage = partial(
            run_stage,
            plan=p,
            out=inherited,
            device=device,
            usage=usage,
            scorer=scorer,
            provenance=provenance,
        )
        result = run_pair(donors, inherited, p, mode, stage)
        summary.update(
            history_digest=history_digest,
            scores_by_continuation_step=result["scores_by_continuation_step"],
            parent_passes=result["quote_rebuilds"],
        )
        if (usage.train_tokens, usage.score_tokens) != (plan.train_tokens, plan.score_tokens):
            raise ValueError("stage A consumed an unexpected number of tokens")
        summary["status"] = "complete"
    except BaseException as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary.update(
            train_tokens=usage.train_tokens,
            score_tokens=usage.score_tokens,
            driver_seconds=time.perf_counter() - started,
        )
        write_json(root / "result.json", summary)


def summarize(audits: list[dict]) -> dict:
    if [a["parent"] for a in audits] != list(PARENTS):
        raise ValueError("expected all five parents once each in the sealed order")
    first = audits[0]
    if any(
        (a["mode"], a["status"]) != ("formal", "complete")
        or a["code"] != first["code"]
        or a["lock_hash"] != first["lock_hash"]
        for a in audits
    ):
        raise ValueError("expected five completed formal audits at the same commit and lock")
    for key in (
        "init_digest",
        "source_digest",
        "first_batches",
        "prefix_state_digest",
        "history_digest",
    ):
        if len({digest(a[key]) for a in audits}) != len(PARENTS):
            raise ValueError(f"parents are not independent in {key}")
    stats = {}
    for step in ("32", "256"):
        values = [a["contrasts"][step]["fast_minus_slow"] for a in audits]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("nonfinite parent contrast")
        positive = sum(v > 0 for v in values)
        stats[step] = {
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
            "positive": positive,
            "negative": sum(v < 0 for v in values),
            "zero": sum(v == 0 for v in values),
        }
        if step == "256":
            stats[step]["one_sided_sign_p"] = sum(math.comb(5, k) for k in range(positive, 6)) / 32
    intervals = [a["contrasts"]["256"]["interval"] for a in audits]
    passes = [gate_passes(ci) for ci in intervals]
    if passes != [a["parent_passes"] for a in audits]:
        raise ValueError("parent gate reports disagree with their intervals")
    if all(passes):
        decision = "all_parents_pass"
    elif all(ci[1] < -GUARD for ci in intervals):
        decision = "predicted_direction_challenged_attribution_unresolved"
    else:
        decision = "insufficient_attribution_evidence"
    return {"decision": decision, "stage_b_allowed": all(passes), "stats": stats, "parents": audits}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "audit"):
        command = sub.add_parser(name)
        command.add_argument("--mode", choices=PLANS, required=True)
        command.add_argument("--parent", type=int, choices=PARENTS, required=True)
        command.add_argument("--root", type=Path, required=True)
        if name == "run":
            command.add_argument("--first-audit", type=Path)
            command.add_argument("--first-digest")
        else:
            command.add_argument("--out", type=Path, required=True)
    aggregation = sub.add_parser("summarize")
    aggregation.add_argument("--root", type=Path, nargs=5, required=True, metavar="PARENT_DIR")
    aggregation.add_argument("--first-audit", type=Path, required=True)
    aggregation.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":

        def terminate(_signum, _frame) -> None:
            raise TimeoutError("stage A wall-time wrapper sent SIGTERM")

        signal.signal(signal.SIGTERM, terminate)
        launch(
            args.root,
            args.parent,
            args.mode,
            first_audit=args.first_audit,
            first_digest=args.first_digest,
        )
    elif args.command == "audit":
        write_json(args.out, audit_run(args.root.resolve(), args.parent, args.mode))
    else:
        audits = [audit_run(root.resolve(), n, "formal") for n, root in enumerate(args.root, 1)]
        first_hash = file_digest(args.first_audit)
        first_receipt(args.first_audit, first_hash, audits[0]["code"])
        receipt = read_json(args.first_audit)
        check_contrasts(audits[0]["contrasts"], receipt["contrasts"])
        recomputed = json.loads(json.dumps(audits[0]))
        if any(
            receipt[key] != value for key, value in recomputed.items() if key != "contrasts"
        ) or any(a["first_audit_digest"] != first_hash for a in audits[1:]):
            raise ValueError("later parents did not use the reviewed first-parent audit")
        write_json(args.out, summarize(audits))


if __name__ == "__main__":
    main()
