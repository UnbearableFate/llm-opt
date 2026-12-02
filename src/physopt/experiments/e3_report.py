"""Validate E-0014 traces, freeze W1 calibration and summarize the observed arms."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

from physopt.data.splits import DOMAIN_IDS, decode_sample_id
from physopt.experiments.e3_protocol import (
    DATA_FINGERPRINT,
    InvalidRun,
    Plan,
    arms,
    check_topology,
    make_plan,
    require,
    runspec,
    software_key,
)
from physopt.runtime.clock import CosineSchedule

# Draft rules for the scientist to seal. A noisy W1 calibration fails at the ceiling.
CALIBRATION_RULE = {
    "multiplier": 4,
    "bounds": {
        "loss_abs": [1e-6, 1e-3],
        "parameter_rel_l2": [1e-6, 1e-4],
        "parameter_max_abs": [1e-6, 1e-3],
    },
}
PAIR_FAMILIES = ("adamw", "muon")
CALIBRATION_SUFFIXES = ("w1", "w1_repeat", "w1_reverse")
LOAD_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError)


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return (
            "blake2b:"
            + hashlib.file_digest(stream, lambda: hashlib.blake2b(digest_size=32)).hexdigest()
        )


def number(value, label: str, *, positive: bool = False) -> float:
    require(
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0),
        f"{label} must be {'positive' if positive else 'nonnegative'} and finite",
    )
    return value


def read_json(path: Path) -> dict:
    def invalid(value: str):
        raise InvalidRun(f"{path.name}: non-finite JSON number {value}")

    with path.open() as stream:
        return json.load(stream, parse_constant=invalid)


def publish(path: Path, data: dict) -> None:
    """Publish a complete, immutable-by-contract JSON file, without overwriting a prior run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.close()
            os.link(temporary, path)
        finally:
            temporary.unlink()


def hex_digest(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def validate_trace(plan: Plan, trace: dict) -> dict:
    require(
        trace["schema"] == 1
        and (trace["arm"], trace["seed"], trace["profile"]) == (plan.arm, plan.seed, plan.profile),
        "unexpected trace identity",
    )
    require(trace["data_manifest_fingerprint"] == DATA_FINGERPRINT, "wrong data fingerprint")
    if plan.profile == "miyabi":
        require(bool(trace["pbs_job_id"]), "missing PBS job ID")
    ranks = trace["ranks"]
    check_topology(plan, ranks, trace["allocation"])
    commits = {row["doctor"]["repo"]["commit"] for row in ranks}
    require(commits == {trace["commit"]}, "ranks used different source commits")
    require(
        all(software_key(row) == software_key(ranks[0]) for row in ranks),
        "ranks used different platform environments",
    )
    if plan.kind == "doctor":
        require(
            trace["imports"]
            == ["torch", "transformers", "tokenizers", "datasets", "eo.Muon", "tfg"]
            and trace["device_probe"] == [2.0, 4.0],
            "imports or device computation missing",
        )
        return {"passed": True}

    spec = runspec(plan)
    require(trace["runspec"] == spec.to_dict(), "wrong resolved RunSpec")
    require(
        trace["determinism"]["float32_matmul_precision"] == "highest",
        "Runner FP32 matmul precision differs",
    )
    rows = trace["steps"]
    require(len(rows) == plan.steps and plan.steps > 0, "missing or unexpected steps")
    seq, batch, micro = (
        spec.data.sequence_length,
        spec.data.global_batch_sequences,
        spec.runtime.microbatch_size,
    )
    schedule = CosineSchedule(
        spec.optimizer.lr,
        spec.target_main_tokens,
        spec.optimizer.warmup_fraction,
        spec.optimizer.min_lr_ratio,
    )
    per_step = seq * batch
    cumulative_decay = 0.0
    for step, row in enumerate(rows, start=1):
        lr = schedule.lr((step - 1) * per_step)
        cumulative_decay += lr * spec.optimizer.weight_decay
        clock = {
            "successful_steps": step,
            "consumed_tokens": step * per_step,
            "committed_main_tokens": step * per_step,
            "rejected_steps": 0,
            "shadow_steps": 0,
            "macro_steps": 0,
            "param_version": step,
        }
        observed_clock = row["clock"]
        # Offline rollups may validate aarch64 traces on an x86 libm.
        decay = number(observed_clock["cumulative_decay"], f"step {step} cumulative decay")
        observed_lr = number(row["lr"], f"step {step} LR")
        require(
            row["step"] == step
            and row["accepted"] is True
            and row["n_tokens"] == per_step
            and math.isclose(observed_lr, lr, rel_tol=1e-14)
            and math.isclose(decay, cumulative_decay, rel_tol=1e-14)
            and observed_clock.keys() == clock.keys() | {"cumulative_decay"}
            and all(observed_clock[key] == value for key, value in clock.items()),
            f"step {step}: invalid clock or update",
        )
        number(row["loss"], f"step {step} loss", positive=True)
        number(row["grad_norm"], f"step {step} gradient norm")
        ids = row["sample_ids"]
        require(
            len(ids) == len(set(ids)) == batch
            and all(
                type(i) is int and decode_sample_id(i)[:3] == ("train", DOMAIN_IDS["text"], seq)
                for i in ids
            ),
            f"step {step}: invalid text.train sample IDs",
        )
        if plan.kind == "pair":
            _pair_step(plan, trace, row, ids, micro)

    if plan.kind == "timing":
        peaks = trace["peaks"]
        hbm = ranks[0]["doctor"]["gpu"]["devices"][0]["total_memory_bytes"]
        allocated = number(peaks["max_allocated"], "allocated peak", positive=True)
        reserved = number(peaks["max_reserved"], "reserved peak", positive=True)
        require(allocated <= reserved <= hbm, "invalid CUDA peak ordering")
        elapsed = number(trace["measured_seconds"], "synchronized window", positive=True)
        require(trace["state_finite"] is True, "final model or optimizer state was non-finite")
        return {
            "passed": True,
            "warmup_steps": plan.warmup,
            "measured_steps": plan.config["steps"],
            "measured_tokens": plan.config["steps"] * per_step,
            "measured_seconds": elapsed,
            "tokens_per_second": plan.config["steps"] * per_step / elapsed,
            "peak_allocated_bytes": allocated,
            "peak_reserved_bytes": reserved,
            "device_memory_bytes": hbm,
        }

    initial = trace["initial_parameter_digest"]
    require(
        hex_digest(initial) and initial != rows[-1]["rank_states"][0]["parameter_digest"],
        "model failed to update or initial digest is missing",
    )
    if plan.role == "reference":
        require(
            len(trace["snapshots"]) == plan.steps
            and all(d.startswith("blake2b:") and hex_digest(d[8:]) for d in trace["snapshots"]),
            "incomplete W1 parameter snapshots",
        )
        return {"passed": True}
    differences = {
        "parameter_rel_l2": max(row["parameter_difference"]["rel_l2"] for row in rows),
        "parameter_max_abs": max(row["parameter_difference"]["max_abs"] for row in rows),
    }
    result = {"max_differences": differences}
    if plan.role == "distributed":
        for metric, value in trace["observed_differences"].items():
            number(value, metric)
        require(
            set(trace["observed_differences"]) == set(CALIBRATION_RULE["bounds"])
            and all(
                trace["observed_differences"][key] == value for key, value in differences.items()
            ),
            "incomplete or inconsistent W2 comparisons",
        )
        limits = trace["limits"]
        require(
            set(limits) == set(CALIBRATION_RULE["bounds"])
            and all(
                low <= number(limits[name], name) <= cap
                for name, (low, cap) in CALIBRATION_RULE["bounds"].items()
            ),
            "invalid calibration limits",
        )
        differences = trace["observed_differences"]
        result = {
            "max_differences": differences,
            "limits": limits,
            "passed": all(value <= limits[key] for key, value in differences.items()),
        }
    return result


def _pair_step(plan: Plan, trace: dict, row: dict, ids: list[int], micro: int) -> None:
    step = row["step"]
    slots = [ids[start : start + micro] for start in range(0, len(ids), micro)]
    if plan.config["order"] == "reverse":
        slots.reverse()
    states = row["rank_states"]
    require(len(states) == plan.world, f"step {step}: missing rank states")
    owners = trace["owners"]
    if plan.pair == "muon":
        require(
            trace["matrix_precision"] == "highest"
            and set(owners.values()) == set(range(plan.world)),
            "wrong Muon precision or missing layer owners",
        )
        for name, owner in owners.items():
            layer = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            require(
                layer is not None and owner == int(layer[1]) % plan.world,
                f"incorrect matrix owner for {name}",
            )
    else:
        require(not owners and trace["matrix_precision"] is None, "unexpected AdamW matrix state")

    active = set(states[0]["matrix_state_expected"])
    require(active <= owners.keys(), f"step {step}: unrecognized matrix")
    for rank, state in enumerate(states):
        require(
            state["rank"] == rank and state["microbatch_ids"] == slots[rank :: plan.world],
            f"step {step}: wrong rank/microbatch sample order",
        )
        require(
            state["clock"] == row["clock"]
            and state["loss"] == row["loss"]
            and state["lr"] == row["lr"],
            f"step {step}: rank clocks, loss or LR disagree",
        )
        require(
            set(state["matrix_state_expected"]) == active
            and set(state["private_state"]) == {name for name in active if owners[name] == rank}
            and all(hex_digest(value) for value in state["private_state"].values()),
            f"step {step}: missing, foreign, or unsynchronized owner state",
        )
        require(
            hex_digest(state["parameter_digest"])
            and state["parameter_digest"] == states[0]["parameter_digest"]
            and hex_digest(state["replicated_optimizer_digest"])
            and state["replicated_optimizer_digest"] == states[0]["replicated_optimizer_digest"],
            f"step {step}: rank replicas disagree",
        )
        if owners:
            require(state["private_state"], f"step {step}: rank {rank} holds no Muon state")
        sync = number(state["optimizer_sync_seconds"], f"step {step} optimizer synchronization")
        require(
            (sync > 0) == bool(owners and plan.world > 1),
            f"step {step}: unexpected owner synchronization",
        )
        cursor = state["source_cursor_digest"]
        require(
            hex_digest(cursor) and cursor == states[0]["source_cursor_digest"],
            f"step {step}: rank data cursors disagree",
        )
        rng = state["rng"]
        require(
            set(rng) == {"python", "numpy", "torch_cpu", "torch_cuda"}
            and all(
                re.fullmatch(r"[0-9a-f]{32}", rng[key]) for key in ("python", "numpy", "torch_cpu")
            )
            and (
                bool(re.fullmatch(r"[0-9a-f]{32}", rng["torch_cuda"]))
                if plan.device == "cuda"
                else rng["torch_cuda"] == ""
            ),
            f"step {step}: missing rank RNG state digest",
        )
    require(
        len({state["rng"]["torch_cpu"] for state in states}) == plan.world,
        f"step {step}: rank RNG states are not private",
    )
    if plan.role != "reference":
        for metric in ("rel_l2", "max_abs"):
            number(row["parameter_difference"][metric], f"step {step} parameter {metric}")


def artifact(plan: Plan, path: Path) -> dict:
    location = (
        {"uri": f"miyabi:{path.resolve()}"}
        if plan.profile == "miyabi"
        else {"path": str(path.resolve())}
    )
    return {**location, "digest": file_digest(path)}


def load_arm(directory: Path, plan: Plan) -> tuple[dict, str]:
    failure = directory / "failure.json"
    if failure.is_file():
        raise InvalidRun(f"{plan.arm}: {read_json(failure)['reason']}")
    manifest, trace_path = read_json(directory / "manifest.json"), directory / "trace.json"
    require(
        manifest["status"] == "complete"
        and manifest["arm"] == plan.arm
        and manifest["seed"] == plan.seed
        and manifest["split"] == plan.split
        and manifest["config"] == plan.config,
        f"{plan.arm}: invalid result identity",
    )
    trace = read_json(trace_path)
    digest = file_digest(trace_path)
    require(
        any(
            entry["digest"] == digest
            and str(entry.get("path", entry.get("uri", ""))).endswith("/trace.json")
            for entry in manifest["artifacts"]
        ),
        f"{plan.arm}: unbound trace",
    )
    require(manifest["commit"] == trace["commit"], f"{plan.arm}: wrong result commit")
    require(manifest["metrics"] == validate_trace(plan, trace), f"{plan.arm}: inconsistent metrics")
    return trace, digest


def compatible(reference: dict, current: dict) -> None:
    require(
        reference["commit"] == current["commit"]
        and reference["profile"] == current["profile"]
        and reference["seed"] == current["seed"]
        and software_key(reference["ranks"][0]) == software_key(current["ranks"][0]),
        "pair uses different commits, seeds or platform environments",
    )
    require(
        reference["source_fingerprint"] == current["source_fingerprint"]
        and reference["initial_parameter_digest"] == current["initial_parameter_digest"],
        "pair uses different data stream or initial parameters",
    )


def pair_differences(reference: dict, current: dict, reference_digest: str) -> dict:
    compatible(reference, current)
    require(
        current["reference_digest"] == reference_digest
        and len(reference["steps"]) == len(current["steps"]),
        "pair used wrong reference trace",
    )
    maxima = dict.fromkeys(CALIBRATION_RULE["bounds"], 0.0)
    for baseline, row in zip(reference["steps"], current["steps"], strict=True):
        require(
            all(row[key] == baseline[key] for key in ("clock", "lr", "n_tokens", "sample_ids")),
            f"step {row['step']}: pair used different samples, clocks or LR",
        )
        observed = {
            "loss_abs": abs(row["loss"] - baseline["loss"]),
            "parameter_rel_l2": row["parameter_difference"]["rel_l2"],
            "parameter_max_abs": row["parameter_difference"]["max_abs"],
        }
        for key, value in observed.items():
            maxima[key] = max(maxima[key], number(value, key))
    return maxima


def calibration_limits(observed: dict) -> dict:
    require(set(observed) == {"repeat", "reverse"}, "requires independent repeat and reverse runs")
    limits = {}
    for metric, (floor, cap) in CALIBRATION_RULE["bounds"].items():
        peak = max(number(values[metric], metric) for values in observed.values())
        limits[metric] = max(floor, CALIBRATION_RULE["multiplier"] * peak)
        require(limits[metric] <= cap, f"W1 calibration exceeds {metric} ceiling: {limits[metric]}")
    return limits


def build_calibration(pair: str, seed: int, profile: str, locate) -> dict:
    names = [f"{pair}_{suffix}" for suffix in CALIBRATION_SUFFIXES]
    runs = [load_arm(locate(name), make_plan(name, seed, profile)) for name in names]
    reference, digest = runs[0]
    processes = {tuple(run["ranks"][0]["process"]) for run, _ in runs}
    require(len(processes) == 3, "calibration W1 launches must be independent processes")
    observed = {
        role: pair_differences(reference, run[0], digest)
        for role, run in zip(("repeat", "reverse"), runs[1:], strict=True)
    }
    return {
        "schema": 1,
        "pair": pair,
        "seed": seed,
        "profile": profile,
        "commit": reference["commit"],
        "sources": {name: run_digest for name, (_, run_digest) in zip(names, runs, strict=True)},
        "rule": CALIBRATION_RULE,
        "observed": observed,
        "limits": calibration_limits(observed),
    }


def check_frozen(calibration: dict, plan: Plan, reference: dict, digest: str) -> None:
    require(
        calibration["schema"] == 1
        and calibration["rule"] == CALIBRATION_RULE
        and (
            calibration["pair"],
            calibration["seed"],
            calibration["profile"],
            calibration["commit"],
        )
        == (plan.pair, plan.seed, plan.profile, reference["commit"]),
        "wrong calibration identity or rule",
    )
    sources = calibration["sources"]
    require(
        set(sources) == {f"{plan.pair}_{suffix}" for suffix in CALIBRATION_SUFFIXES}
        and sources[f"{plan.pair}_w1"] == digest
        and len(set(sources.values())) == 3
        and all(
            value.startswith("blake2b:") and hex_digest(value[8:]) for value in sources.values()
        ),
        "calibration not bound to three W1 traces",
    )
    require(
        calibration["limits"] == calibration_limits(calibration["observed"]),
        "frozen calibration does not follow the predeclared rule",
    )


def summarize(root: Path, seed: int, profile: str) -> dict:
    expected = {
        "miyabi": list(arms()),
        "cpu-contract": [name for name, arm in arms().items() if arm["config"]["kind"] == "pair"],
        "l4-smoke": [name for name in arms() if name.startswith("timing_")],
    }[profile]
    metrics, errors = {}, {}
    identities = []
    for name in expected:
        plan = make_plan(name, seed, profile)
        try:
            trace, _ = load_arm(root / name, plan)
            identities.append((trace["commit"], trace["ranks"][0]["lock_sha256"]))
            if plan.role == "distributed":
                path = root / f"{plan.pair}-calibration.json"
                require(
                    file_digest(path) == trace["calibration_digest"],
                    "W2 used a different frozen calibration",
                )
                certificate = read_json(path)
                require(
                    build_calibration(plan.pair, seed, profile, root.joinpath) == certificate,
                    "calibration does not reproduce from independent W1s",
                )
                base, base_digest = load_arm(
                    root / f"{plan.pair}_w1", make_plan(f"{plan.pair}_w1", seed, profile)
                )
                require(
                    pair_differences(base, trace, base_digest) == trace["observed_differences"]
                    and trace["limits"] == certificate["limits"],
                    "W2 differences or limits disagree",
                )
            metrics[name] = validate_trace(plan, trace)
        except LOAD_ERRORS as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    if identities and any(identity != identities[0] for identity in identities[1:]):
        errors["source"] = "arms used different source commits or lockfiles"
    return {
        "profile": profile,
        "seed": seed,
        "pass": not errors and all(metrics[name].get("passed", True) for name in expected),
        "arms": metrics,
        "invalid_arms": errors,
    }
