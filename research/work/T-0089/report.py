"""Audit trace coverage and extrapolate only from complete scheduled measurements."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ARMS = [
    f"{mode}.{action}"
    for mode in ("ordinary", "equal_length")
    for action in ("retain", "half", "reset")
]
FINGERPRINT = "59c327ffc4cf89970eb88f185a3593469d7af4c53103d20d3f1de41c18917c72"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def project(wall, costs):
    extra = 28
    return {
        name: wall + extra * sum(fn(times) for times in costs.values())
        for name, fn in (("mean", statistics.mean), ("min", min), ("max", max))
    }


def audit(rows, result, decision, commit, *, smoke=False, formal_steps=4):
    n = 1 if smoke else formal_steps
    window_status = "complete" if n == 32 else "partial"
    parent, parent_step, parent_digest, gpu = (
        ("RES-0360", 100, "442573b62bbfdbc4d292fcb410b53720", "L4")
        if smoke
        else ("RES-0384", 6103, "154fc2610d20a90927d28dd2aef7320d", "GH200")
    )

    def one(kind):
        matches = [r for r in rows if r["kind"] == kind]
        require(len(matches) == 1, f"Expected one {kind} record")
        return matches[0]

    require(
        result["status"] == "complete" and result["main_window"] == window_status,
        "run status or window",
    )
    require(one("end") == {"kind": "end", **result}, "result versus end")
    require(result["mode"] == ("smoke-l4" if smoke else "formal-timing"), "execution mode")
    require(result["scored_steps"] == dict.fromkeys(ARMS, n), "result score coverage")
    require(
        result["parent_result"] == parent and result["parent_state_digest"] == parent_digest,
        "parent",
    )
    require(result["code"]["commit"] == commit and not result["code"]["dirty"], "source")
    require(
        gpu in result["gpu"] and result["restored"]["ok"] and not result["restored"]["mismatches"],
        "device or restore",
    )
    require(
        result["manifest_fingerprint"] == FINGERPRINT and result["requested_steps_per_arm"] == n,
        "data or steps",
    )
    require(
        result["train_valid_tokens"] == 6 * n * 16384 and result["probe_valid_tokens"] == 4096,
        "tokens",
    )
    switch = one("switch")
    require(
        switch["code_weight_before"] == 0.2
        and switch["code_weight_after"] == 0.9
        and switch["lr"] == 0.0003,
        "switch",
    )
    require(one("decision") == decision, "decision file")
    kinds = [r["kind"] for r in rows]
    freeze = kinds.index("decision")
    require(
        freeze < kinds.index("dev_inventory") and freeze < kinds.index("score"),
        "decision after dev access",
    )
    require(all(r.get("step", 1) == 1 for r in rows[:freeze]), "future step before decision")
    require(
        not any(r.get("operation") == "open_dev" for r in rows[:freeze]),
        "dev opened before decision",
    )
    inv = one("dev_inventory")["domains"]
    counts = {"text": 8, "code": 8} if smoke else {"text": 980, "code": 978}
    expected_tokens = {"text": 8192, "code": 8192} if smoke else {"text": 1003520, "code": 1001472}
    counted_tokens = 0
    for d, count in counts.items():
        require(
            inv[d]["split"] == "dev"
            and len(set(inv[d]["sample_ids"])) == inv[d]["samples"] == count,
            d,
        )
        require(inv[d]["manifest_fingerprint"] == FINGERPRINT, d)
    wanted = {(a, s) for a in ARMS for s in range(1, n + 1)}

    def indexed(kind):
        entries = [r for r in rows if r["kind"] == kind]
        by_key = {(r["arm"], r["step"]): r for r in entries}
        require(len(entries) == len(wanted) and by_key.keys() == wanted, f"{kind} coverage")
        return by_key

    steps, scores = indexed("step"), indexed("score")
    forks = [r for r in rows if r["kind"] == "fork"]
    require(Counter(r["arm"] for r in forks) == Counter(ARMS), "fork coverage")
    for r in forks:
        factor = {"retain": 1, "half": 0.5, "reset": 0}[r["arm"].split(".")[1]]
        require(
            r["paired_state"] == switch["parent_paired_state"]
            and r["initial_m_multiplier"] == factor,
            "fork state",
        )
    max_err, min_cos = 0.0, 1.0
    zeros = Counter()
    pairs = []
    later = {arm: [] for arm in ARMS}
    timed = [r for r in rows if r["kind"] == "timing"]
    for arm, s in sorted(wanted):
        key = (arm, s)
        row = steps[key]
        retain = steps["ordinary.retain", s]
        require(
            row["sample_ids"] == retain["sample_ids"]
            and row["adam_step_range"] == [parent_step + s] * 2,
            f"pair {key}",
        )
        require(
            row["lr"] == 0.0003
            and row["train_valid_tokens"] == 16384
            and row["absolute_step"] == parent_step + s,
            f"update {key}",
        )
        if arm.startswith("equal_length"):
            require(
                row["layers"].keys() == retain["layers"].keys() == switch["layer_groups"].keys(),
                "layers",
            )
            for layer, mv in row["layers"].items():
                target = retain["layers"][layer]["adaptive_applied_norm"]
                require(mv["retain_adaptive_norm"] == target, f"target {key} {layer}")
                if target == 0:
                    require(
                        mv["adaptive_applied_norm"] == 0
                        and mv["match"] in ("both_zero", "zero_target"),
                        "zero target",
                    )
                    zeros[mv["match"]] += 1
                else:
                    err = abs(mv["adaptive_applied_norm"] / target - 1)
                    cos = mv["direction_cosine"]
                    require(
                        mv["match"] == "matched"
                        and err <= 1e-4
                        and cos is not None
                        and cos >= 0.9999,
                        f"match {key} {layer}",
                    )
                    max_err, min_cos = max(max_err, err), min(min_cos, cos)
        score = scores[key]
        require(score["domains"].keys() == counts.keys(), "domain coverage")
        for d, obs in score["domains"].items():
            require(
                obs["samples"] == counts[d] and obs["valid_tokens"] == expected_tokens[d],
                f"dev samples or valid_tokens {key} {d}",
            )
            counted_tokens += obs["valid_tokens"]
            require(
                all(
                    obs[k] == inv[d][k]
                    for k in ("sample_fingerprint", "group_fingerprint", "manifest_fingerprint")
                ),
                "score identity",
            )
            require(
                math.isclose(obs["nll_sum"] / obs["valid_tokens"], obs["nll"], rel_tol=1e-12),
                "domain mean",
            )
        for q in (0.1, 0.9):
            mixed = (1 - q) * score["domains"]["text"]["nll"] + q * score["domains"]["code"]["nll"]
            require(math.isclose(mixed, score["q_nll"][str(q)], rel_tol=1e-12), "target mean")
        times = [
            r
            for r in timed
            if r.get("arm") == arm
            and r.get("step") == s
            and r["phase"] in ("train", "match", "score")
        ]
        require(
            Counter(r["phase"] for r in times) == {"train": 1, "match": 2, "score": 1},
            "phase coverage",
        )
        subtotal = sum(r["seconds"] for r in times)
        require(
            all(math.isfinite(r["seconds"]) and r["seconds"] >= 0 for r in times), "invalid timing"
        )
        if s > 1:
            later[arm].append(subtotal)
        pairs.append(
            {
                "arm": arm,
                "step": s,
                "dual_dev_s": next(r["seconds"] for r in times if r["phase"] == "score"),
                "train_match_score_s": subtotal,
            }
        )
    require(result["dev_valid_tokens"] == counted_tokens, "aggregate dev_valid_tokens")
    return {
        "max_match_relative_error": max_err,
        "min_direction_cosine": min_cos,
        "zero_matches": dict(zeros),
        "measurements": pairs,
        "later_costs_s": later,
        "phase_seconds": result["times_s"],
    }


def observed(rows):
    """Preserve recorded measurements, including elapsed time inside a failed phase."""
    timings, scores, interrupted, open_phase = [], [], [], None
    totals = Counter()
    for r in rows:
        kind = r["kind"]
        if kind == "score":
            scores.append(r)
        elif kind == "phase_start":
            open_phase = r
        elif kind == "timing":
            timings.append(r)
            totals[r["phase"]] += r["seconds"]
            if "phase_error" in r:
                interrupted.append(r)
            open_phase = None
    if open_phase is not None:
        interrupted.append(
            {**open_phase, "seconds": None, "phase_error": "no closing timing record"}
        )
    coverage = Counter(r["arm"] for r in scores)
    return {
        "scored_steps": {a: coverage[a] for a in ARMS},
        "recorded_scores": scores,
        "recorded_timings": timings,
        "observed_phase_seconds": dict(totals),
        "interrupted_phases": interrupted,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--process-seconds", type=float)
    args = parser.parse_args()
    rows, errors = [], []
    try:
        with (args.raw / "trace.jsonl").open() as log:
            for number, line in enumerate(log, 1):
                try:
                    row = json.loads(line)
                    require(
                        isinstance(row, dict) and isinstance(row.get("kind"), str), "record kind"
                    )
                    rows.append(row)
                except ValueError as exc:
                    errors.append(f"trace line {number}: {exc}")
                    break
    except OSError as exc:
        errors.append(str(exc))

    report = observed(rows)
    process_s = args.process_seconds
    if process_s is None or not math.isfinite(process_s) or process_s <= 0:
        errors.append("Missing or invalid measured process time")
        process_s = None
    report["process_s"] = process_s
    result = None
    try:
        result = read(args.raw / "result.json")
    except (ValueError, OSError) as exc:
        errors.append(str(exc))
    outcome = result or next((r for r in reversed(rows) if r["kind"] == "end"), {})
    report["execution_status"] = outcome.get("status")
    if outcome.get("error"):
        report["execution_error"] = outcome["error"]
        if not report["interrupted_phases"]:
            report["interruption_location"] = "No interrupted phase was identified in the recorded trace."
        errors.append(outcome["error"])
    if outcome.get("times_s"):
        report["reported_phase_seconds"] = outcome["times_s"]
    report["complete_timing"] = False
    try:
        if not errors:
            require(not report["interrupted_phases"], "interrupted phase in trace")
            data = audit(rows, result, read(args.raw / "decision.json"), args.commit)
            report.update(data)
            report["projected_32_step_process_s"] = project(process_s, data["later_costs_s"])
            report["complete_timing"] = True
    except (ValueError, KeyError, OSError, TypeError) as exc:
        errors.append(str(exc))
    if errors:
        report["reason"] = "; ".join(errors)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["complete_timing"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
