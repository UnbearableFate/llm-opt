"""Score the single-parent development screen after auditing the complete raw trace."""

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "T-0089"))
from report import ARMS, audit, observed, read, require

REFERENCE = Path("/home/yu/workspace/llm-opt/research/artifacts/ATT-0453-1/output/raw/trace.jsonl")
REFERENCE_SHA256 = "4cb25b8a7caaa65f0837d147084d87faf350581f8d0483c8a2b40c5853863e7c"
TARGETS = ("0.1", "0.9")
MODES = ("ordinary", "equal_length")


def verify_replay(rows):
    raw = REFERENCE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == REFERENCE_SHA256, "RES-0430 reference hash")
    reference = [json.loads(line) for line in raw.splitlines()]

    def identity(trace):
        fixed = {r["kind"]: r for r in trace if r["kind"] in ("switch", "dev_inventory")}
        batches = {
            (r["arm"], r["step"]): r["sample_ids"]
            for r in trace
            if r["kind"] == "step" and r["step"] <= 4
        }
        return fixed, batches

    require(
        identity(rows) == identity(reference),
        "R4 switch, development inventory or initial four batches differ",
    )


def endpoints(scores):
    by_arm = defaultdict(dict)
    for r in scores:
        vals = {d: r["domains"][d]["nll"] for d in ("text", "code")}
        vals.update({q: r["q_nll"][q] for q in TARGETS})
        require(all(math.isfinite(x) for x in vals.values()), "nonfinite score")
        by_arm[r["arm"]][r["step"]] = vals
    steps = range(1, 33)
    require(
        len(scores) == 192
        and by_arm.keys() == set(ARMS)
        and all(v.keys() == set(steps) for v in by_arm.values()),
        "endpoint coverage",
    )
    metrics = ("text", "code", *TARGETS)
    means = {
        arm: {k: math.fsum(vals[t][k] for t in steps) / 32 for k in metrics}
        for arm, vals in by_arm.items()
    }
    diffs, passed = {}, {}
    for mode in MODES:
        retain, reset = by_arm[mode + ".retain"], by_arm[mode + ".reset"]
        diffs[mode] = {
            k: math.fsum(retain[t][k] - reset[t][k] for t in steps) / 32 for k in metrics
        }
        passed[mode] = diffs[mode]["0.1"] < 0 and diffs[mode]["0.9"] > 0
    return dict(
        arm_mean_nll=means,
        paired_retain_minus_reset=diffs,
        mode_pass=passed,
        screen_pass=all(passed.values()),
    )


def analyze(raw_dir, commit):
    rows = []
    report = {"valid_screen": False}
    try:
        with (raw_dir / "trace.jsonl").open() as stream:
            for line in stream:
                r = json.loads(line)
                require(
                    isinstance(r, dict) and isinstance(r.get("kind"), str), "malformed trace record"
                )
                rows.append(r)
        result = read(raw_dir / "result.json")
        require(not result.get("error"), result.get("error"))
        decision = read(raw_dir / "decision.json")
        data = audit(rows, result, decision, commit, formal_steps=32)
        require(not any("phase_error" in r for r in rows), "interrupted phase")
        verify_replay(rows)
        choices = {}
        for q in TARGETS:
            predictions = decision["targets"][q]["predicted_delta_nll"]
            require(
                predictions.keys() == {"retain", "half", "reset"}
                and all(math.isfinite(x) for x in predictions.values()),
                "probe scores",
            )
            choice = min(("retain", "half", "reset"), key=predictions.__getitem__)
            require(decision["targets"][q]["chosen"] == choice, "frozen probe choice")
            choices[q] = choice
        report.update(endpoints([r for r in rows if r["kind"] == "score"]))
        report.update(
            valid_screen=True,
            probe_actions=choices,
            max_match_relative_error=data["max_match_relative_error"],
            min_direction_cosine=data["min_direction_cosine"],
        )
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        report["error"] = str(exc)
    report.update(observed(rows))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    report = analyze(args.raw, args.commit)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["valid_screen"] else 1)
