import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import audit, project

SMOKE = Path("/home/yu/workspace/llm-opt/research/artifacts/ATT-0452-1/raw/raw")
ENGINEERING_COMMIT = "00e9c52a4cc8c338d5928ea90c528a2456492baa"


@pytest.fixture(scope="module")
def smoke():
    rows = [json.loads(line) for line in (SMOKE / "trace.jsonl").read_text().splitlines()]
    return (
        rows,
        json.loads((SMOKE / "result.json").read_text()),
        json.loads((SMOKE / "decision.json").read_text()),
    )


def test_retained_smoke_trace(smoke):
    report = audit(*smoke, ENGINEERING_COMMIT, smoke=True)
    assert len(report["measurements"]) == 6
    with pytest.raises(ValueError):
        audit(*smoke, ENGINEERING_COMMIT)


def test_missing_and_corrupt_measurements(smoke):
    rows, result, decision = smoke
    missing = list(rows)
    missing.pop(next(i for i, r in enumerate(rows) if r["kind"] == "score"))
    with pytest.raises(ValueError, match="score coverage"):
        audit(missing, result, decision, ENGINEERING_COMMIT, smoke=True)
    corrupt = copy.deepcopy(rows)
    row = next(r for r in corrupt if r["kind"] == "step" and r["arm"] == "equal_length.half")
    row["layers"]["layer_0"]["adaptive_applied_norm"] *= 2
    with pytest.raises(ValueError, match="match"):
        audit(corrupt, result, decision, ENGINEERING_COMMIT, smoke=True)


def test_projection_keeps_measured_first_steps():
    assert project(100, {"a": [2, 3, 4], "b": [3, 5, 7]}) == {"mean": 324, "min": 240, "max": 408}


def test_dev_token_denominators_and_aggregate(smoke):
    rows, result, decision = copy.deepcopy(smoke)
    obs = next(r for r in rows if r["kind"] == "score")["domains"]["text"]
    obs["valid_tokens"], obs["nll_sum"] = 1, obs["nll"]
    with pytest.raises(ValueError, match="valid_tokens"):
        audit(rows, result, decision, ENGINEERING_COMMIT, smoke=True)

    rows, result, decision = copy.deepcopy(smoke)
    result["dev_valid_tokens"] -= 1
    rows[-1]["dev_valid_tokens"] = result["dev_valid_tokens"]
    with pytest.raises(ValueError, match="aggregate dev_valid_tokens"):
        audit(rows, result, decision, ENGINEERING_COMMIT, smoke=True)


def run_report(tmp_path, rows, result, decision, process_s=None, incomplete_line=False):
    import subprocess

    stream = "".join(json.dumps(r) + "\n" for r in rows)
    (tmp_path / "trace.jsonl").write_text(stream + ('{"kind":' if incomplete_line else ""))
    if result is not None:
        (tmp_path / "result.json").write_text(json.dumps(result))
    (tmp_path / "decision.json").write_text(json.dumps(decision))
    command = [
        sys.executable,
        str(Path(__file__).with_name("report.py")),
        str(tmp_path),
        "--commit",
        ENGINEERING_COMMIT,
    ]
    if process_s is not None:
        command.extend(["--process-seconds", str(process_s)])
    proc = subprocess.run(command, capture_output=True, text=True)
    return proc.returncode, json.loads(proc.stdout)


@pytest.mark.parametrize("hard_kill", [False, True])
def test_partial_report_keeps_observations(smoke, tmp_path, hard_kill):
    rows, result, decision = copy.deepcopy(smoke)
    i = next(i for i, r in enumerate(rows) if r["kind"] == "score")
    rows = rows[: i + 1]
    phase = {"phase": "score", "arm": "ordinary.half", "step": 1, "operation": "dual_dev"}
    rows.append({"kind": "phase_start", **phase})
    error = "TimeoutError: timing process received SIGTERM"
    if hard_kill:
        result = None
    else:
        rows.append({"kind": "timing", **phase, "seconds": 0.4, "phase_error": error})
        result.update(status="failed", error=error)
        rows.append({"kind": "end", **result})
    rc, report = run_report(tmp_path, rows, result, decision, None if hard_kill else 4, hard_kill)
    assert rc == 1 and not report["complete_timing"]
    assert "projected_32_step_process_s" not in report
    assert report["recorded_scores"] == [rows[i]]
    assert report["scored_steps"]["ordinary.retain"] == 1
    timings = [r for r in rows if r["kind"] == "timing"]
    assert report["recorded_timings"] == timings
    assert report["observed_phase_seconds"]["score"] == pytest.approx(
        sum(r["seconds"] for r in timings if r["phase"] == "score")
    )
    (interrupted,) = report["interrupted_phases"]
    assert interrupted["arm"] == "ordinary.half"
    if hard_kill:
        assert interrupted["seconds"] is None and report["process_s"] is None
        assert "trace line" in report["reason"] and "result.json" in report["reason"]
    else:
        assert interrupted["seconds"] == 0.4
        assert report["execution_error"] == error and error in report["reason"]


def test_phase_records_timeout():
    import torch
    from physopt.experiments.h06_momentum_42m import Trace

    rows = []
    trace = Trace(rows.append, torch.device("cpu"))
    with pytest.raises(TimeoutError):
        with trace.timed("score", arm="ordinary.half", step=1, operation="dual_dev"):
            raise TimeoutError("test interruption")
    start, elapsed = rows
    assert start["kind"] == "phase_start"
    assert elapsed["kind"] == "timing" and elapsed["seconds"] >= 0
    assert elapsed["phase_error"] == "TimeoutError: test interruption"


def test_synthetic_four_step_formal_report(smoke, tmp_path):
    """Fabricated local trace for report arithmetic; never a GH200 measurement."""
    from report import ARMS
    from physopt.experiments.h06_p1 import digest

    original, result, decision = copy.deepcopy(smoke)
    result.update(
        mode="formal-timing",
        requested_steps_per_arm=4,
        parent_result="RES-0384",
        parent_state_digest="154fc2610d20a90927d28dd2aef7320d",
        gpu="synthetic GH200",
        train_valid_tokens=393216,
        dev_valid_tokens=24 * (1003520 + 1001472),
        scored_steps=dict.fromkeys(ARMS, 4),
    )
    inventory = next(r for r in original if r["kind"] == "dev_inventory")["domains"]
    for domain, count in (("text", 980), ("code", 978)):
        meta = inventory[domain]
        meta["sample_ids"] = list(range(meta["sample_ids"][0], meta["sample_ids"][0] + count))
        meta.update(samples=count, sample_fingerprint=digest(meta["sample_ids"]))

    rows = []
    for row in original:
        if row["kind"] == "end":
            rows.append({"kind": "end", **result})
            continue
        if row["kind"] == "step":
            row.update(absolute_step=6104, adam_step_range=[6104, 6104])
        if row["kind"] == "score":
            for d, obs in row["domains"].items():
                meta = inventory[d]
                obs.update(samples=meta["samples"], sample_fingerprint=meta["sample_fingerprint"])
                obs["valid_tokens"] = 1024 * meta["samples"]
                obs["nll_sum"] = obs["nll"] * obs["valid_tokens"]
        rows.append(row)
        if row["kind"] != "score":
            continue
        arm = row["arm"]
        arm_index = ARMS.index(arm)
        first = next(r for r in original if r["kind"] == "step" and r["arm"] == arm)
        for step in range(2, 5):
            for phase, op, seconds in [
                ("match", "decay_baseline", 0.1),
                ("train", None, arm_index + 1.0),
                ("match", "measure_or_match", 0.4),
                ("score", "dual_dev", float(step)),
            ]:
                event = {"arm": arm, "step": step, "phase": phase}
                if op:
                    event["operation"] = op
                rows += [
                    {"kind": "phase_start", **event},
                    {"kind": "timing", **event, "seconds": seconds},
                ]
                if op == "measure_or_match":
                    rows.append(
                        {
                            **first,
                            "step": step,
                            "absolute_step": 6103 + step,
                            "adam_step_range": [6103 + step] * 2,
                        }
                    )
            rows.append({**row, "step": step})
    rc, report = run_report(tmp_path, rows, result, decision, 200)
    assert rc == 0 and report["complete_timing"]
    assert report["scored_steps"] == dict.fromkeys(ARMS, 4)
    assert len(report["measurements"]) == len(report["recorded_scores"]) == 24
    assert report["later_costs_s"] == {
        arm: [i + 3.5, i + 4.5, i + 5.5] for i, arm in enumerate(ARMS)
    }
    # Per-step sums over all six arms are 36, 42, and 48 seconds respectively.
    assert report["projected_32_step_process_s"] == {"min": 1208, "mean": 1376, "max": 1544}
