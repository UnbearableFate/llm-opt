import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screen import ARMS, REFERENCE, TARGETS, endpoints


def score(arm, step, text, code):
    return {
        "kind": "score",
        "arm": arm,
        "step": step,
        "domains": {"text": {"nll": text}, "code": {"nll": code}},
        "q_nll": {q: (1 - float(q)) * text + float(q) * code for q in TARGETS},
    }


def test_paired_window_and_strict_gate():
    rows = [score(a, t, 3, 3) for a in ARMS for t in range(1, 33)]
    # No preference until the endpoint step. A tie never passes.
    out = endpoints(rows)
    assert not out["screen_pass"] and not any(out["mode_pass"].values())
    for r in rows:
        if r["arm"].endswith(".retain") and r["step"] == 32:
            r.update(score(r["arm"], 32, 2, 4))
    out = endpoints(rows)
    assert out["screen_pass"]
    for mode, diffs in out["paired_retain_minus_reset"].items():
        assert diffs == pytest.approx(
            {"text": -1 / 32, "code": 1 / 32, "0.1": -0.8 / 32, "0.9": 0.8 / 32}
        )
        assert out["arm_mean_nll"][mode + ".retain"]["text"] == 2.96875
    for r in rows:
        if r["arm"] == "equal_length.retain" and r["step"] == 32:
            r.update(score(r["arm"], 32, 4, 2))
    assert endpoints(rows)["mode_pass"] == {"ordinary": True, "equal_length": False}
    assert not endpoints(rows)["screen_pass"]
    with pytest.raises(ValueError, match="coverage"):
        endpoints(rows[:-1])


def test_full_shape_cli_and_partial(tmp_path):
    # Expand recorded four-step rows into a clearly synthetic report-only input.
    reference = [json.loads(line) for line in REFERENCE.read_text().splitlines()]
    result = json.loads((REFERENCE.parent / "result.json").read_text())
    result.update(
        requested_steps_per_arm=32,
        main_window="complete",
        scored_steps=dict.fromkeys(ARMS, 32),
        train_valid_tokens=3145728,
        dev_valid_tokens=384958464,
    )
    rows = []
    for row in reference:
        if row["kind"] == "end":
            rows.append({"kind": "end", **result})
            continue
        rows.append(row)
        if not (row["kind"] == "score" and row["step"] == 4):
            continue
        arm = row["arm"]
        fourth = [r for r in reference if r.get("arm") == arm and r.get("step") == 4]
        for t in range(5, 33):
            for template in fourth:
                extra = copy.deepcopy(template)
                extra["step"] = t
                if extra["kind"] == "step":
                    extra.update(absolute_step=6103 + t, adam_step_range=[6103 + t] * 2)
                rows.append(extra)
    (tmp_path / "result.json").write_text(json.dumps(result))
    (tmp_path / "decision.json").write_bytes((REFERENCE.parent / "decision.json").read_bytes())

    def run(trace):
        (tmp_path / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in trace))
        command = [
            sys.executable,
            str(Path(__file__).with_name("screen.py")),
            str(tmp_path),
            "--commit",
            result["code"]["commit"],
        ]
        proc = subprocess.run(command, capture_output=True, text=True)
        return proc.returncode, json.loads(proc.stdout)

    rc, report = run(rows)
    assert rc == 0 and report["valid_screen"]
    assert report["scored_steps"] == dict.fromkeys(ARMS, 32)
    expected = {}
    for arm in ARMS:
        orig = [r for r in reference if r["kind"] == "score" and r["arm"] == arm]
        expected[arm] = {
            q: (sum(r["q_nll"][q] for r in orig) + 28 * orig[-1]["q_nll"][q]) / 32 for q in TARGETS
        }
        for q in TARGETS:
            assert report["arm_mean_nll"][arm][q] == pytest.approx(expected[arm][q])
    for mode in ("ordinary", "equal_length"):
        for q in TARGETS:
            assert report["paired_retain_minus_reset"][mode][q] == pytest.approx(
                expected[mode + ".retain"][q] - expected[mode + ".reset"][q]
            )
    assert report["screen_pass"] is False
    # A common but different stream leaves arms paired with one another.
    altered = copy.deepcopy(rows)
    for r in altered:
        if r["kind"] == "step" and r["step"] == 1:
            r["sample_ids"][0] += 1
    rc, report = run(altered)
    assert rc == 1 and not report["valid_screen"] and "initial four batches" in report["error"]
    rc, report = run(rows[: next(i for i, r in enumerate(rows) if r["kind"] == "score") + 1])
    assert (
        rc == 1 and report["scored_steps"]["ordinary.retain"] == 1 and "screen_pass" not in report
    )
