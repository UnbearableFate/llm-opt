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
