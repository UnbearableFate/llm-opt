import json
from pathlib import Path
import runpy

import pytest
import yaml

pilot = runpy.run_path("research/work/T-0074/pilot.py")


def test_two_checkpoint_cost_uses_separate_fastest_complete_cells(tmp_path: Path):
    arm, = yaml.safe_load(pilot["MANIFEST"].read_text())["arms"]
    calls = list(pilot["invocations"](arm))
    assert len(set(tag for tag, _, _ in calls)) == len(calls) == 8
    for (tag, step, item), rate in zip(calls[:2], [100000, 500000], strict=True):
        path = tmp_path / tag
        path.mkdir()
        cell = {"measured_sequence_direction_pairs": 48, "measured_directional_tokens": 49152,
                "measured_directional_tokens_per_second": rate,
                "jvp_only_directional_tokens_per_second": 2 * rate}
        report = {"status": "failed", "grid": [cell, {}], "resolved_config": dict(
            step=step, direction_mode=item["mode"], grid=item["grid"], sequences=24,
            directions=2, direction_seed=7301, direction_origin="generated_timing_only")}
        (path / "report.json").write_text(json.dumps(report))
    summary = pilot["summarize"](arm, tmp_path)
    work = 32768 * 96 * 1024
    assert summary["optimistic_jvp_hours"]["tile"] == pytest.approx(work*(1/100000+1/500000)/3600)
    assert summary["optimistic_jvp_hours"]["kernel"] == pytest.approx(summary["optimistic_jvp_hours"]["tile"]/2)
    cell["measured_sequence_direction_pairs"] -= 1
    (path / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="incomplete workload"):
        pilot["summarize"](arm, tmp_path)
