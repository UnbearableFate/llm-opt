import json
import sys

import pytest
import yaml

from physopt.experiments.n3_p0 import calibration
from physopt.experiments.n3_p0.design import Cell


@pytest.mark.parametrize(("optimizer", "expected_seconds"), [("momentum", 17), ("adam", 20)])
def test_grid_price_keeps_only_applicable_phases_linear(optimizer, expected_seconds):
    config = Cell(seed=1, optimizer=optimizer, predictor_replicates=32, outcome_replicates=32)
    phases = {"prediction": 3, "measurement": 7}
    estimate = calibration.price(config, phases, total_cpu=10, repeats=64)
    assert estimate == pytest.approx(1.25 * 600 * expected_seconds / 3600)


def test_development_runner_on_fixture(tmp_path, monkeypatch):
    data = yaml.safe_load(calibration.MANIFEST.read_text())
    arm, = data["arms"]
    assert arm["split"] == "dev" and arm["seeds"] == [67001]
    arm["seeds"] = [123]
    arm["config"]["dimensions"] = [2]
    arm["config"]["cell"].update(batches_per_buffer=8, band_periods=[2, 8],
                                 predictor_replicates=4, outcome_replicates=4)
    manifest = tmp_path / "fixture.yaml"
    manifest.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(calibration, "MANIFEST", manifest)
    output = tmp_path / "cells"
    monkeypatch.setattr(sys, "argv", ["fixture", str(output)])
    calibration.main()
    summary = json.loads((output / "summary.json").read_text())
    assert len(summary["cells"]) == 2
    for cell in summary["cells"]:
        raw = json.loads((output / cell["raw"]).read_text())
        assert raw["seed"]["instance"] == 123
        assert cell["precision"]["paired_loss_gain_mc_se"] >= 0
        assert cell["precision"]["half_sample_slow_variances"].keys() == raw["arms"].keys()
    projection = list(summary["projected_core_hours_with_margin"].values())
    assert all(0 < a < b for a, b in zip(projection, projection[1:]))
