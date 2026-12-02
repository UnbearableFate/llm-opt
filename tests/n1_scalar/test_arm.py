"""Exercise the registered arm with analytic fixtures in place of expensive measurements."""
import json
from itertools import product

import pytest
import yaml

from physopt.experiments.n1_scalar import arm, report
from physopt.experiments.n1_scalar.sampling import Sample
from physopt.experiments.n1_scalar.stationary import Estimate, Stationary


@pytest.fixture
def synthetic_measurements(monkeypatch):
    def solve(cell, points_per_sd, tol, max_iterations):
        assert (points_per_sd, tol, max_iterations) == (16, 2e-10, 50000)
        # Make each possible gate status observable while retaining nonzero curvature in eta.
        bias = {0.5: 0.05, 1.0: 0.10, 2.0: 0.17}[cell.g]
        reference = -cell.g * cell.eta * cell.sigma**2 / (2 * (2 - cell.eta))
        mean = Estimate(reference * (1 + bias), abs(reference) * 1e-7, True)
        return Stationary(mean, Estimate(0.01, 0, True), [])

    def sample(cell, pairs, seed, steps):
        assert steps is None
        assert (pairs, seed) == (2048, 59)
        return Sample(seed, pairs, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0)

    monkeypatch.setattr(report, "solve", solve)
    monkeypatch.setattr(report, "sample", sample)


def test_registered_grid_and_all_six_metrics(tmp_path, synthetic_measurements):
    output = tmp_path / "grid.json"
    assert arm.run(output) == 0
    data = json.loads(output.read_text())
    manifest = yaml.safe_load(arm.MANIFEST.read_text())
    (registered,) = manifest["arms"]
    cfg = registered["config"]
    assert registered["name"] == "scalar_grid"
    assert data["command"] == "grid" and data["status"] == "complete"
    assert data["solver_settings"] == {
        "points_per_sd": cfg["points_per_sd"], "tol": cfg["tol"],
        "max_iterations": cfg["max_iterations"], "sample_pairs": cfg["sample_pairs"],
        "sample_seed": registered["seeds"][0], "sample_steps": None,
    }
    expected = set(product(cfg["eta"], cfg["sigma"], cfg["g"]))
    cells = data["cells"]
    assert len(cells) == len(expected) == 24
    keys = set()
    for row in cells:
        spec = row["cell"]
        keys.add((spec["eta"], spec["sigma"], spec["g"]))
        assert spec["k"] == cfg["k"] == 1 and spec["radius"] == 0.9 / abs(spec["g"])
        assert row["sampling"]["pairs"] == 2048 and row["sampling"]["seed"] == 59
        expected_status = {0.5: "within", 1.0: "unresolved", 2.0: "outside"}[spec["g"]]
        assert row["relative_error"]["status"] == expected_status
    assert keys == expected
    summary = data["summary"]
    groups = summary["richardson_series"]
    assert len(groups) == 6
    assert {(s["sigma"], s["g"]) for s in groups} == set(product(cfg["sigma"], cfg["g"]))
    for group in groups:
        pairs = group["pairs"]
        assert [(p["eta_cold"], p["eta_hot"]) for p in pairs] == list(zip(cfg["eta"], cfg["eta"][1:]))
        assert [p["order_from_preceding_pair"] is not None for p in pairs] == [False, True, True]
        assert all(p["s"] == 1 and p["resolved"] for p in pairs)
    metrics = summary["metrics"]
    assert set(metrics) == set(manifest["metrics"])
    assert metrics == pytest.approx({
        "max_relative_error": 0.17, "max_relative_error_upper": 0.1700001,
        "within_cells": 8, "unresolved_cells": 8, "outside_cells": 8,
        "resolved_richardson_pairs": 18,
    }, abs=1e-12, rel=0)


def test_third_cell_failure_preserves_first_two(tmp_path, synthetic_measurements, monkeypatch):
    output = tmp_path / "partial.json"
    solve = report.solve

    def fail_on_third(cell, *args):
        snapshot = json.loads(output.read_text())
        assert snapshot["status"] == "partial" and snapshot["summary"] is None
        if len(snapshot["cells"]) == 2:
            raise RuntimeError("interrupted")
        return solve(cell, *args)

    monkeypatch.setattr(report, "solve", fail_on_third)
    with pytest.raises(SystemExit) as stopped:
        arm.run(output)
    assert stopped.value.code != 0
    saved = json.loads(output.read_text())
    assert saved["status"] == "partial" and saved["summary"] is None
    assert [row["cell"]["g"] for row in saved["cells"]] == [0.5, 1.0]
    assert all(row["sampling"]["pairs"] == 2048 for row in saved["cells"])
