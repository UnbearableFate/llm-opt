import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("evidence_grid", ROOT / "research/work/T-0084/run.py")
grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grid)


def test_manifest_crosses_both_spectra_and_durations():
    from physopt.experiments.n9_extensions.__main__ import parser

    arm, = yaml.safe_load(grid.MANIFEST.read_text())["arms"]
    cases = arm["config"]["cases"]
    assert len(cases) == len({case["name"] for case in cases}) == 8
    resolved = [parser().parse_args([c["command"], *c["args"], "--out", "fixture"])
                for c in cases]
    assert {(r.spectrum, r.steps) for r in resolved if r.command == "shape"} == {
        (s, d) for s in ("log_uniform", "inverse_sqrt") for d in (250, 1000)}
    assert {r.spectrum for r in resolved if r.command == "river"} == {"log_uniform", "inverse_sqrt"}
    adam, = [r for r in resolved if r.command == "adam"]
    assert adam.seed == arm["seeds"][0] == 20261203
    assert (adam.ensembles, adam.paths, adam.resamples) == (96, 128, 1000)


def test_unresolved_integral_blocks_positive_even_for_accurate_slope():
    result = {
        "primary_components": 3, "response_reasons": [], "diagnostic_only": False,
        "staircase": [dict(name=name, fits=[dict(components=3, tau_integral=tau)],
                           exact_audit={"stationary_tau_integral": 10})
                      for name, tau in (("small", 10), ("half", 8), ("quarter", 11))],
        "slopes": [{"power": 1, "observables": {"replica_loss": {
            "slope_minus_beta": 0.02, "status": "within_tolerance"}}}],
    }
    summary = grid.summarize_gaussian(result)
    assert summary["integral_audit"]["ratios"]["half"] == 0.8
    assert summary["comparisons"][0]["difference"] == 0.02
    assert not summary["comparisons"][0]["positive"]


def test_runner_persists_short_fixture_and_refuses_overwrite(tmp_path, monkeypatch):
    manifest = tmp_path / "fixture.yaml"
    manifest.write_text(yaml.safe_dump({"arms": [{"config": {"cases": [
        dict(name="river_toy", command="river", args=["--modes", "4", "--durations", "12", "24",
             "--staircase-windows", "32", "48", "64", "--probe-stride", "4"])
    ]}}]}))
    monkeypatch.setattr(grid, "MANIFEST", manifest)
    output = tmp_path / "run"
    grid.run(output)
    raw = json.loads((output / "river_toy.json").read_text())
    assert raw["input"]["durations"] == [12, 24]
    summary = json.loads((output / "summary.json").read_text())["river_toy"]
    assert not any(item["positive"] for item in summary["comparisons"])
    with pytest.raises(FileExistsError):
        grid.run(output)
