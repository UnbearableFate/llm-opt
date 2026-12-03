import gzip
import json
import runpy
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
grid = runpy.run_path(str(ROOT / "research/work/T-0081/run.py"))


def test_sealed_grid_has_exact_crossing_and_early_control():
    arm, = yaml.safe_load(grid["MANIFEST"].read_text())["arms"]
    rows = list(grid["settings"](arm["config"]))
    keys = {(s["spectrum"], s["kappa"], s["power"], s["steps"]) for s in rows}
    assert len(keys) == len(rows) == 126
    assert sum(s["early_hold"] == 1000 for s in rows) == 21
    assert all(s["early_hold"] == (1000 if s["steps"] == 1000 else 0) for s in rows)
    assert {(s["spectrum"], s["kappa"]) for s in rows} == {
        ("single", None),
        *((name, k) for name in ("log_uniform", "inverse_sqrt") for k in (0, 0.5, 1)),
    }
    assert {s["steps"] for s in rows} == {250, 500, 1000, 2000, 4000, 8000}
    assert {s["power"] for s in rows} == {0.5, 1, 2}


def test_incomplete_fixture_persists_raw_and_refuses_full_summary(tmp_path):
    config = dict(populations=[dict(spectrum="single", mode_count=1, kappa=None)],
                  steps=[12], powers=[1], windows=[24, 32, 48], probe_stride=4, early_fork_at=12)
    out = tmp_path / "cells"
    with pytest.raises(ValueError, match="missing primary endpoints"):
        grid["run"](config, out)
    raw, = out.glob("*.json.gz")
    with gzip.open(raw, "rt") as stream:
        cell = json.load(stream)
    assert cell["input"]["early_hold"] == 12
    assert cell["cooling"]["early"]["hold_steps_at_eta0"] == 12
    assert not (out / "summary.json").exists()
    with pytest.raises(FileExistsError):
        grid["run"](config, out)
