import gzip
import json

import pytest
import yaml

from physopt.experiments.n1_valley import batch_report, dev_resolution


def test_calibration_arm_reduces_five_real_development_structures(tmp_path):
    manifest = yaml.safe_load(dev_resolution.MANIFEST.read_text())
    (arm,) = manifest["arms"]
    output = tmp_path / "results"
    assert arm["split"] == "development" and arm["seeds"] == [68]
    assert arm["config"]["steps"] == 512 and arm["config"]["fast_dim"] == 64
    # Use the same code path and independent streams at a reduced test cost.
    arm["config"].update(
        fast_dim=4,
        steps=8,
        label_repeats=4,
        mechanism_repeats=8,
        calibration_draws=512,
    )
    metrics = dev_resolution.run(arm, output)
    assert set(metrics) == set(manifest["metrics"])
    assert json.loads((output / "metrics.json").read_text()) == metrics
    assert metrics["completed_structures"] == 5
    assert metrics["calibrated_structures"] == 4
    assert sum(metrics["positive_curves_" + k] for k in ("passed", "rejected", "insufficient")) == 4
    expected_correct = expected_labels = 0
    for family in arm["config"]["families"]:
        with gzip.open(output / f"dev-batch-{family}-00.json.gz", "rt") as stream:
            raw = json.load(stream)
        assert raw["instance"]["cell"]["steps"] == 8
        assert set(raw["modes"]) == {"shared", "independent"}
        for mode in raw["modes"].values():
            if family in ("weak", "strong"):
                assert len(mode["prediction_repeats"]) == 2 and len(mode["label_repeats"]) == 4
                expected_labels += mode["label"]["primary"]["status"] in ("positive", "negative")
            else:
                expected_correct += (
                    mode["mechanism"]["reason"]
                    == {
                        "no_noise": "unidentifiable_ratio",
                        "reversed": "wrong_direction",
                        "harmonic": "zero_bias",
                    }[family]
                )
    assert metrics["resolved_positive_labels"] == expected_labels
    assert metrics["negative_controls_correct"] == expected_correct


def test_calibration_rejects_holdout_before_any_simulation(tmp_path, monkeypatch):
    (arm,) = yaml.safe_load(dev_resolution.MANIFEST.read_text())["arms"]
    arm["split"] = "holdout"
    monkeypatch.setattr(
        batch_report, "run_instance", lambda *_a, **_k: pytest.fail("ran a structure")
    )
    with pytest.raises(ValueError, match="development"):
        dev_resolution.run(arm, tmp_path / "results")
    assert not (tmp_path / "results").exists()
