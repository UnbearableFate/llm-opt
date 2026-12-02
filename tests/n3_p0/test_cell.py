import json
import sys
from dataclasses import replace

import numpy as np

from physopt.experiments.n3_p0 import cell as report
from physopt.experiments.n3_p0.__main__ import main
from physopt.experiments.n3_p0.design import Cell, Stream


def fixture(**kwargs):
    return Cell(
        seed=65001,
        dimension=2,
        condition_number=10,
        buffers=2,
        batches_per_buffer=8,
        batch_size=3,
        band_periods=(4, 8),
        predictor_replicates=2,
        outcome_replicates=2,
        **kwargs,
    )


def test_noiseless_null_has_zero_endpoint_and_undefined_fractions():
    result = report.run_cell(fixture(gradient_scale=0))
    assert result["population"]["r2_at_minimizer"]["measured_example_by_outcome_replicate"] == [
        None,
        None,
    ]
    for arm in result["arms"].values():
        assert arm["prediction"]["excess_loss_mean"] == 0
        assert arm["prediction"]["slow_coordinate_variance"] == 0
        assert arm["measurement"]["excess_loss_mean"] == 0
        assert arm["measurement"]["band_power_mean"] == 0
    for contrast in result["measured_fractional_reduction_vs_same_batch_random"].values():
        assert set(contrast.values()) == {None}


def test_zero_additive_signal_and_fixed_gradient_multiset_audit():
    result = report.run_cell(fixture(r2=0))
    assert result["population"]["r2_at_minimizer"]["measured_example_by_outcome_replicate"] == [
        0,
        0,
    ]
    arms = result["arms"]
    reference = arms["same_batch_random"]
    for name, arm in arms.items():
        audit = arm["audit"]
        assert (
            audit["per_buffer_exposure_digest"] == reference["audit"]["per_buffer_exposure_digest"]
        )
        assert arm["r2_at_minimizer"]["measured_batch_by_outcome_replicate"] == [0, 0]
        if name in ("ordinary_random", "stratified"):
            assert audit["batch_reconstituted"]
            continue
        assert not audit["batch_reconstituted"]
        assert (
            audit["batch_membership_multiset_digest"]
            == reference["audit"]["batch_membership_multiset_digest"]
        )
        for draw, baseline in zip(
            arm["measurement"]["replicates"], reference["measurement"]["replicates"], strict=True
        ):
            assert (
                draw["fixed_gradient_multiset_digest"] == baseline["fixed_gradient_multiset_digest"]
            )
            np.testing.assert_allclose(
                draw["nonzero_power_by_buffer"], baseline["nonzero_power_by_buffer"]
            )


def test_prediction_and_permutations_do_not_see_outcomes(monkeypatch):
    spec = fixture(optimizer="adam", curvature_contrast=0.4, probe_displacement=0.1)
    before = report.run_cell(spec)
    original = report.draw_residuals

    def change_outcomes(cell, stream, index):
        values = original(cell, stream, index)
        return -3 * values if stream == Stream.OUTCOME_RESIDUALS else values

    monkeypatch.setattr(report, "draw_residuals", change_outcomes)
    after = report.run_cell(spec)
    assert before["features_digest"] == after["features_digest"]
    for name, arm in before["arms"].items():
        modified = after["arms"][name]
        assert arm["prediction"] == modified["prediction"]
        assert arm["audit"] == modified["audit"]
        assert arm["measurement"]["replicates"] != modified["measurement"]["replicates"]

    more_prediction = report.run_cell(replace(spec, predictor_replicates=3))
    for name, arm in after["arms"].items():
        assert arm["measurement"] == more_prediction["arms"][name]["measurement"]


def test_cell_cli_json(monkeypatch, tmp_path):
    path = tmp_path / "fixture.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "n3_p0",
            "cell",
            "--seed",
            "65001",
            "--dimension",
            "1",
            "--condition-number",
            "1",
            "--batches-per-buffer",
            "4",
            "--batch-size",
            "2",
            "--band-periods",
            "2",
            "4",
            "--outcome-replicates",
            "2",
            "--out",
            str(path),
        ],
    )
    assert main() == 0
    output = json.loads(path.read_text())
    assert output["status"] == "complete"
    assert output["config"]["resolved_learning_rate"] == 0.5
    assert output["spectrum"]["bins"] == [1, 2]
    assert set(output["arms"]) == {
        "blue",
        "red",
        "shuffled_feature_blue",
        "same_batch_random",
        "stratified",
        "ordinary_random",
    }
