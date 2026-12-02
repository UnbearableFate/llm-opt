from copy import deepcopy
import json

import numpy as np
import pytest
import yaml

from physopt.experiments.n3_p0 import heldout
from physopt.experiments.n3_p0.cell import run_cell
from physopt.experiments.n3_p0.design import Cell


def test_registered_seeds_and_grid_coverage():
    arms = yaml.safe_load(heldout.MANIFEST.read_text())["arms"]
    grid = [cell for arm in arms for cell in heldout.cells(arm)]
    assert len({c.seed for c in grid}) == len(grid) == 2400
    assert 67001 not in {c.seed for c in grid}
    assert sum(c.r2 >= 0.1 for c in grid) == 960
    assert all(c.predictor_replicates == c.outcome_replicates == 128 for c in grid)


def test_pairing_checks_and_direction():
    cell = Cell(seed=13, dimension=2, batches_per_buffer=8, band_periods=(2, 8),
                outcome_replicates=4, predictor_replicates=4)
    arms = run_cell(cell)["arms"]
    heldout.audit(arms)
    blue, ref = arms["blue"], arms["same_batch_random"]
    blue["measurement"]["excess_loss_mean"] = 1.5
    ref["measurement"]["excess_loss_mean"] = 2.0
    blue["prediction"]["excess_loss_mean"] = 2.5
    ref["prediction"]["excess_loss_mean"] = 2.0
    scores = heldout.scores(arms)
    assert scores["blue_loss_gain"] == 0.25
    assert scores["blue_loss_error"] == pytest.approx(1 / 1.5)
    assert scores["direction_agreement"] == 0 and scores["blue_benefit_frequency"] == 1
    arms["red"]["measurement"]["replicates"][0]["fixed_gradient_multiset_digest"] = "altered"
    with pytest.raises(ValueError, match="fixed-gradient"):
        heldout.audit(arms)


def test_stratified_bootstrap_retains_configuration_weights():
    groups = [[{"gain": v, "direction_agreement": float(v > 0)} for _ in range(4)]
              for v in (-1, 3)]
    summary = heldout.summarize(groups, draws=40)
    assert summary["instances"] == 8
    np.testing.assert_allclose(summary["statistics"]["gain"], [1, 1, 1])
    np.testing.assert_allclose(summary["statistics"]["direction_agreement"], [0.5, 0.5, 0.5])


def test_archive_to_pooled_summary_on_fixture(tmp_path):
    arm = deepcopy(yaml.safe_load(heldout.MANIFEST.read_text())["arms"][0])
    arm["seeds"] = [17]
    arm["config"]["dimension"] = 2
    design = arm["config"]["design"]
    design.update(condition_numbers=[10], signal_fractions=[0, 0.1], curvature_contrasts=[0],
                  instances=2)
    design["cell"].update(batches_per_buffer=8, band_periods=[2, 8], predictor_replicates=4,
                          outcome_replicates=4)
    heldout.run(arm, tmp_path)
    target = tmp_path / "summary.json"
    heldout.analyze([arm], tmp_path, target)
    report = json.loads(target.read_text())
    assert len(report["cells"]) == 2
    assert report["pooled"]["positive"]["instances"] == report["pooled"]["zero_shared"]["instances"] == 2
