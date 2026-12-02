import gzip
import json
from collections import Counter
from dataclasses import replace

import yaml

from physopt.experiments.n1_valley import batch, heldout_loss


def test_registered_loss_grid_is_disjoint_and_has_fixed_cost():
    (arm,) = yaml.safe_load(heldout_loss.MANIFEST.read_text())["arms"]
    cfg = arm["config"]
    cases = [x for x in batch.instances(arm["split"]) if x.family in cfg["families"]]
    assert Counter(x.family for x in cases) == {"weak": 20, "strong": 20}
    assert len({x.structure_seed for x in cases}) == 40
    assert not {x.structure_seed for x in cases} & {
        x.structure_seed for x in batch.instances("development")
    }
    assert {x.cell.steps for x in cases} == {512, 1024}
    for x in cases:
        cost = batch.cost_plan(x, cfg["calibration_draws"])
        assert cost["deployment_total_gradient_samples"] == (512 + x.cell.steps) * 6
        assert all(
            c["gradient_samples"] == cost["deployment_total_gradient_samples"]
            for c in cost["controls"].values()
        )


def test_loss_arm_replays_metrics_from_development_substitutes(tmp_path, monkeypatch):
    manifest = yaml.safe_load(heldout_loss.MANIFEST.read_text())
    (arm,) = manifest["arms"]
    # Substitute five development structures; the real argument and family selectors still run.
    cases = tuple(
        replace(x, cell=replace(x.cell, steps=8, fast_dim=4))
        for x in batch.instances("development")
    )

    def fixture_instances(split):
        assert split == "holdout"
        return cases

    monkeypatch.setattr(batch, "instances", fixture_instances)
    arm["config"].update(instances_per_family=1, label_repeats=8, bootstrap_draws=40)
    outdir = tmp_path / "cpu"
    result = heldout_loss.run(arm, outdir)
    assert result == json.loads((outdir / "summary.json").read_text())
    metrics = result["metrics"]
    assert set(metrics) == set(manifest["metrics"])
    assert metrics["completed_structures"] == metrics["calibrated_structures"] == 2
    expected = Counter()
    for raw in outdir.glob("*.gz"):
        with gzip.open(raw, "rt") as stream:
            row = json.load(stream)
        assert row["instance"]["family"] in ("weak", "strong")
        assert row["completed_cost"]["third_validation_gradient_samples"] == 0
        assert row["completed_cost"]["extra_exact_noiseless_gradient_evaluations"] == 0
        assert "third_temperature" not in row
        for mode, data in row["modes"].items():
            assert len(data["prediction_repeats"]) == 2 and len(data["label_repeats"]) == 8
            assert data["mechanism"]["status"] == "unmeasured"
            observed = data["label"]["primary"]["status"]
            expected[mode] += (
                observed in ("negative", "positive")
                and observed == data["prediction"]["primary"]["sign"]
            )
    for mode in ("shared", "independent"):
        summary = result["by_noise_mode"][mode]
        assert summary["positive_sign"]["denominator"] == 2
        assert metrics[mode + "_correct"] == expected[mode]
        assert metrics[mode + "_strengths_at_5pct"] == sum(
            family["excess_loss"]["status"] == "supports_5_percent"
            for family in summary["families"].values()
        )
