"""Check the registered scale using development trajectories only."""

import gzip
import json
from collections import Counter

import numpy as np
import pytest
import yaml

from physopt.experiments.n1_valley import batch, heldout_curve
from physopt.experiments.n1_valley.batch_diagnostics import curve
from physopt.experiments.n1_valley.model import Valley


def test_registered_frames_and_run_budget():
    arms = yaml.safe_load(heldout_curve.MANIFEST.read_text())["arms"]
    planned = batch.instances("holdout")
    assert len({i.structure_seed for i in planned}) == 100
    assert Counter(x.family for x in planned) == dict.fromkeys(heldout_curve.EXPECTED, 20)
    assert {a["name"] for a in arms} == set(heldout_curve.EXPECTED)
    assert not {i.structure_seed for i in planned} & {
        i.structure_seed for i in batch.instances("development")
    }
    for arm in arms:
        cfg = arm["config"]
        assert cfg["family"] == arm["name"] and arm["seeds"] == [72]
        assert cfg["instances"] == 20 and cfg["blocks"] == cfg["calibration_draws"] == 8192
        for i in (x for x in planned if x.family == arm["name"]):
            assert i.cell.fast_dim == 64 and i.cell.steps in (512, 1024)


@pytest.mark.parametrize(
    ("family", "blocks", "expected"),
    [
        ("strong", 8192, ("passed", "linear_response")),
        ("no_noise", 8192, ("insufficient", "unidentifiable_ratio")),
        ("weak", 256, ("passed", "linear_response")),
        ("harmonic", 256, ("rejected", "zero_bias")),
        ("reversed", 256, ("rejected", "wrong_direction")),
    ],
)
def test_development_arm_records(family, blocks, expected, tmp_path, monkeypatch):
    manifest = yaml.safe_load(heldout_curve.MANIFEST.read_text())
    arm = next(a for a in manifest["arms"] if a["name"] == family)
    instance = batch.resize(
        next(i for i in batch.instances("development") if i.family == family), 64, 512
    )

    def development_only(split):
        assert split == "development"
        return [instance]

    monkeypatch.setattr(batch, "instances", development_only)
    arm["split"] = "development"
    arm["config"].update(instances=1, blocks=blocks)
    out = tmp_path / "results"
    result = heldout_curve.run(arm, out)
    assert result == json.loads((out / "summary.json").read_text())
    assert result["metrics"].keys() == set(manifest["metrics"])
    assert result["metrics"]["completed_instances"] == 1
    cell_id = instance.cell.id
    with gzip.open(out / f"{cell_id}.json.gz", "rt") as stream:
        header = json.load(stream)
    assert header["instance"]["family"] == family
    assert header["instance"]["cell"]["id"] == cell_id
    assert header["calibration_update_draws"] == 3 * 8192
    for mode in ("shared", "independent"):
        with gzip.open(out / f"{cell_id}-{mode}.json.gz", "rt") as stream:
            row = json.load(stream)
        assert row["id"] == cell_id and row["shared_noise"] == (mode == "shared")
        if family == "no_noise":
            assert result["metrics"][mode + "_expected"] == 1
            assert row["curve"] == {"status": "insufficient", "reason": "unidentifiable_ratio"}
            assert "block_file" not in row
        else:
            assert result["metrics"]["calibrated_instances"] == 1
            assert row["path_cost"]["updates"] == 3 * blocks * 2 * 512
            assert row["curve_mean_errors"]["hot"]["independent_blocks"] == blocks // 2
            assert row["curve_mean_errors"]["third"]["independent_blocks"] == blocks
            assert (
                row["first_block_seed_entropy"]["fit"] != row["first_block_seed_entropy"]["third"]
            )
            with np.load(out / row["block_file"], allow_pickle=False) as arrays:
                assert set(arrays.files) == {"cold", "hot", "third"}
                for name in arrays.files:
                    assert arrays[name].shape == (blocks, 65) and arrays[name].dtype == np.float64
                    assert np.isfinite(arrays[name]).all()
                audit = curve(
                    Valley(instance.cell, instance.structure_seed),
                    np.array(header["noiseless_tail"]),
                    arrays["cold"],
                    arrays["hot"],
                    arrays["third"],
                    header["calibration"],
                    header["validation_temperature"],
                    family == "reversed",
                    4.5,
                    0.01,
                )
                assert audit == row["curve"]
        actual = row["curve"]
        observed = (actual["status"], actual["reason"])
        if family in ("harmonic", "reversed", "no_noise"):
            assert observed == expected
        summary = result["modes"][mode]
        assert summary["expected_status_reason"] == list(expected)
        assert summary["reason_counts"] == {actual["reason"]: 1}
        assert summary["rows"] == [{"id": cell_id, **actual}]
        assert result["metrics"][mode + "_expected"] == int(observed == expected)
        assert result["metrics"][mode + "_insufficient"] == int(actual["status"] == "insufficient")
