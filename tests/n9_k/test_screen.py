import json

import numpy as np
import pytest
import yaml

from physopt.experiments import n9_k_screen as screen


def test_persistent_gain_distinguishes_identity_exchange():
    identity = np.eye(16)
    average = np.mean([np.roll(identity, i, axis=1) for i in range(16)], axis=0)
    assert screen._gain(identity) == pytest.approx(15 / 16)
    assert screen._gain(average) == pytest.approx(0)


def test_phase_labels_require_stationarity_and_order_beyond_jitter():
    ordered = dict(persistent=0.80, instantaneous=0.82, rms_norm=1)
    null = dict(persistent=0.2, instantaneous=0.45, rms_norm=1)
    assert screen.label_windows(ordered, ordered) == "ordered"
    assert screen.label_windows(null, null) == "disordered"
    assert screen.label_windows(null, ordered) == "unresolved"
    assert screen.label_windows(null, dict(null, rms_norm=2)) == "unresolved"
    jitter = dict(null, instantaneous=0.8)
    assert screen.label_windows(jitter, jitter) == "unresolved"


def test_pooled_bracket_requires_agreement_and_direction(tmp_path):
    arms = yaml.safe_load(screen.MANIFEST.read_text())["arms"]
    paths = []
    for arm in arms:
        for seed in arm["seeds"]:
            labels = ["ordered", "ordered", "disordered"] + ["disordered"] * 4
            if seed == arm["seeds"][1]:
                labels[1] = "unresolved"
            settings = [dict(eta=eta, label=label)
                        for eta, label in zip(arm["config"]["etas"], labels, strict=True)]
            path = tmp_path / f"{arm['name']}-{seed}.json"
            path.write_text(json.dumps(dict(arm=arm["name"], seed=seed,
                                            config=arm["config"], settings=settings)))
            paths.append(path)
    pooled = screen.pooled(paths)
    assert pooled["committee"]["bracket"] == [0.025, 0.125]
    assert pooled["committee"]["labels"][1] == "unresolved"
    assert screen.bracket([1, 2, 3], ["ordered", "disordered", "ordered"]) is None
    with pytest.raises(ValueError):
        screen.pooled(paths[:-1])
    with pytest.raises(ValueError):
        screen.pooled(paths[:-1] + [paths[0]])


@pytest.mark.parametrize("arm", yaml.safe_load(screen.MANIFEST.read_text())["arms"],
                         ids=lambda arm: arm["name"])
def test_short_trajectory_persists_late_windows(arm, tmp_path):
    config = dict(arm["config"], steps=32, etas=[0.025])
    root = tmp_path / "trial"
    screen.run_arm(arm["name"], 11, config, root)
    result = json.loads((root / "screen.json").read_text())
    assert sum(result["metrics"].values()) == 1
    assert result["settings"][0]["label"] == screen.agreement(
        [s["label"] for s in result["settings"][0]["starts"].values()])
    for start in screen.STARTS:
        with np.load(root / f"eta0-{start}.npz") as data:
            assert data["responses"].shape == (33, 16, 16)
            np.testing.assert_array_equal(data["step"], np.arange(33))
            assert data["finite"].all()
            np.testing.assert_allclose(
                result["settings"][0]["starts"][start]["late"]["persistent"],
                screen._gain(data["responses"][25:33].mean(axis=0)))
