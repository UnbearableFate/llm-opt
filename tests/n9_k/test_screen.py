import json
import sys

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
    ordered = dict(persistent=0.80, common_gain=0.80, instantaneous=0.82, rms_norm=1, identity_retention=1)
    null = dict(persistent=0.2, common_gain=0.2, instantaneous=0.45, rms_norm=1, identity_retention=1/16)
    assert screen.label_windows(ordered, ordered, 16) == "ordered"
    assert screen.label_windows(null, null, 16) == "disordered"
    assert screen.label_windows(null, ordered, 16) == "unresolved"
    assert screen.label_windows(null, dict(null, rms_norm=2), 16) == "unresolved"
    jitter = dict(null, instantaneous=0.8)
    assert screen.label_windows(jitter, jitter, 16) == "unresolved"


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


def test_attenuated_but_locked_prototypes_do_not_supply_disordered_endpoint():
    toy = screen.GaussianMixture(16)
    radius = np.linalg.norm(toy.centers[0])
    shift = radius * np.sqrt(0.52**-2 - 1) / np.sqrt(16)
    observations = [screen.Simulation(toy, seed=0, weights=toy.centers + sign * shift).observe()
                    for sign in (1, -1)]
    probes = observations * 4
    result = screen.classify_late_probes(probes, probes)
    assert result["late"]["instantaneous"] == pytest.approx(0.52)
    assert result["late"]["identity_retention"] == 1
    assert result["label"] == "unresolved"
    exchanged = [screen.Simulation(toy, seed=0, weights=np.roll(toy.centers, i, axis=0) + shift)
                 .observe() for i in range(8)]
    result = screen.classify_late_probes(exchanged, exchanged)
    assert result["late"]["instantaneous"] == pytest.approx(0.52)
    assert result["late"]["identity_retention"] == 0
    assert result["label"] == "disordered"


def test_switching_teachers_between_windows_cannot_supply_ordered_endpoint():
    toy = screen.Committee(16, 16)
    aligned = screen.Simulation(toy, seed=0, weights=np.eye(16)).observe()
    shifted = screen.Simulation(toy, seed=0, weights=np.roll(np.eye(16), 1, axis=1)).observe()
    result = screen.classify_late_probes([aligned] * 8, [shifted] * 8)
    for phase in ("early", "late"):
        assert result[phase]["persistent"] == pytest.approx(15 / 16)
    assert result["label"] == "unresolved"
    assert screen.classify_late_probes([aligned] * 8, [aligned] * 8)["label"] == "ordered"


def test_partial_teacher_exchange_detects_common_assignment_drift():
    toy = screen.Committee(16, 16)
    weights = np.eye(16)
    aligned = screen.Simulation(toy, seed=0, weights=weights).observe()
    weights[:4] = np.roll(weights[:4], 1, axis=0)
    exchanged = screen.Simulation(toy, seed=0, weights=weights).observe()
    result = screen.classify_late_probes([aligned] * 8, [aligned] * 2 + [exchanged] * 6)
    assert result["early"]["common_gain"] == pytest.approx(0.9375)
    assert result["late"]["common_gain"] == pytest.approx(0.75)
    assert result["early"]["persistent"] - result["late"]["persistent"] == pytest.approx(0.0625)
    assert result["label"] == "unresolved"


def test_short_registered_grid_and_pool(tmp_path, monkeypatch, capsys):
    manifest = yaml.safe_load(screen.MANIFEST.read_text())
    for arm in manifest["arms"]:
        arm["config"]["steps"] = 32
    test_manifest = tmp_path / "arms.yaml"
    test_manifest.write_text(yaml.safe_dump(manifest))
    monkeypatch.setattr(screen, "MANIFEST", test_manifest)
    result_paths = []
    for arm in manifest["arms"]:
        for seed in arm["seeds"]:
            root = tmp_path / f"{arm['name']}-{seed}"
            monkeypatch.setattr(sys, "argv", ["screen", "run", "--arm", arm["name"], "--seed",
                                              str(seed), "--out", str(root)])
            screen.main()
            path = root / "screen.json"
            result_paths.append(str(path))
            result = json.loads(path.read_text())
            assert result["config"] == arm["config"]
            assert [row["eta"] for row in result["settings"]] == arm["config"]["etas"]
            assert sum(result["metrics"].values()) == 7
            for index, row in enumerate(result["settings"]):
                assert set(row["starts"]) == set(screen.STARTS)
                for start in screen.STARTS:
                    with np.load(root / f"eta{index}-{start}.npz") as data:
                        assert data["finite"].all()
                        np.testing.assert_array_equal(data["step"], np.arange(33))
                        assert data["responses"].shape == (33, 16, 16)
                        np.testing.assert_allclose(row["starts"][start]["late"]["persistent"],
                                                   screen._gain(data["responses"][25:].mean(axis=0)))
    monkeypatch.setattr(sys, "argv", ["screen", "pool", *result_paths])
    screen.main()
    pooled = json.loads(capsys.readouterr().out)
    assert set(pooled) == {"committee", "mixture"}
    for arm in manifest["arms"]:
        assert pooled[arm["name"]]["etas"] == arm["config"]["etas"]
        assert len(pooled[arm["name"]]["labels"]) == 7
