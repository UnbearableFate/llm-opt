from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from physopt.experiments.n1_valley import __main__ as cli
from physopt.experiments.n1_valley import batch, batch_report
from physopt.experiments.n1_valley.batch_diagnostics import (
    calibrate,
    curve,
    excess_statistics,
    prediction,
)
from physopt.experiments.n1_valley.diagnostics import LabelPolicy, label
from physopt.experiments.n1_valley.model import ETA, Valley
from physopt.experiments.n1_valley.simulation import Replicate, Seed


def _dev(family):
    instance = next(i for i in batch.instances("development") if i.family == family)
    return batch.resize(instance, 4, 8)


def test_batch_plan_has_disjoint_instances_and_metadata_only(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("holdout planning attempted to construct a valley or run a simulation")

    monkeypatch.setattr(batch_report, "Valley", forbidden)
    monkeypatch.setattr(batch_report, "run_instance", forbidden)
    plan = cli._batch_output(
        SimpleNamespace(
            command="batch-plan",
            split="holdout",
            label_repeats=16,
            mechanism_repeats=16,
            calibration_draws=128,
        )
    )
    assert Counter(item["family"] for item in plan["configs"]) == dict.fromkeys(batch.FAMILIES, 20)
    seeds = {item["structure_seed"] for item in plan["configs"]}
    assert len(seeds) == 100
    assert not seeds & {inst.structure_seed for inst in batch.instances("development")}
    assert all(item["batch_sizes"] == (4, 2, 1) for item in plan["configs"])
    for family in ("weak", "strong"):
        cells = [row for row in plan["configs"] if row["family"] == family]
        assert {row["anisotropic"] for row in cells} == {True, False}
        assert {row["cell"]["steps"] for row in cells} == {512, 1024}
        assert {row["cell"]["cubic"] > 0 for row in cells if row["cell"]["steps"] == 512} == {
            True,
            False,
        }
    with pytest.raises(ValueError, match="development only"):
        batch.resize(batch.instances("holdout")[0], 4, 8)


def test_batch_shared_prefix_covariance_and_anisotropy():
    instance = _dev("weak")
    seed = Seed(71, "prediction", 0)
    cold, hot, third = batch.batch_noise(instance, seed, (16384,) * 3, True)
    expectation = batch.noise_scale(instance)
    for which, b in zip((cold, hot, third), (4, 2, 1), strict=True):
        np.testing.assert_allclose(which.std(axis=0), expectation / np.sqrt(b), rtol=0.03)
    assert third.std(axis=0)[-1] / third.std(axis=0)[0] == pytest.approx(4, rel=0.04)
    assert np.mean(cold * hot / expectation**2) == pytest.approx(1 / 4, abs=0.005)
    assert np.mean(cold * third / expectation**2) == pytest.approx(1 / 4, abs=0.005)
    assert np.mean(hot * third / expectation**2) == pytest.approx(1 / 2, abs=0.01)
    independent_c, independent_h, independent_q = batch.batch_noise(
        instance, seed, (16384,) * 3, False
    )
    for a, b in ((independent_c, independent_h), (independent_h, independent_q)):
        assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.03


def test_calibration_uses_update_variance_and_rejects_zero_noise():
    instance = _dev("strong")
    valley = Valley(instance.cell, instance.structure_seed)
    result = calibrate(instance, valley, 127, 4096, 2, 0.6)
    assert result["status"] == "calibrated"
    assert result["c"] == pytest.approx(2.0, rel=0.12)
    assert result["ratio"]["interval"][0] > 1
    assert result["cold"]["trace"] == pytest.approx(
        ETA**2 * np.sum(batch.noise_scale(instance) ** 2) / 4, rel=0.08
    )
    assert result["relative_covariance_residual"] < 0.6
    none = replace(instance, cell=replace(instance.cell, sigma=0))
    rejected = calibrate(none, Valley(none.cell, none.structure_seed), 127, 32, 2, 0.6)
    assert rejected["status"] == "unidentifiable_ratio"
    assert rejected["c"] is None
    assert rejected["cold"]["trace"] == 0


def test_fixed_eta_cost_covariance_and_shared_tail(monkeypatch):
    instance = _dev("strong")
    valley = Valley(instance.cell, instance.structure_seed)
    costs = batch.cost_plan(instance, 16)
    total = costs["deployment_total_gradient_samples"]
    assert costs["calibration_gradient_samples"] == 16 * (4 + 2)
    assert costs["deployed_pair_gradient_samples"] == instance.cell.steps * (4 + 2)
    assert costs["deployment_branch_tail"] == [5, 8]
    assert all(row["gradient_samples"] == total for row in costs["controls"].values())
    assert costs["third_point_calibration_gradient_samples"] == 16
    assert "third" not in costs["controls"]
    assert batch_report.bill(costs, 5, 6, 2)["total_stochastic_gradient_samples"] == (
        costs["calibration_gradient_samples"]
        + 2 * 7 * costs["unique_gradient_samples_per_prediction_or_label_repeat"]
        + 2 * 6 * costs["mechanism_fit_gradient_samples_per_repeat"]
        + 2 * 6 * costs["third_point_trajectory_gradient_samples_per_repeat"]
        + costs["third_point_calibration_gradient_samples"]
    )

    c = 1.75
    count = 0
    gradient = valley.gradient

    def recorded(points):
        nonlocal count
        count += 1
        return gradient(points)

    monkeypatch.setattr(valley, "gradient", recorded)
    repeats = batch.simulate(
        instance, valley, [Seed(91, "prediction", i) for i in range(2)], True, c, costs
    )
    assert count == costs["unique_gradient_steps_per_prediction_or_label_repeat"]
    h, k = -1 / (c - 1), c / (c - 1)
    for repeat in repeats:
        arms = repeat.positions
        cold, hot = arms["cold_branch"], arms["hot_branch"]
        assert cold[-1] == pytest.approx(hot[-1])
        np.testing.assert_allclose(arms["extrapolate"], k * cold + h * hot)
        for arm in ("random_direction", "trajectory_direction"):
            assert np.linalg.norm(arms[arm] - cold) == pytest.approx(
                np.linalg.norm(arms["extrapolate"] - cold)
            )
    estimate = prediction(repeats, valley, h, k)
    var = {arm: terms["quadratic_variance"] for arm, terms in estimate["arms"].items()}
    assert var["extrapolate"] == pytest.approx(
        h * h * var["hot_branch"]
        + k * k * var["cold_branch"]
        + estimate["cross_contribution_to_extrapolate_variance"]
    )


def test_third_point_evaluates_frozen_line_and_negative_direction():
    instance = _dev("strong")
    valley = Valley(instance.cell, instance.structure_seed)
    ref = valley.reference()
    num = 8
    offset = np.r_[np.linalg.solve(valley.transform, np.array([0.01, 0, 0, 0])), 0]
    c, h, q = (np.repeat((ref + k * offset)[None, :], num, axis=0) for k in (1, 2, 4))
    calibration = {"c": 2.0, "ratio": {"interval": [1.95, 2.05]}}
    validation = {"ratio_to_cold": {"value": 4.0, "interval": [3.9, 4.1]}}
    passed = curve(valley, ref, c, h, q, calibration, validation, False, 2.0, 0)
    assert passed["status"] == "passed"
    assert passed["slope"] == pytest.approx(1)
    assert passed["third_relative_residual"] == pytest.approx(0, abs=1e-12)
    corrupted = curve(valley, ref, c, h, q + 3 * offset, calibration, validation, False, 2.0, 0)
    assert corrupted["reason"] == "curve"
    assert corrupted["slope"] == passed["slope"]
    np.testing.assert_array_equal(corrupted["third_predicted_bias"], passed["third_predicted_bias"])
    reversed_direction = curve(valley, ref, c, h, q, calibration, validation, True, 2.0, 0)
    assert reversed_direction["reason"] == "wrong_direction"
    zero = np.repeat(ref[None, :], num, axis=0)
    equivalent = curve(valley, ref, zero, zero, zero, calibration, validation, False, 2.0, 0)
    assert equivalent["status"] == "rejected" and equivalent["reason"] == "zero_bias"
    noisy = np.tile(np.stack([ref + offset, ref - offset]), (num // 2, 1))
    noisy[: num // 2] = ref + offset  # Identifiable fitting direction, inconclusive validation.
    unresolved = curve(valley, ref, noisy, noisy, zero, calibration, validation, False, 2.0, 0.001)
    assert unresolved["status"] == "insufficient" and unresolved["reason"] == "unresolved_bias"
    assert unresolved["bias_norm_intervals"]["cold"][1] > 0.001


def test_prediction_order_and_seed_separation(monkeypatch):
    instance = _dev("strong")
    seen = []

    def simulate(inst, valley, seeds, shared, c, costs):
        seen.append(seeds[0].domain)
        return [
            Replicate(
                seed,
                {
                    arm: valley.reference().copy()
                    for arm in (*batch.CONTROLS, "hot_branch", "cold_branch", "extrapolate")
                },
            )
            for seed in seeds
        ]

    def third_temperature(*args):
        seen.append("third_calibration")
        return {"ratio_to_cold": None}

    def branch_means(inst, valley, seeds, shared, *, third_only=False):
        seen.append(seeds[0].domain)
        points = np.repeat(valley.reference()[None, :], len(seeds), axis=0)
        return (points,) if third_only else (points, points)

    monkeypatch.setattr(batch, "simulate", simulate)
    monkeypatch.setattr(batch, "branch_means", branch_means)
    monkeypatch.setattr(
        batch_report,
        "calibrate",
        lambda *a: {
            "c": 2.0,
            "status": "calibrated",
            "ratio": {"interval": [1.95, 2.05]},
        },
    )
    monkeypatch.setattr(batch_report, "third_temperature", third_temperature)
    kwargs = {
        "prediction_seed": 1,
        "label_seed": 2,
        "calibration_seed": 3,
        "mechanism_seed": 4,
        "third_seed": 5,
        "label_n": 2,
        "mechanism_n": 4,
        "calibration_draws": 8,
        "shape_limit": 2,
        "bias_tolerance": 0,
        "label_policy": LabelPolicy(2, 2, 0),
    }
    first = batch_report.run_instance(instance, **kwargs)
    assert seen == [
        "prediction",
        "prediction",
        "label",
        "label",
        "third_calibration",
        "mechanism",
        "third_point",
        "mechanism",
        "third_point",
    ]
    second = batch_report.run_instance(instance, **(kwargs | {"label_seed": 8, "third_seed": 9}))
    for mode in batch_report.MODES:
        assert first["modes"][mode]["prediction"] == second["modes"][mode]["prediction"]
        assert (
            first["modes"][mode]["prediction_repeats"]
            == second["modes"][mode]["prediction_repeats"]
        )


def test_bootstrap_resamples_instance_pairs_and_preserves_missing_denominator():
    known = tuple(
        instance
        for instance in batch.instances("development")
        if instance.family in ("weak", "strong", "no_noise")
    )
    results = {}
    for instance in known:
        record = {
            "prediction": {"primary": {"sign": "positive"}},
            "label": {
                "primary": {
                    "gain": 1.0 if instance.family == "strong" else 0.2,
                    "status": "positive",
                },
                "excess_loss": {
                    "denominator": 10.0,
                    "denominator_interval": [10.0, 10.0],
                    "interval": [0.5, 0.5] if instance.family == "strong" else [-0.3, -0.3],
                    "status": "positive",
                },
            },
            "mechanism": {"status": "passed", "reason": "linear_response"},
        }
        if instance.family == "no_noise":
            record = {
                "prediction": {"primary": {"sign": "insufficient"}},
                "label": {
                    "primary": {"status": "insufficient"},
                    "excess_loss": {"status": "insufficient"},
                },
                "mechanism": {"status": "insufficient", "reason": "unidentifiable_ratio"},
            }
        results[instance.cell.id] = {"modes": dict.fromkeys(batch_report.MODES, record)}
    policy = LabelPolicy(2, 2, 0)
    full = batch_report.summarize_instances(known, results, 7, 64, 0.95, policy)
    report = full["shared"]
    assert report["positive_sign"]["denominator"] == 2
    assert report["positive_sign"]["bootstrap_interval"] == [1, 1]
    assert report["strengths_supporting_5_percent"] == [1.2]
    assert report["families"]["strong"]["excess_loss"]["interval"] == [0.1, 0.1]
    assert report["families"]["no_noise"]["correct_rejections"] == 1

    del results[known[0].cell.id]
    partial = batch_report.summarize_instances(known, results, 7, 64, 0.95, policy)["shared"]
    assert partial["positive_sign"]["accuracy_all_planned"] == 0.5
    assert partial["positive_sign"]["bootstrap_interval"] is None
    assert partial["families"]["weak"]["excess_loss"]["status"] == "insufficient"


def test_third_point_orthogonal_noise_and_temperature_uncertainty():
    instance = _dev("strong")
    valley = Valley(instance.cell, instance.structure_seed)
    ref = valley.reference()
    axis = np.r_[np.linalg.solve(valley.transform, [0.01, 0, 0, 0]), 0]
    orthogonal = np.r_[np.linalg.solve(valley.transform, [0, 0.03, 0, 0]), 0]
    c, h, q = (np.repeat((ref + k * axis)[None, :], 8, axis=0) for k in (1, 2, 4))
    calibration = {"c": 2.0, "ratio": {"interval": [1.95, 2.05]}}
    validation = {"ratio_to_cold": {"value": 4.0, "interval": [3.9, 4.1]}}
    for n_positive in (5, 6):
        third = q.copy()
        third[:n_positive] += orthogonal
        third[n_positive:] -= orthogonal
        result = curve(valley, ref, c, h, third, calibration, validation, False, 2.0, 0)
        assert result["slope"] == pytest.approx(1)
        assert (result["third_relative_residual"] < 0.2) == (n_positive == 5)
        low, high = result["third_relative_residual_interval"]
        assert low < 0.2 < high
        assert result["reason"] == "unresolved_curve_threshold"
    wide_c = {"c": 2.0, "ratio": {"interval": [1.35, 2.5]}}
    uncertain = curve(valley, ref, c, h, q, wide_c, validation, False, 2.0, 0)
    assert uncertain["slope_interval"][1] > 1.3
    assert uncertain["reason"] == "unresolved_curve_threshold"


def test_near_tied_controls_propagate_paired_label_uncertainty():
    policy = LabelPolicy(8, 2.0, 0)
    rng = np.random.Generator(np.random.PCG64(17))
    simulated = {}
    for i, draws in enumerate(rng.choice([-0.12, 0.12], size=(20, 8))):
        rows = []
        for j, epsilon in enumerate(draws):
            losses = dict.fromkeys(batch.CONTROLS, 1.5)
            losses.update(cold_tail=1 + epsilon, hot_tail=1 - epsilon, extrapolate=0.94)
            rows.append((Seed(i, "label", j), losses))
        stats = label(rows, policy, controls=batch.CONTROLS, cooldowns=batch.COOLDOWNS)
        stats["excess_loss"] = excess_statistics(rows, stats, policy)
        simulated[str(i)] = {
            "label": stats,
            "prediction": {"primary": {"sign": "positive"}},
            "mechanism": {"status": "passed", "reason": "linear_response"},
        }

    resampled = rng.integers(20, size=(2048, 20))
    result = batch_report._instance_summary(
        list(simulated), simulated, "positive", resampled, 0.95, policy
    )
    excess = result["excess_loss"]
    assert excess["relative_reduction"] < 0.05
    assert excess["interval"][0] < 0.05
    assert excess["interval"][1] > 0.06
    assert excess["status"] == "indistinguishable"


def test_unresolved_harmonic_bias_is_not_counted_as_a_rejection():
    records = {
        cell: {
            "mechanism": {"status": status, "reason": reason},
            "label": {"primary": {"status": "insufficient"}},
            "prediction": {"primary": {"sign": "insufficient"}},
        }
        for cell, status, reason in (
            ("a", "rejected", "zero_bias"),
            ("b", "insufficient", "unresolved_bias"),
        )
    }
    report = batch_report._instance_summary(
        list(records), records, "zero_bias", np.array([[0, 1], [0, 1]]), 0.95, LabelPolicy(2, 2, 0)
    )
    assert report["planned_instances"] == 2
    assert report["correct_rejections"] == 1
    assert report["mechanism_reason_counts"] == {"zero_bias": 1, "unresolved_bias": 1}
