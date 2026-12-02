from dataclasses import replace

import numpy as np
import pytest

from physopt.experiments.n1_valley import batch, mechanism
from physopt.experiments.n1_valley.mechanism import CurveSampling
from physopt.experiments.n1_valley.model import ETA, SLOW_CURVATURE, Valley


def _valley(family, steps):
    instance = next(item for item in batch.instances("development") if item.family == family)
    instance = batch.resize(instance, 4, steps)
    return instance, Valley(instance.cell, instance.structure_seed)


def _measure(instance, valley, sampling, *, shared=True):
    return mechanism.measure_curve(
        instance,
        valley,
        mechanism.noiseless_tail(valley),
        {"c": 2.0, "ratio": {"interval": [1.95, 2.05]}},
        {"ratio_to_cold": {"value": 4.0, "interval": [3.9, 4.1]}},
        sampling,
        shared=shared,
        critical=2.0,
        bias_tolerance=1e-12,
    )


@pytest.mark.parametrize("shared", [False, True])
def test_harmonic_pairs_equal_the_noiseless_tail_from_a_displaced_fork(shared):
    instance, valley = _valley("harmonic", 32)
    sampling = CurveSampling(9, True, 371, 551, max_paths=7)
    measured = _measure(instance, valley, sampling, shared=shared)
    powers = np.arange(17, 33)[:, None]
    rates = 1 - ETA * np.r_[valley.curvatures, SLOW_CURVATURE]
    expected = valley.fork * (rates**powers).mean(axis=0)
    assert np.linalg.norm(expected[:-1]) > 0.05
    for rows in measured["block_tail_means"].values():
        rows = np.array(rows)
        np.testing.assert_allclose(rows, np.broadcast_to(expected, rows.shape), rtol=0, atol=1e-14)
    assert measured["curve"]["reason"] == "zero_bias"


def test_nonlinear_pairs_retain_the_two_step_even_response():
    instance, _ = _valley("strong", 2)
    cell = replace(instance.cell, sigma=0.1)
    instance = replace(instance, cell=cell)
    valley = Valley(cell, instance.structure_seed)
    sampling = CurveSampling(8, True, 61, 172)
    measured = _measure(instance, valley, sampling)
    initial = valley.transform @ valley.fork[:-1]
    rates = ETA * (valley.transform @ valley.transform.T)
    noiseless_step1 = initial - rates @ (
        initial + cell.cubic * initial**2 + cell.quartic * initial**3
    )
    for name, rows in measured["block_tail_means"].items():
        third = name == "third"
        lengths = (0, 0, 2) if third else (2, 2, 0)
        point = mechanism.POINTS.index(name)
        seeds = (sampling.seed(i, third) for i in range(sampling.blocks))
        innovations = np.stack(
            [batch.batch_noise(instance, seed, lengths, True)[point][0] for seed in seeds]
        )
        displacement = ETA * innovations @ valley.transform.T
        assert np.max(np.abs(noiseless_step1) + np.abs(displacement)) < 0.5
        # Half the two cubic-gradient evaluations at z ± delta, minus the gradient at z.
        expected = -((cell.cubic + 3 * cell.quartic * noiseless_step1) * displacement**2) @ rates
        observed = (np.array(rows)[:, :-1] - measured["noiseless_tail"][:-1]) @ valley.transform.T
        assert np.linalg.norm(expected) > 1e-6
        np.testing.assert_allclose(observed, expected, rtol=2e-9, atol=1e-16)


@pytest.mark.parametrize("shared", [False, True])
def test_each_antithetic_leg_preserves_the_original_noise_law(monkeypatch, shared):
    steps = 8192
    instance, valley = _valley("weak", steps)
    sampling = CurveSampling(4, True, 71, 187)
    actual = []

    def record(_valley, draws, _rates):
        actual.append(draws.copy())
        return np.zeros((steps + 1, draws.shape[1], valley.cell.fast_dim + 1))

    monkeypatch.setattr(batch, "_path", record)
    fit_seed = sampling.seed(0, False)
    third_seed = sampling.seed(0, True)
    batch.branch_means(instance, valley, [fit_seed], shared, antithetic=True)
    batch.branch_means(instance, valley, [third_seed], shared, third_only=True, antithetic=True)
    scale = batch.noise_scale(instance)
    for draws, size in zip(actual, batch.batch_sizes(instance.cell), strict=True):
        np.testing.assert_array_equal(draws[:, 0], -draws[:, 1])
        np.testing.assert_allclose(
            draws.std(axis=0), np.tile(scale / np.sqrt(size), (2, 1)), rtol=0.03
        )
    expected_cross = 0.25 if shared else 0
    for leg in range(2):
        covariance = np.mean(actual[0][:, leg] * actual[1][:, leg] / scale**2)
        assert covariance == pytest.approx(expected_cross, abs=0.008)


def test_equal_path_cost_and_bounded_chunking(monkeypatch):
    instance, valley = _valley("strong", 24)
    reference = mechanism.noiseless_tail(valley)
    calibration = {"c": 2.0, "ratio": {"interval": [1.9, 2.1]}}
    validation = {"ratio_to_cold": {"value": 4.0, "interval": [3.8, 4.2]}}
    gradient = valley.gradient
    updates = []

    def record(points):
        updates.append(len(points))
        return gradient(points)

    monkeypatch.setattr(valley, "gradient", record)
    pair = CurveSampling(10, True, 11, 82, max_paths=7)
    iid = CurveSampling(20, False, 11, 82, max_paths=7)
    results = []
    for sampling in (pair, iid, replace(pair, max_paths=2)):
        updates.clear()
        result = mechanism.measure_curve(
            instance,
            valley,
            reference,
            calibration,
            validation,
            sampling,
            shared=True,
            critical=2,
            bias_tolerance=0,
        )
        assert sum(updates) == result["path_cost"]["updates"] == 3 * 20 * instance.cell.steps
        assert max(updates) == result["peak_paths_per_batch"] <= sampling.max_paths
        assert result["path_cost"]["gradient_samples"] == 7 * 20 * instance.cell.steps
        assert [result["path_cost"]["points"][point]["paths"] for point in mechanism.POINTS] == [
            20
        ] * 3
        results.append(result)
    for point in mechanism.POINTS:
        np.testing.assert_allclose(
            results[0]["block_tail_means"][point],
            results[2]["block_tail_means"][point],
            rtol=0,
            atol=2e-14,
        )
    assert (
        results[0]["first_block_seed_entropy"]["fit"]
        != results[1]["first_block_seed_entropy"]["fit"]
    )


def test_fit_projections_and_third_errors_use_disjoint_block_rows():
    instance, valley = _valley("strong", 128)
    sampling = CurveSampling(12, True, 923, 322)
    measured = _measure(instance, valley, sampling)
    changed_third = _measure(instance, valley, replace(sampling, third_root=105))
    changed_fit = _measure(instance, valley, replace(sampling, fit_root=728))
    rows = measured["block_tail_means"]
    for name in ("cold", "hot"):
        assert rows[name] == changed_third["block_tail_means"][name]
        assert rows[name] != changed_fit["block_tail_means"][name]
    assert rows["third"] != changed_third["block_tail_means"]["third"]
    assert rows["third"] == changed_fit["block_tail_means"]["third"]
    assert (
        measured["first_block_seed_entropy"]["fit"] != measured["first_block_seed_entropy"]["third"]
    )

    curve = measured["curve"]
    split = sampling.blocks // 2
    modes = {
        name: (np.array(samples)[:, :-1] - measured["noiseless_tail"][:-1]) @ valley.transform.T
        for name, samples in rows.items()
    }
    direction = modes["cold"][:split].mean(axis=0)
    direction /= np.linalg.norm(direction)
    np.testing.assert_allclose(curve["direction"], direction)
    np.testing.assert_array_equal(curve["direction"], changed_third["curve"]["direction"])
    for name, samples in modes.items():
        use = samples if name == "third" else samples[split:]
        errors = measured["curve_mean_errors"][name]
        assert errors["independent_blocks"] == len(use)
        np.testing.assert_allclose(
            errors["coordinate_se"], use.std(axis=0, ddof=1) / np.sqrt(len(use))
        )
        projected = use @ direction
        assert curve[f"{name}_projected"]["gain"] == pytest.approx(projected.mean())
        assert curve[f"{name}_projected"]["paired_se"] == pytest.approx(
            projected.std(ddof=1) / np.sqrt(len(use))
        )
    difference = (modes["hot"][split:] - modes["cold"][split:]) @ direction
    assert curve["hot_minus_cold_projected"]["paired_se"] == pytest.approx(
        difference.std(ddof=1) / np.sqrt(len(difference))
    )
    assert curve["slope"] == changed_third["curve"]["slope"]


def test_unidentifiable_calibration_stops_before_curve_sampling(monkeypatch):
    instance, valley = _valley("no_noise", 16)
    monkeypatch.setattr(batch, "branch_means", lambda *_a, **_k: pytest.fail("sampled a curve"))
    report = mechanism.measure_curve(
        instance,
        valley,
        mechanism.noiseless_tail(valley),
        {"c": None, "status": "unidentifiable_ratio"},
        {},
        CurveSampling(4, True, 31, 41),
        shared=True,
        critical=2,
        bias_tolerance=0,
    )
    assert report["curve"] == {"status": "insufficient", "reason": "unidentifiable_ratio"}
