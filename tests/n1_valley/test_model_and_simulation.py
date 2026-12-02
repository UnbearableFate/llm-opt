from dataclasses import replace

import numpy as np
import pytest

from physopt.experiments.n1_valley.model import (
    ETA,
    POLYNOMIAL_RADIUS,
    SLOW_CURVATURE,
    TAYLOR_RELATIVE_ERROR,
    Valley,
    grid,
    reduce_development,
)
from physopt.experiments.n1_valley.simulation import (
    EMA_DECAY,
    Seed,
    _path,
    cooldown_rates,
    cost_plan,
    noise,
    seed_entropy,
    simulate,
    weights,
)


@pytest.mark.parametrize("modes", [(0.21, -0.18, 0.08), (0.8, -1.2, 0.5)])
def test_gradient_hessian_and_global_stability(modes):
    cell = reduce_development(grid("development")[2], 3, 24)
    valley = Valley(cell)
    point = np.r_[np.linalg.solve(valley.transform, modes), 0.5]
    perturbations = 1e-5 * np.eye(len(point))
    delta = 2e-5
    grad_fd = (valley.loss(point + perturbations) - valley.loss(point - perturbations)) / delta
    hess_fd = (
        (valley.gradient(point + perturbations) - valley.gradient(point - perturbations)) / delta
    ).T
    np.testing.assert_allclose(valley.gradient(point), grad_fd, atol=1e-9)
    np.testing.assert_allclose(valley.hessian(point), hess_fd, atol=1e-5)

    for scale in (0, 1, 10, 1000):
        test_point = scale * point
        hessian = valley.hessian(test_point)
        relative = hessian[:-1, :-1] / np.sqrt(np.outer(valley.curvatures, valley.curvatures))
        assert np.linalg.eigvalsh(relative).min() >= 2 / 3 - 1e-12
        assert ETA * np.linalg.eigvalsh(hessian).max() <= 1
        assert valley.loss(test_point) >= 0.5 * SLOW_CURVATURE * (test_point @ test_point)


def test_reference_curvature_noiseless_drift_and_taylor_domain():
    cell = grid("development")[1]
    valley = Valley(cell)
    reference = valley.reference()
    slow_mean = (
        np.exp(-SLOW_CURVATURE * ETA * cell.steps / 2) - np.exp(-SLOW_CURVATURE * ETA * cell.steps)
    ) / (SLOW_CURVATURE * ETA * cell.steps / 2)
    assert reference[-1] == pytest.approx(slow_mean)
    np.testing.assert_allclose(valley.gradient(reference)[:-1], 0)
    assert valley.gradient(reference)[-1] > 0
    np.testing.assert_allclose(
        valley.hessian(reference),
        np.diag(np.r_[np.geomspace(0.01, 1.0, 64), SLOW_CURVATURE]),
        atol=1e-14,
    )

    point = reference.copy()
    for ratio, should_hold in ((1, True), (1.2, False)):
        modes = np.full(64, np.sign(cell.cubic) * cell.taylor_radius * ratio)
        point[:-1] = np.linalg.solve(valley.transform, modes)
        quadratic_fast = 0.5 * (modes @ modes)
        remainder = abs(float(valley.loss(point) - valley.loss(reference)) - quadratic_fast)
        assert (remainder <= quadratic_fast * (TAYLOR_RELATIVE_ERROR + 1e-12)) == should_hold
        assert valley.max_mode(point) <= POLYNOMIAL_RADIUS

    noiseless = replace(cell, sigma=0)
    same_potential = Valley(noiseless)
    np.testing.assert_array_equal(same_potential.gradient(point), valley.gradient(point))
    harmonic = Valley(replace(noiseless, cubic=0, cold_quartic=0))
    assert same_potential.loss(point) != pytest.approx(harmonic.loss(point))


def test_paired_noise_marginals_batch_scaling_and_domains():
    cell = reduce_development(grid("development")[1], 16, 256)
    seed = Seed(74, "prediction", 0)
    hot, cold, direction = noise(cell, seed)
    np.testing.assert_allclose(
        hot[: cell.steps], (cold[: 2 * cell.steps : 2] + cold[1 : 2 * cell.steps : 2]) / np.sqrt(2)
    )
    target_std = cell.sigma / np.sqrt(cell.batch)
    assert hot.std() == pytest.approx(target_std, rel=0.03)
    assert cold.std() == pytest.approx(target_std, rel=0.03)
    b4 = noise(replace(cell, batch=4 * cell.batch), seed)
    np.testing.assert_array_equal(b4[0], hot / 2)
    np.testing.assert_array_equal(b4[1], cold / 2)
    np.testing.assert_array_equal(b4[2], direction)

    independent_hot, same_cold, _ = noise(replace(cell, shared_noise=False), seed)
    np.testing.assert_array_equal(same_cold, cold)
    assert (
        abs(np.corrcoef(independent_hot[: cell.steps].ravel(), hot[: cell.steps].ravel())[0, 1])
        < 0.06
    )

    other_seeds = (Seed(74, "prediction", 1), Seed(74, "label", 0))
    assert len({tuple(seed_entropy(cell, item)) for item in (seed, *other_seeds)}) == 3
    assert all(not np.array_equal(noise(cell, item)[1], cold) for item in other_seeds)
    assert seed_entropy(grid("development")[0], seed) != seed_entropy(cell, seed)


def test_forks_controls_weights_cooldown_and_deduplicated_steps(monkeypatch):
    cell = reduce_development(grid("development")[1], 4, 8)
    valley = Valley(cell)
    n = cell.steps
    seed = Seed(1, "prediction", 0)
    calls = []
    gradient = valley.gradient

    def counted(points):
        calls.append(points.copy())
        return gradient(points)

    monkeypatch.setattr(valley, "gradient", counted)
    record = simulate(valley, [seed])[0].positions
    plan = cost_plan(cell)
    assert len(calls) == plan["executed_unique_gradient_steps_per_repeat"] == 9 * n
    for fork_step in (0, 3 * n, 6 * n):
        np.testing.assert_array_equal(calls[fork_step][0], valley.fork)

    n_samples = n * cell.batch
    assert (
        plan["paths"]["hot_branch"]["tail"]["time_interval"]
        == (plan["paths"]["cold_branch"]["tail"]["time_interval"])
    )
    assert (
        plan["paths"]["hot_branch"]["cumulative_step_size"]
        == (plan["paths"]["cold_branch"]["cumulative_step_size"])
    )
    assert plan["arms"]["hot_branch"]["gradient_samples"] == n_samples
    assert plan["arms"]["cold_branch"]["gradient_samples"] == 2 * n_samples
    for arm in set(record) - {"hot_branch", "cold_branch"}:
        assert plan["arms"][arm]["gradient_samples"] == 3 * n_samples
    assert plan["arms"]["extrapolate"]["readout"]["coefficients"] == {
        "hot_branch": -1,
        "cold_branch": 2,
    }
    assert plan["arms"]["cold_tail"]["readout"]["tail"]["first_post_update_step"] == 3 * n // 2 + 1
    assert plan["arms"]["hot_ema"]["readout"] == {"checkpoint_weights": "ema"}

    hot, cold, _ = noise(cell, seed)
    hot_path = _path(valley, hot[:, None, :], np.full(3 * n, ETA))[:, 0]
    cold_path = _path(valley, cold[:, None, :], np.full(3 * n, ETA / 2))[:, 0]
    np.testing.assert_allclose(record["hot_branch"], hot_path[n // 2 + 1 : n + 1].mean(axis=0))
    np.testing.assert_allclose(record["cold_branch"], cold_path[n + 1 : 2 * n + 1].mean(axis=0))
    np.testing.assert_allclose(record["hot_tail"], hot_path[3 * n // 2 + 1 :].mean(axis=0))
    np.testing.assert_allclose(record["cold_tail"], cold_path[3 * n // 2 + 1 :].mean(axis=0))
    c, h = record["cold_branch"], record["hot_branch"]
    np.testing.assert_array_equal(record["extrapolate"], 2 * c - h)
    for control in ("random_direction", "trajectory_direction"):
        assert np.linalg.norm(record[control] - c) == pytest.approx(np.linalg.norm(c - h))
    displacement = record["trajectory_direction"] - c
    direction = cold_path[2 * n] - c
    np.testing.assert_allclose(
        displacement, np.linalg.norm(c - h) * direction / np.linalg.norm(direction)
    )

    rates = cooldown_rates(n)
    assert rates[0] == ETA and rates[-1] == 0
    assert rates.sum() == pytest.approx(plan["arms"]["cooldown"]["cumulative_step_size"])
    cooling = _path(valley, cold[:, None, :], rates)[:, 0]
    np.testing.assert_array_equal(cooling[-1], cooling[-2])
    np.testing.assert_array_equal(record["cooldown"], cooling[-1])

    coefficients = weights(n)
    for coeff in coefficients.values():
        assert np.all(coeff >= 0) and coeff.sum() == pytest.approx(1)
    for temperature in ("hot", "cold"):
        path, eta = (hot_path, ETA) if temperature == "hot" else (cold_path, ETA / 2)
        ema = path[0].copy()
        for state in path[1:]:
            ema = EMA_DECAY * ema + (1 - EMA_DECAY) * state
        np.testing.assert_allclose(record[f"{temperature}_ema"], ema)
        wsm = path[0] + np.diff(path, axis=0).T @ (cooldown_rates(n, eta) / eta)
        np.testing.assert_allclose(record[f"{temperature}_wsm"], wsm)

    # The slow coordinate makes deterministic, monotone progress under every noise repeat.
    expected_slow = (1 - ETA * SLOW_CURVATURE) ** np.arange(3 * n + 1)
    np.testing.assert_allclose(hot_path[:, -1], expected_slow)
    second = simulate(valley, [Seed(1, "prediction", 1)])[0].positions
    assert second["hot_tail"][-1] == pytest.approx(record["hot_tail"][-1])
