from itertools import permutations
from math import sqrt, tanh

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from physopt.experiments.n9_k import Committee, GaussianMixture, Simulation


def test_committee_online_gradient_and_noisy_target():
    toy = Committee(k=2, n=3, output_noise=0.4)
    weights = np.array([[0.3, -0.2, 0.1], [-0.5, 0.4, -0.3]])
    rng = np.random.default_rng(92)
    reference_rng = np.random.default_rng(92)
    eta = 0.3
    for _ in range(3):
        x = reference_rng.normal(size=3)
        y = (tanh(x[0]) + tanh(x[1])) / sqrt(2) + 0.4 * reference_rng.normal()
        h0, h1 = (tanh(sum(w * x)) for w in weights)
        residual = (h0 + h1) / sqrt(2) - y
        gradient = np.array([residual * (1 - h0**2) * x, residual * (1 - h1**2) * x]) / sqrt(2)
        assert_allclose(toy.gradient(weights, x, y), gradient, atol=1e-15)

        expected = weights - eta * gradient
        toy.step(weights, rng, eta)
        assert_allclose(weights, expected, atol=1e-15)


def test_mixture_updates_one_winner_and_handles_exact_ties():
    toy = GaussianMixture(k=2)
    weights = np.array([[-1.0, 0.0], [1.0, 0.0]])
    toy.update(weights, np.array([1.0, 2.0]), eta=0.5)
    assert_array_equal(weights, [[-1.0, 0.0], [1.0, 1.0]])
    toy.update(weights, np.array([0.0, 0.5]), eta=0.5)
    assert_array_equal(weights, [[-0.5, 0.25], [1.0, 1.0]])
    toy.update(weights, np.array([2.0, 1.0]), eta=2.0)
    assert_array_equal(weights, [[-0.5, 0.25], [3.0, 1.0]])


def test_committee_generalizes_to_the_noiseless_teacher():
    toy = Committee(k=2, n=3, output_noise=10)
    state = np.eye(2, 3)[::-1]
    ordered = Simulation(toy, seed=101, weights=state)
    assert ordered.observe().generalization_error == 0
    seed, size = 24, 5
    x = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2]).normal(size=(size, 3))
    expected = sum((tanh(a) + tanh(b)) ** 2 / 2 for a, b, _ in x) / size
    zero = Simulation(toy, seed=seed, weights=np.zeros((2, 3)), eval_size=size)
    assert zero.observe().generalization_error == pytest.approx(expected)


def test_mixture_geometry_and_held_out_nearest_squared_distance():
    toy = GaussianMixture(k=3, sigma=0.4, separation=2.0)
    assert_allclose(toy.centers.sum(axis=0), 0, atol=1e-15)
    for i, j in permutations(range(3), 2):
        assert np.linalg.norm(toy.centers[i] - toy.centers[j]) == pytest.approx(2.0)
    seed, size = 12, 7
    train_rng = np.random.default_rng(seed)
    reference_rng = np.random.default_rng(seed)
    coordinate_std = 0.4 / sqrt(3)
    for _ in range(3):
        expected = toy.centers[reference_rng.integers(3)] + coordinate_std * reference_rng.normal(
            size=3
        )
        assert_array_equal(toy.sample(train_rng), expected)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2])
    x = toy.centers[rng.integers(3, size=size)] + coordinate_std * rng.normal(size=(size, 3))
    weights = toy.centers * 0.5
    expected = sum(min(sum((point - row) ** 2) for row in weights) for point in x) / size
    sim = Simulation(toy, seed=seed, weights=weights, eval_size=size)
    assert sim.observe().generalization_error == pytest.approx(expected)


@pytest.mark.parametrize("first_coordinate,defects", [(0.5, 1), (np.nextafter(0.5, 1), 0), (-1, 1)])
def test_committee_requires_strictly_positive_cosine_above_half(first_coordinate, defects):
    toy = Committee(k=1, n=4)
    obs = Simulation(toy, seed=0, weights=[[first_coordinate, 0.5, 0.5, 0.5]]).observe()
    assert obs.defect == defects


def test_mixture_includes_euclidean_boundary():
    toy = GaussianMixture(k=2, sigma=1, separation=2 * sqrt(2))
    weights = toy.centers.copy()
    weights[0, 0] += 0.5
    edge = Simulation(toy, seed=0, weights=weights).observe()
    assert edge.pair_measure[0, 0] == 0.5
    assert edge.defect == 0
    weights[0, 0] = np.nextafter(weights[0, 0], np.inf)
    outside = Simulation(toy, seed=0, weights=weights).observe()
    assert outside.pair_measure[0, 0] > 0.5
    assert outside.defect == 1


def test_committee_matching_counts_feasible_pairs_before_total_overlap():
    toy = Committee(k=2, n=3)
    weights = [[0.8, 0.6, 0], [0.55, 0.45, sqrt(1 - 0.55**2 - 0.45**2)]]
    obs = Simulation(toy, seed=0, weights=weights).observe()
    assert_allclose(obs.pair_measure, [[0.8, 0.6], [0.55, 0.45]])
    assert_array_equal(obs.specialization_assignment, [0, 1])
    assert_array_equal(obs.defect_assignment, [1, 0])
    assert obs.defect == 0


def test_mixture_matching_counts_feasible_pairs_before_total_distance():
    sep = 0.75
    toy = GaussianMixture(k=2, sigma=1, separation=sep)
    direction = (toy.centers[1] - toy.centers[0]) / sep
    perpendicular = np.roll(direction, 1) * [1, -1]
    r0, r1 = 0.49, 0.51
    projection = (r0**2 - r1**2 + sep**2) / (2 * sep)
    weights = toy.centers[0] + np.array(
        [
            0.26 * direction,
            projection * direction + sqrt(r0**2 - projection**2) * perpendicular,
        ]
    )
    obs = Simulation(toy, seed=0, weights=weights).observe()
    assert_allclose(obs.pair_measure, [[0.26, 0.49], [0.49, 0.51]])
    assert 0.26 + 0.51 < 0.49 + 0.49
    assert_array_equal(obs.defect_assignment, [1, 0])
    assert obs.defect == 0


@pytest.mark.parametrize("toy", [Committee(3, 4), GaussianMixture(3)])
def test_ordered_repeated_and_rescaled_states(toy):
    reference = np.eye(3, 4) if isinstance(toy, Committee) else toy.centers
    ordered = reference[[2, 0, 1]]
    obs = Simulation(toy, seed=0, weights=ordered).observe()
    assert obs.defect == 0
    assert obs.specialization == pytest.approx(2 / 3 if isinstance(toy, Committee) else 1)
    assert_array_equal(obs.specialization_assignment, [2, 0, 1])
    assert_array_equal(obs.defect_assignment, [2, 0, 1])

    scaled = Simulation(toy, seed=0, weights=ordered * [[0.25], [0.5], [2]]).observe()
    assert_allclose(scaled.responses, obs.responses, atol=1e-15)
    assert scaled.specialization == pytest.approx(obs.specialization)
    assert_array_equal(scaled.specialization_assignment, obs.specialization_assignment)
    assert_allclose(scaled.row_norms, obs.row_norms * [0.25, 0.5, 2])

    duplicates = np.repeat(reference[[0]], 3, axis=0) * [[0.99], [1], [1.01]]
    repeat = Simulation(toy, seed=0, weights=duplicates).observe()
    assert repeat.specialization == pytest.approx(0, abs=1e-15)
    assert repeat.defect == 2
    assert_array_equal(repeat.defect_assignment[repeat.defect_assignment >= 0], [0])
    if isinstance(toy, GaussianMixture):
        assert_array_equal(repeat.defect_assignment, [-1, 0, -1])


def test_committee_overlap_breaks_feasible_ties():
    weights = [[0.8, 0.6], [0.6, 0.8]]
    obs = Simulation(Committee(2, 2), seed=0, weights=weights).observe()
    assert_array_equal(obs.defect_assignment, [0, 1])


@pytest.mark.parametrize("toy", [Committee(3, 4), GaussianMixture(3)])
def test_forks_and_segmented_continuation_replay_without_eval_interference(toy):
    seed = 2026
    base = Simulation(toy, seed=seed, eval_size=17)
    continuous = Simulation(toy, seed=seed, eval_size=11)
    assert_array_equal(base.state, continuous.state)
    assert len(np.unique(base.state, axis=0)) == toy.k
    continuous.advance(19, eta=0.03)

    prefix = base.advance(7, eta=0.03, observe_every=3)
    low, high = base.fork(), base.fork()
    frozen = base.state
    assert base.observe().generalization_error == base.observe().generalization_error
    left = low.advance(4, eta=0.03, observe_every=3)
    right = low.advance(8, eta=0.03, observe_every=3)
    high.advance(12, eta=0.09, observe_every=4)
    assert [obs.step for obs in prefix + left + right] == [3, 6, 9, 12, 15, 18]
    assert base.observe().step == 7
    assert_array_equal(base.state, frozen)
    assert_array_equal(low.state, continuous.state)
    assert not np.array_equal(low.state, high.state)

    for eta, branch in [(0.03, low), (0.09, high)]:
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[1])
        expected = Simulation(toy, seed=seed).state
        for step in range(19):
            toy.step(expected, rng, 0.03 if step < 7 else eta)
        assert_array_equal(branch.state, expected)


def test_zero_rate_advances_the_stream_and_nonfinite_state_has_no_defect_count():
    toy = GaussianMixture(2)
    sim = Simulation(toy, seed=13)
    start = sim.state
    paused = sim.advance(3, eta=0, observe_every=2)
    assert_array_equal(sim.state, start)
    assert [obs.step for obs in paused] == [2]
    rng = np.random.default_rng(np.random.SeedSequence(13).spawn(3)[1])
    expected = start.copy()
    for _ in range(3):
        toy.sample(rng)
    toy.update(expected, toy.sample(rng), eta=0.2)
    sim.advance(1, eta=0.2)
    assert_array_equal(sim.state, expected)

    start[0, 0] = np.nan
    broken = Simulation(toy, seed=0, weights=start).observe()
    assert not broken.finite
    assert np.isnan(broken.row_norms[0])
    assert broken.defect is None
    assert broken.specialization is None


@pytest.mark.parametrize("k", [16, 32, 64])
@pytest.mark.parametrize("toy_type", [Committee, GaussianMixture])
def test_tiny_constant_eta_smoke(toy_type, k):
    toy = Committee(k, k + 3) if toy_type is Committee else GaussianMixture(k)
    random_rows = np.random.default_rng(23).standard_normal(toy.shape)
    unstructured = Simulation(toy, seed=19, weights=random_rows, eval_size=16).observe()
    assert 0 < unstructured.specialization < 0.6
    for initialization in ("near_symmetric", "specialized"):
        sim = Simulation(toy, seed=19, initialization=initialization, eval_size=16)
        start = sim.observe()
        assert start.finite
        assert (start.defect == 0) == (initialization == "specialized")
        if initialization == "specialized":
            assert start.specialization > 0.9
        for eta in (0.02, 0.08):
            observations = sim.fork().advance(6, eta=eta, observe_every=2)
            assert [obs.step for obs in observations] == [2, 4, 6]
            for obs in observations:
                assert obs.finite
                assert obs.responses.shape == obs.pair_measure.shape == (k, k)
                assert obs.row_norms.shape == (k,)
                assert obs.defect == k - np.count_nonzero(obs.defect_assignment >= 0)


@pytest.mark.parametrize("k", [16, 32, 64])
def test_ordered_mixture_retains_matches_after_prototype_noise_has_equilibrated(k):
    toy = GaussianMixture(k)
    ordered = Simulation(toy, seed=79, initialization="specialized", eval_size=16)
    for eta in (0.02, 0.08):
        sim = ordered.fork()
        sim.advance(10_000, eta=eta)
        observations = sim.advance(10_000, eta=eta, observe_every=2_000)
        for obs in observations:
            assert obs.finite
            assert obs.defect == 0
            assert_array_equal(obs.defect_assignment, np.arange(k))
        # Independent same-component wins give stationary E[||p-c||²] = sigma² eta/(2-eta).
        expected_rms = toy.sigma * sqrt(eta / (2 - eta))
        observed_rms = sqrt(
            np.mean(np.stack([obs.pair_measure.diagonal() for obs in observations]) ** 2)
        )
        assert observed_rms == pytest.approx(expected_rms, rel=0.3)
