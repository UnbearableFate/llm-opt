from itertools import product
from math import prod, sqrt

import numpy as np
import pytest
from scipy.integrate import quad

from physopt.experiments.n9_harmonic.moments import (
    Modes,
    continuum_prefactor,
    endpoint,
    make_modes,
    power_tail,
    product_sum,
    propagate,
)


@pytest.mark.parametrize("eta", [0.2, 1.0, 2.0])
def test_stationary_and_finite_step_contraction(eta):
    modes = Modes(np.array([0.1, 0.5]), np.array([1.2, 2.0]), np.array([0.75, 0.25]))
    q = (1 - eta * modes.curvature) ** 2
    eq = eta**2 * modes.noise_variance / (1 - q)
    np.testing.assert_allclose(modes.equilibrium(eta), eq)
    shared, fresh = modes.constant_fork(eta, 0)
    np.testing.assert_allclose(shared, eq)
    np.testing.assert_array_equal(fresh, [0, 0])
    shared, fresh = modes.constant_fork(eta, 7)
    np.testing.assert_allclose(shared, q**7 * eq)
    np.testing.assert_allclose(fresh, eq - q**7 * eq)
    np.testing.assert_allclose(modes.survival(eta, [0, 7]), [np.ones(2), q**7])
    initial = eq + np.array([0.2, -0.9])
    shared, fresh = propagate(modes, [eta] * 7, initial, np.zeros(2))
    np.testing.assert_allclose(shared + fresh, eq + q**7 * (initial - eq))


def test_replica_observable_from_direct_quadratic_midpoint_losses():
    curvature, shared, fresh = 0.35, 2.0, 3.5
    modes = Modes(np.array([curvature]), np.ones(1), np.ones(1))

    def loss(x):
        return curvature * x**2 / 2

    # Two-point Gaussian quadrature is exact for each quadratic dependence.
    endpoint_losses, midpoint_losses, thermometers = [], [], []
    for signs in product([-1, 1], repeat=3):
        center = signs[0] * sqrt(shared)
        a, b = center + signs[1] * sqrt(fresh), center + signs[2] * sqrt(fresh)
        average = (loss(a) + loss(b)) / 2
        midpoint = loss((a + b) / 2)
        endpoint_losses.append(average)
        midpoint_losses.append(midpoint)
        thermometers.append(2 * (average - midpoint))
    observed = endpoint(modes, np.array([shared]), np.array([fresh]))
    assert observed["total_loss"] == pytest.approx(np.mean(endpoint_losses))
    assert observed["midpoint_loss"] == pytest.approx(np.mean(midpoint_losses))
    assert observed["replica_loss"] == pytest.approx(np.mean(thermometers))


def test_cooling_step_index_and_independent_product_expansion():
    modes = make_modes("single", None, 1)
    rates = power_tail(0.5, 4)
    np.testing.assert_allclose(rates, [1, sqrt(3 / 4), sqrt(1 / 2), 1 / 2])
    shared0, fresh0 = np.array([1.4]), np.array([0.9])
    q = [(1 - 0.05 * eta) ** 2 for eta in rates]
    shared = 1.4 * prod(q)
    fresh = 0.9 * prod(q) + sum(eta**2 * prod(q[j + 1 :]) for j, eta in enumerate(rates))
    expected = ([shared], [fresh])
    np.testing.assert_allclose(propagate(modes, rates, shared0, fresh0), expected)
    np.testing.assert_allclose(product_sum(modes, rates, shared0, fresh0), expected)
    np.testing.assert_allclose(propagate(modes, np.r_[rates, 0], shared0, fresh0), expected)


def test_deterministic_fork_limits_preserve_marginals():
    # The cooling updates in this fixture are deterministic. Only whether states agree can change
    # the replica observable. At fixed temperature independent noise drives covariance to zero.
    modes = make_modes("single", None, 1)
    cooling_modes = Modes(modes.curvature, np.zeros(1), modes.weight)
    rates = [0.6, 0.4, 0.2]
    late_start = modes.constant_fork(1, 0)
    partially_shared_start = modes.constant_fork(1, 7)
    early_start = modes.constant_fork(1, 10000)
    late, partial, early = (
        endpoint(cooling_modes, *propagate(cooling_modes, rates, *start))
        for start in (late_start, partially_shared_start, early_start)
    )
    assert late["total_loss"] == pytest.approx(partial["total_loss"])
    assert late["total_loss"] == pytest.approx(early["total_loss"])
    assert late["capture_fraction"] == 0
    assert partial["capture_fraction"] == pytest.approx(1 - 0.95**14)
    assert early["capture_fraction"] == pytest.approx(1)


@pytest.mark.parametrize("power", [0.5, 1.0, 2.0])
def test_continuum_prefactor_against_quadrature_and_large_finite_products(power):
    modes = make_modes("single", None, 1)
    # In remaining steps s = u D**(p/(1+p)), expand the exact contraction to leading order.
    expected, _ = quad(
        lambda u: u ** (2 * power) * np.exp(-0.1 * u ** (power + 1) / (power + 1)),
        0,
        np.inf,
    )
    prefactor = continuum_prefactor(modes, power)[0]
    assert prefactor > 0
    assert prefactor == pytest.approx(expected, rel=1e-10)

    def exact_variance(steps):
        rates = (np.arange(steps, 0, -1) / steps) ** power
        suffix_including_current = np.cumprod(((1 - 0.05 * rates) ** 2)[::-1])[::-1]
        return (
            suffix_including_current[0] / 0.0975 + rates**2 @ np.r_[suffix_including_current[1:], 1]
        )

    small, large = 10007, 31789
    first, last = exact_variance(small), exact_variance(large)
    beta = power / (1 + power)
    assert last * large**beta == pytest.approx(prefactor, rel=0.015)
    assert np.log(first / last) / np.log(large / small) == pytest.approx(beta, abs=0.01)


@pytest.mark.parametrize("spectrum", ["log_uniform", "inverse_sqrt"])
def test_canonical_spectra_and_flat_aligned_noise(spectrum):
    flat, middle, aligned = (make_modes(spectrum, kappa, 400) for kappa in (0, 0.5, 1))
    np.testing.assert_array_equal(flat.noise_variance, np.ones(400))
    np.testing.assert_allclose(middle.noise_variance, np.sqrt(flat.curvature))
    np.testing.assert_allclose(aligned.noise_variance, flat.curvature)
    np.testing.assert_allclose(flat.weight, np.full(400, 1 / 400))
    assert np.all(np.diff(flat.curvature) > 0)
    if spectrum == "log_uniform":
        np.testing.assert_allclose(flat.curvature[[0, -1]], [1e-5, 0.5])
        np.testing.assert_allclose(np.diff(np.log(flat.curvature)), np.log(0.5 / 1e-5) / 399)
    else:
        actual_cdf = (np.sqrt(flat.curvature) - sqrt(1e-5)) / (sqrt(0.5) - sqrt(1e-5))
        np.testing.assert_allclose(actual_cdf, (np.arange(400) + 0.5) / 400)
