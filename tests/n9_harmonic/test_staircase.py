from math import ceil, log

import numpy as np
import pytest

from physopt.experiments.n9_harmonic.moments import Modes, make_modes
from physopt.experiments.n9_harmonic.staircase import calibrate, fit_exponentials, staircase
from physopt.experiments.n9_harmonic.study import thermometers


def test_quarter_starts_from_actual_half_checkpoint_and_keeps_its_own_twin():
    curvature = 0.11
    modes = Modes(np.array([curvature]), np.ones(1), np.ones(1))
    small, half, quarter = staircase(modes, windows=(26, 33, 49), probe_stride=4)
    equilibrium = 1 / (1 - (1 - curvature) ** 2)

    def path(eta, steps, start):
        values = [start]
        for _ in range(steps):
            values.append((1 - eta * curvature) ** 2 * values[-1] + eta**2)
        return np.array(values)

    half_path = path(0.5, 33, equilibrium)
    quarter_path = path(0.25, 49, half_path[-1])
    quarter_twin = path(0.5, 49, half_path[-1])
    assert small["times"] == list(range(27))
    assert small["cadence_probe_times"] == [0, 4, 8, 12, 16, 20, 24, 26]
    assert quarter["parent"] == "half"
    assert quarter["start_distribution"]["covariance_diagonal"] == half["end_branch_variance"]
    assert quarter["start_distribution"]["covariance_diagonal"] == pytest.approx([half_path[-1]])
    factor = curvature / 2
    probes = quarter["times"]
    np.testing.assert_allclose(quarter["branch_loss"], factor * quarter_path[probes])
    np.testing.assert_allclose(quarter["constant_twin_loss"], factor * quarter_twin[probes])
    np.testing.assert_allclose(
        quarter["delta_loss"], factor * (quarter_path - quarter_twin)[probes]
    )
    assert quarter["exact_audit"]["twin_drift_at_window"] < 0
    q_low = (1 - 0.25 * curvature) ** 2
    assert quarter["exact_audit"]["stationary_tau_integral"] == pytest.approx(-1 / log(q_low))
    assert quarter["exact_audit"]["stationary_tau_discrete_sum_t_ge_0"] == pytest.approx(
        1 / (1 - q_low)
    )
    eq_half = 0.5**2 / (1 - (1 - 0.5 * curvature) ** 2)
    eq_quarter = 0.25**2 / (1 - q_low)
    assert quarter["exact_audit"]["stationary_heat_capacity_secant"] == pytest.approx(
        factor * (eq_half - eq_quarter) / 0.25
    )
    assert quarter["exact_audit"]["fraction_stationary_drop_observed_at_window"] != pytest.approx(1)


def test_dense_early_probes_recover_a_decay_hidden_at_the_regular_cadence():
    modes = Modes(np.array([0.5]), np.ones(1), np.ones(1))
    first, *_ = staircase(modes, windows=(384, 448, 512))
    assert first["times"] == [*range(64), 64, 128, 192, 256, 320, 384]
    assert first["cadence_probe_times"] == [0, 64, 128, 192, 256, 320, 384]
    q = (1 - 0.8 * 0.5) ** 2
    primary = first["fits"][-1]
    assert primary["tau_integral"] == pytest.approx(-1 / log(q), rel=0.03)
    assert primary["rmse_over_observed_peak"] < 1e-7
    assert primary["first_positive_probe_steps"] == 1
    assert primary["observed_fraction_of_amplitude_at_first_probe"] == pytest.approx(1 - q)
    sensitivity = first["cadence_only_fit"]
    assert sensitivity["first_positive_probe_steps"] == 64
    assert sensitivity["observed_fraction_of_amplitude_at_first_probe"] > 0.999


def test_exponential_fit_keeps_residuals_and_recovers_exact_decay():
    times = np.arange(0, 201, 4)
    delta = -0.37 * (1 - np.exp(-times / 26))
    fit = fit_exponentials(times, delta, 1)
    assert fit["amplitude"] == pytest.approx(0.37, rel=1e-6)
    assert fit["tau_integral"] == pytest.approx(26, rel=1e-6)
    assert fit["kernel_remaining_at_window"] == pytest.approx(np.exp(-200 / 26), rel=1e-5)
    np.testing.assert_allclose(fit["residual_loss"], 0, atol=1e-8)

    mixed = -0.25 * (1 - np.exp(-times / 4)) - 0.4 * (1 - np.exp(-times / 48))
    fit1, fit2, fit3 = (fit_exponentials(times, mixed, n) for n in (1, 2, 3))
    assert fit1["rmse_over_observed_peak"] > 0.01
    assert fit2["rmse_over_observed_peak"] < 1e-7
    assert fit3["rmse_over_observed_peak"] < 1e-5
    for fit in (fit1, fit2, fit3):
        assert len(fit["residual_loss"]) == len(times)
        assert sum(fit["weights"]) == pytest.approx(1)


def known_responses():
    heat_capacity, tau0, gamma = 0.26, 19.25, 1.35
    responses = []
    for source, destination in [(1.0, 0.8), (1.0, 0.5), (0.5, 0.25)]:
        tau = tau0 * destination**-gamma
        responses.append(
            {
                "eta_to": destination,
                "eta_from": source,
                "fits": [
                    {
                        "components": 3,
                        "amplitude": heat_capacity * (source - destination),
                        "weights": [0.25, 0.5, 0.25],
                        "tau_steps": [0.5 * tau, tau, 1.5 * tau],
                        "tau_integral": tau,
                    }
                ],
            }
        )
    return responses


def test_prediction_can_be_reconstructed_from_fitted_responses_alone():
    model = calibrate(known_responses())
    assert model.gamma == pytest.approx(1.35)
    assert model.tau_integral_eta0 == pytest.approx(19.25)
    assert model.heat_capacity_eta0 == pytest.approx(0.26)
    rates, held = np.array([1.0, 0.8, 0.3, 0.0]), 7
    total, replica = 0.0, 0.0
    for fraction, tau in [(0.25, 9.625), (0.5, 19.25), (0.25, 28.875)]:
        amplitude = fraction * 0.26
        powers = rates**1.35
        survived = amplitude * np.exp(-(held + sum(powers)) / tau)
        last = amplitude * np.exp(-sum(powers) / tau)
        last += sum(
            amplitude * eta * (1 - np.exp(-power / tau)) * np.exp(-sum(powers[j + 1 :]) / tau)
            for j, (eta, power) in enumerate(zip(rates, powers, strict=True))
        )
        total += last
        replica += last - survived
    assert model.predict(rates, early_hold=held) == pytest.approx(
        {
            "total_loss": total,
            "replica_loss": replica,
        }
    )


def test_constant_rate_thermometers_separate_finite_window_from_infinite_gap():
    result = thermometers(make_modes("single", None, 1), calibrate(known_responses()))
    elapsed = ceil(3 * 19.25)
    equilibrium_loss = 0.025 / 0.0975
    replica = equilibrium_loss * (1 - 0.95 ** (2 * elapsed))
    assert result["elapsed_steps"] == elapsed
    assert result["finite"]["replica_loss"] == pytest.approx(replica)
    assert result["finite"]["c_eta0"] == pytest.approx(0.26)
    assert result["finite"]["relative_gap"] == pytest.approx(abs(replica / 0.26 - 1))
    assert result["infinite"]["ratio"] == pytest.approx(equilibrium_loss / 0.26)
    assert result["finite_fraction_missing"] == pytest.approx(1 - replica / equilibrium_loss)
    assert result["exact_derivative_c_eta0"] == pytest.approx(1 / 1.95**2)
