"""Measure the staircase and calibrate a reduced model from its loss traces."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .moments import ETA0

WINDOWS = (2000, 4000, 8000)
PROBE_STRIDE = 64
FIRST_DENSE_STEPS = 63
# The quarter-rate branch uses the measured end of the half-rate branch.
STEPS = (
    ("small", ETA0, 0.8 * ETA0, "stationary"),
    ("half", ETA0, 0.5 * ETA0, "stationary"),
    ("quarter", 0.5 * ETA0, 0.25 * ETA0, "half"),
)


def fit_exponentials(times, delta_loss, components):
    """Fit ΔL = -sum_j a_j (1 - exp(-t/τ_j)) with nonnegative amplitudes."""
    decrement = -np.asarray(delta_loss)
    scale = np.max(np.abs(decrement))
    if scale == 0:
        raise ValueError("the staircase has no observable response")
    target = decrement / scale
    bounds = np.log([0.001, 1e4 * times[-1]])

    def basis(parameters):
        time_over_tau = times[:, None] / np.exp(parameters[components:])
        return time_over_tau, -np.expm1(-time_over_tau)

    def residual(parameters):
        _, rise = basis(parameters)
        return rise @ parameters[:components] - target

    def jacobian(parameters):
        time_over_tau, rise = basis(parameters)
        time_derivative = -time_over_tau * np.exp(-time_over_tau) * parameters[:components]
        return np.column_stack((rise, time_derivative))

    starts = (
        np.geomspace(times[1] / 8, times[-1] / 2, components),
        np.geomspace(times[1] / 2, times[-1] * 2, components),
        np.geomspace(times[1] * 2, times[-1] * 8, components),
    )
    fits = [
        least_squares(
            residual,
            np.r_[np.full(components, 1 / components), np.log(taus)],
            jac=jacobian,
            x_scale="jac",
            bounds=(
                np.r_[np.zeros(components), np.full(components, bounds[0])],
                np.r_[np.full(components, np.inf), np.full(components, bounds[1])],
            ),
            max_nfev=1000,
        )
        for taus in starts
    ]
    best = min(fits, key=lambda fit: fit.cost)
    order = np.argsort(best.x[components:])
    taus = np.exp(best.x[components:][order])
    amplitude = float(np.sum(best.x[:components]) * scale)
    weights = best.x[:components][order] * scale / amplitude
    kernel = np.exp(-times[:, None] / taus) @ weights
    residual_loss = np.asarray(delta_loss) + amplitude * (1 - kernel)
    return {
        "components": components,
        "amplitude": amplitude,
        "weights": weights.tolist(),
        "tau_steps": taus.tolist(),
        "tau_integral": float(weights @ taus),
        "kernel": kernel.tolist(),
        "normalized_observed_kernel": (1 + delta_loss / amplitude).tolist(),
        "residual_loss": residual_loss.tolist(),
        "rmse_over_observed_peak": float(np.linalg.norm(best.fun) / np.sqrt(len(times))),
        "first_positive_probe_steps": int(times[1]),
        "fitted_fraction_complete_at_first_probe": float(1 - kernel[1]),
        "observed_fraction_of_amplitude_at_first_probe": float(decrement[1] / amplitude),
        "kernel_remaining_at_window": float(kernel[-1]),
        "solver_status": int(best.status),
        "solver_evaluations": best.nfev,
        "tau_bounds_steps": np.exp(bounds).tolist(),
        "tau_bound_flags": best.active_mask[components:][order].tolist(),
    }


def measure_response(modes, start, eta_from, eta_to, cadence_times):
    times = np.union1d(cadence_times, np.arange(1, min(FIRST_DENSE_STEPS, cadence_times[-1]) + 1))
    equilibrium_from, equilibrium_to = (modes.equilibrium(eta) for eta in (eta_from, eta_to))
    q_from, q_to = (modes.survival(eta, times) for eta in (eta_from, eta_to))
    twin = equilibrium_from + q_from * (start - equilibrium_from)
    branch = equilibrium_to + q_to * (start - equilibrium_to)
    twin_loss, branch_loss = modes.loss(twin), modes.loss(branch)
    delta = modes.loss(branch - twin)
    fits = [fit_exponentials(times, delta, components) for components in (1, 2, 3)]
    cadence_fit = fits[-1]
    if len(cadence_times) < len(times):
        cadence_fit = fit_exponentials(
            cadence_times, delta[np.searchsorted(times, cadence_times)], 3
        )
    delta_eta = eta_from - eta_to
    for fit in (*fits, cadence_fit):
        fit["heat_capacity_secant"] = fit["amplitude"] / delta_eta

    per_mode_drop = equilibrium_from - equilibrium_to
    stationary_amplitude = float(modes.loss(per_mode_drop))
    log_q_to = modes.log_contraction(eta_to)
    tau = -1 / log_q_to
    return branch[-1], {
        "start_distribution": {"mean": 0.0, "covariance_diagonal": start.tolist()},
        "end_branch_variance": branch[-1].tolist(),
        "end_twin_variance": twin[-1].tolist(),
        "times": times.tolist(),
        "branch_loss": branch_loss.tolist(),
        "constant_twin_loss": twin_loss.tolist(),
        "delta_loss": delta.tolist(),
        "fits": fits,
        "cadence_probe_times": cadence_times.tolist(),
        "cadence_only_fit": cadence_fit,
        "exact_audit": {
            "stationary_amplitude": stationary_amplitude,
            "stationary_heat_capacity_secant": stationary_amplitude / delta_eta,
            "stationary_kernel": (modes.loss(q_to * per_mode_drop) / stationary_amplitude).tolist(),
            "stationary_tau_integral": float(
                modes.loss(per_mode_drop * tau) / stationary_amplitude
            ),
            "stationary_tau_discrete_sum_t_ge_0": float(
                modes.loss(per_mode_drop / -np.expm1(log_q_to)) / stationary_amplitude
            ),
            "per_mode_tau_steps_at_destination": tau.tolist(),
            "actual_start_minus_source_eq_loss": float(modes.loss(start - equilibrium_from)),
            "twin_drift_at_window": float(twin_loss[-1] - twin_loss[0]),
            "fraction_stationary_drop_observed_at_window": float(-delta[-1] / stationary_amplitude),
        },
    }


def staircase(modes, windows=WINDOWS, probe_stride=PROBE_STRIDE):
    if probe_stride < 1 or len(windows) != len(STEPS) or min(windows) <= 5 * probe_stride:
        raise ValueError("provide three windows with at least six positive-time probes each")
    starts = {"stationary": modes.equilibrium(ETA0)}
    responses = []
    for (name, eta_from, eta_to, parent), window in zip(STEPS, windows, strict=True):
        times = np.r_[np.arange(0, window, probe_stride), window]
        starts[name], response = measure_response(modes, starts[parent], eta_from, eta_to, times)
        responses.append(
            {
                "name": name,
                "parent": parent,
                "eta_from": eta_from,
                "eta_to": eta_to,
                "window_steps": window,
                **response,
            }
        )
    return responses


@dataclass(frozen=True)
class ResponseModel:
    gamma: float
    heat_capacity_eta0: float
    tau_integral_eta0: float
    weights: np.ndarray
    tau_eta0: np.ndarray
    log_tau_residuals: np.ndarray

    def record(self):
        return {
            "gamma": self.gamma,
            "heat_capacity_eta0": self.heat_capacity_eta0,
            "tau_integral_eta0": self.tau_integral_eta0,
            "weights": self.weights.tolist(),
            "tau_components_eta0": self.tau_eta0.tolist(),
            "log_tau_residuals": self.log_tau_residuals.tolist(),
        }

    def predict(self, rates, early_hold=0):
        amplitude = self.heat_capacity_eta0 * ETA0 * self.weights
        held_exponent = -early_hold / self.tau_eta0
        shared = amplitude * np.exp(held_exponent)
        fresh = -amplitude * np.expm1(held_exponent)
        for eta in rates:
            if eta == 0:
                continue
            exponent = -((eta / ETA0) ** self.gamma) / self.tau_eta0
            shared *= np.exp(exponent)
            fresh = np.exp(exponent) * fresh - np.expm1(exponent) * amplitude * (eta / ETA0)
        return {"total_loss": float(np.sum(shared + fresh)), "replica_loss": float(np.sum(fresh))}


def calibrate(responses, *, cadence_only=False, components=3):
    """Use the destination-rate times and the small-step fit; audit fields are unused."""
    if cadence_only:
        primary = [row["cadence_only_fit"] for row in responses]
    else:
        primary = [
            next(fit for fit in row["fits"] if fit["components"] == components) for row in responses
        ]
    log_eta = np.log([response["eta_to"] / ETA0 for response in responses])
    log_tau = np.log([fit["tau_integral"] for fit in primary])
    slope, intercept = np.polyfit(log_eta, log_tau, 1)
    tau_eta0 = float(np.exp(intercept))
    anchor = primary[0]
    return ResponseModel(
        -float(slope),
        anchor["amplitude"] / (responses[0]["eta_from"] - responses[0]["eta_to"]),
        tau_eta0,
        np.asarray(anchor["weights"]),
        np.asarray(anchor["tau_steps"]) * tau_eta0 / anchor["tau_integral"],
        log_tau - (intercept + slope * log_eta),
    )
