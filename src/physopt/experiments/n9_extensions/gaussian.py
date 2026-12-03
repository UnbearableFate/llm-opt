"""Exact Gaussian expectations for the river and moving-curvature perturbations."""

from dataclasses import dataclass

import numpy as np

from ..n9_harmonic.moments import ETA0, Modes, endpoint, power_tail
from ..n9_harmonic.staircase import PROBE_STRIDE, STEPS, WINDOWS
from ..n9_harmonic.study import POWERS, PRIMARY_STEPS
from .response import cooling_slopes, fit_response, probe_times, response_prediction, river_meter


@dataclass(frozen=True)
class Dynamics:
    score_modes: Modes
    edge: bool = False
    fixed_gradient_curvature: np.ndarray | None = None

    @property
    def gradient_curvature_eta0(self):
        if self.fixed_gradient_curvature is not None:
            return self.fixed_gradient_curvature
        return self.score_modes.curvature

    def update(self, eta):
        """Return a in x'=a*x+noise and the variance of the additive kick."""
        scaled_curvature = self.gradient_curvature_eta0 * (ETA0 if self.edge else eta)
        injection = self.score_modes.noise_variance * (ETA0 * eta if self.edge else eta**2)
        return 1 - scaled_curvature, injection

    def equilibrium(self, eta):
        a, injection = self.update(eta)
        return injection / (1 - a**2)

    def trajectory(self, start, eta, times):
        equilibrium = self.equilibrium(eta)
        a, _ = self.update(eta)
        return equilibrium + (a**2) ** times[:, None] * (start - equilibrium)


def staircase(dynamics, river_rate, windows, probe_stride):
    modes = dynamics.score_modes
    starts = {"stationary": (dynamics.equilibrium(ETA0), 0.0)}
    rows = []
    for (name, eta_from, eta_to, parent), window in zip(STEPS, windows, strict=True):
        times = probe_times(window, probe_stride)
        start, start_area = starts[parent]
        branch = dynamics.trajectory(start, eta_to, times)
        twin = dynamics.trajectory(start, eta_from, times)
        starts[name] = branch[-1], start_area + window * eta_to
        branch_area, twin_area = start_area + eta_to * times, start_area + eta_from * times
        branch_river, twin_river = -river_rate * branch_area, -river_rate * twin_area
        branch_loss, twin_loss = modes.loss(branch) + branch_river, modes.loss(twin) + twin_river
        deficit = twin_area - branch_area
        r_hat = river_meter(deficit, branch_river, twin_river)
        corrected = branch_loss - twin_loss - r_hat * deficit

        a, _ = dynamics.update(eta_to)
        q = a**2
        eq_from, eq_to = [dynamics.equilibrium(eta) for eta in (eta_from, eta_to)]
        amplitude = float(modes.loss(eq_from - eq_to))
        with np.errstate(divide="ignore"):
            tau = -1 / np.log(q)
        rows.append(
            {
                "name": name,
                "parent": parent,
                "eta_from": eta_from,
                "eta_to": eta_to,
                "times": times.tolist(),
                "start_variance": start.tolist(),
                "end_branch_variance": branch[-1].tolist(),
                "end_twin_variance": twin[-1].tolist(),
                "branch_area": branch_area.tolist(),
                "twin_area": twin_area.tolist(),
                "branch_loss": branch_loss.tolist(),
                "twin_loss": twin_loss.tolist(),
                "branch_river_score": branch_river.tolist(),
                "twin_river_score": twin_river.tolist(),
                "river_slope_hat": r_hat,
                "raw_delta_loss": (branch_loss - twin_loss).tolist(),
                "corrected_delta_loss": corrected.tolist(),
                "exact_audit": {
                    "actual_thermal_contrast": modes.loss(branch - twin).tolist(),
                    "variance_contraction_at_destination": q.tolist(),
                    "stationary_amplitude": amplitude,
                    "tau_per_mode": tau.tolist(),
                    "stationary_tau_integral": float(
                        modes.loss((eq_from - eq_to) * tau) / amplitude
                    ),
                    "stationary_tau_discrete_sum_t_ge_0": float(
                        modes.loss((eq_from - eq_to) / (1 - q)) / amplitude
                    ),
                    "stationary_kernel": (
                        modes.loss(q ** times[:, None] * (eq_from - eq_to)) / amplitude
                    ).tolist(),
                    "twin_drift_at_window": float(modes.loss(twin[-1] - twin[0])),
                    "start_minus_source_eq_loss": float(modes.loss(start - eq_from)),
                    "fraction_stationary_drop_observed": float(
                        -modes.loss(branch[-1] - twin[-1]) / amplitude
                    ),
                },
            }
        )
    return rows


def measure_cooling(dynamics, rates, early_hold, river_rate):
    modes = dynamics.score_modes
    shared = dynamics.equilibrium(ETA0)
    a, _ = dynamics.update(ETA0)
    initial_loss = float(modes.loss(shared))
    fresh = shared * (1 - (a**2) ** early_hold)
    shared = shared - fresh
    for eta in rates:
        a, injection = dynamics.update(eta)
        shared = a**2 * shared
        fresh = a**2 * fresh + injection
    measured = endpoint(modes, shared, fresh)
    # Use the cooling start as the progress origin for either fork age.
    area = float(np.sum(rates))
    river_score = -river_rate * area
    endpoint_a = measured["total_loss"] + river_score
    midpoint = measured["midpoint_loss"] + river_score
    return {
        "hold_steps_at_eta0": early_hold,
        "S1": area,
        "S2": float(rates @ rates),
        "cooling_start_thermal_loss": initial_loss,
        "L_a": endpoint_a,
        "L_b": endpoint_a,
        "L_mid": midpoint,
        "R_hat": 2 * (endpoint_a - midpoint),
        "L_river_hat": 2 * midpoint - endpoint_a,
        "progress_score_channel": river_score,
        "river_slope_hat": -river_score / area,
        "measured": measured,
    }


def run(
    dynamics,
    river_rate=0.0,
    durations=PRIMARY_STEPS,
    windows=WINDOWS,
    probe_stride=PROBE_STRIDE,
    *,
    scalar_sharpness=False,
    diagnostic_only=False,
):
    responses = staircase(dynamics, river_rate, windows, probe_stride)
    primary_components = 1 if scalar_sharpness else 3
    model, fits, reasons = fit_response(responses, primary_components)
    for row, fit in zip(responses, fits, strict=True):
        row["fits"] = fit
    exact_slope = (
        sharpness_audit(responses, primary_components, reasons) if scalar_sharpness else None
    )
    if diagnostic_only:
        reasons.append("high-curvature fixed comparator is diagnostic only")
    cells = []
    for power in POWERS:
        for steps in durations:
            rates = power_tail(power, steps)
            cell = {
                "power": power,
                "steps": steps,
                "terminal_eta": 0.0,
                "last_applied_eta": float(rates[-1]),
                "early": None,
            }
            for label, hold in [("late", 0), ("early", steps)] if steps == 1000 else [("late", 0)]:
                observed = measure_cooling(dynamics, rates, hold, river_rate)
                observed["prediction"] = (
                    response_prediction(model, rates / ETA0, hold) if model else None
                )
                cell[label] = observed
            cells.append(cell)
    stationary = []
    for rate in (1.0, 0.8, 0.5, 0.25, 0.01):
        a, injection = dynamics.update(rate)
        stationary.append(
            {
                "eta": rate,
                "score": float(dynamics.score_modes.loss(dynamics.equilibrium(rate))),
                "state_multiplier": a.tolist(),
                "kick_variance": injection.tolist(),
            }
        )
    return {
        "fixed_score_modes": dynamics.score_modes.record(),
        "trajectory_curvature_at_eta0": dynamics.gradient_curvature_eta0.tolist(),
        "edge": dynamics.edge,
        "diagnostic_only": diagnostic_only,
        "declared_r": river_rate,
        "stationary_exact_audit": stationary,
        "staircase": responses,
        "response_model": model.record() if model else None,
        "primary_components": primary_components,
        "exact_discrete_gamma_audit": exact_slope,
        "response_reasons": reasons,
        "cooling": cells,
        "slopes": cooling_slopes(cells, model.gamma if model else None, reasons),
    }


def sharpness_audit(responses, primary_components, reasons):
    """Check identifiability after fitting, keeping audit values out of the forecast."""
    exact_times = []
    for row in responses:
        exact = row["exact_audit"]["stationary_tau_integral"]
        fitted = row["fits"][primary_components - 1] if row["fits"] else None
        relative = fitted["tau_integral"] / exact - 1 if exact > 0 and fitted else None
        row["exact_audit"]["primary_integral_signed_relative_error"] = relative
        if relative is None or abs(relative) > 0.10:
            reasons.append(f"{row['name']}: primary integral fails the ±10% stationary audit")
        exact_times.append(exact)
    if min(exact_times) <= 0:
        return None
    log_eta = np.log([row["eta_to"] / ETA0 for row in responses])
    exact_slope, _ = np.polyfit(log_eta, np.log(exact_times), 1)
    return -float(exact_slope)


def sharpness_conditions():
    score = Modes(np.array([1.8]), np.array([1.8]), np.ones(1))
    return {
        "fixed": Dynamics(score, fixed_gradient_curvature=np.array([0.05])),
        "edge": Dynamics(score, edge=True),
        "fixed_high_diagnostic": Dynamics(score),
    }
