"""Staircase-only calibration and shared cooling report conventions."""

import numpy as np

from ..n9_harmonic.staircase import FIRST_DENSE_STEPS, calibrate, fit_exponentials
from ..n9_harmonic.study import OBSERVABLES, POWERS, PRIMARY_STEPS, slope_fit

SLOPE_TOLERANCE = 0.05


def probe_times(window, stride):
    return np.union1d(
        np.arange(0, window, stride),
        np.r_[np.arange(1, min(FIRST_DENSE_STEPS, window) + 1), window],
    )


def river_meter(area_deficit, branch_river, twin_river):
    """Recover r from the observed progress channel in loss units."""
    return float(area_deficit @ (branch_river - twin_river) / (area_deficit @ area_deficit))


def fit_response(rows, primary_components=3):
    """Fit the corrected observations. Audit fields never enter this function."""
    stages = []
    reasons = []
    for row in rows:
        corrected = np.asarray(row["corrected_delta_loss"])
        times = np.asarray(row["times"])
        if not np.any(corrected < 0):
            reasons.append(f"{row['name']}: no observed thermal decrement")
            stages.append({"fits": []})
            continue
        fits = [fit_exponentials(times, corrected, count) for count in (1, 2, 3)]
        for fit in fits:
            taus = np.asarray(fit["tau_steps"])
            integrated = taus * np.asarray(fit["weights"])
            fit["integral_fraction_beyond_window"] = float(
                integrated @ np.exp(-times[-1] / taus) / np.sum(integrated)
            )
        stages.append({"eta_from": row["eta_from"], "eta_to": row["eta_to"], "fits": fits})
        best = fits[primary_components - 1]
        if best["solver_status"] <= 0 or best["rmse_over_observed_peak"] > 0.05:
            reasons.append(f"{row['name']}: fit quality")
        if best["fitted_fraction_complete_at_first_probe"] > 0.90:
            reasons.append(f"{row['name']}: fast response unresolved")
        if best["kernel_remaining_at_window"] > 0.10:
            reasons.append(f"{row['name']}: slow response unresolved")
        if best["integral_fraction_beyond_window"] > 0.10:
            reasons.append(f"{row['name']}: integral dominated by an unobserved tail")
    model = (
        calibrate(stages, components=primary_components)
        if all(stage["fits"] for stage in stages)
        else None
    )
    return model, [stage["fits"] for stage in stages], reasons


def forecast_beta(power, gamma):
    if gamma is None or 1 + power * gamma <= 0:
        return None
    return power / (1 + power * gamma)


def response_prediction(model, normalized_rates, early_hold=0):
    """Finite-step reduced-model endpoint by suffix products of fitted contractions."""
    exponent = -(normalized_rates[:, None] ** model.gamma) / model.tau_eta0
    suffix = np.exp(np.cumsum(exponent[:0:-1], axis=0)[::-1])
    suffix = np.vstack((suffix, np.ones_like(model.tau_eta0)))
    amplitude = model.heat_capacity_eta0 * model.weights
    equilibrium = normalized_rates[:, None] * amplitude
    injected = np.sum(suffix * -np.expm1(exponent) * equilibrium, axis=0)
    start_survival = np.exp(np.sum(exponent, axis=0))
    shared_fraction = np.exp(-early_hold / model.tau_eta0)
    return {
        "total_loss": float(np.sum(start_survival * amplitude + injected)),
        "replica_loss": float(
            np.sum(start_survival * amplitude * (1 - shared_fraction) + injected)
        ),
    }


def cooling_slopes(cells, gamma, response_reasons):
    rows = []
    for power in POWERS:
        selected = [row for row in cells if row["power"] == power]
        steps = [row["steps"] for row in selected]
        reasons = list(response_reasons)
        if tuple(steps) != PRIMARY_STEPS:
            reasons.append("incomplete six-duration convention")
        beta = forecast_beta(power, gamma)
        if beta is None:
            reasons.append("undefined response-only exponent")
        observations = {}
        for name in OBSERVABLES:
            fits = {}
            for key in ("measured", "prediction"):
                values = [row["late"][key][name] if row["late"][key] else None for row in selected]
                fits[key] = (
                    slope_fit(steps, values)
                    if len(steps) >= 2 and all(value is not None and value > 0 for value in values)
                    else None
                )
            delta = None
            if fits["measured"] is not None and beta is not None:
                delta = fits["measured"]["negative_log_log_slope"] - beta
            fits["slope_minus_beta"] = delta
            if fits["measured"] is None:
                fits["status"] = "unresolved_observed_slope"
            elif reasons:
                fits["status"] = "ineligible"
            else:
                fits["status"] = (
                    "within_tolerance" if abs(delta) <= SLOPE_TOLERANCE else "outside_tolerance"
                )
            observations[name] = fits
        rows.append(
            {
                "power": power,
                "steps": steps,
                "beta": beta,
                "reasons": reasons,
                "observables": observations,
            }
        )
    return rows
