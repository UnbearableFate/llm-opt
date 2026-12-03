"""Adam-style dynamics, factorial scaling and finite-window response uncertainty."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from ..n9_harmonic.staircase import ResponseModel
from ..n9_harmonic.study import OBSERVABLES, POWERS, PRIMARY_STEPS
from .response import SLOPE_TOLERANCE, cooling_slopes, response_prediction

BETA2 = 0.95
EPSILON = 1e-8
CURVATURE = np.array([0.05, 0.2, 0.45])
RATES = (0.02, 0.04, 0.08)
BATCHES = (16, 64, 256)
ALIGNED_RATE, ALIGNED_BATCH = 0.04, 64
LEGS = (("small", "start", 1.0, 0.8), ("half", "start", 1.0, 0.5), ("quarter", "half", 0.5, 0.25))
WINDOWS = (24, 32, 64)
STATIONARY_DRIFT_LIMIT = 0.02


@dataclass(frozen=True)
class Setting:
    seed: int = 20261203
    ensembles: int = 96
    paths: int = 128
    burn: int = 512
    sample: int = 512
    resamples: int = 1000

    def rng(self, *key):
        return np.random.default_rng(np.random.SeedSequence([self.seed, *key]))

    def bootstrap(self):
        return self.rng(9).integers(self.ensembles, size=(self.resamples, self.ensembles))


def update(state, eta, noise):
    """Gradient is λx+ξ. Start v at zero and use the uncorrected second moment."""
    x, v = state
    gradient = CURVATURE * x + noise
    v = BETA2 * v + (1 - BETA2) * gradient**2
    return x - eta * gradient / (np.sqrt(v) + EPSILON), v


def score(x):
    return np.mean(0.5 * CURVATURE * x**2, axis=(1, 2))


def burn_in(setting, eta, batch, rng):
    x = np.zeros((setting.ensembles, setting.paths, len(CURVATURE)))
    state = x, np.zeros_like(x)
    noise_sd = np.sqrt(CURVATURE / batch)
    for _ in range(setting.burn):
        state = update(state, eta, noise_sd * rng.standard_normal(x.shape))
    return state


def interval(values, requested=None):
    values = np.asarray(values)
    valid = values[np.isfinite(values)]
    # Missing draws can depend on the estimated signal. Suppress intervals if too many fail.
    requested = len(values) if requested is None else requested
    bounds = np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) >= 0.95 * requested else None
    return {
        "interval_95": bounds,
        "width_95": bounds[1] - bounds[0] if bounds else None,
        "valid_draws": len(valid),
        "requested_draws": requested,
    }


def estimate(values, indices):
    return {"mean": float(np.mean(values)), **interval(values[indices].mean(axis=1))}


def stationary_cell(setting, eta, batch, key, indices):
    rng = setting.rng(*key)
    state = burn_in(setting, eta, batch, rng)
    at_burn = score(state[0])
    noise_sd = np.sqrt(CURVATURE / batch)
    sums = [np.zeros(setting.ensembles), np.zeros(setting.ensembles)]
    for step in range(setting.sample):
        state = update(state, eta, noise_sd * rng.standard_normal(state[0].shape))
        sums[int(step >= setting.sample // 2)] += score(state[0])
    early = sums[0] / (setting.sample // 2)
    late = sums[1] / (setting.sample - setting.sample // 2)
    values = (sums[0] + sums[1]) / setting.sample
    relative_drift = late[indices].mean(axis=1) / early[indices].mean(axis=1) - 1
    drift = interval(relative_drift)
    bounds = drift["interval_95"]
    drift["resolved_within_limit"] = (
        bounds is not None and max(map(abs, bounds)) <= STATIONARY_DRIFT_LIMIT
    )
    drift["point_relative"] = float(late.mean() / early.mean() - 1)
    return {
        "eta": eta,
        "batch": batch,
        "rng_key": list(key),
        "at_burn": at_burn.tolist(),
        "first_window_by_ensemble": early.tolist(),
        "second_window_by_ensemble": late.tolist(),
        "excess_loss_by_ensemble": values.tolist(),
        "excess_loss": estimate(values, indices),
        "relative_drift": drift,
    }


def scaling(cells, indices):
    eta = np.log([row["eta"] for row in cells])
    batch = np.log([row["batch"] for row in cells])
    values = np.array([row["excess_loss_by_ensemble"] for row in cells])
    log_loss = np.log(values.mean(axis=1))
    resampled = np.log(values[:, indices].mean(axis=2))
    models = {}
    score_arrays = []
    for label, exponent in [("eta_over_sqrt_batch", -0.5), ("eta_over_batch", -1.0)]:
        offset = eta + exponent * batch
        difference = log_loss - offset
        residual = difference - difference.mean()
        deviations = resampled - offset[:, None]
        scores = np.mean((deviations - deviations.mean(axis=0)) ** 2, axis=0)
        models[label] = {
            "intercept": float(difference.mean()),
            "one_free_parameter": True,
            "log_residuals_in_cell_order": residual.tolist(),
            "mean_squared_log_error": float(np.mean(residual**2)),
            **interval(scores),
        }
        score_arrays.append(scores)
    matrix = np.column_stack((np.ones_like(eta), eta, batch))
    coefficients = np.linalg.pinv(matrix)
    exponents = {}
    for index, key in [(1, "rate_exponent_at_fixed_batch"), (2, "batch_exponent_at_fixed_rate")]:
        exponents[key] = {
            "estimate": float(coefficients[index] @ log_loss),
            **interval(coefficients[index] @ resampled),
        }
    by_slice = []
    for vary, fixed, name in [(eta, batch, "batch"), (batch, eta, "rate")]:
        for level in np.unique(fixed):
            mask = fixed == level
            centered = vary[mask] - np.mean(vary[mask])
            weights = centered / (centered @ centered)
            by_slice.append(
                {
                    "fixed": name,
                    "level": float(np.exp(level)),
                    "varying_log_slope": float(weights @ log_loss[mask]),
                    **interval(weights @ resampled[mask]),
                }
            )
    difference = interval(score_arrays[1] - score_arrays[0])
    stationary = all(row["relative_drift"]["resolved_within_limit"] for row in cells)
    bounds = difference["interval_95"]
    winner = None
    if stationary and bounds is not None:
        if bounds[0] > 0:
            winner = "eta_over_sqrt_batch"
        elif bounds[1] < 0:
            winner = "eta_over_batch"
    return {
        "fixed_models": models,
        "mse_eta_over_batch_minus_eta_over_sqrt_batch": {
            "estimate": (
                models["eta_over_batch"]["mean_squared_log_error"]
                - models["eta_over_sqrt_batch"]["mean_squared_log_error"]
            ),
            **difference,
        },
        "factorial_exponents": exponents,
        "fixed_axis_slices": by_slice,
        "stationarity_resolved_in_all_cells": stationary,
        "resolved_winner": winner,
    }


def step_twins(start, from_eta, to_eta, batch, window, rng):
    branch, twin = start, start
    losses = [score(start[0])]
    branch_losses, twin_losses = losses.copy(), losses.copy()
    noise_sd = np.sqrt(CURVATURE / batch)
    for _ in range(window):
        noise = noise_sd * rng.standard_normal(start[0].shape)
        branch = update(branch, to_eta, noise)
        twin = update(twin, from_eta, noise)
        branch_losses.append(score(branch[0]))
        twin_losses.append(score(twin[0]))
    return branch, np.array(branch_losses).T, np.array(twin_losses).T


def finite_response(delta):
    """Use the last quarter as a finite-window reference, then integrate the signed kernel."""
    window = delta.shape[-1] - 1
    tail = max(2, window // 4)
    amplitude = -delta[..., -tail:].mean(axis=-1)
    integral_delta = np.trapezoid(delta, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = window + integral_delta / amplitude
    return amplitude, tau


def response(setting, start, windows, indices):
    parents = {"start": start}
    rows, log_times, gamma_draw_inputs, reasons = [], [], [], []
    for i, ((name, parent, eta_from, eta_to), window) in enumerate(zip(LEGS, windows, strict=True)):
        key = (2, i)
        parents[name], branch, twin = step_twins(
            parents[parent],
            eta_from * ALIGNED_RATE,
            eta_to * ALIGNED_RATE,
            ALIGNED_BATCH,
            window,
            setting.rng(*key),
        )
        delta = branch - twin
        point_delta = delta.mean(axis=0)
        amplitude, tau = finite_response(point_delta)
        sample_delta = delta[indices].mean(axis=1)
        sampled_amplitude, sampled_tau = finite_response(sample_delta)
        sampled_tau[(sampled_amplitude <= 0) | (sampled_tau <= 0)] = np.nan
        tau_ci = interval(sampled_tau)
        amplitude_ci = interval(sampled_amplitude)
        late_count = max(2, window // 4)
        # Compare the penultimate quarter to the terminal quarter, in amplitude units.
        tail_delta = delta[:, -late_count:].mean(axis=1) - delta[
            :, -2 * late_count : -late_count
        ].mean(axis=1)
        drift = interval(tail_delta[indices].mean(axis=1))
        if amplitude_ci["interval_95"][0] <= 0 or tau_ci["interval_95"] is None:
            reasons.append(f"{name}: amplitude or finite-window time unresolved")
        if drift["interval_95"] is None or max(map(abs, drift["interval_95"])) > 0.10 * amplitude:
            reasons.append(f"{name}: tail plateau unresolved")
        valid = amplitude > 0 and np.isfinite(tau) and tau > 0
        log_times.append(np.log(tau) if valid else np.nan)
        gamma_draw_inputs.append(sampled_tau)
        rows.append(
            {
                "name": name,
                "parent": parent,
                "rng_key": list(key),
                "eta_from": eta_from * ALIGNED_RATE,
                "eta_to": eta_to * ALIGNED_RATE,
                "times": list(range(window + 1)),
                "tail_updates": late_count,
                "branch_loss_by_ensemble": branch.tolist(),
                "twin_loss_by_ensemble": twin.tolist(),
                "mean_delta_loss": point_delta.tolist(),
                "amplitude": float(amplitude),
                "amplitude_uncertainty": amplitude_ci,
                "tau_finite_window": float(tau) if valid else None,
                "tau_uncertainty": tau_ci,
                "terminal_minus_penultimate_quarter": {
                    "estimate": float(tail_delta.mean()),
                    **drift,
                },
            }
        )
    log_eta = np.log([row[3] for row in LEGS])
    slope, intercept = np.linalg.pinv(np.column_stack((log_eta, np.ones(len(log_eta)))))
    gamma_draws = -slope @ np.log(gamma_draw_inputs)
    if not np.all(np.isfinite(log_times)):
        return rows, None, reasons, gamma_draws
    tau_eta0 = float(np.exp(intercept @ log_times))
    gamma = -float(slope @ log_times)
    c_eta0 = rows[0]["amplitude"] / (LEGS[0][2] - LEGS[0][3])
    model = ResponseModel(
        gamma,
        c_eta0,
        tau_eta0,
        np.ones(1),
        np.array([tau_eta0]),
        log_times - (np.log(tau_eta0) - gamma * log_eta),
    )
    return rows, model, reasons, gamma_draws


def replicas(start, rates, batch, early_hold, rng_a, rng_b):
    a, b = start, start
    noise_sd = np.sqrt(CURVATURE / batch)
    for eta in np.r_[np.full(early_hold, rates[0]), rates]:
        a = update(a, eta, noise_sd * rng_a.standard_normal(start[0].shape))
        b = update(b, eta, noise_sd * rng_b.standard_normal(start[0].shape))
    return a[0], b[0]


def cooling_cell(setting, start, power, steps, hold, model, indices, key):
    fractions = (np.arange(steps, 0, -1) / steps) ** power
    rates = ALIGNED_RATE * fractions
    a, b = replicas(start, rates, ALIGNED_BATCH, hold, setting.rng(*key, 0), setting.rng(*key, 1))
    first, second, midpoint = score(a), score(b), score((a + b) / 2)
    total, replica = (first + second) / 2, score(a - b) / 2
    measured = {"total_loss": float(total.mean()), "replica_loss": float(replica.mean())}
    raw = {
        "L_a": first,
        "L_b": second,
        "L_mid": midpoint,
        "total_loss": total,
        "replica_loss": replica,
        "L_river_hat": total - replica,
    }
    return {
        "rng_keys": [[*key, i] for i in range(2)],
        "hold_steps": hold,
        "S1": float(np.sum(rates)),
        "S2": float(rates @ rates),
        "last_applied_eta": float(rates[-1]),
        "terminal_eta": 0.0,
        "measured": measured,
        "prediction": response_prediction(model, fractions, hold) if model else None,
        "by_ensemble": {key: value.tolist() for key, value in raw.items()},
        "uncertainty": {name: estimate(raw[name], indices) for name in OBSERVABLES},
    }


def slope_uncertainty(reports, cells, indices, gamma_draws):
    for row in reports:
        steps = row["steps"]
        if len(steps) < 2:
            continue
        log_steps = np.log(steps)
        centered = log_steps - log_steps.mean()
        weights = -centered / (centered @ centered)
        denominator = 1 + row["power"] * gamma_draws
        forecast = np.divide(
            row["power"], denominator, out=np.full_like(denominator, np.nan), where=denominator > 0
        )
        cooling = [cell["late"] for cell in cells if cell["power"] == row["power"]]
        for name, fit in row["observables"].items():
            endpoints = np.array([cell["by_ensemble"][name] for cell in cooling])
            bootstrap_slopes = weights @ np.log(endpoints[:, indices].mean(axis=2))
            fit["slope_uncertainty"] = interval(bootstrap_slopes)
            fit["difference_from_beta_uncertainty"] = interval(bootstrap_slopes - forecast)
            bounds = fit["difference_from_beta_uncertainty"]["interval_95"]
            fit["precision_half_width_within_tolerance"] = (
                bounds is not None and (bounds[1] - bounds[0]) / 2 <= SLOPE_TOLERANCE
            )
            if row["reasons"] or bounds is None:
                fit["interval_decision"] = "ineligible" if row["reasons"] else "unresolved"
            elif max(map(abs, bounds)) <= SLOPE_TOLERANCE:
                fit["interval_decision"] = "within_tolerance"
            elif bounds[0] > SLOPE_TOLERANCE or bounds[1] < -SLOPE_TOLERANCE:
                fit["interval_decision"] = "outside_tolerance"
            else:
                fit["interval_decision"] = "unresolved"


def run(setting, durations=PRIMARY_STEPS, windows=WINDOWS):
    indices = setting.bootstrap()
    stationary = [
        stationary_cell(setting, eta, batch, (0, i), indices)
        for i, (eta, batch) in enumerate(product(RATES, BATCHES))
    ]
    checkpoint = burn_in(setting, ALIGNED_RATE, ALIGNED_BATCH, setting.rng(1))
    steps, model, reasons, gamma_draws = response(setting, checkpoint, windows, indices)
    cells = []
    for p, power in enumerate(POWERS):
        for duration in durations:
            key = (3, p, duration)
            late = cooling_cell(setting, checkpoint, power, duration, 0, model, indices, (*key, 0))
            early = (
                cooling_cell(
                    setting, checkpoint, power, duration, duration, model, indices, (*key, 1)
                )
                if duration == 1000
                else None
            )
            cells.append({"power": power, "steps": duration, "late": late, "early": early})
    aligned = next(
        row for row in stationary if row["eta"] == ALIGNED_RATE and row["batch"] == ALIGNED_BATCH
    )
    if not aligned["relative_drift"]["resolved_within_limit"]:
        reasons.append("aligned stationary-window drift unresolved")
    slopes = cooling_slopes(cells, model.gamma if model else None, reasons)
    slope_uncertainty(slopes, cells, indices, gamma_draws)
    return {
        "settings": vars(setting),
        "curvature": CURVATURE.tolist(),
        "beta2": BETA2,
        "epsilon": EPSILON,
        "bias_correction": False,
        "stationary": stationary,
        "scaling": scaling(stationary, indices),
        "aligned": {"eta": ALIGNED_RATE, "batch": ALIGNED_BATCH, "checkpoint_rng_key": [1]},
        "staircase": steps,
        "response_model": (
            {**model.record(), "physical_heat_capacity": model.heat_capacity_eta0 / ALIGNED_RATE}
            if model
            else None
        ),
        "gamma_uncertainty": interval(gamma_draws),
        "response_reasons": reasons,
        "cooling": cells,
        "slopes": slopes,
    }
