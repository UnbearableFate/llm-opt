"""One endpoint cell and summaries of previously measured cells."""

from collections import defaultdict
from math import ceil

import numpy as np

from .moments import (
    ETA0,
    continuum_prefactor,
    endpoint,
    make_modes,
    power_tail,
    product_sum,
    propagate,
)
from .staircase import PROBE_STRIDE, WINDOWS, calibrate, staircase

POWERS = (0.5, 1.0, 2.0)
PRIMARY_STEPS = (250, 500, 1000, 2000, 4000, 8000)
OBSERVABLES = ("total_loss", "replica_loss")
SCHEMA = "n9-harmonic-cell-v1"


def _thermometer_comparison(replica, staircase_temperature):
    ratio = replica / staircase_temperature
    return {
        "replica_loss": replica,
        "c_eta0": staircase_temperature,
        "ratio": ratio,
        "signed_relative_gap": ratio - 1,
        "relative_gap": abs(ratio - 1),
    }


def thermometers(modes, model):
    elapsed = ceil(3 * model.tau_integral_eta0)
    shared, fresh = modes.constant_fork(ETA0, elapsed)
    equilibrium = modes.equilibrium(ETA0)
    exact_temperature = float(modes.loss(equilibrium))
    c_eta0 = model.heat_capacity_eta0 * ETA0
    exact_c_eta0 = float(
        ETA0 * modes.weight @ (modes.noise_variance / (2 - ETA0 * modes.curvature) ** 2)
    )
    measured = endpoint(modes, shared, fresh)
    return {
        "elapsed_steps": elapsed,
        "tau_integral_eta0": model.tau_integral_eta0,
        "finite": _thermometer_comparison(measured["replica_loss"], c_eta0),
        "infinite": _thermometer_comparison(exact_temperature, c_eta0),
        "finite_fraction_missing": measured["shared_loss"] / exact_temperature,
        "finite_endpoint": measured,
        "exact_equilibrium_loss": exact_temperature,
        "exact_derivative_c_eta0": exact_c_eta0,
        "exact_infinite_ratio_using_derivative": exact_temperature / exact_c_eta0,
    }


def measure_endpoint(modes, rates, model, early_hold):
    initial_shared, initial_fresh = modes.constant_fork(ETA0, early_hold)
    shared, fresh = propagate(modes, rates, initial_shared, initial_fresh)
    measured = endpoint(modes, shared, fresh)
    checked_shared, checked_fresh = product_sum(modes, rates, initial_shared, initial_fresh)
    checked = endpoint(modes, checked_shared, checked_fresh)
    predicted = model.predict(rates, early_hold)
    return {
        "hold_steps_at_eta0": early_hold,
        "measured": measured,
        "product_sum_audit": {
            **{name: checked[name] for name in OBSERVABLES},
            "max_abs_shared_variance_difference": float(np.max(np.abs(shared - checked_shared))),
            "max_abs_fresh_variance_difference": float(np.max(np.abs(fresh - checked_fresh))),
        },
        "prediction": {
            **predicted,
            "signed_relative_error": {
                name: predicted[name] / measured[name] - 1 for name in OBSERVABLES
            },
            "absolute_relative_error": {
                name: abs(predicted[name] / measured[name] - 1) for name in OBSERVABLES
            },
        },
    }


def run_cell(
    *,
    spectrum,
    kappa,
    mode_count,
    power,
    steps,
    early_hold=None,
    windows=WINDOWS,
    probe_stride=PROBE_STRIDE,
):
    if early_hold is None:
        early_hold = steps if steps == 1000 else 0
    if early_hold < 0:
        raise ValueError("early hold must be nonnegative")
    modes = make_modes(spectrum, kappa, mode_count)
    rates = power_tail(power, steps)
    responses = staircase(modes, windows, probe_stride)
    model = calibrate(responses)
    cadence_model = calibrate(responses, cadence_only=True)

    late = measure_endpoint(modes, rates, model, early_hold=0)
    early = measure_endpoint(modes, rates, model, early_hold) if early_hold else None
    variance_prefactor = continuum_prefactor(modes, power)
    analytic_beta = power / (1 + power)
    continuum_loss_prefactor = float(modes.loss(variance_prefactor))
    asymptotic_loss = continuum_loss_prefactor * steps**-analytic_beta
    denominator = 1 + power * model.gamma
    return {
        "schema": SCHEMA,
        "input": {
            "spectrum": spectrum,
            "kappa": kappa,
            "mode_count": mode_count,
            "eta0": ETA0,
            "power": power,
            "steps": steps,
            "early_hold": early_hold,
            "staircase_windows": list(windows),
            "probe_stride": probe_stride,
        },
        "modes": modes.record(),
        "stationary_start_variance": modes.equilibrium(ETA0).tolist(),
        "staircase": responses,
        "response_model": model.record(),
        "cadence_only_response_model": cadence_model.record(),
        "river_slope": 0.0,
        "thermometers": thermometers(modes, model),
        "cooling": {
            "last_applied_eta": float(rates[-1]),
            "terminal_eta": 0.0,
            "late": late,
            "early": early,
            "response_only_beta": power / denominator if denominator > 0 else None,
            "continuum_total_audit": {
                "beta": analytic_beta,
                "variance_prefactor_per_mode": variance_prefactor.tolist(),
                "loss_prefactor": continuum_loss_prefactor,
                "asymptotic_loss_at_steps": asymptotic_loss,
                "product_sum_to_asymptotic_ratio": (
                    late["product_sum_audit"]["total_loss"] / asymptotic_loss
                ),
                "late_replica_product_sum_to_asymptotic_ratio": (
                    late["product_sum_audit"]["replica_loss"] / asymptotic_loss
                ),
            },
        },
    }


def slope_fit(steps, values):
    log_d, log_y = np.log(steps), np.log(values)
    slope, intercept = np.polyfit(log_d, log_y, 1)
    return {
        "negative_log_log_slope": -float(slope),
        "log_intercept": float(intercept),
        "log_residuals": (log_y - (slope * log_d + intercept)).tolist(),
    }


def _fits_by_observable(rows, steps):
    fits = {}
    beta = rows[steps[0]]["cooling"]["response_only_beta"]
    for name in OBSERVABLES:
        late = [rows[step]["cooling"]["late"] for step in steps]
        values = [row["measured"][name] for row in late]
        predicted = [row["prediction"][name] for row in late]
        fit = slope_fit(steps, values)
        fit["slope_minus_response_only_beta"] = (
            fit["negative_log_log_slope"] - beta if beta is not None else None
        )
        fit["median_absolute_relative_prediction_error"] = float(
            np.median([row["prediction"]["absolute_relative_error"][name] for row in late])
        )
        fits[name] = {"measured": fit, "predicted": slope_fit(steps, predicted)}
    return {"steps": list(steps), "observables": fits}


def _identification(setting, flat, aligned):
    return {
        **setting,
        "flat_kappa": 0.0,
        "aligned_kappa": 1.0,
        "flat_ratio": flat["finite"]["ratio"],
        "aligned_ratio": aligned["finite"]["ratio"],
        "flat_minus_aligned_relative_gap": (
            flat["finite"]["relative_gap"] - aligned["finite"]["relative_gap"]
        ),
        "flat_infinite_ratio": flat["infinite"]["ratio"],
        "aligned_infinite_ratio": aligned["infinite"]["ratio"],
        "flat_minus_aligned_infinite_relative_gap": (
            flat["infinite"]["relative_gap"] - aligned["infinite"]["relative_gap"]
        ),
    }


def summarize(cells):
    """Fit slopes over the supplied endpoints and pair only like spectrums and probe settings."""
    groups = defaultdict(dict)
    comparisons = {}
    comparable = defaultdict(dict)
    for cell in cells:
        if cell["schema"] != SCHEMA:
            raise ValueError("expected n9-harmonic-cell-v1 raw cells")
        spec = cell["input"]
        setting = (
            spec["spectrum"],
            spec["mode_count"],
            tuple(spec["staircase_windows"]),
            spec["probe_stride"],
        )
        key = (setting, spec["kappa"])
        group = groups[key, spec["power"]]
        if spec["steps"] in group:
            raise ValueError("duplicate endpoint for the same spectrum, kappa, power and steps")
        group[spec["steps"]] = cell
        thermometer = cell["thermometers"]
        comparison = {
            field: thermometer[field]
            for field in (
                "elapsed_steps",
                "tau_integral_eta0",
                "finite",
                "infinite",
                "finite_fraction_missing",
                "exact_derivative_c_eta0",
            )
        }
        observed = (comparison, cell["response_model"])
        if key in comparisons and comparisons[key] != observed:
            raise ValueError("inconsistent staircase across cooling cells")
        comparisons[key] = observed
        comparable[setting][spec["kappa"]] = comparison

    def describe(setting):
        spectrum, mode_count, windows, probe_stride = setting
        return {
            "spectrum": spectrum,
            "mode_count": mode_count,
            "staircase_windows": list(windows),
            "probe_stride": probe_stride,
        }

    slopes = []
    for ((setting, kappa), power), rows in sorted(groups.items()):
        steps = sorted(rows)
        primary = all(step in rows for step in PRIMARY_STEPS)
        slopes.append(
            {
                **describe(setting),
                "kappa": kappa,
                "power": power,
                "response_only_beta": rows[steps[0]]["cooling"]["response_only_beta"],
                "primary": _fits_by_observable(rows, PRIMARY_STEPS) if primary else None,
                "available": _fits_by_observable(rows, steps) if len(steps) >= 2 else None,
                "endpoints": [
                    {
                        "steps": step,
                        "late_capture_fraction": rows[step]["cooling"]["late"]["measured"][
                            "capture_fraction"
                        ],
                        "early_capture_fraction": (
                            rows[step]["cooling"]["early"]["measured"]["capture_fraction"]
                            if rows[step]["cooling"]["early"] is not None
                            else None
                        ),
                    }
                    for step in steps
                ],
            }
        )
    return {
        "schema": "n9-harmonic-summary-v1",
        "primary_steps": list(PRIMARY_STEPS),
        "slopes": slopes,
        "thermometers": [
            {**describe(setting), "kappa": kappa, **comparison}
            for (setting, kappa), (comparison, _) in sorted(comparisons.items())
        ],
        "flat_aligned_identification": [
            _identification(describe(setting), entries[0.0], entries[1.0])
            for setting, entries in sorted(comparable.items())
            if {0.0, 1.0} <= entries.keys()
        ],
    }
