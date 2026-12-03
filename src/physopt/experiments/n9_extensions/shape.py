"""Finite-step controls with a measured scheduler and independent exact evaluator."""

import numpy as np
from scipy.optimize import brentq, minimize

from ..n9_harmonic.moments import ETA0, make_modes
from ..n9_harmonic.staircase import PROBE_STRIDE, WINDOWS
from .gaussian import Dynamics, staircase
from .response import fit_response, response_prediction

RHO = (0.0, 0.05, 0.2, 0.8, 3.2)
LOSS_UNIT = 0.01
RIVER_RATE_UNIT = LOSS_UNIT / (256 * ETA0)
KNOTS = 32
DEVELOPMENT_STEPS = 192
POWER_BASELINES = (0.5, 1.0, 1.5, 2.0, 3.0)
RECIPROCAL_HALFLIFE_FRACTIONS = (0.02, 0.10, 0.50)
PREDICTED_POWERS = np.r_[np.arange(0.25, 3.01, 0.25), 3.5, 4.0, 5.0, 6.0]
TERMINAL_FRACTIONS = np.geomspace(0.002, 0.99, 25)
SOLVER_TOLERANCE = 2e-6  # Projected gradient in normalized objective units.
OBJECTIVE_TOLERANCE = 1e-8 * LOSS_UNIT
MAX_ITERATIONS = 800
MAX_EVALUATIONS = 1000


def objective(modes, rates, r, *, gradient=False):
    """Exact variance recurrence and reverse adjoint, with the terminal zero unapplied."""
    rates = np.asarray(rates)
    a = 1 - rates[:, None] * modes.curvature
    q = a**2
    injection = rates[:, None] ** 2 * modes.noise_variance
    weight = 0.5 * modes.weight * modes.curvature
    start = modes.equilibrium(ETA0)
    if gradient:
        states = np.empty((len(rates) + 1, len(start)))
        states[0] = start
        for i, (contraction, kick) in enumerate(zip(q, injection, strict=True)):
            states[i + 1] = contraction * states[i] + kick
        suffix = np.cumprod(q[:0:-1], axis=0)[::-1]
        adjoint = np.vstack((suffix, np.ones_like(weight))) * weight
        local_derivative = -2 * modes.curvature * a * states[:-1]
        local_derivative += 2 * rates[:, None] * modes.noise_variance
        return float(states[-1] @ weight - r * np.sum(rates)), (adjoint * local_derivative).sum(
            axis=1
        ) - r
    suffix = np.cumprod(q[:0:-1], axis=0)[::-1]
    surviving_noise = np.vstack((suffix, np.ones_like(weight))) * injection
    end = np.prod(q, axis=0) * start + np.sum(surviving_noise, axis=0)
    area = float(np.sum(rates))
    thermal = float(end @ weight)
    return {
        "thermal": thermal,
        "S1": area,
        "S2": float(rates @ rates),
        "river": -r * area,
        "J": thermal - r * area,
    }


def reference(modes, steps, r, knots=KNOTS):
    """Box-constrained search. Each start and final point is evaluated for feasibility."""
    knot_times = np.linspace(0.0, steps, knots)
    times = np.arange(steps + 1)
    basis = np.column_stack([np.interp(times, knot_times, unit) for unit in np.eye(knots)])
    active = basis[:-1, 1:-1]
    offset = ETA0 * basis[:-1, 0]
    upper = np.full(knots - 2, ETA0)

    def loss_and_gradient(interior):
        value, gradient = objective(modes, offset + active @ interior, r, gradient=True)
        return value / LOSS_UNIT, active.T @ gradient / LOSS_UNIT

    fractions = knot_times / steps
    starts = {
        "d2z": 1 - fractions,
        "fast": (1 - fractions) ** 3,
        "slow": np.sqrt(1 - fractions),
        "plateau": np.minimum(1, 5 * (1 - fractions)),
    }
    diagnostics = []
    best = None
    for name, start in starts.items():
        initial = ETA0 * start[1:-1]
        fit = minimize(
            loss_and_gradient,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(np.zeros_like(upper), upper, strict=True)),
            options={
                "maxiter": MAX_ITERATIONS,
                "maxfun": MAX_EVALUATIONS,
                "ftol": 1e-13,
                "gtol": 1e-8,
            },
        )
        for point, interior in [("initial", initial), ("final", fit.x)]:
            feasible = bool(
                np.all(np.isfinite(interior)) and np.all((interior >= 0) & (interior <= upper))
            )
            if not feasible:
                diagnostics.append({"start": name, "point": point, "feasible": False})
                continue
            rates = basis @ np.r_[ETA0, interior, 0.0]
            evaluation = objective(modes, rates[:-1], r)
            _, grad = loss_and_gradient(interior)
            projected = interior - np.clip(interior - grad, 0, upper)
            diagnostic = {
                "start": name,
                "point": point,
                "feasible": True,
                "objective": evaluation["J"],
                "projected_gradient_inf": float(np.linalg.norm(projected, np.inf)),
                "iterations": int(fit.nit) if point == "final" else None,
                "evaluations": int(fit.nfev) if point == "final" else None,
                "success": bool(fit.success) if point == "final" else None,
                "message": str(fit.message) if point == "final" else None,
            }
            diagnostics.append(diagnostic)
            if best is None or evaluation["J"] < best["objective"]["J"]:
                best = {
                    "objective": evaluation,
                    "rates": rates.tolist(),
                    "knot_rates": np.r_[ETA0, interior, 0.0].tolist(),
                    "selected": diagnostic,
                }
    return {
        **best,
        "knot_times": knot_times.tolist(),
        "starts": diagnostics,
        "first_order_resolved": best["selected"]["projected_gradient_inf"] <= SOLVER_TOLERANCE,
    }


def scheduled_power(steps, power):
    return ETA0 * (np.arange(steps, -1, -1) / steps) ** power


def ramped_rates(steps, body):
    ramp = max(1, int(np.ceil(0.02 * steps)))
    join = steps - ramp
    start = body(np.arange(join + 1, dtype=float), join)
    return np.r_[start, start[-1] * (np.arange(ramp - 1, -1, -1) / ramp)]


def reciprocal(steps, half_life_fraction):
    rates = ramped_rates(steps, lambda t, _: 0.5 * ETA0 / (1 + t / (steps * half_life_fraction)))
    rates[0] = ETA0  # Common anchor before the prescribed half-rate body starts.
    return rates


def metric_rates(steps, terminal_fraction, exponent):
    def body(t, join):
        if abs(exponent) < 1e-8:
            return ETA0 * np.exp(t / join * np.log(terminal_fraction))
        with np.errstate(divide="ignore"):
            transformed = np.logaddexp(
                np.log1p(-t / join), np.log(t / join) - exponent * np.log(terminal_fraction)
            )
        return ETA0 * np.exp(-transformed / exponent)

    rates = ramped_rates(steps, body)
    rates[0] = ETA0
    return rates


def plateau_to_zero(steps, hold):
    t = np.arange(steps + 1)
    return ETA0 * np.minimum(1, (steps - t) / (steps - hold))


def match_area(steps, target):
    lower = float(plateau_to_zero(steps, 0)[:-1].sum())
    upper = float(plateau_to_zero(steps, steps - 1)[:-1].sum())
    result = {"target_S1": target, "admissible_S1": [lower, upper]}
    # Roundoff at the same analytically represented edge is reflected in the area residual.
    tolerance = 1e-12 * upper
    if target < lower - tolerance or target > upper + tolerance:
        return None, {**result, "status": "infeasible"}
    if abs(target - lower) <= tolerance:
        hold = 0.0
    elif abs(target - upper) <= tolerance:
        hold = float(steps - 1)
    else:
        hold = brentq(lambda h: plateau_to_zero(steps, h)[:-1].sum() - target, 0, steps - 1)
    rates = plateau_to_zero(steps, hold)
    return rates, {
        **result,
        "hold_updates": hold,
        "status": "matched",
        "area_residual": float(rates[:-1].sum() - target),
    }


def develop(rhos=RHO):
    """Select one parameter per baseline on a fixed, independent development quadratic."""
    modes = make_modes("single", None, 1)
    steps = DEVELOPMENT_STEPS
    result = {"spectrum": "single", "modes": modes.record(), "steps": steps, "rho": list(rhos)}
    for name, grid, scheduler in [
        ("power", POWER_BASELINES, scheduled_power),
        ("reciprocal", RECIPROCAL_HALFLIFE_FRACTIONS, reciprocal),
    ]:
        scores = []
        for parameter in grid:
            rates = scheduler(steps, parameter)
            values = [objective(modes, rates[:-1], rho * RIVER_RATE_UNIT)["J"] for rho in rhos]
            scores.append(
                {"parameter": parameter, "J_in_rho_order": values, "mean_J": float(np.mean(values))}
            )
        result[name] = {
            "trial_scores": scores,
            "chosen": min(scores, key=lambda row: row["mean_J"])["parameter"],
        }
    return result


def select_from_staircase(model, r_hat, steps, candidates, scheduler):
    """A scheduler sees only its fitted response, measured r and its candidate family."""
    trials = []
    best_rates = None
    best_value = np.inf
    for parameter in candidates:
        rates = scheduler(steps, parameter)
        area = float(rates[:-1].sum())
        prediction = response_prediction(model, rates[:-1] / ETA0)["total_loss"]
        value = prediction - r_hat * area
        trials.append(
            {
                "parameter": float(parameter),
                "predicted_thermal": prediction,
                "S1": area,
                "predicted_J": value,
            }
        )
        if value < best_value:
            best_value = value
            best_rates = rates
    best = min(trials, key=lambda trial: trial["predicted_J"])
    areas = [trial["S1"] for trial in trials]
    return best_rates, {
        "chosen": best,
        "trials": trials,
        "candidate_S1_range": [min(areas), max(areas)],
    }


def evaluated_cell(modes, model, reasons, development, steps, rho, r_hat, knots=KNOTS):
    r = rho * RIVER_RATE_UNIT
    t = np.linspace(0, 1, steps + 1)
    rate_candidates = {
        "d2z": (scheduled_power(steps, 1), {}),
        "one_minus_sqrt": (ETA0 * (1 - np.sqrt(t)), {}),
        "cosine": (ETA0 / 2 * (1 + np.cos(np.pi * t)), {}),
        "power": (scheduled_power(steps, development["power"]["chosen"]), {}),
        "reciprocal": (reciprocal(steps, development["reciprocal"]["chosen"]), {}),
    }
    if model is None:
        for name in ("ns", "sc", "predicted_p_star", "s1_matched"):
            rate_candidates[name] = (None, {"status": "missing_staircase_forecast"})
    else:
        rate_candidates.update(measurement_based_candidates(model, r_hat, steps))

    comparators = {}
    for name, (rates, design) in rate_candidates.items():
        within_bounds = rates is not None and np.all((rates >= 0) & (rates <= ETA0))
        eligible = bool(within_bounds and rates[0] == ETA0 and rates[-1] == 0)
        comparators[name] = {
            "design": design,
            "feasible": eligible,
            "rates": rates.tolist() if rates is not None else None,
            "objective": objective(modes, rates[:-1], r) if eligible else None,
        }
    return compare_reference(modes, steps, rho, r, r_hat, knots, comparators, reasons)


def measurement_based_candidates(model, r_hat, steps):
    rate_candidates = {}
    for name, exponent in [("ns", model.gamma), ("sc", model.gamma / 2)]:

        def schedule(n, value, exponent=exponent):
            return metric_rates(n, value, exponent)

        rate_candidates[name] = select_from_staircase(
            model, r_hat, steps, TERMINAL_FRACTIONS, schedule
        )
    rate_candidates["predicted_p_star"] = select_from_staircase(
        model, r_hat, steps, PREDICTED_POWERS, scheduled_power
    )
    rate_candidates["s1_matched"] = match_area(steps, rate_candidates["ns"][0][:-1].sum())
    return rate_candidates


def compare_reference(modes, steps, rho, r, r_hat, knots, comparators, reasons):
    base = comparators["d2z"]["objective"]
    ref = reference(modes, steps, r, knots)
    headroom = base["J"] - ref["objective"]["J"]
    better = []
    for name, entry in comparators.items():
        values = entry["objective"]
        if values is None:
            continue
        entry["increment_over_d2z"] = base["J"] - values["J"]
        entry["thermal_increment_over_d2z"] = base["thermal"] - values["thermal"]
        entry["progress_increment_over_d2z"] = base["river"] - values["river"]
        if values["J"] < ref["objective"]["J"] - OBJECTIVE_TOLERANCE:
            better.append(name)
    headroom_resolved = (
        headroom > OBJECTIVE_TOLERANCE and ref["first_order_resolved"] and not better
    )
    for entry in comparators.values():
        entry["fraction_of_reference_gain"] = (
            entry["increment_over_d2z"] / headroom
            if entry["feasible"] and headroom_resolved
            else None
        )
    matched = comparators["s1_matched"]["objective"]
    ns = comparators["ns"]
    test = {name: None for name in ("ns", "predicted_p_star")}
    if headroom_resolved and not reasons:
        for name in test:
            fraction = comparators[name]["fraction_of_reference_gain"]
            test[name] = fraction >= 0.5 if fraction is not None else None
    return {
        "steps": steps,
        "rho": rho,
        "r": r,
        "r_hat": r_hat,
        "comparators": comparators,
        "reference": ref,
        "headroom": headroom,
        "headroom_resolved": headroom_resolved,
        "feasible_comparators_better_than_reference": better,
        "source_50_percent": test,
        "source_50_percent_any": any(test.values())
        if any(v is not None for v in test.values())
        else None,
        "response_reasons": reasons,
        "ns_minus_s1_matched_thermal": ns["objective"]["thermal"] - matched["thermal"]
        if matched
        else None,
        "matched_reproduces_ns_gain": (
            ns["increment_over_d2z"] > OBJECTIVE_TOLERANCE
            and matched["J"] <= ns["objective"]["J"] + OBJECTIVE_TOLERANCE
        )
        if matched
        else None,
    }


def run(modes, steps, rhos=RHO, windows=WINDOWS, stride=PROBE_STRIDE):
    development = develop(rhos=RHO)
    cells = []
    for rho in rhos:
        r = rho * RIVER_RATE_UNIT
        observations = staircase(Dynamics(modes), r, windows, stride)
        model, fits, reasons = fit_response(observations)
        for row, fit in zip(observations, fits, strict=True):
            row["fits"] = fit
        r_hat = float(np.mean([row["river_slope_hat"] for row in observations]))
        cell = evaluated_cell(modes, model, reasons, development, steps, rho, r_hat)
        cell["staircase"] = observations
        cell["response_model"] = model.record() if model else None
        cells.append(cell)
    return {
        "modes": modes.record(),
        "loss_unit": LOSS_UNIT,
        "river_rate_unit": RIVER_RATE_UNIT,
        "development": development,
        "cells": cells,
    }
