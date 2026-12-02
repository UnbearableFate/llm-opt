"""Stationary bias, boundary effects and adjacent-step Richardson diagnostics."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict
from itertools import pairwise

from .sampling import sample
from .stationary import (
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_POINTS_PER_SD,
    DEFAULT_TOL,
    Cell,
    Stationary,
    solve,
)

REFERENCE_THRESHOLD = 0.1


def richardson(cold: float, hot: float, temperature_ratio: float = 2.0) -> float:
    if not (1 < temperature_ratio < math.inf):
        raise ValueError("require a finite hot/cold temperature ratio > 1")
    return cold + (cold - hot) / (temperature_ratio - 1)


def _boundary(cell: Cell, stationary: Stationary) -> dict:
    fine = stationary.levels[-1] if stationary.levels else None
    left = fine.overshoot_left if fine else 0.0
    right = fine.overshoot_right if fine else 0.0
    adjustment = (left - right) / cell.eta
    curvature = 1 - abs(cell.g) * cell.radius
    extension = min(cell.radius, 0.5 * curvature / abs(cell.g)) if cell.g else cell.radius
    wider_radius = cell.radius + extension
    wider_gap = cell.eta * (curvature - abs(cell.g) * extension)
    # |F(x)| <= a|x|. The stationary cosh moment and the next Gaussian draw
    # give a two-sided sub-Gaussian bound with v = noise_sd**2 / (1 - a**2).
    # Keep the bounds in log10 units so extremely small tails remain visible.
    bounds = None
    if cell.sigma:
        radial_gap = cell.eta * (1 + curvature) / 2
        sd = cell.noise_sd / math.sqrt(radial_gap * (2 - radial_gap))
        log_tail = math.log(2) - 0.5 * (cell.radius / sd) ** 2
        log_overshoot = log_tail + 2 * math.log(sd) - math.log(cell.radius)
        bounds = {
            "mass_total": min(0.0, log_tail) / math.log(10),
            "abs_mean_drift_adjustment": (log_overshoot - math.log(cell.eta)) / math.log(10),
            "abs_mean_change_at_wider_radius": (
                (log_overshoot - math.log(wider_gap)) / math.log(10)
            ),
        }
    return {
        "mass_left": fine.boundary_mass_left if fine else 0.0,
        "mass_right": fine.boundary_mass_right if fine else 0.0,
        "mean_drift_adjustment": adjustment,
        "mean_balance_residual": (
            fine.mean + 0.5 * cell.g * (fine.variance + fine.mean**2) - adjustment if fine else 0.0
        ),
        "wider_radius": wider_radius,
        "estimated_mean_change_bound_at_wider_radius": (left + right) / wider_gap,
        "log10_upper_bounds": bounds,
    }


def _relative_error(reference: float, stationary: Stationary) -> dict | None:
    if reference == 0:
        return None
    mean = stationary.mean
    value = abs(mean.value - reference) / abs(reference)
    error = mean.abs_uncertainty / abs(reference)
    low, high = max(0.0, value - error), value + error
    if not mean.spatial_converged:
        status = "unresolved"
    elif high <= REFERENCE_THRESHOLD:
        status = "within"
    elif low > REFERENCE_THRESHOLD:
        status = "outside"
    else:
        status = "unresolved"
    return {"value": value, "interval": [low, high], "status": status}


def cell_report(
    cell: Cell,
    *,
    points_per_sd: int = DEFAULT_POINTS_PER_SD,
    tol: float = DEFAULT_TOL,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    sample_pairs: int = 0,
    sample_seed: int = 0,
    sample_steps: int | None = None,
) -> dict:
    stationary = solve(cell, points_per_sd, tol, max_iterations)
    sampled = sample(cell, sample_pairs, sample_seed, sample_steps) if sample_pairs else None
    return {
        "cell": {"k": 1, **asdict(cell)},
        "reference_mean": cell.reference_mean,
        "mean": stationary.mean.value,
        "variance": stationary.variance.value,
        "relative_error": _relative_error(cell.reference_mean, stationary),
        "boundary": _boundary(cell, stationary),
        "convergence": {
            "mean_abs_uncertainty": stationary.mean.abs_uncertainty,
            "variance_abs_uncertainty": stationary.variance.abs_uncertainty,
            "mean_spatial_converged": stationary.mean.spatial_converged,
            "variance_spatial_converged": stationary.variance.spatial_converged,
            "levels": [asdict(level) for level in stationary.levels],
        },
        "sampling": (
            {
                **asdict(sampled),
                "mean_difference": sampled.mean - stationary.mean.value,
                "second_moment_difference": (
                    sampled.second_moment - (stationary.variance.value + stationary.mean.value**2)
                ),
            }
            if sampled
            else None
        ),
    }


def _richardson_report(cold: dict, hot: dict) -> dict:
    cold_conv, hot_conv = cold["convergence"], hot["convergence"]
    value = richardson(cold["mean"], hot["mean"])
    uncertainty = 2 * cold_conv["mean_abs_uncertainty"] + hot_conv["mean_abs_uncertainty"]
    resolved = (
        cold_conv["mean_spatial_converged"]
        and hot_conv["mean_spatial_converged"]
        and abs(value) > uncertainty
    )
    return {
        "eta_cold": cold["cell"]["eta"],
        "eta_hot": hot["cell"]["eta"],
        "s": 1,
        "residual": value,
        "abs_uncertainty": uncertainty,
        "resolved": resolved,
        "abs_residual_over_eta_cold_squared": abs(value) / cold["cell"]["eta"] ** 2,
        "order_from_preceding_pair": None,
        "order_interval": None,
    }


def summarize(cells: list[dict]) -> dict:
    groups = {}
    for row in cells:
        cfg = row["cell"]
        key = (cfg["sigma"], cfg["g"], cfg["radius"])
        groups.setdefault(key, []).append(row)
    series = []
    unresolved = []
    for (sigma, g, radius), rows in sorted(groups.items()):
        rows.sort(key=lambda row: row["cell"]["eta"])
        pairs = []
        for cold, hot in pairwise(rows):
            if hot["cell"]["eta"] != 2 * cold["cell"]["eta"]:
                continue
            pair = _richardson_report(cold, hot)
            if pairs and pairs[-1]["eta_hot"] == pair["eta_cold"]:
                previous = pairs[-1]
                if pair["resolved"] and previous["resolved"]:
                    curr, prev = abs(pair["residual"]), abs(previous["residual"])
                    c_err, p_err = pair["abs_uncertainty"], previous["abs_uncertainty"]
                    pair["order_from_preceding_pair"] = math.log2(curr / prev)
                    pair["order_interval"] = [
                        math.log2((curr - c_err) / (prev + p_err)),
                        math.log2((curr + c_err) / (prev - p_err)),
                    ]
            pairs.append(pair)
            if not pair["resolved"]:
                unresolved.append({"sigma": sigma, "g": g, "radius": radius, **pair})
        if pairs:
            series.append({"sigma": sigma, "g": g, "radius": radius, "pairs": pairs})

    applicable = [row for row in cells if row["relative_error"] is not None]
    worst = max(applicable, key=lambda row: row["relative_error"]["value"], default=None)
    counts = Counter(row["relative_error"]["status"] for row in applicable)
    upper = max((row["relative_error"]["interval"][1] for row in applicable), default=None)
    return {
        "metrics": {
            "max_relative_error": worst["relative_error"]["value"] if worst else None,
            "max_relative_error_upper": upper,
            "within_cells": counts["within"],
            "outside_cells": counts["outside"],
            "unresolved_cells": counts["unresolved"],
            "resolved_richardson_pairs": sum(
                pair["resolved"] for group in series for pair in group["pairs"]
            ),
        },
        "reference_relative_error_threshold": REFERENCE_THRESHOLD,
        "max_relative_error": (
            {"cell": worst["cell"], **worst["relative_error"]} if worst is not None else None
        ),
        "max_relative_error_interval": (
            [max(row["relative_error"]["interval"][i] for row in applicable) for i in (0, 1)]
            if applicable
            else None
        ),
        "unresolved_relative_error_cells": [
            row["cell"] for row in applicable if row["relative_error"]["status"] == "unresolved"
        ],
        "richardson_series": series,
        "unresolved_richardson": unresolved,
    }
