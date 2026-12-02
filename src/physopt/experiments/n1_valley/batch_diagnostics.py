"""Independent calibration, curve checks, and paired fixed-eta loss diagnostics."""

import numpy as np

from .batch import (
    AVERAGES,
    CONTROLS,
    COOLDOWNS,
    Instance,
    _rng,
    batch_sizes,
    noise_scale,
)
from .diagnostics import LabelPolicy, _sign, label, paired_summary, quadratic_estimates, strongest
from .model import ETA, Array, Valley
from .simulation import Replicate, Seed

EXCESS_REDUCTION = 0.05


def _update_statistics(
    instance: Instance, valley: Valley, batch: int, seed: Seed, draws: int, child: int
) -> tuple[dict, Array]:
    rng = _rng(instance.cell, seed, child)
    actual_updates = np.repeat((-ETA * valley.gradient(valley.fork))[None, :], draws, axis=0)
    actual_updates[:, :-1] -= (
        ETA
        * rng.standard_normal((draws, instance.cell.fast_dim))
        * (noise_scale(instance) / np.sqrt(batch))
    )
    # Independent pairs of updates remove the deterministic update without estimating its mean.
    differences = (actual_updates[::2, :-1] - actual_updates[1::2, :-1]) / np.sqrt(2)
    energies = np.sum(differences**2, axis=1)
    covariance = differences.T @ differences / len(differences)
    return {
        "batch": batch,
        "n_draws": draws,
        "trace": float(energies.mean()),
        "trace_se": float(energies.std(ddof=1) / np.sqrt(len(energies))),
        "mean_update": actual_updates.mean(axis=0).tolist(),
        "covariance": covariance.tolist(),
    }, covariance


def _ratio(numerator: dict, denominator: dict, critical: float) -> dict | None:
    trace, se = denominator["trace"], denominator["trace_se"]
    if trace - critical * se <= 0:
        return None
    ratio = numerator["trace"] / trace
    ratio_se = float(np.hypot(numerator["trace_se"], ratio * se) / trace)
    return {
        "value": ratio,
        "se": ratio_se,
        "interval": [ratio - critical * ratio_se, ratio + critical * ratio_se],
    }


def calibrate(
    instance: Instance, valley: Valley, root: int, draws: int, critical: float, shape_limit: float
) -> dict:
    cold_batch, hot_batch, _ = batch_sizes(instance.cell)
    seed = Seed(root, "calibration", 0)
    cold, cold_cov = _update_statistics(instance, valley, cold_batch, seed, draws, 0)
    hot, hot_cov = _update_statistics(instance, valley, hot_batch, seed, draws, 1)
    ratio = _ratio(hot, cold, critical)
    shape = None
    c = None
    reason = "unidentifiable_ratio"
    if ratio is not None and ratio["interval"][0] > 1:
        scaled = ratio["value"] * cold_cov
        shape = float(np.linalg.norm(hot_cov - scaled) / np.linalg.norm(scaled))
        reason = "covariance_shape" if shape > shape_limit else "calibrated"
        if reason == "calibrated":
            c = ratio["value"]
    return {
        "seed": seed.__dict__,
        "cold": cold,
        "hot": hot,
        "ratio": ratio,
        "c": c,
        "relative_covariance_residual": shape,
        "status": reason,
    }


def third_temperature(
    instance: Instance, valley: Valley, root: int, draws: int, critical: float, calibration: dict
) -> dict:
    seed = Seed(root, "third_calibration", 0)
    third, _ = _update_statistics(instance, valley, batch_sizes(instance.cell)[2], seed, draws, 0)
    ratio = _ratio(third, calibration["cold"], critical)
    return {"seed": seed.__dict__, "third": third, "ratio_to_cold": ratio}


def _pick(gains: dict, arms: tuple[str, ...]) -> dict:
    arm = min(arms, key=gains.__getitem__)
    return {"comparator": arm, "gain": gains[arm], "sign": _sign(gains[arm])}


def prediction(
    repeats: list[Replicate], valley: Valley, hot_weight: float, cold_weight: float
) -> dict:
    reference = valley.reference()
    estimates, covariance = quadratic_estimates(
        repeats, reference, valley.gradient(reference), valley.hessian(reference)
    )
    baseline = estimates["extrapolate"]["predicted_relative_loss"]
    gains = {arm: estimates[arm]["predicted_relative_loss"] - baseline for arm in CONTROLS}
    return {
        "n": len(repeats),
        "arms": estimates,
        "half_hessian_trace_hot_cold_covariance": covariance,
        "cross_contribution_to_extrapolate_variance": 2 * hot_weight * cold_weight * covariance,
        "paired_gains": gains,
        "primary": _pick(gains, CONTROLS),
        "average": _pick(gains, AVERAGES),
        "cooldown": _pick(gains, COOLDOWNS),
    }


def loss_labels(
    repeats: list[Replicate], valley: Valley, policy: LabelPolicy
) -> tuple[dict, list[tuple[Seed, dict[str, float]]]]:
    rows = [
        (
            repeat.seed,
            {arm: float(valley.loss(position)) for arm, position in repeat.positions.items()},
        )
        for repeat in repeats
    ]
    result = label(rows, policy, controls=CONTROLS, cooldowns=COOLDOWNS)
    result["average"] = strongest(
        result["pairs"], AVERAGES, result["arm_mean_losses"], len(rows), policy
    )
    result["excess_loss"] = excess_statistics(rows, result, policy)
    # Diagnostic plug-in means from label repeats only, not a deployed mean oracle.
    result["loss_at_empirical_mean"] = {
        arm: float(valley.loss(np.mean([r.positions[arm] for r in repeats], axis=0)))
        for arm in result["arm_mean_losses"]
    }
    return result, rows


def excess_statistics(
    rows: list[tuple[Seed, dict[str, float]]], result: dict, policy: LabelPolicy
) -> dict:
    n = len(rows)
    if not n:
        return {"status": "insufficient"}
    comparator = result["primary"]["comparator"]
    excess = result["arm_mean_losses"][comparator]  # V(0)=0, the common exact lower bound.
    samples = {
        arm: np.array([losses[arm] for _, losses in rows]) for arm in (*CONTROLS, "extrapolate")
    }
    contrasts = {
        arm: paired_summary((1 - EXCESS_REDUCTION) * samples[arm] - samples["extrapolate"], policy)
        for arm in CONTROLS
    }
    min_interval, denominator_interval = None, None
    if n >= 2:
        # Simultaneous arm intervals propagate through the minimum expected loss.
        min_interval = [min(contrasts[arm]["interval"][i] for arm in CONTROLS) for i in (0, 1)]
        arm_intervals = [paired_summary(samples[arm], policy)["interval"] for arm in CONTROLS]
        denominator_interval = [min(interval[i] for interval in arm_intervals) for i in (0, 1)]
    valid = (
        n >= policy.min_repeats
        and denominator_interval is not None
        and denominator_interval[0] > policy.zero_tolerance
    )
    return {
        "optimal_loss": 0.0,
        "denominator": excess,
        "denominator_interval": denominator_interval,
        "relative_reduction": result["primary"]["gain"] / excess if valid else None,
        "target_reduction": EXCESS_REDUCTION,
        "contrast_to_target": contrasts[comparator]["gain"],
        "interval": min_interval,
        "paired_control_contrasts": contrasts,
        "status": policy.status(min_interval, n) if valid else "insufficient",
    }


def _mean_radius(samples: Array, critical: float) -> float:
    # Simultaneous coordinate intervals give this Euclidean error bound.
    return float(critical * np.linalg.norm(samples.std(axis=0, ddof=1)) / np.sqrt(len(samples)))


def curve(
    valley: Valley,
    noiseless: Array,
    cold: Array,
    hot: Array,
    third: Array,
    calibration: dict,
    validation_temperature: dict,
    reversed_direction: bool,
    critical: float,
    bias_tolerance: float,
) -> dict:
    """Use only fit repeats for the first two points and an independent third repeat pool."""
    if len(cold) < 4 or len(hot) != len(cold) or len(third) < 2:
        return {"status": "insufficient", "reason": "too_few_curve_repeats"}
    split = len(cold) // 2
    b_c, b_h, b_q = (
        (values[:, :-1] - noiseless[:-1]) @ valley.transform.T for values in (cold, hot, third)
    )
    fit_cold, fit_hot = b_c[split:], b_h[split:]
    cold_mean, hot_mean = fit_cold.mean(axis=0), fit_hot.mean(axis=0)
    cold_radius, hot_radius = (_mean_radius(values, critical) for values in (fit_cold, fit_hot))
    bounds = {}
    for name, mean, radius in (("cold", cold_mean, cold_radius), ("hot", hot_mean, hot_radius)):
        norm = float(np.linalg.norm(mean))
        bounds[name] = [max(0.0, norm - radius), norm + radius]
    output = {"bias_norm_intervals": bounds, "bias_equivalence_tolerance": bias_tolerance}
    if all(interval[1] <= bias_tolerance for interval in bounds.values()):
        return {**output, "status": "rejected", "reason": "zero_bias"}
    direction = b_c[:split].mean(axis=0)
    norm = float(np.linalg.norm(direction))
    if norm == 0:
        return {**output, "status": "insufficient", "reason": "unresolved_bias"}
    direction /= norm
    policy = LabelPolicy(2, critical, 0)
    cold_summary = paired_summary(fit_cold @ direction, policy)
    hot_summary = paired_summary(fit_hot @ direction, policy)
    third_summary = paired_summary(b_q @ direction, policy)
    projected_difference = (fit_hot - fit_cold) @ direction
    difference = paired_summary(projected_difference, policy)
    output.update(
        {
            "cold_projected": cold_summary,
            "hot_projected": hot_summary,
            "third_projected": third_summary,
            "hot_minus_cold_projected": difference,
            "direction_fit_count": split,
            "bias_fit_count": len(cold) - split,
            "third_count": len(third),
            "direction": direction.tolist(),
        }
    )
    if any(point["status"] != "positive" for point in (cold_summary, hot_summary)):
        return {**output, "status": "insufficient", "reason": "unresolved_bias"}
    # Wrong-direction control applies a sign-reversed extrapolation from the same C.
    orientation = -1 if reversed_direction else 1
    alignment = paired_summary(orientation * projected_difference, policy)
    output["alignment_toward_noiseless"] = alignment
    if alignment["status"] == "negative":
        return {**output, "status": "rejected", "reason": "wrong_direction"}
    slope = float(np.log(hot_summary["gain"] / cold_summary["gain"]) / np.log(calibration["c"]))
    output["slope"] = slope
    c_lower, c_upper = calibration["ratio"]["interval"]
    hot_lower, hot_upper = hot_summary["interval"]
    cold_lower, cold_upper = cold_summary["interval"]
    log_bias_ratios = np.log([hot_lower / cold_upper, hot_upper / cold_lower])
    slopes = log_bias_ratios[:, None] / np.log([c_lower, c_upper])
    slope_interval = [float(slopes.min()), float(slopes.max())]
    output["slope_interval"] = slope_interval
    ratio = validation_temperature["ratio_to_cold"]
    if (
        alignment["status"] != "positive"
        or third_summary["status"] != "positive"
        or ratio is None
        or ratio["interval"][0] <= c_upper
    ):
        return {**output, "status": "insufficient", "reason": "unresolved_third_point"}

    third_mean = b_q.mean(axis=0)
    third_radius = _mean_radius(b_q, critical)
    weight = (ratio["value"] - 1) / (calibration["c"] - 1)
    ratio_lower, ratio_upper = ratio["interval"]
    weight_bounds = [(ratio_lower - 1) / (c_upper - 1), (ratio_upper - 1) / (c_lower - 1)]
    fit_third = cold_mean + weight * (hot_mean - cold_mean)
    error_norm = float(np.linalg.norm(third_mean - fit_third))
    denominator = float(np.linalg.norm(third_mean))
    output.update(
        {
            "third_predicted_bias": fit_third.tolist(),
            "third_measured_bias": third_mean.tolist(),
            "residual_denominator": denominator,
            "residual_denominator_interval": [
                max(0.0, denominator - third_radius),
                denominator + third_radius,
            ],
            "third_relative_residual": error_norm / denominator,
        }
    )
    if denominator <= third_radius:
        return {**output, "status": "insufficient", "reason": "unresolved_residual_denominator"}
    # Triangle bounds propagate fit, validation, and both measured noise ratios.
    weight_error = max(abs(bound - weight) for bound in weight_bounds)
    error_radius = (
        third_radius
        + max(abs(1 - bound) for bound in weight_bounds) * cold_radius
        + max(abs(bound) for bound in weight_bounds) * hot_radius
        + weight_error * float(np.linalg.norm(hot_mean - cold_mean))
    )
    residual_interval = [
        max(0.0, error_norm - error_radius) / (denominator + third_radius),
        (error_norm + error_radius) / (denominator - third_radius),
    ]
    output["third_relative_residual_interval"] = residual_interval
    slope_lo, slope_hi = slope_interval
    residual_lo, residual_hi = residual_interval
    if 0.7 <= slope_lo and slope_hi <= 1.3 and residual_hi <= 0.2:
        return {**output, "status": "passed", "reason": "linear_response"}
    if slope_hi < 0.7 or slope_lo > 1.3 or residual_lo > 0.2:
        return {**output, "status": "rejected", "reason": "curve"}
    return {**output, "status": "insufficient", "reason": "unresolved_curve_threshold"}
