"""Two-repeat quadratic predictions and independent paired loss labels."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .model import Array
from .simulation import ARMS, PRIMARY_CONTROLS, Replicate, Seed

PAIR_CONTROLS = (*PRIMARY_CONTROLS, "cooldown")
STATUSES = ("positive", "negative", "zero", "indistinguishable", "insufficient", "missing")


def _check_stream(seeds: list[Seed], domain: str) -> None:
    if len(set(seeds)) != len(seeds) or any(seed.domain != domain for seed in seeds):
        raise ValueError(f"expected distinct {domain} repeats")


def _sign(gain: float) -> str:
    if gain > 0:
        return "positive"
    if gain < 0:
        return "negative"
    return "zero"


def predict(repeats: list[Replicate], reference: Array, gradient: Array, hessian: Array) -> dict:
    """Estimate E[L] minus the common reference loss, without any observed loss."""
    if len(repeats) != 2:
        raise ValueError("predict requires exactly two repeats")
    _check_stream([repeat.seed for repeat in repeats], "prediction")

    arms = {}
    differences = {}
    for arm in ARMS:
        first, second = (repeat.positions[arm] - reference for repeat in repeats)
        diff = first - second
        differences[arm] = diff
        linear = float(0.5 * (first + second) @ gradient)
        bias = float(0.5 * first @ hessian @ second)
        variance = float(0.25 * diff @ hessian @ diff)
        arms[arm] = {
            "linear_progress": linear,
            "quadratic_bias": bias,
            "quadratic_variance": variance,
            "predicted_relative_loss": linear + bias + variance,
        }

    covariance = float(0.25 * differences["hot_branch"] @ hessian @ differences["cold_branch"])
    extrapolated = arms["extrapolate"]["predicted_relative_loss"]
    gains = {arm: arms[arm]["predicted_relative_loss"] - extrapolated for arm in PAIR_CONTROLS}
    chosen = min(PRIMARY_CONTROLS, key=gains.__getitem__)
    return {
        "arms": arms,
        "half_hessian_trace_hot_cold_covariance": covariance,
        "paired_gains": gains,
        "primary": {"comparator": chosen, "gain": gains[chosen], "sign": _sign(gains[chosen])},
        "cooldown": {"gain": gains["cooldown"], "sign": _sign(gains["cooldown"])},
        "n": len(repeats),
    }


@dataclass(frozen=True)
class LabelPolicy:
    min_repeats: int
    critical_value: float
    zero_tolerance: float

    def __post_init__(self) -> None:
        if self.min_repeats < 2:
            raise ValueError("minimum label repeats must be at least two")
        if not np.isfinite(self.critical_value) or self.critical_value <= 0:
            raise ValueError("critical value must be positive and finite")
        if not np.isfinite(self.zero_tolerance) or self.zero_tolerance < 0:
            raise ValueError("zero tolerance must be nonnegative and finite")

    def status(self, interval: list[float] | None, count: int) -> str:
        if count < self.min_repeats or interval is None:
            return "insufficient"
        lower, upper = interval
        tolerance = self.zero_tolerance
        if lower > tolerance:
            return "positive"
        if upper < -tolerance:
            return "negative"
        if lower >= -tolerance and upper <= tolerance:
            return "zero"
        return "indistinguishable"


def label(rows: list[tuple[Seed, dict[str, float]]], policy: LabelPolicy) -> dict:
    """Estimate means by arm first, then take the better constant-temperature arm."""
    seeds = [seed for seed, _ in rows]
    _check_stream(seeds, "label")
    n = len(rows)
    if n == 0:
        empty = {"gain": None, "interval": None, "status": "insufficient"}
        return {
            "n": 0,
            "arm_mean_losses": {},
            "pairs": {},
            "raw_paired_gains": [],
            "primary": {"comparator": None, **empty},
            "cooldown": empty,
        }

    losses = {arm: np.asarray([row[arm] for _, row in rows]) for arm in ARMS}
    if not all(np.isfinite(values).all() for values in losses.values()):
        raise ValueError("label losses must be finite")
    paired = {arm: losses[arm] - losses["extrapolate"] for arm in PAIR_CONTROLS}
    pairs = {}
    for arm, values in paired.items():
        gain = float(values.mean())
        se = float(values.std(ddof=1) / np.sqrt(n)) if n >= 2 else None
        interval = (
            [gain - policy.critical_value * se, gain + policy.critical_value * se]
            if se is not None
            else None
        )
        pairs[arm] = {
            "gain": gain,
            "paired_se": se,
            "interval": interval,
            "status": policy.status(interval, n),
        }

    means = {arm: float(values.mean()) for arm, values in losses.items()}
    chosen = min(PRIMARY_CONTROLS, key=means.__getitem__)
    # If the two paired intervals cover jointly, this interval covers their minimum.
    interval = (
        None
        if n < 2
        else [min(pairs[arm]["interval"][i] for arm in PRIMARY_CONTROLS) for i in (0, 1)]
    )
    return {
        "n": n,
        "arm_mean_losses": means,
        "pairs": pairs,
        "raw_paired_gains": [
            {arm: float(paired[arm][i]) for arm in PAIR_CONTROLS} for i in range(n)
        ],
        "primary": {
            "comparator": chosen,
            "gain": pairs[chosen]["gain"],
            "interval": interval,
            "status": policy.status(interval, n),
        },
        "cooldown": pairs["cooldown"],
    }


def summarize(planned_ids: list[str], results: dict[str, dict], comparison: str) -> dict:
    if len(set(planned_ids)) != len(planned_ids) or not set(results).issubset(planned_ids):
        raise ValueError("results must be keyed by distinct planned cells")
    counts: Counter = Counter()
    prediction_counts: Counter = Counter()
    correct = 0
    for cell_id in planned_ids:
        if cell_id not in results:
            counts["missing"] += 1
            continue
        record = results[cell_id]
        actual = record["label"][comparison]["status"]
        predicted = record["prediction"][comparison]["sign"]
        counts[actual] += 1
        prediction_counts[predicted] += 1
        correct += actual in ("positive", "negative") and actual == predicted

    denominator = len(planned_ids)
    baselines = {sign: counts[sign] for sign in ("positive", "negative")}
    return {
        "denominator": denominator,
        "label_counts": {status: counts[status] for status in STATUSES},
        "prediction_counts": {status: prediction_counts[status] for status in STATUSES[:3]},
        "correct": correct,
        "accuracy_all_planned": correct / denominator if denominator else None,
        "constant_sign_correct": baselines,
        "constant_sign_accuracy_all_planned": {
            sign: count / denominator if denominator else None for sign, count in baselines.items()
        },
    }
