"""Offline fixed-eta curve sampling with independent blocks and bounded path batches."""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from . import batch
from .batch_diagnostics import curve
from .model import ETA, Array, Valley
from .simulation import Seed, _path, seed_entropy

POINTS = (*batch.BATCH_NAMES, "third")


@dataclass(frozen=True)
class CurveSampling:
    blocks: int
    antithetic: bool
    fit_root: int
    third_root: int
    max_paths: int = 32

    def __post_init__(self) -> None:
        if self.blocks < 4:
            raise ValueError("at least four independent curve blocks are required")
        if min(self.fit_root, self.third_root) < 0:
            raise ValueError("seed roots must be nonnegative")
        if self.max_paths < self.paths_per_block:
            raise ValueError("path cap must accommodate one block")

    @property
    def paths_per_block(self) -> int:
        return 2 if self.antithetic else 1

    def path_cost(self, instance: batch.Instance) -> dict:
        steps = instance.cell.steps
        paths = self.blocks * self.paths_per_block
        points = {
            name: {
                "paths": paths,
                "updates_per_path": steps,
                "gradient_samples_per_path": size * steps,
                "updates": paths * steps,
                "gradient_samples": paths * size * steps,
            }
            for name, size in zip(POINTS, batch.batch_sizes(instance.cell), strict=True)
        }
        return {
            "paths_per_point_per_block": self.paths_per_block,
            "points": points,
            "paths": 3 * paths,
            "updates": 3 * paths * steps,
            "gradient_samples": sum(point["gradient_samples"] for point in points.values()),
        }

    def seed(self, index: int, third: bool) -> Seed:
        scheme = "antithetic" if self.antithetic else "iid"
        return Seed(
            self.third_root if third else self.fit_root,
            f"{scheme}_curve_{'third' if third else 'fit'}",
            index,
        )


def noiseless_tail(valley: Valley) -> Array:
    cell = valley.cell
    draws = np.zeros((cell.steps, 1, cell.fast_dim))
    return batch._tail(_path(valley, draws, np.full(cell.steps, ETA)))[0]


def _sample(
    instance: batch.Instance, valley: Valley, sampling: CurveSampling, shared: bool, *, third: bool
) -> tuple[Array, ...]:
    count = 1 if third else 2
    result = tuple(np.empty((sampling.blocks, instance.cell.fast_dim + 1)) for _ in range(count))
    chunk = sampling.max_paths // sampling.paths_per_block
    for start in range(0, sampling.blocks, chunk):
        stop = min(start + chunk, sampling.blocks)
        means = batch.branch_means(
            instance,
            valley,
            [sampling.seed(index, third) for index in range(start, stop)],
            shared,
            third_only=third,
            antithetic=sampling.antithetic,
        )
        for values, measured in zip(result, means, strict=True):
            values[start:stop] = measured
    return result


def _mean_errors(
    valley: Valley, reference: Array, errors: tuple[Array, ...], critical: float
) -> dict:
    report = {}
    for name, values in zip(POINTS, errors, strict=True):
        bias = (values[:, :-1] - reference[:-1]) @ valley.transform.T
        mean = bias.mean(axis=0)
        se = bias.std(axis=0, ddof=1) / np.sqrt(len(bias))
        report[name] = {
            "independent_blocks": len(bias),
            "mean_bias": mean.tolist(),
            "coordinate_se": se.tolist(),
            "coordinate_intervals": np.column_stack(
                (mean - critical * se, mean + critical * se)
            ).tolist(),
            "mean_error_radius": float(critical * np.linalg.norm(se)),
        }
    return report


def _calibration_effects(fitted: dict, errors: dict, measured: dict, validation: dict) -> dict:
    """Propagate calibration endpoints at fixed means, separately from curve sampling."""
    c = measured["c"]
    c_low, c_high = measured["ratio"]["interval"]
    effects = {}
    if "slope" in fitted:
        cold, hot = (fitted[f"{name}_projected"] for name in batch.BATCH_NAMES)
        log_ratio = np.log(hot["gain"] / cold["gain"])
        effects["slope_c_only_interval"] = sorted((log_ratio / np.log([c_low, c_high])).tolist())
        effects["slope_sampling_only_interval"] = (
            np.log(
                [hot["interval"][0] / cold["interval"][1], hot["interval"][1] / cold["interval"][0]]
            )
            / np.log(c)
        ).tolist()
    ratio = validation["ratio_to_cold"]
    if ratio is not None:
        q = ratio["value"]
        q_low, q_high = ratio["interval"]
        weight = (q - 1) / (c - 1)
        # Both ratios share the measured cold trace. Retain the curve's rectangular bounds
        # when the temperature order is resolved, and use all corners for diagnostics.
        corners = [(temp - 1) / (base - 1) for temp in (q_low, q_high) for base in (c_low, c_high)]
        c_only = [(q - 1) / (base - 1) for base in (c_low, c_high)]
        cold, hot, third = (errors[name] for name in POINTS)
        delta = float(np.linalg.norm(np.subtract(hot["mean_bias"], cold["mean_bias"])))
        effects.update(
            third_weight=weight,
            third_weight_calibration_interval=[min(corners), max(corners)],
            third_prediction_c_only_radius=max(abs(x - weight) for x in c_only) * delta,
            third_prediction_calibration_radius=max(abs(x - weight) for x in corners) * delta,
            third_residual_sampling_only_radius=(
                third["mean_error_radius"]
                + abs(1 - weight) * cold["mean_error_radius"]
                + abs(weight) * hot["mean_error_radius"]
            ),
        )
    return effects


def measure_curve(
    instance: batch.Instance,
    valley: Valley,
    reference: Array,
    calibration: dict,
    validation_temperature: dict,
    sampling: CurveSampling,
    *,
    shared: bool,
    critical: float,
    bias_tolerance: float,
) -> dict:
    """Estimate the existing curve from one offline sampling scheme and measured ratios."""
    started = perf_counter()
    output = {
        "sampling": asdict(sampling),
        "shared_noise": shared,
        "critical_value": critical,
        "noiseless_tail": reference.tolist(),
        "local_reference": valley.reference().tolist(),
        "calibration": calibration,
        "third_temperature": validation_temperature,
    }
    if calibration["c"] is None:
        return {
            **output,
            "curve": {"status": "insufficient", "reason": calibration["status"]},
            "elapsed_seconds": perf_counter() - started,
        }

    fit_start = perf_counter()
    cold, hot = _sample(instance, valley, sampling, shared, third=False)
    third_start = perf_counter()
    fit_seconds = third_start - fit_start
    (third,) = _sample(instance, valley, sampling, shared, third=True)
    third_seconds = perf_counter() - third_start
    split = sampling.blocks // 2
    errors = _mean_errors(valley, reference, (cold[split:], hot[split:], third), critical)
    fitted = curve(
        valley,
        reference,
        cold,
        hot,
        third,
        calibration,
        validation_temperature,
        instance.reversed,
        critical,
        bias_tolerance,
    )
    return {
        **output,
        "curve": fitted,
        "curve_mean_errors": errors,
        "calibration_effects": _calibration_effects(
            fitted, errors, calibration, validation_temperature
        ),
        "block_tail_means": {
            name: values.tolist() for name, values in zip(POINTS, (cold, hot, third), strict=True)
        },
        "first_block_seed_entropy": {
            name: seed_entropy(instance.cell, sampling.seed(0, third_pool))
            for name, third_pool in (("fit", False), ("third", True))
        },
        "path_cost": sampling.path_cost(instance),
        "peak_paths_per_batch": min(sampling.blocks, sampling.max_paths // sampling.paths_per_block)
        * sampling.paths_per_block,
        "fit_seconds": fit_seconds,
        "third_seconds": third_seconds,
        "elapsed_seconds": perf_counter() - started,
    }
