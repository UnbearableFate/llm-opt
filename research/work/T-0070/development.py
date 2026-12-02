"""Two small development profiles for the offline curve estimator."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from physopt.experiments.n1_valley import batch, mechanism
from physopt.experiments.n1_valley.batch_diagnostics import calibrate, third_temperature
from physopt.experiments.n1_valley.batch_report import MODES
from physopt.experiments.n1_valley.model import ETA, POLYNOMIAL_RADIUS, Valley

CRITICAL = 4.5
DRAW_COUNT = 512
CALIBRATION_ROOT = 68


def _two_step_reference(instance, valley, nodes):
    """Integrate the scalar mode update after the first Gaussian perturbation."""
    cell = instance.cell
    assert cell.steps == 2
    abscissa, weights = np.polynomial.hermite.hermgauss(nodes)

    def gradient(z):
        edge = np.clip(z, -POLYNOMIAL_RADIUS, POLYNOMIAL_RADIUS)
        a, q = cell.cubic, cell.quartic
        return edge + a * edge**2 + q * edge**3 + (z - edge) * (1 + 2 * a * edge + 3 * q * edge**2)

    start = valley.transform @ valley.fork[:-1]
    rate = ETA * (valley.transform @ valley.transform.T)
    first = start - rate @ gradient(start)
    variance = ETA**2 * (valley.transform**2 @ batch.noise_scale(instance) ** 2)
    result = {}
    for name, size in zip(mechanism.POINTS, batch.batch_sizes(cell), strict=True):
        inputs = first[:, None] + np.sqrt(2 * variance[:, None] / size) * abscissa
        average_gradient = gradient(inputs) @ weights / np.sqrt(np.pi)
        # The second innovation is centered, and the two-step tail contains only update 2.
        result[name] = -rate @ (average_gradient - gradient(first))
    return result


def _measure(instance, pair_blocks, baseline_results, scalar):
    valley = Valley(instance.cell, instance.structure_seed)
    started = perf_counter()
    calibration = calibrate(instance, valley, CALIBRATION_ROOT, DRAW_COUNT, CRITICAL, 0.8)
    validation = (
        third_temperature(instance, valley, CALIBRATION_ROOT, DRAW_COUNT, CRITICAL, calibration)
        if calibration["c"] is not None
        else {}
    )
    calibration_seconds = perf_counter() - started
    reference = mechanism.noiseless_tail(valley)
    if baseline_results is not None:
        with gzip.open(baseline_results / f"{instance.cell.id}.json.gz", "rt") as source:
            baseline = json.load(source)
        assert baseline["instance"]["cell"]["steps"] == instance.cell.steps
        assert baseline["instance"]["cell"]["fast_dim"] == instance.cell.fast_dim
        assert baseline["calibration"]["status"] == calibration["status"]
        if calibration["c"] is not None:
            for reproduced, recorded in (
                (calibration["ratio"], baseline["calibration"]["ratio"]),
                (validation["ratio_to_cold"], baseline["third_temperature"]["ratio_to_cold"]),
            ):
                np.testing.assert_allclose(reproduced["interval"], recorded["interval"], rtol=1e-12)
            np.testing.assert_allclose(reference, baseline["noiseless_tail"], atol=1e-14)
        calibration = baseline["calibration"]
        validation = baseline.get("third_temperature", {})

    samplings = {
        "iid": mechanism.CurveSampling(2 * pair_blocks, False, 40851, 61031),
        "antithetic": mechanism.CurveSampling(pair_blocks, True, 70477, 92051),
    }
    costs = batch.cost_plan(instance, DRAW_COUNT)
    result = {
        "structure": instance.cell.id,
        "fast_dim": instance.cell.fast_dim,
        "steps": instance.cell.steps,
        "calibration_seconds": calibration_seconds,
        "calibration_cost": {
            "fit_update_probes": 2 * DRAW_COUNT,
            "third_update_probes": DRAW_COUNT if validation else 0,
            "fit_gradient_samples": costs["calibration_gradient_samples"],
            "third_gradient_samples": costs["third_point_calibration_gradient_samples"]
            if validation
            else 0,
        },
        "modes": {},
    }
    if scalar:
        expected = _two_step_reference(instance, valley, 64)
        for name, check in _two_step_reference(instance, valley, 96).items():
            np.testing.assert_allclose(expected[name], check, atol=1e-12, rtol=0)
        result["scalar_reference_bias"] = {key: value.tolist() for key, value in expected.items()}

    for mode, shared in MODES.items():
        estimates = {
            name: mechanism.measure_curve(
                instance,
                valley,
                reference,
                calibration,
                validation,
                settings,
                shared=shared,
                critical=CRITICAL,
                bias_tolerance=0.01,
            )
            for name, settings in samplings.items()
        }
        result["modes"][mode] = estimates
        if calibration["c"] is None:
            continue
        for point in mechanism.POINTS:
            assert (
                estimates["iid"]["path_cost"]["points"][point]
                == estimates["antithetic"]["path_cost"]["points"][point]
            )
            if scalar:
                for report in estimates.values():
                    stats = report["curve_mean_errors"][point]
                    discrepancy = np.subtract(stats["mean_bias"], expected[point])
                    stats["error_against_scalar_reference"] = discrepancy.tolist()
                    standardized = discrepancy / stats["coordinate_se"]
                    stats["scalar_error_in_se"] = standardized.tolist()
                    assert np.all(np.abs(standardized) <= CRITICAL)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("scalar", "valley"))
    parser.add_argument("--baseline-results", type=Path, help="EV-0025 raw results directory")
    args = parser.parse_args()
    scalar = args.profile == "scalar"
    if scalar and args.baseline_results is not None:
        parser.error("archived results apply only to the valley profile")
    dim, steps, blocks = (2, 2, 1024) if scalar else (64, 512, 64)
    results = [
        _measure(batch.resize(item, dim, steps), blocks, args.baseline_results, scalar)
        for item in batch.instances("development")
        if not scalar or item.family == "strong"
    ]
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
