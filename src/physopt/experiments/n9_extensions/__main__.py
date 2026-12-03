"""Pinned CPU runs are launched through research/work/n9-extensions/cpu.sh."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..n9_harmonic.moments import make_modes
from ..n9_harmonic.staircase import PROBE_STRIDE, WINDOWS
from ..n9_harmonic.study import OBSERVABLES, PRIMARY_STEPS
from . import adam, gaussian, shape
from .response import forecast_beta

SCHEMA = "n9-extensions-v1"


def timing():
    """Price kernels and assess precision on a subset outside the proposed evidence grid."""
    timings = {}

    def timed(name, operation, *args, **kwargs):
        begin = perf_counter()
        result = operation(*args, **kwargs)
        timings[name] = perf_counter() - begin
        return result

    modes = make_modes("log_uniform", 1.0, 24)
    windows = (128, 256, 512)
    exact_durations = (156, 625)
    timed("river", gaussian.run, gaussian.Dynamics(modes), 0.0001, exact_durations, windows, 16)
    timed(
        "sharpness",
        gaussian.run,
        gaussian.Dynamics(modes, edge=True),
        0.0,
        exact_durations,
        windows,
        16,
    )
    shape_toy = timed("shape", shape.run, modes, 256, (0.2,), windows, 16)["cells"][0]
    setting = adam.Setting()
    indices = setting.bootstrap()
    stationary = timed(
        "adam_one_stationary_cell",
        adam.stationary_cell,
        setting,
        adam.ALIGNED_RATE,
        adam.ALIGNED_BATCH,
        (0, 0),
        indices,
    )
    start = timed(
        "adam_checkpoint",
        adam.burn_in,
        setting,
        adam.ALIGNED_RATE,
        adam.ALIGNED_BATCH,
        setting.rng(1),
    )
    rows, response, reasons, gamma = timed(
        "adam_staircase", adam.response, setting, start, adam.WINDOWS, indices
    )
    probe_durations = (256, 2048)
    if not stationary["relative_drift"]["resolved_within_limit"]:
        reasons.append("toy aligned stationary-window drift unresolved")
    log_steps = np.log(PRIMARY_STEPS)
    centered = log_steps - log_steps.mean()
    log_slope_weights = centered / (centered @ centered)
    gamma_ci = adam.interval(gamma)
    projection = []
    endpoints = []
    for p, power in enumerate((0.5, 1.0, 2.0)):
        cells = [
            timed(
                f"adam_endpoint_p{power}_{duration}",
                adam.cooling_cell,
                setting,
                start,
                power,
                duration,
                0,
                response,
                indices,
                (4, p, duration),
            )
            for duration in probe_durations
        ]
        endpoints.extend(
            {"power": power, "steps": duration, **cell}
            for duration, cell in zip(probe_durations, cells, strict=True)
        )
        bounds = gamma_ci["interval_95"]
        betas = [forecast_beta(power, value) for value in bounds] if bounds else [None, None]
        beta_half_width = abs(betas[1] - betas[0]) / 2 if None not in betas else None
        for name in OBSERVABLES:
            sd = max(
                float(
                    np.std(
                        np.log(np.asarray(cell["by_ensemble"][name])[indices].mean(axis=1)), ddof=1
                    )
                )
                for cell in cells
            )
            # L1 is conservative for unknown correlations if other endpoints have similar log SD.
            slope_half_width = float(1.96 * sd * np.sum(np.abs(log_slope_weights)))
            total_half_width = (
                slope_half_width + beta_half_width if beta_half_width is not None else None
            )
            projection.append(
                {
                    "power": power,
                    "observable": name,
                    "projected_endpoint_only_half_width": slope_half_width,
                    "beta_half_width": beta_half_width,
                    "projected_difference_half_width": total_half_width,
                    "precision_supported_on_toy": (
                        total_half_width is not None and total_half_width <= 0.05 and not reasons
                    ),
                }
            )
    return {
        "seconds": timings,
        "toy_adam_settings": vars(setting),
        "toy_adam_durations": list(probe_durations),
        "toy_adam_response_reasons": reasons,
        "toy_adam_stationary": stationary,
        "toy_adam_gamma_interval": gamma_ci,
        "toy_adam_staircase": rows,
        "toy_adam_endpoints": endpoints,
        "adam_precision_projection": projection,
        "toy_shape_reference_selected": shape_toy["reference"]["selected"],
        "toy_shape_reference_first_order_resolved": shape_toy["reference"]["first_order_resolved"],
        "toy_shape_reference_final_evaluations": [
            row["evaluations"]
            for row in shape_toy["reference"]["starts"]
            if row["point"] == "final"
        ],
    }


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("river", "sharpness", "adam", "shape", "timing"):
        command = commands.add_parser(name)
        command.add_argument("--out", required=True, type=Path)
        if name in ("river", "sharpness", "shape"):
            command.add_argument("--staircase-windows", type=int, nargs=3, default=WINDOWS)
            command.add_argument("--probe-stride", type=int, default=PROBE_STRIDE)
        if name in ("river", "shape"):
            command.add_argument(
                "--spectrum", choices=("log_uniform", "inverse_sqrt"), default="log_uniform"
            )
            command.add_argument("--modes", type=int, default=32)
        if name in ("river", "sharpness", "adam"):
            command.add_argument("--durations", type=int, nargs="+", default=PRIMARY_STEPS)
        if name == "river":
            command.add_argument("--river-rate", type=float, default=0.0001)
        if name == "shape":
            command.add_argument("--steps", type=int, default=250)
        if name == "adam":
            command.add_argument("--staircase-windows", type=int, nargs=3, default=adam.WINDOWS)
            for name, default in vars(adam.Setting()).items():
                command.add_argument(f"--{name}", type=int, default=default)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    command = args.command
    if command in ("river", "sharpness", "adam") and (
        min(args.durations) < 2 or sorted(set(args.durations)) != list(args.durations)
    ):
        cli.error("durations must be unique, increasing and at least 2")
    if command in ("river", "sharpness", "shape") and (
        args.probe_stride < 1 or min(args.staircase_windows) < 8
    ):
        cli.error("use positive probe stride and three windows of at least 8 updates")
    if command in ("river", "shape"):
        if args.modes < 2:
            cli.error("use at least two modes")
        modes = make_modes(args.spectrum, 1.0, args.modes)

    if command == "river":
        if not np.isfinite(args.river_rate) or args.river_rate < 0:
            cli.error("river rate must be finite and nonnegative")
        result = gaussian.run(
            gaussian.Dynamics(modes),
            args.river_rate,
            args.durations,
            args.staircase_windows,
            args.probe_stride,
        )
    elif command == "sharpness":
        curvature = np.array([1.8])
        modes = gaussian.Modes(curvature, curvature.copy(), np.ones(1))
        result = {}
        for label, edge in [("fixed", False), ("edge", True)]:
            result[label] = gaussian.run(
                gaussian.Dynamics(modes, edge),
                0.0,
                args.durations,
                args.staircase_windows,
                args.probe_stride,
            )
    elif command == "adam":
        setting = adam.Setting(**{key: getattr(args, key) for key in vars(adam.Setting())})
        if (
            setting.seed < 0
            or min(setting.ensembles, setting.paths, setting.sample) < 2
            or setting.burn < 1
            or setting.resamples < 100
            or min(args.staircase_windows) < 8
        ):
            cli.error(
                "use nonnegative seed, at least two ensembles, paths and samples, positive burn, "
                "at least 100 resamples and three staircase windows of at least 8 updates"
            )
        result = adam.run(setting, args.durations, args.staircase_windows)
    elif command == "shape":
        if args.steps < shape.KNOTS:
            cli.error("use at least 32 updates for the 32-knot reference")
        result = shape.run(
            modes, args.steps, windows=args.staircase_windows, stride=args.probe_stride
        )
    else:
        result = timing()

    record = {
        "schema": SCHEMA,
        "command": command,
        "input": {key: value for key, value in vars(args).items() if key not in ("out", "command")},
        "result": result,
    }
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
