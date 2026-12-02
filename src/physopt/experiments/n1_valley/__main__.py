"""Plan or run the CPU-only N1 river-valley protocol."""

import argparse
import json
from dataclasses import asdict
from time import perf_counter

import numpy as np

from . import batch, batch_report
from .diagnostics import LabelPolicy, label, predict, summarize
from .model import (
    ETA,
    POLYNOMIAL_RADIUS,
    SLOW_CURVATURE,
    STRONG_PROBE_RADIUS,
    STRONG_THRESHOLD,
    STRUCTURE_SEED,
    TAYLOR_RELATIVE_ERROR,
    Cell,
    Valley,
    grid,
    reduce_development,
)
from .simulation import (
    ARMS,
    EMA_DECAY,
    Seed,
    cost_plan,
    seed_entropy,
    simulate,
    weights,
)

SCHEMA_VERSION = 1


def describe(cell: Cell) -> dict:
    return {
        **asdict(cell),
        "total_fast_quartic": cell.quartic,
        "strong": cell.strong,
        "curvature_change_at_probe_radius": cell.curvature_change(STRONG_PROBE_RADIUS),
        "taylor_radius": cell.taylor_radius,
    }


def budget(cells: tuple[Cell, ...], label_repeats: int) -> dict:
    steps = sum(9 * cell.steps for cell in cells)
    samples = sum(9 * cell.steps * cell.batch for cell in cells)
    return {
        "cells": len(cells),
        "prediction_repeats_per_cell": 2,
        "label_repeats_per_cell": label_repeats,
        "gradient_steps": steps * (label_repeats + 2),
        "gradient_samples": samples * (label_repeats + 2),
        "gpu_hours": 0,
        "real_tokens": 0,
    }


def _header(split: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "split": split,
        "structure_seed": STRUCTURE_SEED,
        "hot_step_size": ETA,
        "slow_curvature": SLOW_CURVATURE,
        "polynomial_radius": POLYNOMIAL_RADIUS,
        "taylor_relative_error_bound": TAYLOR_RELATIVE_ERROR,
        "strong_probe_radius": STRONG_PROBE_RADIUS,
        "strong_threshold": STRONG_THRESHOLD,
        "ema_decay": EMA_DECAY,
        "numpy_version": np.__version__,
    }


def _seed_record(cell: Cell, seed: Seed) -> dict:
    return {**asdict(seed), "seed_sequence_entropy": seed_entropy(cell, seed)}


def _run_cell(
    cell: Cell, predict_root: int, label_root: int, count: int, policy: LabelPolicy
) -> dict:
    valley = Valley(cell)
    reference = valley.reference()
    started = perf_counter()
    prediction_repeats = simulate(valley, [Seed(predict_root, "prediction", i) for i in range(2)])
    predicted = predict(
        prediction_repeats, reference, valley.gradient(reference), valley.hessian(reference)
    )
    prediction_seconds = perf_counter() - started

    started = perf_counter()
    label_repeats = simulate(valley, [Seed(label_root, "label", i) for i in range(count)])
    rows = [
        (repeat.seed, {arm: float(valley.loss(repeat.positions[arm])) for arm in ARMS})
        for repeat in label_repeats
    ]
    actual = label(rows, policy)
    label_seconds = perf_counter() - started

    prediction_radius = [
        {arm: float(valley.max_mode(point)) for arm, point in repeat.positions.items()}
        for repeat in prediction_repeats
    ]
    label_radius = [
        {arm: float(valley.max_mode(point)) for arm, point in repeat.positions.items()}
        for repeat in label_repeats
    ]
    return {
        "config": describe(cell),
        "fork": valley.fork.tolist(),
        "reference": reference.tolist(),
        "cost": cost_plan(cell),
        "checkpoint_coefficients": {
            key: value.tolist() for key, value in weights(cell.steps).items()
        },
        "prediction": predicted,
        "prediction_repeats": [
            {
                "seed": _seed_record(cell, repeat.seed),
                "positions": {arm: point.tolist() for arm, point in repeat.positions.items()},
                "max_fast_mode": radius,
            }
            for repeat, radius in zip(prediction_repeats, prediction_radius, strict=True)
        ],
        "label": actual,
        "label_repeats": [
            {"seed": _seed_record(cell, seed), "losses": losses, "max_fast_mode": radius}
            for (seed, losses), radius in zip(rows, label_radius, strict=True)
        ],
        "taylor_domain": {
            "prediction_outside": {
                arm: sum(row[arm] > cell.taylor_radius for row in prediction_radius) for arm in ARMS
            },
            "label_outside": {
                arm: sum(row[arm] > cell.taylor_radius for row in label_radius) for arm in ARMS
            },
        },
        "prediction_seconds": prediction_seconds,
        "label_seconds": label_seconds,
    }


def _batch_args(commands) -> None:
    for command in ("batch-plan", "batch-run"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--split", choices=("development", "holdout"), required=True)
        for flag in ("label-repeats", "mechanism-repeats", "calibration-draws"):
            subparser.add_argument(f"--{flag}", type=int, required=True)
    run = commands.choices["batch-run"]
    run.add_argument("--cell", help="select one planned instance and report missing instances")
    run.add_argument("--fast-dim", type=int, help="development override")
    run.add_argument("--steps", type=int, help="development override")
    for flag in ("prediction", "label", "calibration", "mechanism", "third", "bootstrap"):
        run.add_argument(f"--{flag}-seed", type=int, required=True)
    for flag in ("min-label-repeats", "bootstrap-repeats"):
        run.add_argument(f"--{flag}", type=int, required=True)
    for flag in (
        "critical-value",
        "zero-tolerance",
        "shape-limit",
        "bias-tolerance",
        "bootstrap-confidence",
    ):
        run.add_argument(f"--{flag}", type=float, required=True)


def _batch_output(args) -> dict:
    if args.mechanism_repeats < 4:
        raise ValueError("require at least four mechanism repeats")
    planned = batch.instances(args.split)
    scheduled = [
        batch_report.bill(
            batch.cost_plan(instance, args.calibration_draws),
            args.label_repeats,
            args.mechanism_repeats,
            2,
        )
        for instance in planned
    ]
    output = {
        **_header(args.split),
        "protocol": "fixed_eta_batch",
        "structure_seed": None,
        "configs": [batch_report.describe(instance) for instance in planned],
        "planned_cost": {key: sum(row[key] for row in scheduled) for key in scheduled[0]},
        "real_tokens": 0,
        "gpu_hours": 0,
        "repeats": {
            "prediction": 2,
            "label": args.label_repeats,
            "mechanism_fit_and_third_each": args.mechanism_repeats,
            "calibration_per_batch": args.calibration_draws,
        },
    }
    if args.command == "batch-plan":
        return output

    policy = LabelPolicy(args.min_label_repeats, args.critical_value, args.zero_tolerance)
    seeds = {
        f"{stage}_seed": getattr(args, f"{stage}_seed")
        for stage in ("prediction", "label", "calibration", "mechanism", "third", "bootstrap")
    }
    if min(seeds.values()) < 0:
        raise ValueError("seed roots must be nonnegative")
    if not np.isfinite(args.shape_limit) or args.shape_limit <= 0:
        raise ValueError("shape limit must be positive and finite")
    if not np.isfinite(args.bias_tolerance) or args.bias_tolerance < 0:
        raise ValueError("bias tolerance must be nonnegative and finite")
    if args.bootstrap_repeats < 2 or not 0 < args.bootstrap_confidence < 1:
        raise ValueError("require at least two bootstrap repeats and confidence in (0, 1)")
    selected = tuple(
        instance for instance in planned if args.cell is None or instance.cell.id == args.cell
    )
    if not selected:
        raise ValueError(f"unknown {args.split} instance {args.cell!r}")
    if args.fast_dim is not None or args.steps is not None:
        selected = tuple(batch.resize(instance, args.fast_dim, args.steps) for instance in selected)

    start = perf_counter()
    results = {
        instance.cell.id: batch_report.run_instance(
            instance,
            **{key: seed for key, seed in seeds.items() if key != "bootstrap_seed"},
            label_n=args.label_repeats,
            mechanism_n=args.mechanism_repeats,
            calibration_draws=args.calibration_draws,
            shape_limit=args.shape_limit,
            bias_tolerance=args.bias_tolerance,
            label_policy=policy,
        )
        for instance in selected
    }
    return {
        **output,
        "results": results,
        "label_policy": asdict(policy),
        "seed_roots": seeds,
        "shape_limit": args.shape_limit,
        "bias_tolerance": args.bias_tolerance,
        "bootstrap_repeats": args.bootstrap_repeats,
        "bootstrap_confidence": args.bootstrap_confidence,
        "by_noise_mode": batch_report.summarize_instances(
            planned,
            results,
            args.bootstrap_seed,
            args.bootstrap_repeats,
            args.bootstrap_confidence,
            policy,
        ),
        "elapsed_seconds": perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "run"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--split", choices=("development", "holdout"), required=True)
        subparser.add_argument("--label-repeats", type=int, required=True)
    run = commands.choices["run"]
    run.add_argument("--cell", help="select one planned cell and report missing cells")
    run.add_argument("--fast-dim", type=int, help="development override")
    run.add_argument("--steps", type=int, help="development override")
    run.add_argument("--prediction-seed", type=int, required=True)
    run.add_argument("--label-seed", type=int, required=True)
    run.add_argument("--min-label-repeats", type=int, required=True)
    run.add_argument("--critical-value", type=float, required=True)
    run.add_argument("--zero-tolerance", type=float, required=True)
    _batch_args(commands)
    args = parser.parse_args()

    if args.label_repeats < 0:
        parser.error("--label-repeats must be nonnegative")
    if args.command in ("batch-plan", "batch-run"):
        try:
            output = _batch_output(args)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(output, indent=2, allow_nan=False))
        return
    cells = grid(args.split)
    output = _header(args.split)
    if args.command == "plan":
        output.update(
            configs=[describe(cell) for cell in cells], budget=budget(cells, args.label_repeats)
        )
    else:
        try:
            policy = LabelPolicy(args.min_label_repeats, args.critical_value, args.zero_tolerance)
            if min(args.prediction_seed, args.label_seed) < 0:
                raise ValueError("seed roots must be nonnegative")
            selected = tuple(cell for cell in cells if args.cell is None or cell.id == args.cell)
            if not selected:
                raise ValueError(f"unknown {args.split} cell {args.cell!r}")
            if args.fast_dim is not None or args.steps is not None:
                selected = tuple(
                    reduce_development(cell, args.fast_dim, args.steps) for cell in selected
                )
        except ValueError as exc:
            parser.error(str(exc))

        started = perf_counter()
        results = {
            cell.id: _run_cell(
                cell, args.prediction_seed, args.label_seed, args.label_repeats, policy
            )
            for cell in selected
        }
        ids = [cell.id for cell in cells]
        strong_ids = [cell.id for cell in cells if cell.strong]
        strong_results = {cell_id: results[cell_id] for cell_id in strong_ids if cell_id in results}
        output.update(
            planned_cells=ids,
            planned_strong_cells=strong_ids,
            budget=budget(selected, args.label_repeats),
            label_policy=asdict(policy),
            results=results,
            primary=summarize(ids, results, "primary"),
            cooldown=summarize(ids, results, "cooldown"),
            strong_cooldown=summarize(strong_ids, strong_results, "cooldown"),
            elapsed_seconds=perf_counter() - started,
        )
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
