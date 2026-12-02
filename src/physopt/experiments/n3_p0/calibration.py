"""Price the N3 confirmation grid using the sealed development shapes."""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import yaml

from .cell import run_cell
from .design import Cell

MANIFEST = Path("src/physopt/configs/n3_p0/development.yaml")
REPLICATE_COUNTS = (16, 32, 64, 128)
CELLS_PER_SHAPE = 3 * 5 * 2 * 20


def price(cell: Cell, phases: dict, total_cpu: float, repeats: int) -> float:
    """Return core-hours for this shape with a 25% planning reserve."""
    scalable = phases["measurement"]
    if cell.optimizer == "adam":
        scalable += phases["prediction"]
    fixed = max(0.0, total_cpu - scalable)
    return 1.25 * CELLS_PER_SHAPE * (fixed + scalable * repeats / cell.outcome_replicates) / 3600


def precision(arms: dict) -> dict:
    blue = arms["blue"]["measurement"]["replicates"]
    reference = arms["same_batch_random"]["measurement"]["replicates"]
    diffs = [r["excess_loss"] - b["excess_loss"] for b, r in zip(blue, reference, strict=True)]
    variances = {}
    for name, arm in arms.items():
        rows = arm["measurement"]["replicates"]
        coordinates = np.array([row["slow_coordinate"] for row in rows])
        half1, half2 = [float(a.var(ddof=1)) for a in np.split(coordinates, 2)]
        variances[name] = {
            "first_half": half1,
            "second_half": half2,
            "relative_disagreement": 2 * abs(half1 - half2) / (half1 + half2) if half1 + half2 else None,
        }
    return {
        "paired_loss_gain": float(np.mean(diffs)),
        "paired_loss_gain_mc_se": float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))),
        "half_sample_slow_variances": variances,
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    arm, = yaml.safe_load(MANIFEST.read_text())["arms"]
    seed, = arm["seeds"]
    config = arm["config"]
    summaries = []
    projected = {n: 0.0 for n in REPLICATE_COUNTS}
    for dimension, optimizer in product(config["dimensions"], config["optimizers"]):
        cell = Cell(seed=seed, dimension=dimension, optimizer=optimizer, **config["cell"])
        cpu_start, wall_start = process_time(), perf_counter()
        result = run_cell(cell)
        filename = f"{optimizer}-d{dimension}.json"
        write_json(out / filename, result)
        phases = result["runtime"]["process_cpu_seconds"]
        stats = precision(result["arms"])
        cpu, wall = process_time() - cpu_start, perf_counter() - wall_start
        summaries.append(dict(raw=filename, phase_cpu_seconds=phases, cpu_seconds=cpu,
                              wall_seconds=wall, precision=stats))
        for n in REPLICATE_COUNTS:
            projected[n] += price(cell, phases, cpu, n)
    write_json(out / "summary.json", {"development_seed": seed, "cells": summaries,
                                     "projected_core_hours_with_margin": projected})


if __name__ == "__main__":
    main()
