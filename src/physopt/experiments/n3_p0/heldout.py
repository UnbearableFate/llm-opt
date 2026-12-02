"""Run the fixed N3 ordering grid and compute paired, instance-resampled summaries."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import gzip
from itertools import product
import json
from pathlib import Path
import signal
from time import perf_counter, process_time

import numpy as np
import yaml

from .cell import run_cell
from .design import Cell

MANIFEST = Path("src/physopt/configs/n3_p0/heldout.yaml")
REFERENCE = "same_batch_random"
FIXED = ("blue", REFERENCE, "red", "shuffled_feature_blue")


def cells(arm: dict):
    cfg = arm["config"]
    design = cfg["design"]
    seed, = arm["seeds"]
    grid = product(design["condition_numbers"], design["signal_fractions"],
                   design["curvature_contrasts"], range(design["instances"]))
    for index, (condition, r2, contrast, _) in enumerate(grid):
        yield Cell(seed=seed * 1000 + index, dimension=cfg["dimension"], optimizer=cfg["optimizer"],
                   condition_number=condition, r2=r2, curvature_contrast=contrast, **design["cell"])


def audit(arms: dict) -> None:
    exposure = {a["audit"]["per_buffer_exposure_digest"] for a in arms.values()}
    members = {arms[name]["audit"]["batch_membership_multiset_digest"] for name in FIXED}
    if len(exposure) != 1 or len(members) != 1:
        raise ValueError("buffer exposure or fixed membership changed across orderings")
    reference = arms[REFERENCE]["measurement"]["replicates"]
    for name in FIXED:
        for row, base in zip(arms[name]["measurement"]["replicates"], reference, strict=True):
            if (row["replicate"] != base["replicate"]
                or row["fixed_gradient_multiset_digest"] != base["fixed_gradient_multiset_digest"]
                or not np.isclose(row["nonzero_power_mean"], base["nonzero_power_mean"], rtol=1e-11, atol=0)):
                raise ValueError(f"{name} failed fixed-gradient or total-power check")


def scores(arms: dict) -> dict:
    baseline = arms[REFERENCE]
    result = {}
    fields = {"loss": "excess_loss_mean", "band": "band_power_mean"}
    for name, arm in arms.items():
        for label, field in fields.items():
            result[f"{name}_{label}_gain"] = 1 - arm["measurement"][field] / baseline["measurement"][field]
        for label, field in (("loss", "excess_loss_mean"), ("variance", "slow_coordinate_variance")):
            measured = arm["measurement"][field]
            result[f"{name}_{label}_error"] = abs(arm["prediction"][field] - measured) / measured
    predicted = baseline["prediction"]["excess_loss_mean"] - arms["blue"]["prediction"]["excess_loss_mean"]
    measured = result["blue_loss_gain"]
    result["direction_agreement"] = float(predicted * measured > 0)
    result["blue_benefit_frequency"] = float(measured > 0)
    result["predicted_and_observed_blue_benefit"] = float(predicted > 0 and measured > 0)
    if not all(np.isfinite(v) for v in result.values()):
        raise ValueError("nonfinite score or invalid denominator")
    return result


def run(arm: dict, root: Path) -> None:
    path = root / arm["name"]
    path.mkdir(parents=True, exist_ok=False)
    signal.alarm(arm["config"]["wall_seconds"])
    start, cpu = perf_counter(), process_time()
    for cell in cells(arm):
        result = run_cell(cell)
        audit(result["arms"])
        scores(result["arms"])
        target = path / f"{cell.seed}.json.gz"
        partial = target.with_suffix(".partial")
        with gzip.open(partial, "wt", compresslevel=1, encoding="utf-8") as handle:
            json.dump(result, handle, allow_nan=False, separators=(",", ":"))
        partial.replace(target)
    (path / "runtime.json").write_text(json.dumps({
        "cpu_seconds": process_time() - cpu, "wall_seconds": perf_counter() - start,
    }))
    signal.alarm(0)


def summarize(groups: list[list[dict]], *, draws: int = 2000) -> dict:
    """Equal-weight cells, unique instances per cell, paired indices shared by metrics."""
    count = len(groups[0])
    if not count or any(len(group) != count for group in groups):
        raise ValueError("incomplete stratum")
    rng = np.random.default_rng(69771)
    offsets = count * np.arange(len(groups))
    indices = (rng.integers(0, count, (draws, len(groups), count)) + offsets[None, :, None])
    indices = indices.reshape(draws, -1)
    rows = [row for group in groups for row in group]
    summary = {}
    for key in rows[0]:
        values = np.array([row[key] for row in rows])
        aggregate = np.mean if key in ("direction_agreement", "blue_benefit_frequency",
                                        "predicted_and_observed_blue_benefit") else np.median
        point = float(aggregate(values))
        # Bound transient memory when pooling the full positive grid.
        reps = np.concatenate([aggregate(values[block], axis=1) for block in np.array_split(indices, 20)])
        summary[key] = [point, *np.quantile(reps, [0.025, 0.975]).tolist()]
    return {"instances": len(rows), "statistics": summary}


def analyze(arms: list[dict], root: Path, out: Path) -> None:
    groups = defaultdict(list)
    for arm in arms:
        for cell in cells(arm):
            source = root / arm["name"] / f"{cell.seed}.json.gz"
            with gzip.open(source, "rt", encoding="utf-8") as handle:
                result = json.load(handle)
            expected = asdict(cell)
            expected["band_periods"] = list(cell.band_periods)
            expected["resolved_learning_rate"] = cell.step_size
            if result["config"] != expected or result["seed"]["instance"] != cell.seed:
                raise ValueError(f"configuration mismatch in {source}")
            audit(result["arms"])
            key = (arm["name"], cell.condition_number, cell.r2, cell.curvature_contrast)
            groups[key].append(scores(result["arms"]))
    output = {"cells": {str(key): summarize([rows]) for key, rows in groups.items()}}
    pooled = {
        "positive": [rows for key, rows in groups.items() if key[2] >= 0.1],
        "zero": [rows for key, rows in groups.items() if key[2] == 0],
        "zero_shared": [rows for key, rows in groups.items() if key[2:] == (0, 0)],
    }
    for r2 in sorted({key[2] for key in groups}):
        pooled[f"r2_{r2:g}"] = [rows for key, rows in groups.items() if key[2] == r2]
    output["pooled"] = {name: summarize(rows) for name, rows in pooled.items()}
    with out.open("x") as handle:
        json.dump(output, handle, allow_nan=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("arm")
    runner.add_argument("root", type=Path)
    analysis = commands.add_parser("analyze")
    analysis.add_argument("root", type=Path)
    analysis.add_argument("out", type=Path)
    args = parser.parse_args()
    arms = yaml.safe_load(MANIFEST.read_text())["arms"]
    if args.action == "run":
        arm, = [a for a in arms if a["name"] == args.arm]
        run(arm, args.root)
    else:
        analyze(arms, args.root, args.out)


if __name__ == "__main__":
    main()
