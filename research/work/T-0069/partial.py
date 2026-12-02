"""Inventory a stopped held-out grid and describe valid instances by configuration."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from statistics import mean, median
import zlib

import yaml

from physopt.experiments.n3_p0 import heldout


def describe(arms: list[dict], root: Path) -> dict:
    report = {"status": "descriptive_only", "arms": {}}
    frequencies = {
        "direction_agreement", "blue_benefit_frequency", "predicted_and_observed_blue_benefit",
    }
    for arm in arms:
        path = root / arm["name"]
        missing = []
        invalid = {}
        groups = defaultdict(list)
        expected_count = 0
        for cell in heldout.cells(arm):
            expected_count += 1
            source = path / f"{cell.seed}.json.gz"
            try:
                with gzip.open(source, "rt", encoding="utf-8") as handle:
                    result = json.load(handle)
                expected = asdict(cell)
                expected["band_periods"] = list(cell.band_periods)
                expected["resolved_learning_rate"] = cell.step_size
                if result["config"] != expected or result["seed"]["instance"] != cell.seed:
                    raise ValueError("configuration or instance seed mismatch")
                heldout.audit(result["arms"])
                values = heldout.scores(result["arms"])
            except FileNotFoundError:
                missing.append(cell.seed)
                continue
            except (EOFError, OSError, ValueError, KeyError, TypeError, ArithmeticError, zlib.error) as exc:
                invalid[cell.seed] = f"{type(exc).__name__}: {exc}"
                continue
            key = (cell.condition_number, cell.r2, cell.curvature_contrast)
            groups[key].append(values)

        report["arms"][arm["name"]] = {
            "expected_instances": expected_count,
            "valid_instances": sum(map(len, groups.values())),
            "missing_seeds": missing,
            "invalid_seeds": invalid,
            "unfinished_files": sorted(p.name for p in path.glob("*.partial")),
            "cells": {
                str(key): {
                    "instances": len(rows),
                    "statistics": {
                        metric: (mean if metric in frequencies else median)(r[metric] for r in rows)
                        for metric in rows[0]
                    },
                }
                for key, rows in groups.items()
            },
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.out.open("x") as handle:
        json.dump(describe(yaml.safe_load(heldout.MANIFEST.read_text())["arms"], args.root),
                  handle, allow_nan=False, indent=2)
