"""Generate one CPU development cell or smoke all families at one dimension."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .design import Cell
from .runner import run_cell
from .systems import FAMILIES


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    single = sub.add_parser("cell")
    single.add_argument("--family", choices=FAMILIES, required=True)
    smoke = sub.add_parser("smoke")
    for command in (single, smoke):
        command.add_argument("--dimension", type=int, choices=(16, 128), required=True)
        command.add_argument("--seed", type=int, required=True)
        command.add_argument("--out", type=Path, required=True, help="new artifact directory")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    args.out.mkdir(parents=True, exist_ok=False)
    reports, arrays = [], {}
    for family in (args.family,) if args.command == "cell" else FAMILIES:
        result = run_cell(Cell(family, args.dimension, args.seed))
        reports.append({**result.report, "raw_array_namespace": family})
        arrays.update({f"{family}/{name}": value for name, value in result.arrays.items()})
    np.savez_compressed(args.out / "raw.npz", **arrays)
    report = {"schema_version": 1, "arrays": "raw.npz", "cells": reports}
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
