"""Run one scalar cell or the 24-cell N1 grid and write JSON."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

from .report import cell_report, summarize
from .stationary import (
    DEFAULT_ETAS,
    DEFAULT_GS,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_POINTS_PER_SD,
    DEFAULT_SIGMAS,
    DEFAULT_TOL,
    Cell,
)


def _publish(path: Path, output: dict) -> None:
    # A timeout leaves the preceding snapshot readable until this write completes.
    serialized = json.dumps(output, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
        try:
            temp.write(serialized)
            temp.flush()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cell = sub.add_parser("cell", help="solve one cell, including semantic controls")
    cell.add_argument("--eta", type=float, required=True)
    cell.add_argument("--sigma", type=float, required=True)
    cell.add_argument("--g", type=float, required=True)
    cell.add_argument("--radius", type=float, help="override the default strictly convex radius")
    sweep = sub.add_parser("grid", help="solve the full 24-cell N1 grid")
    for command in (cell, sweep):
        command.add_argument("--points-per-sd", type=int, default=DEFAULT_POINTS_PER_SD)
        command.add_argument("--tol", type=float, default=DEFAULT_TOL)
        command.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
        command.add_argument("--sample-pairs", type=int, default=0, help="0 disables sampling")
        command.add_argument("--sample-seed", type=int, default=0)
        command.add_argument("--sample-steps", type=int, help="override the sampling burn-in")
        command.add_argument("--out", type=Path, help="defaults to standard output")

    args = parser.parse_args(argv)
    settings = {
        key: getattr(args, key)
        for key in (
            "points_per_sd",
            "tol",
            "max_iterations",
            "sample_pairs",
            "sample_seed",
            "sample_steps",
        )
    }
    rows = []
    output = {
        "schema_version": 1,
        "command": args.command,
        "solver_settings": settings,
        "status": "partial",
        "cells": rows,
        "summary": None,
    }
    checkpoint_grid = args.command == "grid" and args.out is not None
    try:
        if args.command == "cell":
            cells = [Cell(args.eta, args.sigma, args.g, args.radius)]
        else:
            cells = [Cell(*params) for params in product(DEFAULT_ETAS, DEFAULT_SIGMAS, DEFAULT_GS)]
        if checkpoint_grid:
            _publish(args.out, output)
        for spec in cells:
            rows.append(cell_report(spec, **settings))
            if checkpoint_grid:
                _publish(args.out, output)
        output["summary"] = summarize(rows)
        output["status"] = "complete"
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    if args.out:
        _publish(args.out, output)
    else:
        print(json.dumps(output, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
