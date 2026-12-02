"""Run one N3 synthetic quadratic cell and emit a paired JSON result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cell import run_cell
from .design import Cell


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    cell = parser.add_subparsers(dest="command", required=True).add_parser("cell")
    cell.add_argument("--seed", type=int, required=True)
    cell.add_argument("--dimension", type=int, default=16)
    cell.add_argument("--condition-number", type=float, default=100)
    cell.add_argument("--r2", type=float, default=0.1)
    cell.add_argument("--curvature-contrast", type=float, default=0)
    cell.add_argument("--gradient-scale", type=float, default=1)
    cell.add_argument(
        "--residual-law", choices=("fixed-buffer-mean", "iid"), default="fixed-buffer-mean"
    )
    cell.add_argument("--buffers", type=int, default=1)
    cell.add_argument("--batches-per-buffer", type=int, default=256)
    cell.add_argument("--batch-size", type=int, default=8)
    cell.add_argument("--optimizer", choices=("momentum", "adam"), default="momentum")
    cell.add_argument("--learning-rate", type=float)
    cell.add_argument("--beta1", type=float, default=0.9)
    cell.add_argument("--beta2", type=float, default=0.999)
    cell.add_argument("--epsilon", type=float, default=1e-8)
    cell.add_argument("--initial-displacement", type=float, default=0)
    cell.add_argument("--probe-displacement", type=float, default=0)
    cell.add_argument(
        "--band-periods", type=float, nargs=2, metavar=("MIN", "MAX"), default=(16, 128)
    )
    cell.add_argument("--predictor-replicates", type=int, default=16)
    cell.add_argument("--outcome-replicates", type=int, default=16)
    cell.add_argument("--out", type=Path, help="write JSON to this file (defaults to stdout)")
    settings = vars(parser.parse_args())
    settings.pop("command")
    out = settings.pop("out")
    settings["band_periods"] = tuple(settings["band_periods"])
    try:
        output = json.dumps(run_cell(Cell(**settings)), indent=2, allow_nan=False) + "\n"
        if out is None:
            print(output, end="")
        else:
            out.write_text(output, encoding="utf-8")
    except (ValueError, FloatingPointError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
