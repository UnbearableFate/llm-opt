"""Run one N9 harmonic cell or summarize existing cell JSON files."""

import argparse
import json
from pathlib import Path

from .moments import KAPPAS, SPECTRA
from .staircase import PROBE_STRIDE, WINDOWS
from .study import POWERS, run_cell, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="measure exactly one spectrum/kappa/power/steps cell")
    run.add_argument("--spectrum", choices=SPECTRA, required=True)
    run.add_argument("--kappa", type=float, choices=KAPPAS)
    run.add_argument("--mode-count", type=int, help="default 1 for single, 400 otherwise")
    run.add_argument("--power", type=float, choices=POWERS, required=True)
    run.add_argument("--steps", type=int, required=True)
    run.add_argument("--early-hold", type=int, help="default D at D=1000, zero otherwise")
    run.add_argument("--staircase-windows", type=int, nargs=3, default=WINDOWS)
    run.add_argument("--probe-stride", type=int, default=PROBE_STRIDE)
    run.add_argument("--out", required=True, type=Path)
    summary = commands.add_parser("summarize", help="fit slopes and compare already measured cells")
    summary.add_argument("--out", required=True, type=Path)
    summary.add_argument("cells", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        if args.out.exists():
            raise ValueError(f"output already exists: {args.out}")
        if args.command == "run":
            mode_count = args.mode_count
            if mode_count is None:
                mode_count = 1 if args.spectrum == "single" else 400
            result = run_cell(
                spectrum=args.spectrum,
                kappa=args.kappa,
                mode_count=mode_count,
                power=args.power,
                steps=args.steps,
                early_hold=args.early_hold,
                windows=args.staircase_windows,
                probe_stride=args.probe_stride,
            )
        else:
            result = summarize([json.loads(path.read_text()) for path in args.cells])
        encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with args.out.open("x") as output:
            output.write(encoded)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
