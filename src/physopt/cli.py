"""``physopt`` command line entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="physopt", description="Physics-inspired optimizer framework."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Record the environment as JSON.")
    doctor.add_argument("--out", required=True, help="Path of the JSON file to write.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        from physopt.doctor import write_report

        report = write_report(args.out)
        print(f"wrote {args.out} ({len(report['unavailable'])} field(s) unavailable)")
        return 0
    return 2  # unreachable: argparse enforces a known subcommand


if __name__ == "__main__":
    sys.exit(main())
