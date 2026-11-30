"""``physopt`` command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="physopt", description="Physics-inspired optimizer framework."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="Record the environment as JSON.")
    doctor.add_argument("--out", required=True, help="Path of the JSON file to write.")

    def spec_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", required=True, help="YAML config (layers via `extends:`).")
        p.add_argument(
            "--set",
            dest="overrides",
            action="append",
            default=[],
            metavar="SECTION.KEY=VALUE",
            help="Override a value of the merged config (YAML syntax); repeatable.",
        )
        p.add_argument(
            "--runs-root", default=None, help="Evidence root (default $PHYSOPT_RUNS_ROOT)."
        )
        p.add_argument(
            "--ledger",
            default=None,
            help="RunLedger JSONL (default $PHYSOPT_RUNS_ROOT/ledger.jsonl).",
        )

    validate = sub.add_parser("validate", help="Expand and check a config; print its digest.")
    spec_args(validate)

    smoke = sub.add_parser(
        "smoke", help="A few steps plus one save/resume; checks the evidence pack."
    )
    spec_args(smoke)

    run = sub.add_parser("run", help="Train a config (launch with torchrun / mpirun for W > 1).")
    spec_args(run)
    run.add_argument("--resume", default=None, help="Checkpoint (or run) directory to resume from.")
    run.add_argument(
        "--stop-after-steps",
        type=int,
        default=None,
        help="Stop normally after this many successful steps (checkpointing at the end).",
    )

    cmp_ = sub.add_parser("compare-states", help="Compare two checkpoints item by item.")
    cmp_.add_argument("a")
    cmp_.add_argument("b")
    cmp_.add_argument("--out", default=None, help="Write the full JSON report here.")
    cmp_.add_argument(
        "--require-equal",
        action="store_true",
        help="Exit 1 unless every tensor, scalar, RNG state and cursor is identical.",
    )

    params = sub.add_parser("params", help="Exact unique-parameter count of a Dense model.")
    params.add_argument("--model", required=True)
    params.add_argument("--list", action="store_true", help="List every parameter spec.")

    from physopt.data.cli import add_parser as add_data_parser

    add_data_parser(sub)
    return parser


def _load_spec(args: argparse.Namespace):
    from physopt.experiments.runspec import load_runspec

    return load_runspec(args.config, args.overrides)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "doctor":
        from physopt.doctor import write_report

        report = write_report(args.out)
        print(f"wrote {args.out} ({len(report['unavailable'])} field(s) unavailable)")
        return 0

    if args.command == "params":
        from physopt.models.dense import build_dense, describe_dense

        print(describe_dense(args.model))
        if args.list:
            print(build_dense(args.model).describe())
        return 0

    if args.command == "compare-states":
        from physopt.experiments.compare import compare_states

        report = compare_states(args.a, args.b)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(report, f, indent=1, sort_keys=True)
        brief = {k: v for k, v in report.items() if k != "items"}
        print(json.dumps(brief, indent=1, sort_keys=True))
        return 0 if (report["identical"] or not args.require_equal) else 1

    if args.command == "validate":
        from physopt.experiments.runspec import RunSpecError

        try:
            spec = _load_spec(args)
        except RunSpecError as exc:
            print(exc, file=sys.stderr)
            return 1
        from physopt.experiments.models import parameter_counts

        counts = parameter_counts(
            spec.model.name
        )  # counted on the meta device: nothing is allocated
        extra = (
            f" ({counts['active']:,} active per token)"
            if counts["active"] != counts["total"]
            else ""
        )
        print(
            f"ok: RunSpec digest {spec.digest()}; model {spec.model.name} has "
            f"{counts['total']:,} unique parameters{extra}"
        )
        return 0

    if args.command in ("smoke", "run"):
        from physopt.experiments.driver import run_smoke, run_training
        from physopt.experiments.ledger import RunLedger
        from physopt.experiments.runspec import RunSpecError
        from physopt.runtime.dist import init_dist

        try:
            spec = _load_spec(args)
        except RunSpecError as exc:
            print(exc, file=sys.stderr)
            return 1
        ledger = RunLedger(args.ledger) if args.ledger else None
        env = init_dist(spec.runtime.device)
        try:
            if args.command == "smoke":
                report = run_smoke(spec, env, root=args.runs_root, ledger=ledger)
                if env.is_main:
                    print(json.dumps(report, indent=1, sort_keys=True))
                return 0 if report["ok"] else 1
            outcome = run_training(
                spec,
                env,
                root=args.runs_root,
                ledger=ledger,
                resume=args.resume,
                stop_after_steps=args.stop_after_steps,
            )
            if env.is_main:
                print(
                    f"{outcome.run_id}: {outcome.exit_reason} at step "
                    f"{outcome.clock['successful_steps']} -> {outcome.run_dir}"
                )
            return 0 if outcome.ok else 1
        finally:
            env.close()

    if args.command == "data":
        from physopt.data.cli import run as run_data

        return run_data(args)
    return 2  # unreachable: argparse enforces a known subcommand


if __name__ == "__main__":
    sys.exit(main())
