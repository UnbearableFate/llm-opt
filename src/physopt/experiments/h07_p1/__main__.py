"""``python -m physopt.experiments.h07_p1 {replay,run-fork,analyze} ...``

Run from the repository root of the sealed commit (the data manifest path in R1's RunSpec is
relative to it), with ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` and ``OMP_NUM_THREADS=2`` as for R1::

    python -m physopt.experiments.h07_p1 run-fork --fork 50M --r1-run $R1 --out $OUT
    python -m physopt.experiments.h07_p1 run-fork --fork 50M --r1-run $R1 --out $OUT --tag ext   # 512-step extension
    python -m physopt.experiments.h07_p1 analyze --out $OUT

``run-fork`` replays (unless ``<out>/<fork>/replay/replay.json`` exists), runs every arm of the tag
and appends to the run ledger (``--ledger`` or ``$PHYSOPT_LEDGER`` / the runs root).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from physopt.experiments.h07_p1.analysis import analyze
from physopt.experiments.h07_p1.config import CONFIG_PATH, load_config
from physopt.experiments.h07_p1.pipeline import run_fork, run_replay_for
from physopt.experiments.ledger import RunLedger
from physopt.runtime.dist import init_dist


def _ints(text: str | None) -> tuple[int, ...] | None:
    return None if not text else tuple(int(x) for x in text.split(","))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m physopt.experiments.h07_p1", description=__doc__
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default=str(CONFIG_PATH), help="gate-1 run configuration (yaml)")
        p.add_argument("--r1-run", help="R1 run directory (overrides the config's r1_run)")
        p.add_argument("--out", required=True, help="output root")

    def compute(p: argparse.ArgumentParser) -> None:
        p.add_argument("--fork", required=True, help="fork name from the config (50M, 100M, 150M)")
        p.add_argument("--device", default="auto", help="auto | cpu | cuda")
        p.add_argument("--ledger", help="run ledger (default: $PHYSOPT_LEDGER or the runs root)")

    p = sub.add_parser("replay", help="replay one fork's prefix only (bases, series, integrity)")
    common(p)
    compute(p)
    p.add_argument(
        "--l4-fixed-bases", type=Path, help="compare replay against R1 and these L4 fixed bases"
    )
    p = sub.add_parser("run-fork", help="replay (if needed), then the branch arms and evaluations")
    common(p)
    compute(p)
    p.add_argument("--tag", default="primary", help="primary | ext | a custom tag (give arms etc.)")
    p.add_argument("--arms", help="comma-separated arm names (default: the tag's)")
    p.add_argument("--horizon", type=int, help="branch steps (default: the tag's)")
    p.add_argument(
        "--eval-steps", help="comma-separated branch steps to evaluate (default: the tag's)"
    )
    p.add_argument("--skip-replay", action="store_true", help="fail instead of replaying")
    p.add_argument(
        "--l4-fixed-bases", type=Path, help="L4 fixed bases for the replay's drift angles"
    )
    p = sub.add_parser("analyze", help="gate analysis over the outputs under --out")
    common(p)
    p.add_argument("--forks", help="comma-separated fork names (default: all)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, r1_run=args.r1_run)
    out = Path(args.out)
    if args.command == "analyze":
        forks = args.forks.split(",") if args.forks else None
        summary = analyze(cfg, out, forks)
        gate = summary["gate1"]
        print(json.dumps({"gate1": gate and {k: gate[k] for k in ("outcome", "final")}}, indent=1))
        print(f"wrote {out / 'summary.json'} and {out / 'summary.md'}")
        return 0
    env = init_dist(args.device)
    if env.is_distributed:
        raise SystemExit("the gate-1 engine uses a single rank")
    ledger = RunLedger(args.ledger) if args.ledger else RunLedger()
    if args.command == "replay":
        info = run_replay_for(
            cfg, args.fork, out, env=env, ledger=ledger, l4_fixed_bases=args.l4_fixed_bases
        )
        print(
            json.dumps(
                {"compare_fork": info["compare_fork"]["identical"], "run_id": info["run_id"]}
            )
        )
        return 0
    run = run_fork(
        cfg,
        args.fork,
        out,
        env=env,
        ledger=ledger,
        tag=args.tag,
        arm_names=tuple(args.arms.split(",")) if args.arms else None,
        horizon=args.horizon,
        eval_steps=_ints(args.eval_steps),
        skip_replay=args.skip_replay,
        l4_fixed_bases=args.l4_fixed_bases,
    )
    print(json.dumps({"grid_ok": run["grid_ok"], "arms": run["arms"], "tag": run["tag"]}))
    return 0 if run["grid_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
