"""E-0021 (H-0036) H06-P1 evidence: arm configs, decision rule, final-test check.

Design: src/physopt/configs/h06_p1/evidence/DESIGN.md; run: BRIEF.md there. The input is E-0020's frozen.json,
copied unchanged to RUNS/frozen.json; the arm configs are generated from it (no value is typed by hand).

    python -m physopt.experiments.h06_p1_evidence verify-data --manifest src/physopt/configs/data/v2.json
    python -m physopt.experiments.h06_p1_evidence configs --frozen F --out-dir D   # D/<arm>.yaml, D/smoke/<arm>.yaml
    (Miyabi, one GH200 node) ops/miyabi_h06_p1.pbs                        # both steps above, then the five arms
    python -m physopt.experiments.h06_p1_evidence smoke-check --runs S    # trials: S/smoke_check.json, must pass
    python -m physopt.experiments.h06_p1_evidence estimate --runs S       # GH200 smoke -> formal walltime
    python -m physopt.experiments.h06_p1_evidence decide --runs RUNS      # dev rule -> RUNS/decision_dev.json
    python -m physopt.experiments.h06_p1_evidence test-eval --runs RUNS   # local L4, only after a dev pass, once
    python -m physopt.experiments.h06_p1_evidence decide --runs RUNS      # again: adds the test direction
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import re
from collections.abc import Iterator
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path

import torch
import yaml

from physopt.data.manifest import fingerprint, load_manifest, sha256_file, version_dir
from physopt.data.verify import _file_records
from physopt.experiments import h06_p1
from physopt.experiments.evidence import read_jsonl
from physopt.experiments.h06_p1_runner import ForkSpec
from physopt.experiments.runspec import RunSpec
from physopt.runtime.checkpoint import load_checkpoint, read_manifest
from physopt.runtime.dist import DistEnv

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "h06_p1"

# ---- pre-registered (protected) ------------------------------------------------------------------------------
# order on the node; extra needs ctrl's refresh records
ARMS = ("slow", "fast", "ctrl", "rand", "extra")
# ctrl must beat each by the margin on dev, and on the test split in direction
COMPARED = ("fast", "extra", "rand")
FINAL_STEP = 3051
END_WEIGHTS = (0.2, 0.8)  # V_end = 0.2 V_A + 0.8 V_B (H06 doc § 5; the driver's eval rows)
FROZEN_KEYS = ("lr", "margin", "V_target", "control")
CONTROL_KEYS = ("damping", "alpha", "cap", "rank", "refresh_every")
SMOKE = {
    "steps": 96,
    "refresh_every": 8,
    "eval_every": 48,
    "checkpoint_steps": [32, 96],
    "smoke": True,
}


# ---- configs ---------------------------------------------------------------------------------------------------
def load_frozen(path: Path) -> dict:
    frozen = json.loads(path.read_text())
    missing = [k for k in FROZEN_KEYS if k not in frozen] + [
        f"control.{k}" for k in CONTROL_KEYS if k not in frozen.get("control", {})
    ]
    if missing:
        raise ValueError(f"frozen.json lacks {missing}")
    if frozen["control"]["rank"] != 8 or frozen["control"]["refresh_every"] != 32:
        raise ValueError("H-0036 fixes r = 8 and K = 32")
    return frozen


def arm_spec(arm: str, frozen: dict, smoke: bool = False) -> ForkSpec:
    """The formal fork of `arm` at the frozen LR and control setting (the same values on all five arms, so
    ctrl, rand and extra differ only in the method; slow and fast do not use the control values)."""
    c = frozen["control"]
    spec = replace(
        ForkSpec.load(CONFIGS / f"{arm}.yaml"),
        lr=float(frozen["lr"]),
        damping=float(c["damping"]),
        alpha=float(c["alpha"]),
        cap=None if c["cap"] is None else float(c["cap"]),
        rank=int(c["rank"]),
        refresh_every=int(c["refresh_every"]),
    )
    if spec.steps != FINAL_STEP or spec.smoke:
        raise ValueError("evidence arms use the formal fork")
    return replace(spec, **SMOKE) if smoke else spec


def write_configs(frozen_path: Path, out_dir: Path) -> dict[str, Path]:
    frozen = load_frozen(frozen_path)
    paths = {}
    for smoke, folder in ((False, out_dir), (True, out_dir / "smoke")):
        folder.mkdir(parents=True, exist_ok=True)
        for arm in ARMS:
            path = folder / f"{arm}.yaml"
            head = (
                f"# generated from {frozen_path.name} by `h06_p1_evidence configs`; do not edit\n"
            )
            path.write_text(
                head + yaml.safe_dump(asdict(arm_spec(arm, frozen, smoke)), sort_keys=True)
            )
            paths[("smoke/" if smoke else "") + arm] = path
    return paths


def verify_data(manifest: Path) -> list[str]:
    """`physopt data verify` without the final test files (the Miyabi copy of v2 has none): every other file
    listed in the manifest exists with its recorded size and SHA-256, and the copy beside the data matches."""
    m = load_manifest(manifest)
    base = version_dir(m)
    problems = []
    copy = base / "manifest.json"
    if not copy.exists() or fingerprint(load_manifest(copy)) != fingerprint(m):
        problems.append(f"{copy}: missing or differs from {manifest}")
    for label, rec in _file_records(m):
        if label.split("/")[1] == "test":
            continue
        path = base / rec["path"]
        if (
            not path.is_file()
            or path.stat().st_size != rec["bytes"]
            or sha256_file(path) != rec["sha256"]
        ):
            problems.append(f"{label}: missing, wrong size or wrong sha256 ({path})")
    return problems


# ---- rule (pure) -----------------------------------------------------------------------------------------------
def value_at_wall(evals: list[dict], wall: float) -> float:
    """V_end of a finished run at elapsed wall time `wall`: linear between the bracketing evaluations; the
    final value once the run had finished."""
    rows = sorted(evals, key=lambda r: r["step"])
    if rows[-1]["step"] != FINAL_STEP:
        raise ValueError("the run did not finish")
    if any(b["wall_seconds"] < a["wall_seconds"] for a, b in pairwise(rows)):
        raise ValueError("evaluation wall times must not decrease")
    if wall >= rows[-1]["wall_seconds"]:
        return rows[-1]["V_end"]
    if wall < rows[0]["wall_seconds"]:
        raise ValueError("wall time before the first evaluation")
    for a, b in pairwise(rows):
        if a["wall_seconds"] <= wall < b["wall_seconds"]:
            f = (wall - a["wall_seconds"]) / (b["wall_seconds"] - a["wall_seconds"])
            return a["V_end"] + f * (b["V_end"] - a["V_end"])
    raise AssertionError("unreachable")


def decide(
    final: dict[str, float],
    ctrl_at_slow_wall: float,
    margin: float,
    test: dict[str, float] | None = None,
) -> dict:
    """H-0036. final: dev V_end at T per arm. ctrl_at_slow_wall: ctrl's dev V_end at slow's finishing wall
    time. test: final-test V_end per arm, or None before the test check. status None = dev passed, the test
    check is still due."""
    if set(final) != set(ARMS) or not all(
        math.isfinite(v) for v in [*final.values(), ctrl_at_slow_wall]
    ):
        raise ValueError("need finite dev values for every arm")
    if not (math.isfinite(margin) and margin > 0):
        raise ValueError("margin must be finite and positive")
    c = final["ctrl"]
    conditions = {f"better_than_{x}": c <= final[x] - margin for x in COMPARED}
    conditions["equal_time_vs_slow"] = ctrl_at_slow_wall <= final["slow"] + margin
    if test is not None:
        if not all(math.isfinite(test.get(a, math.nan)) for a in ("ctrl", *COMPARED)):
            raise ValueError("need finite test V_end for ctrl, fast, extra and rand")
        conditions["test_direction"] = all(test["ctrl"] < test[x] for x in COMPARED)
    failed = [k for k, ok in conditions.items() if not ok]
    status = "challenged" if failed else ("supported" if test is not None else None)
    return {
        "status": status,
        "conditions": conditions,
        "failed": failed,
        "margin": margin,
        "dev_gaps": {x: final[x] - c for x in COMPARED}
        | {"slow_equal_time": final["slow"] - ctrl_at_slow_wall},
        "test_gaps": None if test is None else {x: test[x] - test["ctrl"] for x in COMPARED},
    }


# ---- io --------------------------------------------------------------------------------------------------------
def training_clock(rows: list[dict]) -> list[dict]:
    """Eval rows on the training clock: wall_seconds minus the wall time at the end of the step-0 evaluation,
    so process setup (model build, checkpoint load, the first evaluation) is not counted. Every arm runs in its
    own process and the first one on the node may start colder (RV-0060#F1)."""
    rows = sorted(rows, key=lambda r: r["step"])
    if rows[0]["step"] != 0:
        raise ValueError("the run has no step-0 evaluation")
    start = rows[0]["wall_seconds"]
    return [{**r, "wall_seconds": r["wall_seconds"] - start} for r in rows]


def collect(runs: Path) -> dict:
    """Dev values from the five run directories RUNS/<arm>; wall times on the training clock."""
    raw = {arm: read_jsonl(runs / arm / "eval.jsonl") for arm in ARMS}
    evals = {arm: training_clock(rows) for arm, rows in raw.items()}
    final = {}
    for arm, rows in evals.items():
        if rows[-1]["step"] != FINAL_STEP:
            raise ValueError(f"{arm} did not reach step {FINAL_STEP}")
        final[arm] = float(rows[-1]["V_end"])
    slow_wall = float(evals["slow"][-1]["wall_seconds"])
    return {
        "final": final,
        "slow_wall": slow_wall,
        "ctrl_wall": float(evals["ctrl"][-1]["wall_seconds"]),
        "ctrl_at_slow_wall": value_at_wall(evals["ctrl"], slow_wall),
        "setup_seconds": {
            arm: float(min(rows, key=lambda r: r["step"])["wall_seconds"])
            for arm, rows in raw.items()
        },
    }


RAMP_EVALS = (1525, 1830)  # the eval inside the fast ramp (1373-1678) and the first after it
CONTROL_TIMES = ("h", "ggn", "solve", "displacement")


def diagnostics(runs: Path) -> dict:
    """Secondary readings for the verdict's diagnosis (never set the status): ramp-window evals; for ctrl and
    rand on the steps with a nonzero Delta lambda the cap-active share, mean cos(delta, -g) and mean |delta|
    relative to the EMA of the base block displacement; ctrl's control-time share of its wall time; per arm the
    main-update seconds per step and the evaluation seconds (to read beside the equal-time gap)."""
    out = {"ramp_evals": {}, "control": {}, "timing": {}}
    for arm in ARMS:
        result = json.loads((runs / arm / "result.json").read_text())
        out["timing"][arm] = {
            "main_s_per_step": result["times_s"]["main"] / result["steps"],
            "eval_s": result["times_s"]["eval"],
            "checkpoint_s": result["times_s"].get("checkpoint", 0.0),
            "wall_s": result["wall_seconds"],
        }
    for arm in ARMS:
        rows = {r["step"]: r for r in read_jsonl(runs / arm / "eval.jsonl")}
        out["ramp_evals"][arm] = {step: rows[step]["V_end"] for step in RAMP_EVALS if step in rows}
    for arm in ("ctrl", "rand"):
        ramp = [r for r in read_jsonl(runs / arm / "metrics.jsonl") if r["delta_lambda"]]
        cos = [
            r["cos_delta_negative_grad"] for r in ramp if r["cos_delta_negative_grad"] is not None
        ]
        rel = [r["delta_norm"] / r["ema"] for r in ramp if r.get("ema")]
        out["control"][arm] = {
            "ramp_steps": len(ramp),
            "cap_active_share": sum(bool(r["cap_active"]) for r in ramp) / len(ramp)
            if ramp
            else None,
            "mean_cos_delta_negative_grad": sum(cos) / len(cos) if cos else None,
            "mean_delta_over_ema": sum(rel) / len(rel) if rel else None,
        }
    result = json.loads((runs / "ctrl" / "result.json").read_text())
    control_s = sum(result["times_s"].get(k, 0.0) for k in CONTROL_TIMES)
    out["control"]["ctrl"]["control_time_share"] = control_s / result["wall_seconds"]
    return out


def run_decide(runs: Path, frozen_path: Path | None = None) -> dict:
    frozen = load_frozen(frozen_path or runs / "frozen.json")
    # Validity gate: one complete run per arm, identical sample streams and base schedules, extra matched to
    # this ctrl run (the T-0046 driver's summary; it raises otherwise).
    summary = h06_p1.summarize([runs / arm for arm in ARMS], float(frozen["V_target"]))
    for arm in ARMS:
        config = json.loads((runs / arm / "result.json").read_text())["config"]
        if ForkSpec(**config) != arm_spec(arm, frozen):
            raise ValueError(f"{arm} did not run the frozen configuration")
    data = collect(runs)
    test_path = runs / "test_eval.json"
    test = (
        {a: v["V_end"] for a, v in json.loads(test_path.read_text()).items()}
        if test_path.exists()
        else None
    )
    verdict = decide(data["final"], data["ctrl_at_slow_wall"], float(frozen["margin"]), test)
    return {
        **verdict,
        **data,
        "test_V_end": test,
        "frozen": frozen,
        "summary": summary,
        "diagnostics": diagnostics(runs),
    }


@contextlib.contextmanager
def final_test_split() -> Iterator[None]:
    """Within this context the driver's evaluator (h06_p1.make_evaluator, which opens split="dev") reads
    the final test split instead, so the test numbers come from the same evaluation code as the dev ones."""
    original = h06_p1.SequenceDataset

    class TestSplit:
        @staticmethod
        def open(*, split: str, **kwargs):
            if split != "dev":
                raise ValueError(f"unexpected split {split!r}")
            return original.open(split="test", allow_final_test=True, **kwargs)

    h06_p1.SequenceDataset = TestSplit
    try:
        yield
    finally:
        h06_p1.SequenceDataset = original


def final_checkpoint(run: Path) -> Path:
    path = run / "checkpoints" / f"step-{FINAL_STEP:06d}"
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def test_eval_run(checkpoint: Path) -> dict:
    """Final-test V_A, V_B, V_end of one checkpoint's weights."""
    spec = RunSpec.from_dict(read_manifest(checkpoint)["runspec"])
    env = DistEnv(device=torch.device(spec.runtime.device))
    runner = h06_p1.make_runner(spec, env)
    load_checkpoint(runner, checkpoint, mode="weights_only")
    with final_test_split():
        evaluate = h06_p1.make_evaluator(spec)
    v_a, v_b = evaluate(runner)
    return {
        "V_A": v_a,
        "V_B": v_b,
        "V_end": END_WEIGHTS[0] * v_a + END_WEIGHTS[1] * v_b,
        "checkpoint": str(checkpoint),
        "device": env.device.type,
    }


def run_test_eval(runs: Path, frozen_path: Path | None = None) -> dict | None:
    """Open the final test split once, and only when every dev condition passed (a dev failure already
    decides the verdict, so the split stays closed)."""
    path, started = runs / "test_eval.json", runs / "test_eval.started"
    if path.exists() or started.exists():
        raise ValueError(
            f"{path} or {started} exists: the final test split is opened once (a started marker "
            "without results means an interrupted opening: report it, do not retry)"
        )
    dev = run_decide(runs, frozen_path)
    if dev["status"] is not None:
        return None
    checkpoints = {
        arm: final_checkpoint(runs / arm) for arm in ARMS
    }  # all present before the marker
    # the marker is written before any access, so an interrupted opening is not repeated silently
    with started.open("x") as marker:
        marker.write(json.dumps({"arms": list(ARMS)}) + "\n")
    result = {arm: test_eval_run(checkpoint) for arm, checkpoint in checkpoints.items()}
    path.write_text(json.dumps(result, indent=1, allow_nan=False))
    return result


# ---- trials: smoke check and walltime estimate -------------------------------------------------------------------
WALL_FACTOR = 1.5  # PBS walltime = 1.5 x estimate, rounded up to 5 min
WALL_LIMIT_S = 3600  # E-0021 budget: one job of at most 1 h
PRELUDE_S = 300  # module load, data check, configs, if the smoke job's job.txt does not give it


def event_steps(spec: ForkSpec) -> set[int]:
    """Steps that carry per-refresh work in the driver: the refresh grid steps that serve the ramp (all
    w = 0.1 arms snapshot the block there; ctrl and rand refresh, extra runs its extra updates) and the
    ramp end (snapshot)."""
    if spec.width != 0.1:
        return set()
    return spec.refresh_steps() | {spec.ramp_end()}


def event_classes(spec: ForkSpec) -> tuple[set[int], set[int]]:
    """The two kinds of event step, priced separately: the refresh-grid steps that serve the ramp, and the
    ramp end when it is not one of them (snapshot only); both empty on slow."""
    if spec.width != 0.1:
        return set(), set()
    grid = spec.refresh_steps()
    return grid, {spec.ramp_end()} - grid


def _smoke_complete(result: dict, spec: ForkSpec) -> bool:
    return (
        result["status"] == "complete"
        and result["steps"] == spec.steps
        and ForkSpec(**result["config"]) == spec
    )


def _motion_checks(runs: Path, spec: ForkSpec) -> dict[str, bool]:
    rows = read_jsonl(runs / spec.arm / "metrics.jsonl")
    return {
        f"{spec.arm}_metrics_complete": [r["step"] for r in rows] == list(range(1, spec.steps + 1)),
        f"{spec.arm}_refresh_grid": {r["step"] for r in rows if r["refresh"]} == spec.refresh_steps(),
        f"{spec.arm}_moves_on_ramp_only": any(r["delta_norm"] > 0 for r in rows)
        and all(r["delta_norm"] == 0 for r in rows if not r["delta_lambda"]),
    }


def local_smoke_check(runs: Path, frozen_path: Path | None = None) -> dict:
    """Check the bounded L4 random-control trial against the accepted freeze."""
    frozen = load_frozen(frozen_path or runs / "frozen.json")
    if json.loads((runs / "frozen.json").read_text()) != frozen:
        raise ValueError("the local smoke ran from another frozen.json")
    spec = arm_spec("rand", frozen, smoke=True)
    result = json.loads((runs / "rand" / "result.json").read_text())
    evals = read_jsonl(runs / "rand" / "eval.jsonl")
    checks = {
        "rand_complete": _smoke_complete(result, spec),
        "rand_evaluations": [row["step"] for row in evals] == eval_steps(spec),
        "rand_charged": result["control_units"] > 0,
        **_motion_checks(runs, spec),
    }
    return {"passed": all(checks.values()), "checks": checks, "control_units": result["control_units"]}


def smoke_check(runs: Path, frozen_path: Path | None = None) -> dict:
    """Checks of the five smoke arms in RUNS (RV-0061#F1): each completed its smoke config derived from the
    same frozen.json; the driver summary accepts the pairing (one complete run per arm, identical samples and
    schedules, extra matched to ctrl); ctrl and rand refreshed exactly on the smoke refresh grid and moved the
    block only on ramp steps; extra ran as many units as ctrl charged."""
    frozen = load_frozen(frozen_path or runs / "frozen.json")
    if json.loads((runs / "frozen.json").read_text()) != frozen:
        raise ValueError("the smoke ran from another frozen.json")
    checks: dict[str, bool] = {}
    results = {}
    for arm in ARMS:
        spec = arm_spec(arm, frozen, smoke=True)
        result = json.loads((runs / arm / "result.json").read_text())
        results[arm] = result
        checks[f"{arm}_complete"] = _smoke_complete(result, spec)
    try:
        h06_p1.summarize([runs / arm for arm in ARMS], float(frozen["V_target"]))
        checks["paired_summary"] = True
    except (ValueError, KeyError, FileNotFoundError):
        checks["paired_summary"] = False
    for arm in ("ctrl", "rand"):
        spec = arm_spec(arm, frozen, smoke=True)
        checks.update(_motion_checks(runs, spec))
    units = results["ctrl"].get("control_units") or 0
    checks["extra_matched"] = units > 0 and results["extra"].get("extra_units") == units
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "units": {"ctrl": units, "extra": results["extra"].get("extra_units")},
    }


def eval_steps(spec: ForkSpec) -> list[int]:
    """The driver's evaluation cadence (h06_p1.summarize): 0, every eval_every, and the last step; 12 on
    the formal fork (0, 305, ..., 3050, 3051)."""
    return sorted({0, spec.steps, *range(spec.eval_every, spec.steps, spec.eval_every)})


def step_walls(rows: list[dict], start: float) -> dict[int, float]:
    """Wall seconds of each step from the metrics rows' cumulative wall_seconds (so logging and other
    per-step work outside the timers count), minus that step's evaluation and checkpoint time."""
    walls, previous = {}, start
    for row in sorted(rows, key=lambda r: r["step"]):
        times = row["times_s"]
        walls[row["step"]] = (
            row["wall_seconds"] - previous - times.get("eval", 0.0) - times.get("checkpoint", 0.0)
        )
        previous = row["wall_seconds"]
    return walls


def _prelude_seconds(runs: Path) -> float:
    """Job start to the first arm's start, from job.txt (UTC stamps written by the job script)."""
    path = runs / "job.txt"
    if not path.exists():
        return PRELUDE_S
    stamps = re.findall(r"start (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", path.read_text())
    if len(stamps) < 2:
        return PRELUDE_S
    first, arm = (dt.datetime.strptime(x, "%Y-%m-%dT%H:%M:%SZ") for x in stamps[:2])
    return (arm - first).total_seconds()


def _mean_extra(walls: dict[int, float], steps: set[int], step_s: float) -> float:
    extra = [walls[t] - step_s for t in steps]
    return sum(extra) / len(extra) if extra else 0.0


def walltime_estimate(runs: Path, frozen_path: Path | None = None) -> dict:
    """Formal job time from the GH200 smoke (RV-0061#F2, RV-0062#F2): per arm, setup once; the mean ordinary
    step times the formal step count; on w = 0.1 arms the mean extra cost of a refresh-grid step (refresh,
    extra updates or snapshot) times the formal grid count (11) and the mean extra cost of the ramp-end step
    (snapshot only) times its count (1), priced separately (pooling them would price 8 refreshes and 4
    snapshots); the mean evaluation times the formal evaluation count (12); the mean checkpoint times the
    formal checkpoint count; plus the job prelude. With formal counts equal to the smoke's this reproduces
    each smoke arm's wall time exactly."""
    frozen = load_frozen(frozen_path or runs / "frozen.json")
    arms = {}
    for arm in ARMS:
        smoke, formal = arm_spec(arm, frozen, smoke=True), arm_spec(arm, frozen)
        rows = read_jsonl(runs / arm / "metrics.jsonl")
        evals = read_jsonl(runs / arm / "eval.jsonl")
        if [e["step"] for e in evals] != eval_steps(smoke) or len(rows) != smoke.steps:
            raise ValueError(f"{arm}: the smoke run is incomplete")
        walls = step_walls(rows, evals[0]["wall_seconds"])
        grid, end = event_classes(smoke)
        ordinary = [w for t, w in walls.items() if t not in grid | end]
        step_s = sum(ordinary) / len(ordinary)

        grid_s, end_s = (_mean_extra(walls, steps, step_s) for steps in (grid, end))
        f_grid, f_end = (len(x) for x in event_classes(formal))
        eval_s = sum(e["times_s"]["eval"] for e in evals) / len(evals)
        ckpts = [r["times_s"]["checkpoint"] for r in rows if r["times_s"].get("checkpoint")]
        ckpt_s = sum(ckpts) / len(ckpts) if ckpts else 0.0
        setup_s = evals[0]["wall_seconds"] - evals[0]["times_s"]["eval"]
        total = (
            setup_s
            + formal.steps * step_s
            + f_grid * grid_s
            + f_end * end_s
            + len(eval_steps(formal)) * eval_s
            + len(formal.checkpoint_steps) * ckpt_s
        )
        arms[arm] = {
            "setup_s": setup_s,
            "step_s": step_s,
            "grid_s": grid_s,
            "grid_steps": f_grid,
            "ramp_end_s": end_s,
            "ramp_end_steps": f_end,
            "evals": len(eval_steps(formal)),
            "eval_s": eval_s,
            "checkpoint_s": ckpt_s,
            "estimate_s": total,
        }
    prelude = _prelude_seconds(runs)
    total = prelude + sum(a["estimate_s"] for a in arms.values())
    walltime = 300 * math.ceil(WALL_FACTOR * total / 300)
    return {
        "arms": arms,
        "prelude_s": prelude,
        "estimate_s": total,
        "walltime_s": walltime,
        "walltime": f"{walltime // 3600:02d}:{walltime % 3600 // 60:02d}:00",
        "within_budget": walltime <= WALL_LIMIT_S,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs")
    c.add_argument("--frozen", type=Path, required=True)
    c.add_argument("--out-dir", type=Path, required=True)
    v = sub.add_parser("verify-data")
    v.add_argument("--manifest", type=Path, required=True)
    for name in ("decide", "test-eval", "local-smoke-check", "smoke-check", "estimate"):
        p = sub.add_parser(name)
        p.add_argument("--runs", type=Path, required=True)
        p.add_argument("--frozen", type=Path, help="default: RUNS/frozen.json")
    args = ap.parse_args()
    if args.cmd == "configs":
        print(
            json.dumps(
                {k: str(v) for k, v in write_configs(args.frozen, args.out_dir).items()}, indent=1
            )
        )
    elif args.cmd == "verify-data":
        problems = verify_data(args.manifest)
        print("\n".join(problems) or f"ok: {args.manifest} (train/dev/probe and tokenizer files)")
        if problems:
            raise SystemExit(1)
    elif args.cmd in ("local-smoke-check", "smoke-check", "estimate"):
        fn, name, ok = {
            "local-smoke-check": (local_smoke_check, "local_smoke_check.json", "passed"),
            "smoke-check": (smoke_check, "smoke_check.json", "passed"),
            "estimate": (walltime_estimate, "estimate.json", "within_budget"),
        }[args.cmd]
        result = fn(args.runs, args.frozen)
        (args.runs / name).write_text(json.dumps(result, indent=1, allow_nan=False))
        print(json.dumps(result, indent=1))
        if not result[ok]:
            raise SystemExit(1)
    elif args.cmd == "test-eval":
        result = run_test_eval(args.runs, args.frozen)
        print(
            json.dumps(result, indent=1)
            if result
            else "dev conditions failed: the test split stays closed"
        )
    else:
        result = run_decide(args.runs, args.frozen)
        name = "decision_dev.json" if result["test_V_end"] is None else "decision.json"
        (args.runs / name).write_text(json.dumps(result, indent=1, allow_nan=False))
        print(
            json.dumps(
                {k: result[k] for k in ("status", "conditions", "failed", "dev_gaps", "test_gaps")},
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
