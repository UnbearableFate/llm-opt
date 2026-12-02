"""E-0021 (H-0036) H06-P1 evidence: arm configs, decision rule, final-test check.

Design: src/physopt/configs/h06_p1/evidence/DESIGN.md; run: BRIEF.md there. The input is E-0020's frozen.json,
copied unchanged to RUNS/frozen.json; the arm configs are generated from it (no value is typed by hand).

    python -m physopt.experiments.h06_p1_evidence verify-data --manifest src/physopt/configs/data/v2.json
    python -m physopt.experiments.h06_p1_evidence configs --frozen F --out-dir D   # D/<arm>.yaml, D/smoke/<arm>.yaml
    (Miyabi, one GH200 node) ops/miyabi_h06_p1.pbs                        # both steps above, then the five arms
    python -m physopt.experiments.h06_p1_evidence decide --runs RUNS      # dev rule -> RUNS/decision_dev.json
    python -m physopt.experiments.h06_p1_evidence test-eval --runs RUNS   # local L4, only after a dev pass, once
    python -m physopt.experiments.h06_p1_evidence decide --runs RUNS      # again: adds the test direction
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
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
    for name in ("decide", "test-eval"):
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
