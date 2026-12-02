"""E-0020 (H-0036) H06-P1 dev calibration on Miyabi GH200 (revision 2; the local L4 only runs the smoke).
Design: src/physopt/configs/h06_p1/calib/DESIGN.md. The stage script ops/h06_p1_calib_stages.sh runs these
commands (stage `smoke` locally and on GH200, then `r4` and `calib` as PBS jobs); `smoke-check` checks the
smoke and sizes the R4 and calibration walltimes.

Stages, in order, each one process (the BRIEF registers one attempt per arm):

    uv run --frozen physopt run --config src/physopt/configs/p1_prefix/r4_v2.yaml \
        --runs-root OUT/r4 --ledger OUT/r4/ledger.jsonl                     # R4 (formal, reused by E-b)
    python -m physopt.experiments.h06_p1_calib arm fast_1e-4 --out OUT     # also fast_3e-4, fast_6e-4
    python -m physopt.experiments.h06_p1_calib choose lr --out OUT
    python -m physopt.experiments.h06_p1_calib arm slow --out OUT
    python -m physopt.experiments.h06_p1_calib arm fastpert --out OUT
    python -m physopt.experiments.h06_p1_calib choose margin --out OUT
    python -m physopt.experiments.h06_p1_calib arm tune_c0.1_a0.25 --out OUT   # and the other three
    python -m physopt.experiments.h06_p1_calib choose control --out OUT    # may ask for tune_cap1
    python -m physopt.experiments.h06_p1_calib arm tune_cap1 --out OUT     # only if asked
    python -m physopt.experiments.h06_p1_calib choose control --out OUT
    python -m physopt.experiments.h06_p1_calib freeze --out OUT            # OUT/frozen.json

Every choice is written to OUT/choices.json; later stages read it, so no value is typed by hand. Dev split only.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch
import yaml

from physopt.experiments import h06_p1
from physopt.experiments.h06_p1_runner import ForkSpec

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "h06_p1"

# ---- pre-registered constants (protected) --------------------------------------------------------------
LRS = {"1e-4": 1.0e-4, "3e-4": 3.0e-4, "6e-4": 6.0e-4}
DEFAULT_LR = "3e-4"
LR_TIE = 0.005  # keep 3e-4 unless another LR is better by more than this
FINAL_STEP = 3051
BRANCH_STEP = 1344  # last step before the first executed refresh (1345): common w = 0.1 state
PERT_STEP = 1374  # first step with λ > 0.2 on the fast path
PERT_REL = 1.0e-3
PERT_SEED = 12345
MARGIN_FLOOR = 0.005
MARGIN_FACTOR = 2.0
TARGET_STEP = 2745  # 9 × 305: V_target = slow's V_end here
TUNE_STOP = 1830  # 6 × 305: ramp 1373-1678 plus 152 steps
TUNE_GRID = {"tune_c0.1_a0.25": (0.1, 0.25), "tune_c0.1_a1": (0.1, 1.0),
             "tune_c1_a0.25": (1.0, 0.25), "tune_c1_a1": (1.0, 1.0)}
CAP_DEFAULT = 0.3
CAP_ALT = 1.0
CAP_TRIGGER = 0.5  # run the pick with cap 1.0 if its cap is active on more than half of its ramp steps
RAMP = range(1373, 1679)  # fast steps with Δλ ≠ 0


# ---- rules (pure, tested) ----------------------------------------------------------------------------------
def choose_lr(final_v_end: dict[str, float]) -> str:
    """Lowest fast-arm V_end at T; 3e-4 unless another LR beats it by more than LR_TIE."""
    if set(final_v_end) != set(LRS) or not all(math.isfinite(v) for v in final_v_end.values()):
        raise ValueError("need a finite final V_end for each of the three LRs")
    best = min(final_v_end, key=lambda k: (final_v_end[k], k != DEFAULT_LR))
    return DEFAULT_LR if final_v_end[DEFAULT_LR] - final_v_end[best] <= LR_TIE else best


def noise_floor(fast: dict[int, float], pert: dict[int, float]) -> float:
    """max |V_end(fastpert) − V_end(fast)| over the evaluations after the perturbation step."""
    steps = sorted(s for s in pert if s > PERT_STEP)
    if not steps or any(s not in fast for s in steps) or FINAL_STEP not in steps:
        raise ValueError("fastpert and fast need matching evaluations after the perturbation up to T")
    return max(abs(pert[s] - fast[s]) for s in steps)


def margin(n_hat: float) -> float:
    return max(MARGIN_FLOOR, MARGIN_FACTOR * n_hat)


def choose_control(tune_v_end: dict[str, float]) -> str:
    """Lowest V_end at TUNE_STOP among the four grid branches (ties: grid order)."""
    if set(tune_v_end) != set(TUNE_GRID) or not all(math.isfinite(v) for v in tune_v_end.values()):
        raise ValueError("need a finite V_end at the tuning stop for all four branches")
    return min(TUNE_GRID, key=lambda k: (tune_v_end[k], list(TUNE_GRID).index(k)))


def cap_active_fraction(metrics: list[dict]) -> float:
    rows = [r for r in metrics if r["step"] in RAMP]
    if len(rows) != len(RAMP):
        raise ValueError("metrics must cover every ramp step")
    return sum(bool(r["cap_active"]) for r in rows) / len(rows)


# ---- io helpers ---------------------------------------------------------------------------------------------
def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evals(run: Path) -> dict[int, float]:
    return {int(r["step"]): float(r["V_end"]) for r in _jsonl(run / "eval.jsonl")}


def _choices(out: Path) -> dict:
    path = out / "choices.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _save_choice(out: Path, key: str, value: dict) -> None:
    data = _choices(out)
    if key in data and data[key] != value:
        raise ValueError(f"choice {key!r} is already recorded with a different value")
    data[key] = value
    (out / "choices.json").write_text(json.dumps(data, indent=1, sort_keys=True))


def r4_checkpoint(out: Path) -> Path:
    found = sorted((out / "r4").glob("*/checkpoints/step-006103"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one finished R4 checkpoint under {out / 'r4'}, found {found}")
    return found[0]


def branch_checkpoint(out: Path, lr_label: str) -> Path:
    path = out / f"fast_{lr_label}" / "checkpoints" / f"step-{BRANCH_STEP:06d}"
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


# ---- arms ----------------------------------------------------------------------------------------------------
def arm_plan(name: str, out: Path) -> tuple[ForkSpec, Path | None, int | None, bool]:
    """(config, resume checkpoint, stop step, perturb) of a calibration arm, from the recorded choices."""
    choices = _choices(out)
    if name.startswith("fast_") and name[5:] in LRS:
        return replace(ForkSpec.load(CONFIGS / "fast.yaml"), lr=LRS[name[5:]]), None, None, False
    lr_label = choices.get("lr", {}).get("chosen")
    if lr_label is None:
        raise ValueError(f"{name} needs the LR choice first (choose lr)")
    lr = LRS[lr_label]
    if name == "slow":
        return replace(ForkSpec.load(CONFIGS / "slow.yaml"), lr=lr), None, None, False
    if name == "fastpert":
        spec = replace(ForkSpec.load(CONFIGS / "fast.yaml"), lr=lr)
        return spec, branch_checkpoint(out, lr_label), None, True
    ctrl = replace(ForkSpec.load(CONFIGS / "ctrl.yaml"), lr=lr, cap=CAP_DEFAULT)
    if name in TUNE_GRID:
        c_mu, alpha = TUNE_GRID[name]
        spec = replace(ctrl, damping=c_mu, alpha=alpha)
        return spec, branch_checkpoint(out, lr_label), TUNE_STOP, False
    if name == "tune_cap1":
        pick = choices.get("control", {}).get("pick")
        if pick is None or not choices["control"].get("needs_cap1"):
            raise ValueError("tune_cap1 runs only when choose control asked for it")
        c_mu, alpha = TUNE_GRID[pick]
        spec = replace(ctrl, damping=c_mu, alpha=alpha, cap=CAP_ALT)
        return spec, branch_checkpoint(out, lr_label), TUNE_STOP, False
    raise ValueError(f"unknown calibration arm {name!r}")


@contextlib.contextmanager
def perturbed_runner(step: int = PERT_STEP, rel: float = PERT_REL, seed: int = PERT_SEED):
    """Within the context, runners made by the driver add one seeded relative Gaussian perturbation of the
    controlled block just before fork step `step`."""
    original = h06_p1.make_runner

    def make(spec, env):
        runner = original(spec, env)
        train_step = runner.train_step
        state = {"done": False}

        def step_with_kick():
            if not state["done"] and runner.fork_step + 1 == step:
                perturb_(runner.adapter.parameter(h06_p1_block()), rel, seed)
                state["done"] = True
            return train_step()

        runner.train_step = step_with_kick
        runner.perturbation = state
        return runner

    h06_p1.make_runner = make
    try:
        yield
    finally:
        h06_p1.make_runner = original


def h06_p1_block() -> str:
    return ForkSpec.load(CONFIGS / "fast.yaml").block


@torch.no_grad()
def perturb_(p: torch.Tensor, rel: float, seed: int) -> torch.Tensor:
    g = torch.Generator(device=p.device).manual_seed(seed)
    noise = torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype)
    kick = noise * (rel * p.norm() / noise.norm())
    p.add_(kick)
    return kick


def run_arm(name: str, out: Path) -> dict:
    spec, resume, stop, kick = arm_plan(name, out)
    (out / "configs").mkdir(parents=True, exist_ok=True)
    (out / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(asdict(spec), sort_keys=True))
    ctx = perturbed_runner() if kick else contextlib.nullcontext()
    with ctx:
        return h06_p1.run_fork(spec, r4_checkpoint(out), out / name, stop=stop, resume=resume)


# ---- choices --------------------------------------------------------------------------------------------------
def choose(stage: str, out: Path) -> dict:
    choices = _choices(out)
    if stage == "lr":
        final = {k: evals(out / f"fast_{k}").get(FINAL_STEP, math.nan) for k in LRS}
        value = {"final_V_end": final, "chosen": choose_lr(final)}
    elif stage == "margin":
        lr_label = choices["lr"]["chosen"]
        fast, pert, slow = evals(out / f"fast_{lr_label}"), evals(out / "fastpert"), evals(out / "slow")
        n_hat = noise_floor(fast, pert)
        if TARGET_STEP not in slow:
            raise ValueError("slow has no evaluation at the V_target step")
        value = {"n_hat": n_hat, "margin": margin(n_hat), "V_target": slow[TARGET_STEP],
                 "V_end_T": {"fast": fast[FINAL_STEP], "slow": slow[FINAL_STEP], "fastpert": pert[FINAL_STEP]}}
    elif stage == "control":
        tune = {k: evals(out / k).get(TUNE_STOP, math.nan) for k in TUNE_GRID}
        pick = choose_control(tune)
        frac = cap_active_fraction(_jsonl(out / pick / "metrics.jsonl"))
        value = {"tune_V_end": tune, "pick": pick, "cap_active_fraction": frac, "needs_cap1": frac > CAP_TRIGGER}
        _save_choice(out, "control", value)
        if not value["needs_cap1"]:
            cap = {"cap": CAP_DEFAULT}
        elif (out / "tune_cap1" / "eval.jsonl").exists():
            v_cap1 = evals(out / "tune_cap1").get(TUNE_STOP, math.nan)
            if not math.isfinite(v_cap1):
                raise ValueError("tune_cap1 has no finite V_end at the tuning stop")
            cap = {"tune_cap1_V_end": v_cap1, "cap": CAP_ALT if v_cap1 < tune[pick] else CAP_DEFAULT}
        else:
            return {**value, "next": "run arm tune_cap1, then choose control again"}
        _save_choice(out, "control_cap", cap)
        return {**value, **cap}
    else:
        raise ValueError(f"unknown stage {stage!r}")
    _save_choice(out, stage, value)
    return value


def freeze(out: Path) -> dict:
    c = _choices(out)
    control = c["control"]
    cap = c.get("control_cap", {}).get("cap")
    if cap is None:
        raise ValueError("the control's cap is not decided yet (run tune_cap1, then choose control)")
    c_mu, alpha = TUNE_GRID[control["pick"]]
    frozen = {"lr": LRS[c["lr"]["chosen"]], "lr_label": c["lr"]["chosen"], "margin": c["margin"]["margin"],
              "n_hat": c["margin"]["n_hat"], "V_target": c["margin"]["V_target"],
              "control": {"damping": c_mu, "alpha": alpha, "cap": cap, "rank": 8, "refresh_every": 32},
              "r4_checkpoint": str(r4_checkpoint(out))}
    (out / "frozen.json").write_text(json.dumps(frozen, indent=1, sort_keys=True))
    return frozen


# ---- trials: smoke check and walltime estimates (revision 2) ------------------------------------------------
SMOKE_PREFIX_STEPS = 100  # R4 steps run by the smoke stage (a paused R4 that parents the smoke forks)
SMOKE_ARMS = ("fast", "ctrl", "extra")  # forks of the smoke stage (configs calib/smoke/<arm>.yaml, 96 steps)
R4_STEPS = 6103
CALIB_ARMS = {  # calibration arm: (base arm, first step, stop step); tune_cap1 counted as if it runs
    **{f"fast_{lr}": ("fast", 0, FINAL_STEP) for lr in LRS},
    "slow": ("slow", 0, FINAL_STEP),
    "fastpert": ("fast", BRANCH_STEP, FINAL_STEP),
    **{name: ("ctrl", BRANCH_STEP, TUNE_STOP) for name in [*TUNE_GRID, "tune_cap1"]},
}
WALL_FACTOR = 1.5  # PBS walltime = 1.5 x estimate, rounded up to 5 min
WALL_LIMIT_S = {"r4": 3600, "calib": 7200}  # E-0020 budget per job
PLANNED_LIMIT_S = 8100  # r4 + calib walltimes together: 2.5 GH200·h ceiling minus 0.25 h for the smoke job
JOB_PRELUDE_S = 120  # module load and imports per job


def event_classes(spec: ForkSpec) -> tuple[set[int], set[int]]:
    """The two kinds of step with extra work in the driver, priced separately: on w = 0.1 arms the refresh-grid
    steps that serve the ramp (block snapshot; ctrl/rand refresh, extra updates) and the ramp end when it is
    not one of them (snapshot only); both empty on slow. Pooling them would misprice a formal arm (11 grid
    steps, 1 ramp end) from a smoke arm (2 and 1)."""
    if spec.width != 0.1:
        return set(), set()
    grid = spec.refresh_steps()
    return grid, {spec.ramp_end()} - grid


def event_steps(spec: ForkSpec) -> set[int]:
    grid, end = event_classes(spec)
    return grid | end


def eval_cadence(spec: ForkSpec) -> list[int]:
    return sorted({0, spec.steps, *range(spec.eval_every, spec.steps, spec.eval_every)})


def arm_counts(spec: ForkSpec, start: int, stop: int) -> dict[str, int]:
    """Steps, refresh-grid steps, ramp-end steps, evaluations and checkpoints a fork run from `start` (0 =
    fresh, evaluated at 0; otherwise a branch whose earlier records are copied) to `stop` executes."""
    def within(steps):
        return sum(1 for t in steps if start < t <= stop)

    grid, end = event_classes(spec)
    return {
        "steps": stop - start,
        "grid": within(grid),
        "ramp_end": within(end),
        "evals": within(eval_cadence(spec)) + (start == 0),
        "checkpoints": within(set(spec.checkpoint_steps) | {stop}),
    }


def step_walls(rows: list[dict], start: float) -> dict[int, float]:
    """Per-step wall seconds from the fork metrics' cumulative wall_seconds, minus that step's evaluation and
    checkpoint time (so logging and other untimed per-step work counts)."""
    walls, previous = {}, start
    for row in sorted(rows, key=lambda r: r["step"]):
        times = row["times_s"]
        walls[row["step"]] = row["wall_seconds"] - previous - times.get("eval", 0.0) - times.get("checkpoint", 0.0)
        previous = row["wall_seconds"]
    return walls


def fork_costs(run: Path) -> dict[str, float]:
    """Unit costs of one smoke fork: setup, ordinary step, extra cost of a refresh-grid step and of the ramp-end
    step (each from its own steps), evaluation, checkpoint."""
    result = json.loads((run / "result.json").read_text())
    spec = ForkSpec(**result["config"])
    rows, ev = _jsonl(run / "metrics.jsonl"), _jsonl(run / "eval.jsonl")
    walls = step_walls(rows, ev[0]["wall_seconds"])
    grid, end = event_classes(spec)
    ordinary = [w for t, w in walls.items() if t not in grid | end]
    step_s = sum(ordinary) / len(ordinary)
    ckpts = [r["times_s"]["checkpoint"] for r in rows if r["times_s"].get("checkpoint")]
    return {
        "setup_s": ev[0]["wall_seconds"] - ev[0]["times_s"]["eval"],
        "step_s": step_s,
        "grid_s": _mean_extra(walls, grid, step_s),
        "ramp_end_s": _mean_extra(walls, end, step_s),
        "eval_s": sum(e["times_s"]["eval"] for e in ev) / len(ev),
        "checkpoint_s": sum(ckpts) / len(ckpts) if ckpts else 0.0,
    }


def _mean_extra(walls: dict[int, float], steps: set[int], step_s: float) -> float:
    extra = [walls[t] - step_s for t in steps]
    return sum(extra) / len(extra) if extra else 0.0


def r4_costs(r4_root: Path) -> dict[str, float]:
    """Setup and per-step seconds of the smoke R4 from `physopt run`'s sampled rows (wall_s since start)."""
    runs = sorted(r4_root.glob("*/metrics.jsonl"))
    if len(runs) != 1:
        raise ValueError(f"expected one smoke R4 run under {r4_root}")
    rows = [r for r in _jsonl(runs[0]) if r.get("accepted") and "wall_s" in r]
    if len(rows) < 2:
        raise ValueError("the smoke R4 logged fewer than two sampled steps")
    first, last = rows[0], rows[-1]
    step_s = (last["wall_s"] - first["wall_s"]) / (last["step"] - first["step"])
    return {"setup_s": first["wall_s"] - first["step"] * step_s, "step_s": step_s, "last_step": last["step"]}


def _walltime(estimate: float) -> int:
    return 300 * math.ceil(WALL_FACTOR * estimate / 300)


def smoke_check(out: Path, gate_budget: bool = False) -> dict:
    """Checks of OUT/smoke (the smoke stage) and the walltimes of the r4 and calib jobs on its platform: the R4
    runs SMOKE_PREFIX_STEPS steps and checkpoints there; fast, ctrl and extra complete their 96 smoke steps;
    ctrl refreshes exactly on its smoke grid and moves the block only on ramp steps; extra runs ctrl's units.
    Estimates scale each measured unit cost by its count in the formal job (arm_counts), not by step ratio;
    refresh-grid steps and the ramp end are priced apart. `passed` needs the functional checks, and with
    gate_budget (the GH200 smoke job; RV-0067#F1: L4 timings are not GH200's) also each job within its limit
    and both together within PLANNED_LIMIT_S (RV-0067#F3)."""
    smoke = out / "smoke"
    checks: dict[str, bool] = {}
    r4 = r4_costs(smoke / "r4")
    checks["r4_paused_at_prefix"] = len(list(smoke.glob(f"r4/*/checkpoints/step-{SMOKE_PREFIX_STEPS:06d}"))) == 1
    results = {}
    for arm in SMOKE_ARMS:
        result = json.loads((smoke / arm / "result.json").read_text())
        results[arm] = result
        spec = ForkSpec(**result["config"])
        checks[f"{arm}_complete"] = result["status"] == "complete" and result["steps"] == spec.steps and spec.smoke
    ctrl_spec = ForkSpec(**results["ctrl"]["config"])
    rows = _jsonl(smoke / "ctrl" / "metrics.jsonl")
    checks["ctrl_refresh_grid"] = {r["step"] for r in rows if r["refresh"]} == ctrl_spec.refresh_steps()
    checks["ctrl_moves_on_ramp_only"] = any(r["delta_norm"] > 0 for r in rows) and all(
        r["delta_norm"] == 0 for r in rows if not r["delta_lambda"]
    )
    units = results["ctrl"].get("control_units") or 0
    checks["extra_matched"] = units > 0 and results["extra"].get("extra_units") == units
    costs = {arm: fork_costs(smoke / arm) for arm in ("fast", "ctrl")}
    arms = {}
    for name, (base, start, stop) in CALIB_ARMS.items():
        n = arm_counts(ForkSpec.load(CONFIGS / f"{base}.yaml"), start, stop)
        c = costs["ctrl" if base == "ctrl" else "fast"]
        arms[name] = {**n, "estimate_s": c["setup_s"] + n["steps"] * c["step_s"] + n["grid"] * c["grid_s"]
                      + n["ramp_end"] * c["ramp_end_s"] + n["evals"] * c["eval_s"] + n["checkpoints"] * c["checkpoint_s"]}
    r4_est = JOB_PRELUDE_S + r4["setup_s"] + R4_STEPS * r4["step_s"] + costs["fast"]["checkpoint_s"]
    calib_est = JOB_PRELUDE_S + sum(a["estimate_s"] for a in arms.values())
    jobs = {}
    for job, est in (("r4", r4_est), ("calib", calib_est)):
        wall = _walltime(est)
        jobs[job] = {"estimate_s": est, "walltime_s": wall, "walltime": f"{wall // 3600:02d}:{wall % 3600 // 60:02d}:00",
                     "within_budget": wall <= WALL_LIMIT_S[job]}
    planned = sum(j["walltime_s"] for j in jobs.values())
    budget_ok = all(j["within_budget"] for j in jobs.values()) and planned <= PLANNED_LIMIT_S
    functional = all(checks.values())
    return {"passed": functional and (budget_ok or not gate_budget), "functional_passed": functional,
            "budget_ok": budget_ok, "gated_on_budget": gate_budget, "planned_walltime_s": planned,
            "checks": checks, "units": {"ctrl": units, "extra": results["extra"].get("extra_units")},
            "costs": {"r4": r4, **costs}, "arms": arms, "jobs": jobs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("arm")
    a.add_argument("name")
    c = sub.add_parser("choose")
    c.add_argument("stage", choices=["lr", "margin", "control"])
    sub.add_parser("freeze")
    sub.add_parser("smoke-check").add_argument(
        "--gate-budget", action="store_true", help="also fail on the walltime limits (GH200 smoke job only)")
    for p in (a, c, sub.choices["freeze"], sub.choices["smoke-check"]):
        p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "arm":
        result = run_arm(args.name, args.out)
        print(json.dumps({k: result.get(k) for k in ("status", "run_id", "final_eval")}, default=str))
    elif args.cmd == "choose":
        print(json.dumps(choose(args.stage, args.out), indent=1))
    elif args.cmd == "smoke-check":
        result = smoke_check(args.out, args.gate_budget)
        (args.out / "smoke" / "smoke_check.json").write_text(json.dumps(result, indent=1, allow_nan=False))
        print(json.dumps(result, indent=1))
        if not result["passed"]:
            raise SystemExit(1)
    else:
        print(json.dumps(freeze(args.out), indent=1))


if __name__ == "__main__":
    main()
