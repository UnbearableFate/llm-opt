"""Semantic tests of the E-0020 calibration rules and plans (CPU, no GPU, no data)."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from physopt.experiments import h06_p1, h06_p1_calib as C
from physopt.experiments.h06_p1_runner import ForkSpec


def fast_spec():
    return ForkSpec.load(C.CONFIGS / "fast.yaml")


# ---- constants agree with the fork path ----------------------------------------------------------------------
def test_constants_match_the_fast_path():
    f = fast_spec()
    assert f.steps == C.FINAL_STEP == 3051
    assert set(C.RAMP) == {t for t in range(1, f.steps + 1) if f.delta(t)}
    assert min(f.refresh_steps()) == C.BRANCH_STEP + 1
    assert f.lam(C.PERT_STEP - 1) == 0.2 < f.lam(C.PERT_STEP)
    for step in (C.TUNE_STOP, C.TARGET_STEP):
        assert step % f.eval_every == 0
    assert C.TUNE_STOP > max(C.RAMP) and C.BRANCH_STEP < min(C.RAMP)


# ---- rules -----------------------------------------------------------------------------------------------------
def test_choose_lr_prefers_3e4_within_tie_and_otherwise_lowest():
    assert C.choose_lr({"1e-4": 3.000, "3e-4": 3.004, "6e-4": 3.010}) == "3e-4"
    assert C.choose_lr({"1e-4": 3.010, "3e-4": 3.006, "6e-4": 3.000}) == "6e-4"
    assert C.choose_lr({"1e-4": 2.990, "3e-4": 3.000, "6e-4": 2.995}) == "1e-4"
    with pytest.raises(ValueError):
        C.choose_lr({"1e-4": math.nan, "3e-4": 3.0, "6e-4": 3.0})
    with pytest.raises(ValueError):
        C.choose_lr({"3e-4": 3.0})


def test_noise_floor_uses_only_post_perturbation_evals_and_margin_floor():
    fast = {1220: 3.0, 1525: 3.0, 1830: 2.9, 3051: 2.5}
    pert = {1220: 9.0, 1525: 3.001, 1830: 2.903, 3051: 2.4995}
    assert C.noise_floor(fast, pert) == pytest.approx(0.003)
    assert C.margin(0.001) == C.MARGIN_FLOOR
    assert C.margin(0.004) == pytest.approx(0.008)
    with pytest.raises(ValueError):
        C.noise_floor(fast, {1525: 3.0})  # does not reach T


def test_choose_control_lowest_with_grid_order_ties():
    v = {"tune_c0.1_a0.25": 3.0, "tune_c0.1_a1": 2.9, "tune_c1_a0.25": 2.9, "tune_c1_a1": 3.1}
    assert C.choose_control(v) == "tune_c0.1_a1"
    with pytest.raises(ValueError):
        C.choose_control({"tune_c0.1_a1": 1.0})
    with pytest.raises(ValueError):  # a crashed branch (no eval at the stop) must not win or silently lose
        C.choose_control({**v, "tune_c0.1_a0.25": math.nan})


def test_cap_active_fraction_needs_every_ramp_step():
    rows = [{"step": t, "cap_active": t % 2 == 0} for t in range(1300, 1700)]
    assert C.cap_active_fraction(rows) == pytest.approx(153 / 306)
    with pytest.raises(ValueError):
        C.cap_active_fraction(rows[:200])


# ---- plans -------------------------------------------------------------------------------------------------------
def _branch(out: Path, lr: str) -> Path:
    path = out / f"fast_{lr}" / "checkpoints" / "step-001344"
    path.mkdir(parents=True)
    return path


def test_arm_plans_resolve_from_recorded_choices(tmp_path):
    spec, resume, stop, kick = C.arm_plan("fast_6e-4", tmp_path)
    assert spec == ForkSpec.load(C.CONFIGS / "fast.yaml").__class__(**{**vars(fast_spec()), "lr": 6e-4})
    assert (resume, stop, kick) == (None, None, False)
    with pytest.raises(ValueError):
        C.arm_plan("slow", tmp_path)  # LR not chosen yet
    (tmp_path / "choices.json").write_text(json.dumps({"lr": {"chosen": "1e-4"}}))
    branch = _branch(tmp_path, "1e-4")
    slow, resume, stop, _ = C.arm_plan("slow", tmp_path)
    assert (slow.arm, slow.width, slow.lr, resume, stop) == ("slow", 0.6, 1e-4, None, None)
    pert, resume, stop, kick = C.arm_plan("fastpert", tmp_path)
    assert (pert.arm, pert.lr, resume, stop, kick) == ("fast", 1e-4, branch, None, True)
    ctrl = ForkSpec.load(C.CONFIGS / "ctrl.yaml")
    for name, (c_mu, alpha) in C.TUNE_GRID.items():
        spec, resume, stop, kick = C.arm_plan(name, tmp_path)
        assert (spec.arm, spec.lr, spec.damping, spec.alpha, spec.cap) == ("ctrl", 1e-4, c_mu, alpha, 0.3)
        assert (spec.rank, spec.refresh_every, spec.block) == (8, 32, ctrl.block)
        assert (resume, stop, kick) == (branch, C.TUNE_STOP, False)
    with pytest.raises(ValueError):
        C.arm_plan("tune_cap1", tmp_path)
    with pytest.raises(ValueError):
        C.arm_plan("rand", tmp_path)


# ---- perturbation ------------------------------------------------------------------------------------------------
def test_perturbation_size_and_determinism():
    p = torch.randn(64, 32, dtype=torch.float32)
    q = p.clone()
    kick = C.perturb_(p, 1e-3, 7)
    assert float(torch.linalg.vector_norm(kick)) == pytest.approx(1e-3 * float(torch.linalg.vector_norm(q)), rel=1e-5)
    r = q.clone()
    C.perturb_(r, 1e-3, 7)
    assert torch.equal(p, r)


def test_perturbed_runner_kicks_once_before_the_step(monkeypatch):
    block = torch.nn.Parameter(torch.ones(4, 4))
    seen = []

    class Fake:
        def __init__(self):
            self.fork_step = C.PERT_STEP - 3
            self.adapter = SimpleNamespace(parameter=lambda name: block)

        def train_step(self):
            seen.append((self.fork_step + 1, block.detach().clone()))
            self.fork_step += 1

    monkeypatch.setattr(h06_p1, "make_runner", lambda spec, env: Fake())
    with C.perturbed_runner():
        runner = h06_p1.make_runner(None, None)
        for _ in range(5):
            runner.train_step()
    assert h06_p1.make_runner(None, None).__class__ is Fake  # restored to the patched original
    changed = [step for (step, w) in seen if not torch.equal(w, torch.ones(4, 4))]
    assert changed[0] == C.PERT_STEP and runner.perturbation["done"]
    before = [w for (step, w) in seen if step >= C.PERT_STEP]
    assert all(torch.equal(before[0], w) for w in before)  # one kick only


# ---- end to end on synthetic outputs ------------------------------------------------------------------------------
def _write(run: Path, evals: dict[int, float], cap_active: bool | None = None):
    run.mkdir(parents=True, exist_ok=True)
    (run / "eval.jsonl").write_text("".join(json.dumps({"step": s, "V_end": v}) + "\n" for s, v in evals.items()))
    if cap_active is not None:
        rows = [{"step": t, "cap_active": cap_active} for t in range(1, 1831)]
        (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("cap_active,cap1_better", [(False, None), (True, True), (True, False)])
def test_choose_and_freeze_flow(tmp_path, cap_active, cap1_better):
    (tmp_path / "r4" / "run" / "checkpoints" / "step-006103").mkdir(parents=True)
    steps = list(range(0, 3051, 305)) + [3051]
    _write(tmp_path / "fast_1e-4", {s: 3.0 for s in steps})
    _write(tmp_path / "fast_3e-4", {s: 2.9 for s in steps})
    _write(tmp_path / "fast_6e-4", {s: 2.898 for s in steps})
    assert C.choose("lr", tmp_path)["chosen"] == "3e-4"
    _write(tmp_path / "slow", {**{s: 2.95 for s in steps}, 2745: 2.91})
    _write(tmp_path / "fastpert", {**{s: 2.9 for s in steps}, 1830: 2.904})
    m = C.choose("margin", tmp_path)
    assert (m["n_hat"], m["margin"], m["V_target"]) == (pytest.approx(0.004), pytest.approx(0.008), 2.91)
    for i, name in enumerate(C.TUNE_GRID):
        _write(tmp_path / name, {1830: 2.80 + 0.01 * i}, cap_active=cap_active)
    first = C.choose("control", tmp_path)
    assert first["pick"] == "tune_c0.1_a0.25" and first["needs_cap1"] is cap_active
    if cap_active:
        assert "next" in first
        with pytest.raises(ValueError):
            C.freeze(tmp_path)
        _write(tmp_path / "tune_cap1", {1830: 2.79 if cap1_better else 2.81})
        C.choose("control", tmp_path)
    frozen = C.freeze(tmp_path)
    expected_cap = 1.0 if cap1_better else 0.3
    assert frozen["control"] == {"damping": 0.1, "alpha": 0.25, "cap": expected_cap, "rank": 8, "refresh_every": 32}
    assert (frozen["lr"], frozen["margin"], frozen["V_target"]) == (3e-4, pytest.approx(0.008), 2.91)
    with pytest.raises(ValueError):  # a recorded choice cannot silently change
        _write(tmp_path / "fast_1e-4", {s: 2.0 for s in steps})
        C.choose("lr", tmp_path)


# ---- revision 2: smoke check and walltime estimates ---------------------------------------------------------------
def test_arm_counts_match_the_formal_schedule():
    full = {"steps": 3051, "grid": 11, "ramp_end": 1, "evals": 12, "checkpoints": 2}
    expected = {"fast_1e-4": full, "fast_3e-4": full, "fast_6e-4": full, "slow": {**full, "grid": 0, "ramp_end": 0},
                "fastpert": {"steps": 1707, "grid": 11, "ramp_end": 1, "evals": 7, "checkpoints": 1},
                **{n: {"steps": 486, "grid": 11, "ramp_end": 1, "evals": 2, "checkpoints": 1}
                   for n in [*C.TUNE_GRID, "tune_cap1"]}}
    for name, (base, start, stop) in C.CALIB_ARMS.items():
        assert C.arm_counts(ForkSpec.load(C.CONFIGS / f"{base}.yaml"), start, stop) == expected[name], name
    ctrl = ForkSpec.load(C.CONFIGS / "ctrl.yaml")
    assert C.event_steps(ctrl) == ctrl.refresh_steps() | {max(C.RAMP) + 1}


def test_smoke_configs_are_compressed_formal_arms():
    for arm in C.SMOKE_ARMS:
        smoke = ForkSpec.load(C.CONFIGS / "calib" / "smoke" / f"{arm}.yaml")
        formal = ForkSpec.load(C.CONFIGS / f"{arm}.yaml")
        assert smoke.smoke and smoke.steps == 96 and len(smoke.refresh_steps()) == 2
        assert ForkSpec(**{**vars(smoke), "steps": formal.steps, "refresh_every": formal.refresh_every,
                           "eval_every": formal.eval_every, "checkpoint_steps": formal.checkpoint_steps,
                           "smoke": False}) == formal
    script = (Path(__file__).resolve().parents[2] / "ops" / "h06_p1_calib_stages.sh").read_text()
    assert f"--stop-after-steps {C.SMOKE_PREFIX_STEPS}" in script


STEP, EVENT, END, EVAL, CKPT, SETUP = 0.2, 1.0, 0.25, 2.0, 0.5, 7.0


def _smoke_fork(root: Path, arm: str, units: int = 24, moves: bool = True):
    from dataclasses import asdict

    spec = ForkSpec.load(C.CONFIGS / "calib" / "smoke" / f"{arm}.yaml")
    grid, end = C.event_classes(spec)
    root.mkdir(parents=True)
    wall = SETUP + EVAL
    evals = [{"step": 0, "V_end": 3.0, "wall_seconds": wall, "times_s": {"eval": EVAL}}]
    rows = []
    for t in range(1, spec.steps + 1):
        times = {"main": STEP + (EVENT if t in grid else END if t in end else 0.0), "eval": 0.0, "checkpoint": 0.0}
        wall += times["main"] + 0.0
        if t in C.eval_cadence(spec):
            times["eval"] = EVAL
            wall += EVAL
            evals.append({"step": t, "V_end": 3.0, "wall_seconds": wall, "times_s": {"eval": EVAL}})
        if t in spec.checkpoint_steps:
            times["checkpoint"] = CKPT
            wall += CKPT
        refresh = {"units": 12} if arm == "ctrl" and t in spec.refresh_steps() else None
        rows.append({"step": t, "times_s": times, "wall_seconds": wall, "refresh": refresh,
                     "delta_lambda": spec.delta(t), "delta_norm": 0.1 if (moves and spec.delta(t)) else 0.0})
    result = {"status": "complete", "steps": spec.steps, "config": asdict(spec),
              "control_units": units if arm == "ctrl" else 0, "extra_units": units if arm == "extra" else 0}
    (root / "result.json").write_text(json.dumps(result))
    (root / "eval.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evals))
    (root / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _smoke(out: Path, extra_units: int = 24):
    run = out / "smoke" / "r4" / "20261202-r4"
    (run / "checkpoints" / "step-000100").mkdir(parents=True)
    rows = [{"step": s, "accepted": True, "wall_s": 5.0 + 0.1 * s} for s in range(10, 101, 10)]
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for arm in C.SMOKE_ARMS:
        _smoke_fork(out / "smoke" / arm, arm, units=extra_units if arm == "extra" else 24)


def test_smoke_check_recovers_unit_costs_and_sizes_the_jobs(tmp_path):
    _smoke(tmp_path)
    out = C.smoke_check(tmp_path)
    assert out["passed"] and all(out["checks"].values()), out["checks"]
    for arm in ("fast", "ctrl"):
        c = out["costs"][arm]
        assert c["step_s"] == pytest.approx(STEP) and c["grid_s"] == pytest.approx(EVENT)
        assert c["ramp_end_s"] == pytest.approx(END)  # priced apart from the grid steps
        assert (c["eval_s"], c["checkpoint_s"], c["setup_s"]) == (pytest.approx(EVAL), pytest.approx(CKPT), pytest.approx(SETUP))
    assert out["costs"]["r4"]["step_s"] == pytest.approx(0.1) and out["costs"]["r4"]["setup_s"] == pytest.approx(5.0)
    fast = SETUP + 3051 * STEP + 11 * EVENT + END + 12 * EVAL + 2 * CKPT
    assert out["arms"]["fast_1e-4"]["estimate_s"] == pytest.approx(fast)
    tune = SETUP + 486 * STEP + 11 * EVENT + END + 2 * EVAL + CKPT
    assert out["arms"]["tune_c1_a1"]["estimate_s"] == pytest.approx(tune)
    r4 = out["jobs"]["r4"]
    assert r4["estimate_s"] == pytest.approx(C.JOB_PRELUDE_S + 5.0 + 6103 * 0.1 + CKPT)
    assert r4["walltime_s"] % 300 == 0 and r4["walltime_s"] >= 1.5 * r4["estimate_s"] and r4["within_budget"]


def test_smoke_check_fails_on_unmatched_extra_or_off_ramp_moves(tmp_path):
    _smoke(tmp_path / "a", extra_units=23)
    assert not C.smoke_check(tmp_path / "a")["checks"]["extra_matched"]
    _smoke(tmp_path / "b")
    rows = [json.loads(l) for l in (tmp_path / "b" / "smoke" / "ctrl" / "metrics.jsonl").read_text().splitlines()]
    rows[0]["delta_norm"] = 0.1  # step 1: delta_lambda == 0
    (tmp_path / "b" / "smoke" / "ctrl" / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    check = C.smoke_check(tmp_path / "b")
    assert not check["passed"] and not check["checks"]["ctrl_moves_on_ramp_only"]


def test_budget_gates_only_the_gh200_smoke(tmp_path, monkeypatch):
    """RV-0067#F1/F3: L4 timings never fail the local smoke; on GH200 each job and both together are bounded."""
    _smoke(tmp_path)
    assert C.smoke_check(tmp_path, gate_budget=True)["passed"]
    monkeypatch.setattr(C, "PLANNED_LIMIT_S", 600)  # r4 + calib exceed it, each within its own limit
    local, gh200 = C.smoke_check(tmp_path), C.smoke_check(tmp_path, gate_budget=True)
    assert local["passed"] and local["functional_passed"] and not local["budget_ok"]
    assert not gh200["passed"] and gh200["functional_passed"] and all(j["within_budget"] for j in gh200["jobs"].values())
    monkeypatch.setattr(C, "PLANNED_LIMIT_S", 10**6)
    monkeypatch.setattr(C, "WALL_LIMIT_S", {"r4": 3600, "calib": 60})
    assert not C.smoke_check(tmp_path, gate_budget=True)["passed"] and C.smoke_check(tmp_path)["passed"]
    script = (Path(__file__).resolve().parents[2] / "ops" / "miyabi_h06_p1_calib.sh").read_text()
    assert "export H06_GATE_BUDGET=1" in script
