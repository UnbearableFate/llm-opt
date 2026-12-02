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
