"""Branch arms from one state and batch: the projection arm differs from the full arm only in
the displacement; proj + comp displacements sum to the full one; span and counters."""

import copy

import numpy as np
import pytest
import torch
from h07p1_helpers import RANKS, dev_source, fresh_runner

from physopt.experiments.h07_p1.arms import BasisFiles, BranchArm
from physopt.experiments.h07_p1.config import ArmDef
from physopt.experiments.h07_p1.layout import ParamLayout
from physopt.experiments.h07_p1.linalg import basis_coefficients, residual_fraction
from physopt.experiments.h07_p1.store import load_basis
from physopt.experiments.p1_forks import ForkContext


def _arm(replayed, arm: ArmDef, *, steps=6, eval_steps=(), evaluate_at_fork=False, tmp=None):
    return BranchArm(
        arm,
        cfg=replayed["cfg"],
        steps=steps,
        eval_steps=eval_steps,
        bases=BasisFiles(replayed["replay"]),
        dev=dev_source(replayed),
        eval_dir=tmp,
        evaluate_at_fork=evaluate_at_fork,
    )


def _started(replayed, arm_def, tmp_path, **kw):
    runner, evidence = fresh_runner(replayed)
    arm = _arm(replayed, arm_def, tmp=tmp_path / "eval", **kw)
    ctx = ForkContext(runner, 0, None, evidence)
    arm.setup(ctx)
    return runner, arm, ctx


def _plain(replayed):
    """The full update without any arm: one Runner step, gradients captured by a hook."""
    runner, _ = fresh_runner(replayed)
    grads = []
    runner.add_post_backward_hook(
        lambda r, ctx: grads.append([p.grad.detach().clone() for p in r.adapter.params])
    )
    layout = ParamLayout(runner)
    before = layout.read()
    result = runner.train_step()
    return runner, layout, before, result, grads[0]


def _state(runner):
    layout = ParamLayout(runner)
    return {
        "exp_avg": [t.clone() for t in layout.adam_state(runner, "exp_avg")],
        "exp_avg_sq": [t.clone() for t in layout.adam_state(runner, "exp_avg_sq")],
        "step": [
            runner.optimizer.parts[0].opt.state[p]["step"].clone() for p in runner.adapter.params
        ],
        "clock": copy.deepcopy(runner.clock.as_dict()),
        "cursor": copy.deepcopy(runner.source.state_dict()),
        "cost": {k: v for k, v in vars(runner.cost).items() if k != "time_s"},
    }


@pytest.mark.parametrize("rank", RANKS)
def test_projection_arm_differs_from_full_only_in_the_displacement(replayed, tmp_path, rank):
    full_runner, layout, theta_n, full_result, full_grads = _plain(replayed)
    scalars = layout.decay_scalars()
    full_state = _state(full_runner)
    decayed = theta_n.clone()
    layout.decay_in_place(decayed, scalars)
    full_displacement = layout.read() - decayed

    runner, arm, ctx = _started(replayed, ArmDef(f"proj{rank}", "proj", rank), tmp_path)
    grads = []
    runner.add_post_backward_hook(
        lambda r, c: grads.append([p.grad.detach().clone() for p in r.adapter.params])
    )
    result = arm.step(ctx)
    state = _state(runner)

    # same gradient (before and after clipping), same optimizer inputs, clocks, cursor, tokens
    assert all(torch.equal(a, b) for a, b in zip(grads[0], full_grads, strict=True))
    assert (result.loss, result.grad_norm, result.clip_coef, result.n_tokens, result.lr) == (
        full_result.loss,
        full_result.grad_norm,
        full_result.clip_coef,
        full_result.n_tokens,
        full_result.lr,
    )
    assert result.sample_ids == full_result.sample_ids
    for key in ("exp_avg", "exp_avg_sq", "step"):
        assert all(torch.equal(a, b) for a, b in zip(state[key], full_state[key], strict=True)), key
    assert state["clock"] == full_state["clock"]  # steps, tokens, param_version, decay
    assert state["cursor"] == full_state["cursor"]
    assert state["cost"] == full_state["cost"]  # backward passes, microbatches, tokens

    # the displacement is the only difference: theta' = decayed + P d, in span(U) up to rounding
    basis = load_basis(replayed["replay_dir"] / "bases" / f"fixed_r{rank}.npy", "cpu")
    theta_new = ParamLayout(runner).read()
    realized = theta_new - decayed
    intended = arm.scratch  # the displacement the arm added to the decayed state
    coeff = basis_coefficients(basis, full_displacement)
    projected = (basis.double() @ coeff).float()  # P d of the real displacement, computed here
    scale = float(projected.abs().max())
    assert torch.allclose(intended, projected, rtol=0, atol=1e-5 * scale)
    assert residual_fraction(basis, intended) < 1e-5  # exactly in span(U) up to the FP32 store
    # realized = intended up to the rounding of theta' itself (half an ulp per element)
    bound = torch.finfo(torch.float32).eps * theta_new.abs()
    assert bool(((realized - intended).abs() <= bound + 1e-30).all())
    assert not torch.equal(layout.read(), theta_new)  # the arm did change theta
    assert arm.agg["outside_span_projected_max"] < 1e-5  # the run-validity span check, projected
    assert 0 < arm.agg["captured"][0] <= 1


def test_proj_and_comp_displacements_sum_to_the_full_displacement(replayed, tmp_path):
    runner_f, arm_f, ctx_f = _started(replayed, ArmDef("full", "full"), tmp_path / "f")
    _, arm_p, ctx_p = _started(replayed, ArmDef("proj2", "proj", 2), tmp_path / "p")
    _, arm_c, ctx_c = _started(replayed, ArmDef("comp2", "comp", 2), tmp_path / "c")
    for arm, ctx in ((arm_f, ctx_f), (arm_p, ctx_p), (arm_c, ctx_c)):
        arm.step(ctx)
    _, decayed_f, d_full = arm_f.tap.buffers  # (theta_n, decayed, d)
    d_p, d_c = arm_p.scratch, arm_c.scratch  # the displacements the arms applied
    assert torch.allclose(d_p + d_c, d_full, rtol=0, atol=1e-6 * float(d_full.abs().max()))
    # the full arm leaves the real displacement in place
    assert torch.equal(ParamLayout(runner_f).read(), decayed_f + d_full)
    basis = load_basis(replayed["replay_dir"] / "bases" / "fixed_r2.npy", "cpu")
    assert float(torch.linalg.vector_norm(basis_coefficients(basis, d_c))) < 1e-5 * float(
        torch.linalg.vector_norm(d_c)
    )  # the complement holds none of the removed span
    assert arm_c.agg["inside_span_projected_max"] < 1e-5


def test_realized_trajectories_proj_plus_comp_equal_full(replayed, tmp_path):
    """theta'_proj + theta'_comp - theta'_full = decayed theta_n, i.e. the displacements add up."""
    _, layout, theta_n, _, _ = _plain(replayed)
    decayed = theta_n.clone()
    layout.decay_in_place(decayed, layout.decay_scalars())
    runner_p, arm_p, ctx_p = _started(replayed, ArmDef("proj4", "proj", 4), tmp_path / "p")
    runner_c, arm_c, ctx_c = _started(replayed, ArmDef("comp4", "comp", 4), tmp_path / "c")
    arm_p.step(ctx_p)
    arm_c.step(ctx_c)
    d_full = layout.read() - decayed
    summed = (ParamLayout(runner_p).read() - decayed) + (ParamLayout(runner_c).read() - decayed)
    assert (
        float(torch.linalg.vector_norm(summed - d_full) / torch.linalg.vector_norm(d_full)) < 1e-4
    )


def test_counters_state_and_span_checks_over_several_steps(replayed, tmp_path):
    runner, arm, ctx = _started(replayed, ArmDef("proj4", "proj", 4), tmp_path, steps=5)
    for _ in range(3):
        arm.step(ctx)
    p = arm.projection
    assert p["projected_steps"] == 3 and p["gradient_passes"] == 0 and p["hvp_passes"] == 0
    assert p["residual_checks"] == 3  # residual_every = 1 in the test configuration
    assert p["matvecs"] == 3 * 2 and p["matvec_columns"] == 3 * 2 * 4  # U^T d and U c per step
    assert p["diagnostic_matvecs"] == 3 * 4 and p["diagnostic_matvec_columns"] == 3 * 4 * 4
    assert p["projection_seconds"] > 0 and p["diagnostic_seconds"] > 0
    calls, work = ctx.work()
    assert work["extra"]["projection"]["projected_steps"] == 3
    assert calls == runner.cost.backward_passes  # the projection adds no backward pass
    n_params = ParamLayout(runner).size
    assert ctx.measure_state() >= n_params * 4 * 4  # at least the basis (D x 4 FP32)
    metrics = [
        m
        for m in __import__("physopt.experiments.evidence", fromlist=["read_jsonl"]).read_jsonl(
            ctx.evidence.path / "metrics.jsonl"
        )
        if m.get("metric") == "h07p1_step"
    ]
    assert [m["branch_step"] for m in metrics] == [1, 2, 3]
    assert all(m["outside_span_projected"] < 1e-5 for m in metrics)


def test_full_arm_observes_captured_fractions_without_touching_the_run(replayed, tmp_path):
    _, layout, _, result, _ = _plain(replayed)
    runner, arm, ctx = _started(replayed, ArmDef("full", "full"), tmp_path)
    out = arm.step(ctx)
    assert torch.equal(ParamLayout(runner).read(), layout.read())  # bitwise the plain full step
    assert out.loss == result.loss
    from physopt.experiments.evidence import read_jsonl

    row = next(
        m
        for m in read_jsonl(ctx.evidence.path / "metrics.jsonl")
        if m.get("metric") == "h07p1_step"
    )
    assert all(0 < row[f"captured_r{r}"] <= 1 for r in RANKS)


def test_fork_evaluation_and_branch_step_evaluations_are_written(replayed, tmp_path):
    _, arm, ctx = _started(
        replayed,
        ArmDef("full", "full"),
        tmp_path,
        steps=2,
        eval_steps=(1, 2),
        evaluate_at_fork=True,
    )
    check = arm.fork_check
    assert (
        check["repeat_bitwise_identical"]
        and check["runner_style_sum_equal"]
        and check["tokens_equal"]
    )
    for _ in range(2):
        arm.step(ctx)
    files = sorted(p.name for p in (tmp_path / "eval" / "full").glob("*.npz"))
    assert files == ["step-0000-repeat.npz", "step-0000.npz", "step-0001.npz", "step-0002.npz"]
    assert (tmp_path / "eval" / "full" / "arm.json").is_file()  # written at the last step
    assert arm.evaluation["evaluations"] == 4
    assert arm.basis is None and not arm.observers  # released after the last step
    from physopt.experiments.h07_p1.arms import read_arm_evals

    evals = read_arm_evals(tmp_path / "eval", "full")
    assert sorted(evals) == [0, 1, 2]
    v = [e["nll_sum"].sum() / e["n_tokens"].sum() for _, e in sorted(evals.items())]
    assert np.all(np.isfinite(v))


def test_fresh_arm_uses_the_fresh_basis(replayed, tmp_path):
    _, arm, _ = _started(replayed, ArmDef("fresh2", "fresh", 2), tmp_path)
    fresh = load_basis(replayed["replay_dir"] / "bases" / "fresh_r2.npy", "cpu")
    fixed = load_basis(replayed["replay_dir"] / "bases" / "fixed_r2.npy", "cpu")
    assert torch.equal(arm.basis, fresh) and not torch.equal(fresh, fixed)
