"""LR schedule, clipping policies, the AdamW step, evaluation and in-step statistics."""

import itertools
import math

import pytest
import rt_helpers
import torch
from rt_helpers import make_runner, run_ranks

from physopt.models.dense import build_dense
from physopt.models.spec import decay_groups
from physopt.runtime.clock import CosineSchedule
from physopt.runtime.dist import DistEnv

# ---- schedule -----------------------------------------------------------------------------------


def test_schedule_warmup_then_cosine_to_ten_percent():
    s = CosineSchedule(base_lr=1.0, target_tokens=10_000)  # defaults: 2 % warmup, floor 10 %
    assert s.warmup_fraction == 0.02 and s.min_ratio == 0.1
    assert s.lr(0) == 0.0
    assert s.lr(100) == pytest.approx(0.5)  # halfway through the 200-token warmup
    assert s.lr(200) == pytest.approx(1.0)  # warmup ends exactly at the base LR
    mid = 200 + (10_000 - 200) // 2
    assert s.lr(mid) == pytest.approx(0.1 + 0.9 * 0.5)  # cosine midpoint
    assert s.lr(10_000) == pytest.approx(0.1)
    assert s.lr(50_000) == pytest.approx(0.1)  # beyond the horizon stays at the floor
    lrs = [s.lr(t) for t in range(200, 10_001, 50)]
    assert all(a >= b for a, b in itertools.pairwise(lrs)), "monotone decay after warmup"
    assert s.lr(5_000) == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (4_800 / 9_800))))


def test_the_runner_lr_is_a_function_of_committed_tokens_only():
    runner = make_runner(DistEnv(), mb=2, target_tokens=2_000)
    assert runner.lr == 0.0
    lrs = []
    for _ in range(4):
        res = runner.train_step()
        lrs.append(res.lr)
        assert runner.lr == runner.schedule.lr(runner.clock.committed_main_tokens)
    assert lrs[0] == 0.0 and lrs[1] > 0
    # the optimizer's group LRs carry the value the step used
    assert all(g["lr"] == lrs[-1] * g["lr_scale"] for g in runner.optimizer.param_groups)


# ---- clipping -----------------------------------------------------------------------------------


@pytest.mark.parametrize("world", [1, 2])
def test_global_clip_scales_all_gradients_to_the_threshold(world):
    for out in run_ranks(rt_helpers.job_clip, world, policy="global", clip_norm=0.05):
        assert out["grad_norm"] > 0.05 and out["clipped"]
        gn = out["grad_norm"]
        # torch's clip uses max_norm / (norm + 1e-6): the result sits just below the threshold
        assert out["at_step"]["total"] == pytest.approx(0.05 * gn / (gn + 1e-6), rel=1e-9)
        assert out["at_step"]["total"] == pytest.approx(0.05, rel=1e-5)
        assert out["clip_coef"] == pytest.approx(0.05 / (out["grad_norm"] + 1e-6))
        # one global coefficient: the groups were scaled by the same factor
        for name, pre in out["group_grad_norms"].items():
            assert (
                out["at_step"]["groups"][name] == pytest.approx(pre * out["clip_coef"], rel=1e-9)
                or not pre
            )


def test_no_clip_leaves_gradients_alone():
    (out,) = run_ranks(rt_helpers.job_clip, 1, policy="global", clip_norm=None)
    assert out["clip_coef"] == 1.0 and not out["clipped"]
    assert out["at_step"]["total"] == pytest.approx(out["grad_norm"], rel=1e-12)


@pytest.mark.parametrize("world", [1, 2])
def test_per_group_clip_scales_each_optimizer_group_separately(world):
    for out in run_ranks(rt_helpers.job_clip, world, policy="per_group", clip_norm=1.0):
        at, raw = out["at_step"]["groups"], out["group_grad_norms"]
        assert set(at) == set(raw) == {"decay", "no_decay"}
        assert raw["decay"] > 0.02 and raw["no_decay"] < 100.0
        # clipped to its own threshold (torch's epsilon puts it a hair below)
        assert at["decay"] == pytest.approx(0.02 * raw["decay"] / (raw["decay"] + 1e-6), rel=1e-9)
        assert at["decay"] == pytest.approx(0.02, rel=1e-5)
        assert at["no_decay"] == pytest.approx(raw["no_decay"], rel=1e-12)  # untouched
        # the metric still reports the global norm before clipping
        assert out["grad_norm"] == pytest.approx(
            math.hypot(raw["decay"], raw["no_decay"]), rel=1e-9
        )
        assert out["clipped"] and out["clip_coef"] == pytest.approx(0.02 / (raw["decay"] + 1e-6))


# ---- AdamW wiring -------------------------------------------------------------------------------


def test_runner_step_equals_a_reference_adamw_with_the_same_groups_lr_and_clipped_gradients():
    runner = make_runner(DistEnv(), dtype=torch.float64, mb=4, clip_norm=0.5, target_tokens=1_500)
    ref = build_dense("tiny", seed=0, dtype=torch.float64)
    groups = decay_groups(ref, 0.1, "ndim_lt_2")
    assert {g.name: g.weight_decay for g in groups} == {"decay": 0.1, "no_decay": 0.0}
    ref_opt = torch.optim.AdamW(
        [{"params": [ref.parameter(n) for n in g.params], "weight_decay": g.weight_decay} for g in groups],
        lr=1.0, betas=(0.9, 0.95), eps=1e-8,
    )  # fmt: skip
    seen: dict = {}
    orig = runner.optimizer.step

    def step(*a, **k):
        seen["grads"] = [p.grad.detach().clone() for p in runner.adapter.params]
        seen["lrs"] = [g["lr"] for g in runner.optimizer.param_groups]
        return orig(*a, **k)

    runner.optimizer.step = step
    expected_decay = 0.0
    for i in range(6):
        res = runner.train_step()
        assert res.accepted
        for p, g in zip(ref.params, seen["grads"], strict=True):
            p.grad = g
        for g, lr in zip(ref_opt.param_groups, seen["lrs"], strict=True):
            g["lr"] = lr
        ref_opt.step()
        for (n, p), (_, q) in zip(
            runner.adapter.named_parameters(), ref.named_parameters(), strict=True
        ):
            assert torch.equal(p, q), f"step {i}: {n} differs from the reference AdamW"
        expected_decay += res.lr * 0.1
    assert runner.clock.cumulative_decay == pytest.approx(expected_decay, rel=1e-12)
    assert seen["lrs"][0] > 0, "the schedule must have left zero (warmup is over after a few steps)"


# ---- evaluation ---------------------------------------------------------------------------------


@pytest.mark.parametrize("world", [1, 2])
def test_evaluate_is_the_token_weighted_mean_and_changes_nothing(world):
    for out in run_ranks(rt_helpers.job_evaluate, world):
        assert out["n"] == out["n_ref"]
        assert out["mean_nll"] == pytest.approx(out["ref"], rel=1e-12)
        assert out["unchanged"] and out["still_training"]


# ---- in-step statistics / DDP with an unused parameter -------------------------------------------


@pytest.mark.parametrize("world", [1, 2])
def test_step_statistics_are_summed_over_microbatches_and_ranks(world):
    outs = run_ranks(rt_helpers.job_stats, world)
    for out in outs:
        assert out["accepted"]
        assert out["stats"]["valid_tokens"] == out["N"]  # = the global N the loss is divided by
        assert out["stats"]["forwards"] == out["M"] * world  # every rank, every microbatch
        # EVAL forwards (evaluate) were not counted; nothing is left over after the step
        assert out["current_after"] is None
        assert out["unused_has_grad"] is False and out["n_params"] == 1 + 9 * 2 + 1 + 1
    if world == 2:
        assert outs[0]["stats"] == outs[1]["stats"]
        assert outs[0]["stats"]["dummy"] == 1.0  # G=5 on 2 ranks: one scheduled empty microbatch
