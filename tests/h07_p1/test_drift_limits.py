"""E-0016 rev 3: pre-registered cross-platform drift limits stop a fork before any branch arm."""

from __future__ import annotations

import json

import pytest
from h07p1_helpers import FORK, tiny_config, tiny_spec

from physopt.experiments.driver import run_training
from physopt.experiments.h07_p1.drift import check_drift
from physopt.experiments.h07_p1.integrity import check_full_arm
from physopt.experiments.h07_p1.pipeline import DriftLimitError, run_fork
from physopt.runtime.dist import DistEnv

LIMITS = {"loss_rel": 0.01, "param_rel_l2": 0.01, "angle_max_deg": 10.0, "angle_forks": ["50M"]}


def _drift(loss=1e-4, params=2e-3, angles=(1.0, 1.0)):
    return {
        "step_drift": {"max_relative": {"loss": loss, "grad_norm": 5e-3, "update_norm": 6e-4}},
        "fork_state": {
            "parameters": {"rel_l2": params, "max_abs": 0.02},
            "exp_avg": {"rel_l2": 0.02, "max_abs": 4e-5},  # reported, never limited
            "exp_avg_sq": {"rel_l2": 6e-3, "max_abs": 8e-7},
        },
        "fixed_basis_angles": (
            {"8": {"max_angle_deg": angles[0]}, "16": {"max_angle_deg": angles[1]}}
            if angles
            else {}
        ),
    }


def test_within_limits_passes_and_moments_are_not_limited():
    res = check_drift(_drift(), LIMITS, "50M")
    assert res["ok"]
    assert set(res["checks"]) == {
        "loss_rel",
        "param_rel_l2",
        "angle_max_deg_r8",
        "angle_max_deg_r16",
    }


@pytest.mark.parametrize(
    ("kwargs", "failing"),
    [
        ({"loss": 0.02}, "loss_rel"),
        ({"params": 0.011}, "param_rel_l2"),
        ({"angles": (1.0, 10.5)}, "angle_max_deg_r16"),
        ({"angles": None}, "angle_max_deg"),  # 50M requires the L4 comparison
    ],
)
def test_each_limit_fails_on_its_own(kwargs, failing):
    res = check_drift(_drift(**kwargs), LIMITS, "50M")
    assert not res["ok"]
    assert [k for k, c in res["checks"].items() if not c["ok"]] == [failing]


def test_forks_without_l4_bases_need_no_angle():
    res = check_drift(_drift(angles=None), LIMITS, "100M")
    assert res["ok"] and set(res["checks"]) == {"loss_rel", "param_rel_l2"}


def test_violated_limit_stops_before_any_arm(tiny, tmp_path):
    limits = {"loss_rel": -1.0, "param_rel_l2": 0.01, "angle_max_deg": 10.0, "angle_forks": []}
    cfg = tiny_config(tiny["r1_run"], drift_limits=limits)
    out = tmp_path / "violated"
    with pytest.raises(DriftLimitError):
        run_fork(cfg, "T", out, env=tiny["env"], ledger=tiny["ledger"])
    replay = json.loads((out / "T" / "replay" / "replay.json").read_text())
    check = replay["platform_drift"]["limits_check"]
    assert not check["ok"] and not check["checks"]["loss_rel"]["ok"]
    assert not (out / "T" / "primary").exists()
    # the recorded replay keeps stopping later attempts (no silent rerun past the limit)
    with pytest.raises(DriftLimitError):
        run_fork(cfg, "T", out, env=tiny["env"], ledger=tiny["ledger"], tag="ext")


@pytest.fixture(scope="module")
def long_r1(tiny):
    """A tiny R1 that runs past its fork, so the full arm's steps are in its log."""
    spec = tiny_spec(tiny["manifest"], steps=FORK + 4)
    outcome = run_training(
        spec, DistEnv(), root=tiny["root"] / "long-runs", ledger=tiny["ledger"], run_id="r1long"
    )
    assert outcome.ok
    return outcome.run_dir


def _small_cfg(r1_run, **limits):
    base = {"loss_rel": 0.01, "param_rel_l2": 0.01, "angle_max_deg": 10.0, "angle_forks": []}
    return tiny_config(
        r1_run,
        drift_limits={**base, **limits},
        arms=[{"name": "full", "kind": "full"}, {"name": "proj2", "kind": "proj", "rank": 2}],
        extension={"arms": ["full"], "horizon": 4, "eval_steps": [4]},
        horizon=2,
        eval_steps=[2],
    )


def test_within_limits_runs_the_arms_and_records_the_checks(tiny, long_r1, tmp_path):
    out = tmp_path / "ok"
    run = run_fork(_small_cfg(long_r1), "T", out, env=tiny["env"], ledger=tiny["ledger"])
    assert run["grid_ok"] and run["full_vs_r1_limits"]["ok"]
    assert run["full_vs_r1_limits"]["checks"]["steps_compared"]["value"] == 2
    replay = json.loads((out / "T" / "replay" / "replay.json").read_text())
    drift = replay["platform_drift"]
    assert drift["limits_check"]["ok"] and drift["limits_check"]["original_state_rule"]["ok"]
    assert drift["reference_fixed_bases"] is None and drift["fixed_basis_angles"] == {}
    # same platform here (CPU replay of a CPU prefix): no drift at all
    assert drift["step_drift"]["max_relative"]["loss"] == 0.0
    assert drift["fork_state"]["parameters"]["rel_l2"] == 0.0


def test_full_arm_missing_from_r1_log_stops_after_recording(tiny, tmp_path):
    # the module's tiny R1 ends at the fork: no R1 rows for the branch steps
    out = tmp_path / "short"
    with pytest.raises(DriftLimitError):
        run_fork(_small_cfg(tiny["r1_run"]), "T", out, env=tiny["env"], ledger=tiny["ledger"])
    run = json.loads((out / "T" / "primary" / "run.json").read_text())
    check = run["full_vs_r1_limits"]
    assert not check["ok"] and not check["checks"]["steps_compared"]["ok"]


def test_original_state_rule_is_reported_not_stopping():
    res = check_drift(_drift(), LIMITS, "50M")  # exp_avg 0.02 as in RES-0359
    assert res["ok"]
    original = res["original_state_rule"]
    assert not original["ok"] and not original["checks"]["exp_avg"]["ok"]
    assert original["checks"]["parameters"]["ok"] and original["checks"]["exp_avg_sq"]["ok"]


def test_full_arm_rule():
    good = {
        "steps_compared": 128,
        "max_rel_difference": {"loss": 1e-4, "lr": 0.0, "grad_norm": 5e-3},
    }
    assert check_full_arm(good, 128, 0.01)["ok"]
    assert not check_full_arm({**good, "steps_compared": 127}, 128, 0.01)["ok"]
    bad_loss = {**good, "max_rel_difference": {"loss": 0.02, "lr": 0.0, "grad_norm": 0.0}}
    assert not check_full_arm(bad_loss, 128, 0.01)["ok"]
    bad_lr = {**good, "max_rel_difference": {"loss": 0.0, "lr": 1e-9, "grad_norm": 0.0}}
    assert not check_full_arm(bad_lr, 128, 0.01)["ok"]
    assert not check_full_arm(None, 128, 0.01)["ok"]
