"""E-0016 rev 3: pre-registered cross-platform drift limits stop a fork before any branch arm."""

from __future__ import annotations

import json

import pytest
from h07p1_helpers import tiny_config

from physopt.experiments.h07_p1.drift import check_drift
from physopt.experiments.h07_p1.pipeline import DriftLimitError, run_fork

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


def test_within_limits_runs_the_arms_and_records_the_check(tiny, tmp_path):
    limits = {"loss_rel": 0.01, "param_rel_l2": 0.01, "angle_max_deg": 10.0, "angle_forks": []}
    cfg = tiny_config(
        tiny["r1_run"],
        drift_limits=limits,
        arms=[{"name": "full", "kind": "full"}, {"name": "proj2", "kind": "proj", "rank": 2}],
        extension={"arms": ["full"], "horizon": 4, "eval_steps": [4]},
        horizon=2,
        eval_steps=[2],
    )
    out = tmp_path / "ok"
    run = run_fork(cfg, "T", out, env=tiny["env"], ledger=tiny["ledger"])
    assert run["grid_ok"]
    replay = json.loads((out / "T" / "replay" / "replay.json").read_text())
    drift = replay["platform_drift"]
    assert drift["limits_check"]["ok"]
    assert drift["reference_fixed_bases"] is None and drift["fixed_basis_angles"] == {}
    # same platform here (CPU replay of a CPU prefix): no drift at all
    assert drift["step_drift"]["max_relative"]["loss"] == 0.0
    assert drift["fork_state"]["parameters"]["rel_l2"] == 0.0
