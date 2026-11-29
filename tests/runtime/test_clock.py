"""Clock invariants: rejected steps, shadow steps and macro steps (H00 sections 6.1 and 6.2)."""

import pytest
import rt_helpers
from rt_helpers import run_ranks

WORLDS = [1, 2]


@pytest.mark.parametrize("world", WORLDS)
def test_nonfinite_step_is_rejected_by_all_ranks_and_changes_nothing(world):
    per_rank = run_ranks(rt_helpers.job_reject_and_empty, world)
    # the poisoned step is the 3rd; ranks other than the poisoned one saw a finite gradient
    for out in per_rank:
        s = out["steps"]
        assert [x["accepted"] for x in s] == [True, True, False, True, True]
        rej = s[2]
        assert rej["reason"] == "nonfinite"
        # parameters, optimizer state (incl. its step counters), successful/committed/param_version
        # are untouched; only consumed / rejected move, and the data cursor advances
        assert sorted(rej["changed"]) == ["clock.consumed_tokens", "clock.rejected_steps", "cursor"]
        # the LR clock did not move: the next step uses exactly the LR the rejected one would have
        assert s[3]["lr"] == rej["lr"] == s[1]["lr_after"]
        assert rej["clock"]["rejected_steps"] == 1
        assert rej["clock"]["committed_main_tokens"] == s[1]["clock"]["committed_main_tokens"]
        assert rej["clock"]["successful_steps"] == 2
        assert rej["clock"]["consumed_tokens"] == s[1]["clock"]["consumed_tokens"] + rej["n"]
        assert (
            s[3]["clock"]["committed_main_tokens"]
            == rej["clock"]["committed_main_tokens"] + s[3]["n"]
        )
        sched = out["schedule"]
        assert s[3]["lr"] == sched.lr(s[1]["clock"]["committed_main_tokens"])
    if world == 2:  # identical decisions and identical state on both ranks
        assert per_rank[0]["steps"] == per_rank[1]["steps"]


@pytest.mark.parametrize("world", WORLDS)
def test_zero_valid_tokens_rejects_the_step_everywhere(world):
    for out in run_ranks(rt_helpers.job_reject_and_empty, world):
        e = out["empty"]
        assert (e["accepted"], e["reason"]) == (False, "no_valid_tokens")
        assert e["clock"]["rejected_steps"] == 1 and e["clock"]["consumed_tokens"] == 0
        assert e["clock"]["committed_main_tokens"] == 0 and e["clock"]["successful_steps"] == 0
        assert e["opt_state_entries"] == 0
        assert sorted(e["changed"]) == ["clock.rejected_steps", "cursor"]
        assert out["empty_then_next"]["accepted"] is True
        assert out["empty_then_next"]["lr"] == 0.0  # LR clock still at zero tokens


@pytest.mark.parametrize("world", WORLDS)
def test_fail_run_policy_stops_every_rank(world):
    assert {o["fail_run"] for o in run_ranks(rt_helpers.job_reject_and_empty, world)} == {
        "NonFiniteStepError"
    }


@pytest.mark.parametrize("world", WORLDS)
def test_shadow_step_restores_all_state_bit_for_bit(world):
    for out in run_ranks(rt_helpers.job_shadow, world):
        assert out["inside_changed_params"] and out["inside_has_opt_state"]
        assert out["first_restored"] == [] and out["rng_first_restored"]
        assert out["second_restored"] == [] and out["rng_second_restored"]
        assert out["shadow_steps"] == 3  # 1 + 2 trial steps; nothing else moved
        assert out["inside_clock"]["successful_steps"] == 3 + 2
        assert out["cost"]["shadow_microbatches"] > 0 and out["cost"]["shadow_tokens"] > 0
        assert out["cost"]["forward_passes"] > out["cost"]["shadow_microbatches"]
        assert out["continues_identically"] == []
        assert out["nested_refused"]


@pytest.mark.parametrize("world", WORLDS)
def test_macro_step_only_adds_a_displacement(world):
    for out in run_ranks(rt_helpers.job_macro, world):
        assert out["accepted"] and out["params_exact"]
        assert sorted(out["changed"]) == [
            "clock.macro_steps",
            "clock.param_version",
            *[k for k in out["changed"] if k.startswith("param/")],
        ]
        assert out["clock_after"]["macro_steps"] == out["clock_before"]["macro_steps"] + 1
        assert out["clock_after"]["param_version"] == out["clock_before"]["param_version"] + 1
        for f in (
            "successful_steps",
            "committed_main_tokens",
            "consumed_tokens",
            "rejected_steps",
            "cumulative_decay",
        ):
            assert out["clock_after"][f] == out["clock_before"][f]
        assert out["opt_unchanged"], "m / v / step counters must not move"
        assert out["lr_unchanged"]
        # refusals are collective and leave everything as it was
        assert out["bad_accepted"] is False and out["bad_changed"] == []
        assert out["unknown_name_accepted"] is False and out["wrong_shape_accepted"] is False
        if world == 2:  # a displacement that differs between ranks never reaches the parameters
            assert out["inconsistent_accepted"] is False
            assert out["permuted_accepted"] is False
            assert out["keys_differ_accepted"] is False
            assert out["refusals_changed"] == []
