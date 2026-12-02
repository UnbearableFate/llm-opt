"""A non-finite step commits nothing in any sub-optimizer, on any rank; a rank-0 decision reaches
every rank with the same collective sequence."""

import opt_helpers as H
import pytest
from opt_helpers import run_ranks


@pytest.mark.parametrize("name", ["muon_eo_stock", "shampoo_eo_stock"])
def test_nan_step_is_rejected_by_all_ranks_and_commits_nothing(name):
    out = run_ranks(H.job_nonfinite, 2, name=name)
    for rank in (0, 1):
        steps = out[rank]["steps"]
        assert [s["accepted"] for s in steps] == [True, True, False, True, True]
        assert steps[2]["reason"] == "nonfinite"
        # nothing changed in the rejected step: no parameter, no AdamW state, no matrix state
        # (neither the owner's nor anybody else's), no counters except the rejection count
        assert steps[2]["changed_keys"] == []
        assert steps[2]["rejected_steps"] == 1 and steps[2]["param_version"] == 2
        assert all(s["changed_keys"] for i, s in enumerate(steps) if i != 2)  # others do change
    # the ranks agree on every decision and counter (the owner-private state keys differ by rank
    # on purpose: each rank holds only its own matrices)
    for a, b in zip(out[0]["steps"], out[1]["steps"], strict=True):
        for key in ("accepted", "reason", "rejected_steps", "successful_steps", "param_version"):
            assert a[key] == b[key], key
    d0, d1 = out[0]["digests"], out[1]["digests"]
    assert all(d0[k] == d1[k] for k in d0 if k.startswith("param/"))


@pytest.mark.parametrize("name", ["muon_eo_stock", "kl_shampoo_eo_stock"])
def test_composite_gate_refuses_before_writing_when_called_directly(name):
    out = run_ranks(H.job_direct_nonfinite, 2, name=name)
    for r in out:
        assert r["raised"]  # also the ranks whose own gradients were finite
        assert r["params_unchanged"] and r["n_states"] == 0
        assert r["total"] == 3  # the next collective works: nobody is left waiting


@pytest.mark.parametrize("name", ["muon_eo_stock", "shampoo_eo_stock"])
def test_an_update_error_on_one_rank_ends_the_step_on_every_rank(name):
    out = run_ranks(H.job_step_failure, 2, name=name)
    for r in out:
        assert r["raised"]  # also the rank whose own update was fine, and it did not hang
        # (no timing assertion: with the old behaviour rank 0 would sit in the broadcast until the
        # 240 s rendezvous timeout and the job would fail instead of returning)
        assert r["grads_back"] and r["total"] == 3
    assert out[1]["chained"] == "RuntimeError"  # the failing rank chains the original error
