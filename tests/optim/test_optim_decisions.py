"""Rank-0 decisions (the ``decide_on_rank0`` pattern): same value everywhere, same collective
sequence and shapes on every rank, failure on rank 0 reaches everyone."""

import opt_helpers as H
from opt_helpers import run_ranks

from physopt.optim import decide_flag_on_rank0, decide_int_on_rank0
from physopt.runtime.dist import DistEnv


def test_all_ranks_get_rank_0s_decision_and_the_same_collectives():
    out = run_ranks(H.job_decisions, 2)
    a, b = out
    # rank-dependent RNG seeds, yet identical decisions: rank 0 decided, the others followed
    assert a["decisions"] == b["decisions"] and 0 < sum(a["decisions"]) < len(a["decisions"])
    assert a["decisions"][0] == 1  # step 0 always refreshes
    assert a["refreshes"] == b["refreshes"]
    # collective order and shapes are identical on both ranks: one int64[2] broadcast per decision,
    # and one all-reduce per decided refresh (+ the final sync); nothing rank-specific
    assert a["calls"] == b["calls"]
    shapes = {s for kind, s in a["calls"] if kind == "broadcast"}
    assert shapes == {(2,)}
    assert sum(k == "all_reduce" for k, _ in a["calls"]) == len(a["refreshes"]) + 1
    # a failing decision procedure on rank 0: everyone raises, nobody hangs afterwards
    assert a["failure"] and a["failure"] == b["failure"] and "rank 0" in a["failure"]
    assert a["total"] == b["total"] == 3


def test_single_process_decision_is_a_plain_call():
    env = DistEnv()
    assert decide_int_on_rank0(env, lambda: 41 + 1) == 42
    assert decide_flag_on_rank0(env, lambda: False) is False
