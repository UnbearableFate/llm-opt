"""Environment detection for the three launch styles, and rank-0 decisions."""

import pytest
import rt_helpers
from rt_helpers import run_ranks

from physopt.runtime.dist import (
    DistEnv,
    RankZeroError,
    apply_determinism,
    decide_on_rank0,
    detect_topology,
    init_dist,
)


def test_single_process_has_no_process_group():
    env = init_dist("cpu", environ={})
    assert (env.launcher, env.rank, env.world_size) == ("single", 0, 1)
    assert env.mesh is None and env.backend is None and not env.is_distributed
    assert env.sum_int(5) == 5 and env.any_flag(True) and not env.any_flag(False)
    env.close()


def test_torchrun_variables():
    assert detect_topology({"RANK": "1", "WORLD_SIZE": "4", "LOCAL_RANK": "1"}) == (
        "torchrun",
        1,
        4,
        1,
    )


def test_openmpi_variables():
    env = {
        "OMPI_COMM_WORLD_RANK": "3",
        "OMPI_COMM_WORLD_SIZE": "4",
        "OMPI_COMM_WORLD_LOCAL_RANK": "1",
    }
    assert detect_topology(env) == ("mpirun", 3, 4, 1)
    # a launcher script that re-exports RANK/WORLD_SIZE from OMPI_* is fine ...
    assert detect_topology({**env, "RANK": "3", "WORLD_SIZE": "4"})[0] == "mpirun"
    # ... but disagreeing values are never guessed around
    with pytest.raises(RuntimeError, match="disagree"):
        detect_topology({**env, "RANK": "0", "WORLD_SIZE": "4"})


def test_mpirun_without_master_address_is_an_error():
    environ = {"OMPI_COMM_WORLD_RANK": "0", "OMPI_COMM_WORLD_SIZE": "2"}
    with pytest.raises(RuntimeError, match="MASTER_ADDR"):
        init_dist("cpu", environ=environ)


def test_rank_out_of_range():
    with pytest.raises(RuntimeError, match="outside world"):
        init_dist("cpu", environ={"RANK": "2", "WORLD_SIZE": "2", "LOCAL_RANK": "0"})


def test_determinism_state_is_reported():
    state = apply_determinism(False)
    assert state["requested"] is False and state["allow_tf32"] is False
    assert state["float32_matmul_precision"] == "highest"


def test_decide_on_rank0_single_process_passthrough():
    env = DistEnv()
    assert decide_on_rank0(lambda: 42, env) == 42
    with pytest.raises(RankZeroError, match="ValueError: boom"):
        decide_on_rank0(lambda: (_ for _ in ()).throw(ValueError("boom")), env)


def test_decide_on_rank0_two_ranks_shares_results_and_failures():
    r0, r1 = run_ranks(rt_helpers.job_decide, 2)
    assert r0["ok"] == r1["ok"] == {"value": 7, "computed_on": 0}
    assert r0["calls"] == [0] and r1["calls"] == []  # only rank 0 ran the function
    assert r0["failure"] == r1["failure"] == "ValueError: rank 0 says no"
    assert r0["total"] == r1["total"] == 3
    assert r0["any"] is True and r1["any"] is True
    assert r0["all"] is False and r1["all"] is False
    assert r0["mesh"] == r1["mesh"] == ("dp",)
