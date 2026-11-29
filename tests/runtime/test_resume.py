"""100 continuous steps == 50 steps + save + resume in a NEW process + 50 steps, bit for bit.

Compared after step 100: parameters, optimizer state values and dtypes, all counters, the RNG
streams (each step draws random numbers, so they only agree if restored), the data cursor and the
sample IDs of step 101. W = 1 and W = 2 (gloo). Cross-checked with ``compare_states``.
"""

import pytest
import rt_helpers
from rt_helpers import run_ranks

from physopt.experiments.compare import compare_states
from physopt.runtime.checkpoint import read_manifest


@pytest.mark.parametrize("world", [1, 2])
def test_continuous_100_equals_50_plus_50_bitwise(world, tmp_path):
    root = str(tmp_path / "ckpt")
    first = run_ranks(rt_helpers.job_resume_first, world, spawn=True, root=root)
    second = run_ranks(rt_helpers.job_resume_second, world, spawn=True, root=root)  # a new process

    for rank in range(world):
        a, b = first[rank], second[rank]
        # the sample IDs of step 101
        assert a["ids101"] == b["ids101"]
        # all parameters, all optimizer state (value digest + dtype), all counters, the data cursor
        assert a["digests"].keys() == b["digests"].keys()
        mismatched = [k for k in a["digests"] if a["digests"][k] != b["digests"][k]]
        assert mismatched == []
        assert any(k.startswith("opt/") and k.endswith("/exp_avg") for k in a["digests"])
        assert a["digests"]["clock"]["successful_steps"] == 100
        assert a["digests"]["cursor"]["epoch"] >= 8  # crossed many epoch boundaries
        # the verification after loading happened and found nothing
        assert b["verification_event"]["ok"] and b["verification_event"]["mismatches"] == []
        assert b["verification_event"]["tensors_checked"] > 50
        assert b["at_resume"]["clock"]["successful_steps"] == 50

    # checkpoint-level view: tensors, dtypes, clocks, RNG digests and cursors of every rank
    report = compare_states(tmp_path / "ckpt" / "A100", tmp_path / "ckpt" / "B100")
    assert report["identical"], {k: v for k, v in report.items() if k != "items"}
    assert report["max_abs"] == 0.0 and report["max_rel"] == 0.0 and report["dtype_all_equal"]
    assert report["n_differing"] == 0 and report["only_in_a"] == report["only_in_b"] == []
    assert {"model", "buffer", "opt", "clock", "sched"} <= set(report["by_part"])
    assert set(report["ranks"]) == {str(r) for r in range(world)}
    assert all(r["rng_equal"] and r["data_cursor_equal"] for r in report["ranks"].values())
    m = read_manifest(tmp_path / "ckpt" / "B100")
    assert m["world_size"] == world and m["clock"]["successful_steps"] == 100

    # sanity: the comparison does see a difference between step 50 and step 100
    diff = compare_states(tmp_path / "ckpt" / "B50", tmp_path / "ckpt" / "B100")
    assert not diff["identical"] and diff["max_abs"] > 0 and diff["n_differing"] > 0
    assert diff["scalars"]["clock_equal"] is False
    assert not all(r["rng_equal"] for r in diff["ranks"].values())
