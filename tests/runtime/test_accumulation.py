"""Gradient accumulation equals one full batch averaged over every valid token (W x S / N).

Synthetic variable-length loss masks: microbatches and ranks hold different numbers of valid
tokens, one microbatch per configuration is entirely masked out, and in the ragged configurations a
rank at W=2 has no sample at all and must run a scheduled empty microbatch.
"""

import pytest
import rt_helpers
from rt_helpers import run_ranks

TOL = {"float64": 1e-12, "float32": 1e-5}


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("dtype_name", ["float64", "float32"])
def test_accumulated_gradient_equals_full_batch(world, dtype_name):
    per_rank = run_ranks(rt_helpers.job_accum_suite, world, dtype_name=dtype_name)
    for results in zip(*per_rank, strict=True):
        r0 = results[0]
        for r in results:
            assert r["accepted"]
            assert r["N"] == r["N_ref"], "global valid-token count must be the full batch's"
            assert r["max_rel"] <= TOL[dtype_name], (
                f"G={r['G']} mb={r['mb']} W={world}: gradient of {r['worst']} off by {r['max_rel']:.3e}"
            )
            assert abs(r["S"] - r["S_ref"]) <= TOL[dtype_name] * abs(r["S_ref"])
            # replicated gradients: the norm is the full-batch norm, not W times / sqrt(W) times it
            assert r["norm_rel"] <= TOL[dtype_name], f"grad norm off by {r['norm_rel']:.3e}"
            assert r["M"] == r0["M"]  # every rank takes the same number of microbatches


@pytest.mark.parametrize("world", [1, 2])
def test_configurations_cover_the_intended_cases(world):
    """The suite really exercises 1/2/4 microbatches, uneven token counts, an all-masked microbatch
    and (at W=2) a scheduled empty batch; otherwise the equivalence above would be vacuous."""
    per_rank = run_ranks(rt_helpers.job_accum_suite, world, dtype_name="float64")
    microbatch_counts = {r["M"] for r in per_rank[0]}
    assert {1, 2, 4} <= microbatch_counts
    all_tokens = [t for rank in per_rank for r in rank for t in r["local_tokens"]]
    assert len({t for t in all_tokens if t > 0}) > 3, (
        "valid-token counts must differ between microbatches"
    )
    for cfg_index, (G, mb, slot) in enumerate(rt_helpers.ACCUM_CONFIGS):
        if slot is None or slot * mb >= G:
            continue
        zero = sum(r[cfg_index]["local_tokens"].count(0) for r in per_rank)
        assert zero >= 1, f"config {(G, mb, slot)} should contain a microbatch with no valid token"
    if world == 2:
        ragged = rt_helpers.ACCUM_CONFIGS.index((5, 2, None))
        assert sum(rank[ragged]["dummy"] for rank in per_rank) >= 1, (
            "expected a scheduled empty batch"
        )
