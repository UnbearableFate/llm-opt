"""Test 2: global routing counts are the same for every microbatch / rank layout; sum_e n_e = k * N."""

import moe_helpers as h
import pytest
import torch

from physopt.recipes.routing import RoutingCountError

# (global batch sequences, index in the first global batch whose loss mask is forced to all zeros or None)
BATCHES = [(8, None), (8, 2), (5, None), (5, 3)]
LAYOUTS = [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 4)]  # (world, microbatch size)


def first_batch_ids(G):
    return h.make_source(G=G).next_global_batch()


def case_matrix(policy):
    """Every (batch, layout) case of one policy; the reference of a batch is W=1 with one microbatch."""
    cases = []
    for G, empty_index in BATCHES:
        empty = () if empty_index is None else (first_batch_ids(G)[empty_index],)
        cases.append(
            ((G, empty_index, 1, G), {"mb": G, "G": G, "empty_ids": empty, "policy": policy})
        )
        for world, mb in LAYOUTS:
            cases.append(
                (
                    (G, empty_index, world, mb),
                    {"mb": mb, "G": G, "empty_ids": empty, "policy": policy},
                )
            )
    return cases


@pytest.mark.parametrize("policy", ["hash", "learned_top2"])
def test_global_counts_independent_of_layout(policy):
    top_k = 2
    cases = case_matrix(policy)
    results = {}
    for world in (1, 2):
        mine = [(key, c) for key, c in cases if key[2] == world]
        out = h.run_ranks(h.job_counts_many, world, cases=[c for _, c in mine])
        for r in range(1, world):
            assert out[r] == out[0], "ranks disagree"
        for (key, _), res in zip(mine, out[0]):
            results[key] = res
    for G, empty_index in BATCHES:
        ref = results[(G, empty_index, 1, G)]
        assert all(r["accepted"] for r in ref)
        for world, mb in LAYOUTS:
            got = results[(G, empty_index, world, mb)]
            for step, (a, b) in enumerate(zip(ref, got)):
                where = f"G={G} empty={empty_index} W={world} mb={mb} step={step}"
                assert a["n_tokens"] == b["n_tokens"], where
                assert a["counts"] == b["counts"], f"n_e differs: {where}"
                assert abs(a["loss"] - b["loss"]) < 1e-11, where
        # sum_e n_e = k * (tokens committed so far), per layer
        total_n = sum(r["n_tokens"] for r in ref)
        for layer_counts in ref[-1]["counts"]:
            assert sum(layer_counts) == top_k * total_n


def test_empty_microbatch_contributes_zero_and_padding_is_not_counted():
    """mb=1 with one all-zero-mask sequence: that microbatch has no valid token; N counts valid positions only."""
    G = 8
    ids = first_batch_ids(G)
    src = h.make_source(G=G, empty_ids=(ids[2],))
    valid = sum(int(src.get(i).loss_mask.sum()) for i in ids)
    assert 0 < valid < G * h.SEQ  # padding exists in this batch (variable valid length)
    out = h.run_ranks(h.job_counts, 1, mb=1, G=G, empty_ids=(ids[2],), policy="hash", steps=1)[0][0]
    assert out["n_tokens"] == valid
    assert [sum(c) for c in out["counts"]] == [2 * valid, 2 * valid]


def test_count_invariant_violation_is_reported():
    """If a layer under-reports, the post-backward check raises on the step instead of recording wrong counts."""
    runner, _module = h.make_common_runner(h.DistEnv(), policy="hash", mb=2)
    layer = runner.adapter.model.model.layers[1].mlp
    original = layer._report

    def lossy(
        chosen, logits, info
    ):  # drops the first token (always a valid position) from the count
        valid = None if info.valid is None else info.valid[1:]
        cut = type(info)(info.mode, info.keys, valid, info.recorder, info.aux)
        original(chosen[1:], None if logits is None else logits[1:], cut)

    layer._report = lossy
    with pytest.raises(RoutingCountError, match="k\\*N"):
        runner.train_step()


def test_unbound_model_reports_nothing():
    """A forward without a recorder (plain model) never touches any statistic."""
    from physopt.models.moe import build_moe, routing_keys
    from physopt.models.spec import model_mode

    adapter = build_moe("tiny", routing_policy="hash")
    ids = torch.randint(0, 512, (2, 16))
    with model_mode("train"), routing_keys(torch.zeros(32, dtype=torch.int64)):
        adapter.model(
            ids
        )  # nothing to assert on: no recorder, so nothing can have been added; must not raise
