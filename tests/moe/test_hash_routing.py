"""Test 5: hash routing sends every token of a document to the same expert pair, whatever the batch."""

import moe_helpers as h
import pytest
import torch

from physopt.models.moe import (
    MoEFeedForward,
    RoutingInfo,
    build_moe,
    expert_combinations,
    hash_combo_index,
    hash_slot,
    moe_config,
    routing_keys,
    splitmix64,
)
from physopt.models.spec import ModelMode
from physopt.recipes.common_hypotheses import (
    DocumentKeyError,
    build_common_runner,
    common_runner_config,
    dataset_spans,
    document_keys,
    make_doc_key_fn,
    sequence_group_keys,
)


def test_splitmix64_reference_values():
    # first outputs of the canonical split-mix64 stream seeded with 0 (state += golden gamma, then finalise)
    assert splitmix64(0) == 0xE220A8397B1DCDAF
    assert splitmix64(0x9E3779B97F4A7C15) == 0x6E789E6AA1B965F4
    assert hash_slot(5, 1, 0) == hash_slot(5, 1, 0)
    assert hash_slot(5, 1, 0) != hash_slot(5, 3, 0) and hash_slot(5, 1, 0) != hash_slot(5, 1, 1)


def test_pair_table_and_uniformity():
    combos = expert_combinations(8, 2)
    assert combos.shape == (28, 2) and bool((combos[:, 0] < combos[:, 1]).all())
    keys = torch.arange(20_000, dtype=torch.int64) * 7919 + 13
    idx = hash_combo_index(keys, layer=1, seed=0, n_combos=28)
    counts = torch.bincount(idx, minlength=28)
    assert counts.min() > 500 and counts.max() < 950  # 20000/28 = 714 each
    again = hash_combo_index(keys.flip(0), layer=1, seed=0, n_combos=28).flip(0)
    assert torch.equal(idx, again)  # a pure function of the key


def test_fixed_weights_are_half_and_half():
    """Output of a hash layer is exactly 0.5 * e1(x) + 0.5 * e2(x) for the pair of the token's key."""
    torch.manual_seed(0)
    cfg = moe_config("tiny", routing_policy="hash")
    layer = MoEFeedForward(cfg, layer_idx=1).to(torch.float64)
    x = torch.randn(1, 6, cfg.hidden_size, dtype=torch.float64)
    keys = torch.tensor([3, 3, 3, 9, 9, 4], dtype=torch.int64)
    info = RoutingInfo(ModelMode.EVAL, keys, None, None, None)
    out = layer(x, info)
    combos = expert_combinations(cfg.num_experts, cfg.num_experts_per_tok)
    pair_idx = hash_combo_index(keys, 1, cfg.hash_seed, combos.shape[0])
    for t in range(6):
        e1, e2 = combos[pair_idx[t]].tolist()
        want = 0.5 * layer.experts[e1](x[0, t]) + 0.5 * layer.experts[e2](x[0, t])
        assert torch.allclose(out[0, t], want, atol=1e-12)
    assert torch.equal(
        layer.route(x.reshape(-1, cfg.hidden_size), info)[1], torch.full((6, 2), 0.5)
    )
    # configurable weights
    cfg2 = moe_config("tiny", routing_policy="hash", hash_weights=[0.8, 0.2])
    layer2 = MoEFeedForward(cfg2, layer_idx=1).to(torch.float64)
    assert torch.allclose(
        layer2.route(x.reshape(-1, cfg.hidden_size), info)[1][0], torch.tensor([0.8, 0.2])
    )


def test_router_not_evaluated_and_gets_no_gradient():
    adapter = build_moe("tiny", routing_policy="hash", dtype=torch.float64)
    ids = torch.randint(0, 512, (2, 16))
    with routing_keys(torch.arange(32) // 8):
        adapter.model(ids).logits.sum().backward()
    for s, p in zip(adapter.specs, adapter.params):
        if s.role == "router":
            assert p.grad is None
        elif s.role == "embedding":
            assert p.grad is not None


def test_missing_keys_raise():
    adapter = build_moe("tiny", routing_policy="hash")
    try:
        adapter.model(torch.zeros(1, 4, dtype=torch.long))
    except ValueError as exc:
        assert "document keys" in str(exc)
    else:
        raise AssertionError("hash routing without keys must not silently pick something")


# ---------------------------------------------------------------------------------------------
# keys from document boundaries
# ---------------------------------------------------------------------------------------------
def test_sequence_group_keys_are_sequence_level_only():
    ids = torch.zeros(3, 5, dtype=torch.long)
    assert sequence_group_keys(ids, [11, 22, 33]).tolist() == [[11] * 5, [22] * 5, [33] * 5]
    empty = sequence_group_keys(torch.zeros(1, 4, dtype=torch.long), [])
    assert empty.tolist() == [[0] * 4]  # scheduled empty batch


def test_document_keys_split_at_eos_and_use_spanned_groups():
    EOS = 2
    # one sequence: tail of doc A, EOS, doc B (3 tokens + EOS), start of doc C
    ids = torch.tensor([[7, 7, EOS, 8, 8, 8, EOS, 9, 9]])
    spanned = lambda sample_id: [101, 202, 303]
    keys = document_keys(ids, [101], eos_id=EOS, sample_ids=[5], spanned=spanned)
    assert keys.tolist() == [
        [101, 101, 101, 202, 202, 202, 202, 303, 303]
    ]  # EOS stays with its document
    empty = document_keys(
        torch.zeros(1, 4, dtype=torch.long), [], eos_id=EOS, sample_ids=[], spanned=spanned
    )
    assert empty.tolist() == [[0] * 4]


def test_document_keys_refuse_to_guess():
    EOS = 2
    ids = torch.tensor([[7, 7, EOS, 8, 8, 8, EOS, 9, 9]])  # three documents
    with pytest.raises(DocumentKeyError, match="refusing to guess"):
        document_keys(ids, [101], eos_id=EOS, sample_ids=[5], spanned=lambda sid: [101, 202])
    with pytest.raises(DocumentKeyError, match="group_id"):
        document_keys(ids, [999], eos_id=EOS, sample_ids=[5], spanned=lambda sid: [101, 202, 303])
    with pytest.raises(TypeError):  # the lookup is required: no keyword defaults to a fallback
        document_keys(ids, [101], eos_id=EOS)


def test_hash_routing_requires_a_document_key_function():
    adapter = build_moe("tiny", routing_policy="hash", dtype=torch.float64)
    cfg = common_runner_config(microbatch_size=2, target_tokens=10_000)
    with pytest.raises(ValueError, match="needs doc_key_fn"):
        build_common_runner(adapter, h.make_source(G=4), cfg, h.DistEnv())
    # learned routing does not need keys
    build_common_runner(
        build_moe("tiny", routing_policy="learned_top2", dtype=torch.float64),
        h.make_source(G=4),
        cfg,
        h.DistEnv(),
    )


def test_dataset_spans_names_a_missing_dataset():
    import numpy as np

    from physopt.data import SequenceDataset
    from physopt.data.splits import encode_sample_id

    tokens = np.arange(40, dtype=np.uint16)
    ds = SequenceDataset(
        tokens,
        np.array([0, 40]),
        np.zeros(1, dtype=np.int32),
        ["g"],
        split="train",
        domain_id=0,
        seq_len=8,
        fingerprint="fp",
    )
    spans = dataset_spans(ds)
    assert len(spans(encode_sample_id("train", 0, 8, 1))) >= 1
    with pytest.raises(KeyError, match="pass every dataset"):
        spans(encode_sample_id("dev", 0, 8, 1))  # a dev id with only the train dataset registered


def test_dataset_spans_give_exact_per_document_keys_whatever_the_sequence_cut():
    import numpy as np

    from physopt.data import SequenceDataset
    from physopt.data.splits import hash63

    EOS, L = 2, 16
    rng = np.random.default_rng(0)
    lengths = [9, 14, 5, 21, 11, 30, 7, 18, 12, 40]
    tokens, offsets = [], [0]
    for n in lengths:
        tokens.extend(rng.integers(3, 500, n - 1).tolist() + [EOS])
        offsets.append(offsets[-1] + n)
    tokens = np.array(tokens, dtype=np.uint16)
    groups = [f"doc{i}" for i in range(len(lengths))]
    ds = SequenceDataset(
        tokens,
        np.array(offsets, dtype=np.int64),
        np.arange(len(lengths), dtype=np.int32),
        groups,
        split="train",
        domain_id=0,
        seq_len=L,
        fingerprint="fp",
    )
    truth = np.zeros(len(tokens), dtype=np.int64)
    for d in range(len(lengths)):
        truth[offsets[d] : offsets[d + 1]] = hash63(groups[d])
    spans = dataset_spans(ds)
    fn = make_doc_key_fn(eos_id=EOS, spanned=spans)
    # two different batch compositions / cuts: the key of a token never changes
    from physopt.runtime.data import Sample, collate

    def mb_of(indices):
        samples = []
        for i in indices:
            r = ds[i]
            samples.append(
                Sample(
                    r["input_ids"],
                    r["targets"],
                    r["loss_mask"],
                    0,
                    int(r["group_id"]),
                    int(r["sample_id"]),
                )
            )
        return collate(samples, L)

    for indices in ([0, 1, 2, 3], [3, 1], [2], [1, 0]):
        mb = mb_of(indices)
        keys = fn(mb)
        for row, i in enumerate(indices):
            want = truth[i * L : i * L + L]
            assert keys[row].tolist() == want.tolist(), (indices, i)


# ---------------------------------------------------------------------------------------------
# end to end through the Runner: key -> pair is the same under every layout
# ---------------------------------------------------------------------------------------------
def job_pairs(env, *, mb: int, G: int, src_seed: int):
    runner, _ = h.make_common_runner(
        env, policy="hash", mb=mb, G=G, source=h.make_source(G=G, seed=src_seed)
    )
    seen: dict = {}
    for i, blk in enumerate(runner.adapter.model.model.layers):
        if not blk.is_moe:
            continue
        orig = blk.mlp.route

        def spy(tokens, info, _orig=orig, _layer=i):
            res = _orig(tokens, info)
            if info.mode is ModelMode.TRAIN:
                for k, pair in zip(info.keys.tolist(), res[0].tolist()):
                    seen.setdefault((_layer, k), set()).add(tuple(pair))
            return res

        blk.mlp.route = spy
    for _ in range(2):
        runner.train_step()
    return {k: sorted(v) for k, v in seen.items()}


def test_same_document_same_pair_under_any_batch_world_or_microbatch():
    merged: dict = {}
    layouts = [
        (1, {"mb": 8, "G": 8, "src_seed": 3}),
        (1, {"mb": 2, "G": 8, "src_seed": 3}),
        (2, {"mb": 2, "G": 8, "src_seed": 3}),
        (
            1,
            {"mb": 4, "G": 8, "src_seed": 11},
        ),  # another batch composition (shared group ids appear)
        (2, {"mb": 1, "G": 6, "src_seed": 5}),
    ]
    for world, kw in layouts:
        for res in h.run_ranks(job_pairs, world, **kw):
            for k, pairs in res.items():
                merged.setdefault(k, set()).update(pairs)
    assert len(merged) > 40
    assert all(len(pairs) == 1 for pairs in merged.values()), (
        "a document went to two different pairs"
    )
    # and it is the function of (key, layer, seed) documented in moe.py
    combos = expert_combinations(8, 2)
    for (layer, key), pairs in merged.items():
        idx = hash_combo_index(torch.tensor([key]), layer, 0, combos.shape[0])
        assert next(iter(pairs)) == tuple(combos[idx[0]].tolist())
    # layers differ: the same key is not always sent to the same pair in layers 1 and 3
    shared = [k for (layer, k) in merged if layer == 1 and (3, k) in merged]
    assert any(merged[(1, k)] != merged[(3, k)] for k in shared)
