"""SequenceSource: world-size independence, resumption, epoch boundaries, mixed domains."""

import json

import numpy as np
import pytest

from physopt.data import (
    MixedSequenceSource,
    SequenceDataset,
    SequenceSource,
    fetch,
    microbatch_slice,
)
from physopt.data.source import interleave_pattern


def make_ds(n_seq, L=4, split="train", domain_id=0, fp="fp"):
    n_tokens = n_seq * L + 1
    tokens = (np.arange(n_tokens) % 50000).astype(np.uint16)
    offs = np.array([0, n_tokens], dtype=np.int64)
    return SequenceDataset(
        tokens,
        offs,
        np.zeros(1, np.int32),
        ["g"],
        split=split,
        domain_id=domain_id,
        seq_len=L,
        fingerprint=fp,
    )


def index_of(ds, ids):
    return np.asarray(ids) - ds._base_id


def run(src, steps):
    return [src.next_batch().sample_ids.copy() for _ in range(steps)]


def test_global_batch_is_permutation_slice_with_documented_seeding():
    ds = make_ds(23)
    src = SequenceSource(ds, seed=11, global_batch=8)
    perm0 = np.random.Generator(np.random.PCG64(np.random.SeedSequence([11, 0]))).permutation(23)
    perm1 = np.random.Generator(np.random.PCG64(np.random.SeedSequence([11, 1]))).permutation(23)
    assert np.array_equal(index_of(ds, src.batch_at(0).sample_ids), perm0[0:8])
    assert np.array_equal(index_of(ds, src.batch_at(1).sample_ids), perm0[8:16])
    stream = np.concatenate([perm0, perm1, perm1])
    assert np.array_equal(
        index_of(ds, src.batch_at(2).sample_ids), stream[16:24]
    )  # crosses the epoch end


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("micro", [1, 2, 4])
def test_global_batch_independent_of_world_size_and_microbatches(world, micro):
    ds = make_ds(37)
    src = SequenceSource(ds, seed=3, global_batch=16)
    ref = SequenceSource(ds, seed=3, global_batch=16)
    for t in range(6):
        batch = src.next_batch()
        assert np.array_equal(batch.sample_ids, ref.batch_at(t).sample_ids)
        parts = [batch.slice(r, world, j, micro) for r in range(world) for j in range(micro)]
        assert all(p.size == 16 // (world * micro) for p in parts)
        cat = np.concatenate(parts)
        assert np.array_equal(cat, batch.sample_ids)  # a partition, in rank-major order
        assert set(cat.tolist()) == set(batch.sample_ids.tolist())
        # the samples really are the ones the slices name
        got = np.concatenate(
            [
                fetch(src, batch, r, world, j, micro)["sample_id"]
                for r in range(world)
                for j in range(micro)
            ]
        )
        assert np.array_equal(got, batch.sample_ids)


def test_slice_requires_divisible_batch_and_valid_indices():
    ids = np.arange(16)
    with pytest.raises(ValueError):
        microbatch_slice(ids, 0, 3, 0, 1)
    with pytest.raises(ValueError):
        microbatch_slice(ids, 2, 2, 0, 1)
    with pytest.raises(ValueError):
        microbatch_slice(ids, 0, 2, 4, 4)


def test_next_batch_equals_batch_at_and_steps_count():
    src = SequenceSource(make_ds(10), seed=1, global_batch=4)
    for t in range(12):
        b = src.next_batch()
        assert b.step == t and np.array_equal(b.sample_ids, src.batch_at(t).sample_ids)
    assert src.step == 12


def test_epochs_cover_every_sequence_exactly_once():
    ds = make_ds(10)
    src = SequenceSource(ds, seed=5, global_batch=4)
    stream = np.concatenate(run(src, 10))  # 40 samples = 4 epochs, no sample dropped at epoch ends
    for e in range(4):
        assert sorted(index_of(ds, stream[e * 10 : (e + 1) * 10])) == list(range(10))


@pytest.mark.parametrize("cut", [1, 2, 3, 5, 7])  # 2 = just before the batch that straddles epochs
def test_resume_gives_identical_next_batches(cut):
    ds = make_ds(10)
    full = run(SequenceSource(ds, seed=9, global_batch=4), 12)
    a = SequenceSource(ds, seed=9, global_batch=4)
    run(a, cut)
    state = json.loads(json.dumps(a.state_dict()))  # must survive JSON (checkpoint files)
    b = SequenceSource(ds, seed=9, global_batch=4)
    b.load_state_dict(state)
    resumed = run(b, 12 - cut)
    for x, y in zip(full[cut:], resumed, strict=True):
        assert np.array_equal(x, y)
    assert b.step == 12


def test_state_dict_has_cursor_seed_and_manifest_fingerprint():
    src = SequenceSource(make_ds(10, fp="abc"), seed=9, global_batch=4)
    run(src, 3)  # 12 samples -> epoch 1, position 2
    st = src.state_dict()
    assert (st["epoch"], st["position"], st["seed"], st["manifest_fingerprint"]) == (1, 2, 9, "abc")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda: SequenceSource(make_ds(10), seed=10, global_batch=4),  # other seed
        lambda: SequenceSource(make_ds(10), seed=9, global_batch=8),  # other global batch
        lambda: SequenceSource(
            make_ds(10, fp="other"), seed=9, global_batch=4
        ),  # other data manifest
        lambda: SequenceSource(make_ds(11), seed=9, global_batch=4),  # other dataset size
        lambda: SequenceSource(make_ds(10, L=8), seed=9, global_batch=4),  # other sequence length
    ],
)
def test_resume_refuses_mismatched_configuration(mutate):
    a = SequenceSource(make_ds(10), seed=9, global_batch=4)
    run(a, 2)
    with pytest.raises(ValueError):
        mutate().load_state_dict(a.state_dict())


def test_resume_refuses_foreign_state():
    a = SequenceSource(make_ds(10), seed=9, global_batch=4)
    m = MixedSequenceSource(
        [(make_ds(10), 2), (make_ds(10, domain_id=1), 2)], seed=9, global_batch=4
    )
    with pytest.raises(ValueError):
        a.load_state_dict(m.state_dict())
    with pytest.raises(ValueError):
        m.load_state_dict(a.state_dict())


def test_different_seeds_give_different_orders():
    ds = make_ds(50)
    a = SequenceSource(ds, seed=1, global_batch=10).batch_at(0).sample_ids
    b = SequenceSource(ds, seed=2, global_batch=10).batch_at(0).sample_ids
    assert not np.array_equal(a, b)


# --- two domains --------------------------------------------------------------------------------


def two_domains(n_a=7, n_b=60):
    return make_ds(n_a, domain_id=0), make_ds(n_b, domain_id=1)


def test_interleave_pattern():
    assert interleave_pattern([2, 2]).tolist() == [0, 1, 0, 1]
    p = interleave_pattern([1, 3])
    assert sorted(p.tolist()) == [0, 1, 1, 1]


def test_mixed_source_fixed_quota_independent_cursors():
    a, b = two_domains()
    src = MixedSequenceSource([(a, 4), (b, 4)], seed=2, global_batch=8)
    for t in range(10):
        batch = src.next_batch()
        doms = [(int(i) >> 48) & 0xFF for i in batch.sample_ids]
        assert doms == [0, 1] * 4  # fixed half/half, interleaved
        for r in (0, 1):  # every rank sees both domains
            assert sorted({(int(i) >> 48) & 0xFF for i in batch.slice(r, 2)}) == [0, 1]
    st = src.state_dict()
    ca, cb = st["components"]
    assert ca["epoch"] == 5 and ca["position"] == 5  # 40 draws from 7 sequences
    assert cb["epoch"] == 0 and cb["position"] == 40  # 40 draws from 60: still epoch 0


def test_mixed_source_resume_and_world_size_invariance():
    a, b = two_domains()
    full = run(MixedSequenceSource([(a, 4), (b, 4)], seed=2, global_batch=8), 15)
    x = MixedSequenceSource([(a, 4), (b, 4)], seed=2, global_batch=8)
    run(x, 6)
    state = json.loads(json.dumps(x.state_dict()))
    y = MixedSequenceSource([(a, 4), (b, 4)], seed=2, global_batch=8)
    y.load_state_dict(state)
    for p, q in zip(full[6:], run(y, 9), strict=True):
        assert np.array_equal(p, q)
    batch = y.batch_at(3)
    for world, micro in [(1, 1), (2, 2), (4, 1), (2, 4)]:
        cat = np.concatenate(
            [batch.slice(r, world, j, micro) for r in range(world) for j in range(micro)]
        )
        assert np.array_equal(cat, batch.sample_ids)
    samples = y.reader.read(batch.sample_ids)
    assert list(samples["domain_id"]) == [0, 1] * 4


def test_mixed_source_validates_quotas():
    a, b = two_domains()
    with pytest.raises(ValueError):
        MixedSequenceSource([(a, 3), (b, 4)], seed=1, global_batch=8)
    with pytest.raises(ValueError):
        MixedSequenceSource([(a, 8), (a, 0)], seed=1, global_batch=8)
    with pytest.raises(ValueError):
        MixedSequenceSource([(a, 4), (make_ds(7, domain_id=0), 4)], seed=1, global_batch=8)


def test_batch_id_depends_only_on_content():
    ds = make_ds(30)
    s1, s2 = SequenceSource(ds, seed=1, global_batch=5), SequenceSource(ds, seed=1, global_batch=5)
    assert s1.batch_at(2).batch_id == s2.batch_at(2).batch_id != s1.batch_at(3).batch_id
    assert 0 <= s1.batch_at(0).batch_id < 2**63


# --- review RV-0002 F6: a rejected checkpoint must not move any cursor --------------------------


def test_rejected_state_leaves_every_component_untouched():
    a, b = two_domains()
    donor = MixedSequenceSource([(a, 4), (b, 4)], seed=2, global_batch=8)
    run(donor, 1)
    state = donor.state_dict()
    # second domain has a different manifest fingerprint: the first component alone would accept
    target = MixedSequenceSource(
        [(a, 4), (make_ds(60, domain_id=1, fp="other"), 4)], seed=2, global_batch=8
    )
    before = target.state_dict()
    with pytest.raises(ValueError):
        target.load_state_dict(state)
    assert target.state_dict() == before and target.step == 0
    fresh = MixedSequenceSource(
        [(a, 4), (make_ds(60, domain_id=1, fp="other"), 4)], seed=2, global_batch=8
    )
    assert np.array_equal(target.next_batch().sample_ids, fresh.batch_at(0).sample_ids)


def test_state_with_inconsistent_step_or_cursor_is_rejected_without_effect():
    a, b = two_domains()
    donor = MixedSequenceSource([(a, 4), (b, 4)], seed=2, global_batch=8)
    run(donor, 3)
    good = donor.state_dict()
    for mutate in (
        lambda s: s.update(step=s["step"] + 1),  # cursor says 3 steps, step says 4
        lambda s: s["components"][1].update(position=s["components"][1]["position"] + 1),
        lambda s: s["components"][0].update(epoch=-1),
        lambda s: s.update(step=-3),
        lambda s: s["components"][0].update(position="3"),
    ):
        bad = json.loads(json.dumps(good))
        mutate(bad)
        target = MixedSequenceSource([(a, 4), (b, 4)], seed=2, global_batch=8)
        before = target.state_dict()
        with pytest.raises(ValueError):
            target.load_state_dict(bad)
        assert target.state_dict() == before
    target = MixedSequenceSource([(a, 4), (b, 4)], seed=2, global_batch=8)
    target.load_state_dict(json.loads(json.dumps(good)))  # the unmodified state still loads
    assert np.array_equal(target.next_batch().sample_ids, donor.batch_at(3).sample_ids)


def test_single_source_rejected_state_is_atomic_too():
    donor = SequenceSource(make_ds(10), seed=9, global_batch=4)
    run(donor, 2)
    bad = donor.state_dict()
    bad["components"][0]["manifest_fingerprint"] = "other"
    target = SequenceSource(make_ds(10), seed=9, global_batch=4)
    with pytest.raises(ValueError):
        target.load_state_dict(bad)
    assert (
        target.step == 0
        and target.state_dict()["epoch"] == 0
        and target.state_dict()["position"] == 0
    )
