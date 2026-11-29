"""Fixed-length sequences: one causal shift, packing windows, ids, evaluation reads."""

import data_helpers as H
import numpy as np
import pytest

from physopt.data import SampleReader, SequenceDataset, iter_eval_batches, to_torch
from physopt.data.splits import decode_sample_id, encode_sample_id


def make(n_tokens=101, L=8, split="train", domain_id=0, offsets=None, groups=("g0", "g1", "g2")):
    tokens = np.arange(n_tokens, dtype=np.uint16)
    if offsets is None:
        offsets = np.array([0, 30, 70, n_tokens], dtype=np.int64)
    group_idx = np.arange(len(offsets) - 1, dtype=np.int32) % len(groups)
    return SequenceDataset(
        tokens,
        offsets,
        group_idx,
        groups,
        split=split,
        domain_id=domain_id,
        seq_len=L,
        fingerprint="fp",
    )


def test_shift_is_applied_exactly_once():
    ds = make()
    for i in (0, 1, 5, ds.n_sequences - 1):
        s = ds[i]
        w = np.arange(i * 8, i * 8 + 9)
        assert np.array_equal(s["input_ids"], w[:-1])
        assert np.array_equal(s["targets"], w[1:])
        assert np.array_equal(s["targets"][:-1], s["input_ids"][1:])  # shifted by one, not two
        assert np.all(s["loss_mask"] == 1) and s["loss_mask"].shape == (8,)


def test_windows_share_exactly_one_token_and_tile_the_stream():
    ds = make()
    b = ds.read(np.arange(ds.n_sequences))
    assert np.array_equal(b["input_ids"].reshape(-1), np.arange(ds.n_sequences * 8))
    assert np.array_equal(
        b["targets"][:-1, -1] + 0, b["input_ids"][1:, 0]
    )  # last target = next input


def test_sequence_count_and_dropped_tail():
    ds = make(n_tokens=101, L=8)
    assert ds.n_sequences == 12 and len(ds) == 12  # (101-1)//8; 4 tokens are never used as input
    assert make(n_tokens=9, L=8).n_sequences == 1
    assert make(n_tokens=8, L=8, offsets=np.array([0, 8])).n_sequences == 0


def test_dtypes_and_shapes():
    b = make().read([0, 3])
    assert b["input_ids"].dtype == b["targets"].dtype == np.int64
    assert b["loss_mask"].dtype == np.float32
    for k in ("domain_id", "group_id", "sample_id"):
        assert b[k].dtype == np.int64 and b[k].shape == (2,)
    assert b["input_ids"].shape == (2, 8)


def test_sample_id_is_the_stable_encoding():
    ds = make(L=8, split="dev", domain_id=1)
    assert ds.sample_id(5) == encode_sample_id("dev", 1, 8, 5)
    assert decode_sample_id(int(ds.read([5])["sample_id"][0])) == ("dev", 1, 8, 5)
    with pytest.raises(IndexError):
        ds.sample_id(ds.n_sequences)
    with pytest.raises(IndexError):
        ds.read([ds.n_sequences])


def test_group_id_is_group_of_first_token_and_spanned_groups():
    ds = make(L=8)  # docs at [0,30) [30,70) [70,101)
    g = ds.read([0, 3, 4, 8])["group_id"]  # first tokens 0, 24, 32, 64
    from physopt.data.splits import hash63

    assert [int(x) for x in g] == [hash63("g0"), hash63("g0"), hash63("g1"), hash63("g1")]
    assert ds.spanned_groups(3) == ["g0", "g1"]  # tokens 24..32 cross the first boundary
    assert ds.spanned_groups(0) == ["g0"]


def test_eval_reads_first_k_in_fixed_order():
    ds = make()
    assert np.array_equal(ds.eval_ids(4), [ds.sample_id(i) for i in range(4)])
    batches = list(iter_eval_batches(ds, 7, 3))
    assert [b["sample_id"].size for b in batches] == [3, 3, 1]
    got = np.concatenate([b["sample_id"] for b in batches])
    assert np.array_equal(got, ds.eval_ids(7))
    again = np.concatenate([b["input_ids"] for b in iter_eval_batches(ds, 7, 5)])
    assert np.array_equal(again, np.concatenate([b["input_ids"] for b in batches]))
    with pytest.raises(ValueError):
        ds.eval_ids(ds.n_sequences + 1)


def test_reader_mixes_datasets_and_preserves_order():
    a = make(split="train", domain_id=0)
    b = make(n_tokens=200, offsets=np.array([0, 200]), groups=("only",), split="train", domain_id=1)
    reader = SampleReader([a, b])
    ids = np.array([b.sample_id(2), a.sample_id(1), b.sample_id(0), a.sample_id(0)])
    out = reader.read(ids)
    assert list(out["domain_id"]) == [1, 0, 1, 0]
    assert np.array_equal(out["input_ids"][0], b[2]["input_ids"])
    assert np.array_equal(out["input_ids"][1], a[1]["input_ids"])
    assert np.array_equal(out["sample_id"], ids)


def test_to_torch_keeps_dtypes():
    torch = pytest.importorskip("torch")
    t = to_torch(make().read([0, 1]))
    assert t["input_ids"].dtype == torch.int64 and t["loss_mask"].dtype == torch.float32
    assert t["input_ids"].shape == (2, 8)


def test_open_from_built_data_matches_arrays(tmp_path):
    manifest, _, root = H.write_tiny_manifest(tmp_path)
    ds = SequenceDataset.open(
        domain="text", split="dev", seq_len=8, manifest=manifest, data_root_dir=root
    )
    info = manifest["result"]["domains"]["text"]["splits"]["dev"]
    assert ds.n_tokens == info["n_tokens"]
    assert ds.n_sequences == info["sequences"]["8"]["n_sequences"]
    tokens = np.load(root / "v1" / info["files"]["tokens"]["path"])
    s = ds[3]
    assert np.array_equal(s["input_ids"], tokens[24:32]) and np.array_equal(
        s["targets"], tokens[25:33]
    )
    assert ds.n_tokens == ds.tokens.shape[0] and isinstance(ds.tokens, np.memmap)
