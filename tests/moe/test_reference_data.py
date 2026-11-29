"""The reference recipe's data adapter reads tfg-format shards exactly as ``tfg.data.Batches`` does."""

import moe_helpers as h
import numpy as np
import pytest
import torch

from physopt.recipes.reference_data import DEFAULT_DATA_DIR, VOCAB_SIZE, TfgShardSource
from physopt.runtime.data import SequenceSource, collate


def make_shards(root, split="train", lengths=(1000, 733, 1500), vocab=16384, seed=0):
    rng = np.random.default_rng(seed)
    for i, n in enumerate(lengths):
        np.save(root / f"{split}_{i:05d}.npy", rng.integers(0, vocab, n).astype(np.uint16))
    return root


@h.requires_vendor
def test_batches_are_bit_identical_to_tfg_data(tmp_path):
    _, tfg_data = h.import_tfg_train()
    make_shards(tmp_path)
    L, G, seed = 15, 7, 4
    src = TfgShardSource(tmp_path, "train", sequence_length=L, global_batch_sequences=G, seed=seed)
    ref = tfg_data.load_batches("train", G, L, seed=seed, data_dir=tmp_path)
    assert src.num_windows == len(ref.windows) and src.batches_per_epoch == len(ref)
    assert isinstance(src, SequenceSource)
    steps = 3 * len(ref) + 2  # crosses several epoch boundaries
    for step in range(steps):
        inputs, targets = ref[step]
        ids = src.next_global_batch()
        assert ids == src.batch_ids(step)
        samples = [src.get(i) for i in ids]
        assert torch.equal(torch.stack([s.input_ids for s in samples]), inputs)
        assert torch.equal(torch.stack([s.targets for s in samples]), targets)
    mb = collate([src.get(i) for i in ids], L)
    assert mb.n_tokens == G * L and bool((mb.loss_mask == 1).all())


def test_windows_never_cross_shards_and_state_roundtrips(tmp_path):
    make_shards(tmp_path, lengths=(50, 31))
    src = TfgShardSource(tmp_path, "train", sequence_length=9, global_batch_sequences=2, seed=1)
    assert src.num_windows == 50 // 10 + 31 // 10  # tails are dropped
    for _ in range(4):
        src.next_global_batch()
    state = src.state_dict()
    nxt = src.next_global_batch()
    other = TfgShardSource(tmp_path, "train", sequence_length=9, global_batch_sequences=2, seed=1)
    other.load_state_dict(state)
    assert other.next_global_batch() == nxt
    different = TfgShardSource(
        tmp_path, "train", sequence_length=9, global_batch_sequences=2, seed=2
    )
    with pytest.raises(ValueError):
        different.load_state_dict(state)


def test_wrong_files_are_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        TfgShardSource(tmp_path, "train", sequence_length=4, global_batch_sequences=1)
    np.save(tmp_path / "train_00000.npy", np.zeros(100, dtype=np.int64))
    with pytest.raises(ValueError, match="uint16"):
        TfgShardSource(tmp_path, "train", sequence_length=4, global_batch_sequences=1)


@pytest.mark.skipif(not DEFAULT_DATA_DIR.is_dir(), reason="bb-muon shards are not on this machine")
def test_real_bb_muon_shards_are_readable_read_only():
    src = TfgShardSource(
        DEFAULT_DATA_DIR, "train", sequence_length=1024, global_batch_sequences=8, seed=0
    )
    ids = src.next_global_batch()
    s = src.get(ids[0])
    assert s.input_ids.shape == (1024,) and s.targets.shape == (1024,)
    assert int(s.input_ids.max()) < VOCAB_SIZE and int(s.targets.max()) < VOCAB_SIZE
    assert torch.equal(s.input_ids[1:], s.targets[:-1])  # one causal shift
    assert src.num_windows > 1000
