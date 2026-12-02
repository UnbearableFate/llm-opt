"""The runtime adapter over the pinned data stream renames only: same batches, same cursor."""

from pathlib import Path

import pytest
import torch

from physopt.data import FinalTestAccessError, SequenceDataset
from physopt.data.runtime_source import FixedTokenSource, open_fixed_tokens
from physopt.data.source import SequenceSource as StreamSource
from physopt.runtime.data import collate

MANIFEST = str(Path(__file__).resolve().parents[2] / "src/physopt/configs/data/v1.json")
L, G = 128, 8


def make(seed=0, split="train", domain="text"):
    return open_fixed_tokens(
        domain=domain, split=split, sequence_length=L, seed=seed, global_batch=G, manifest=MANIFEST
    )


def test_batches_equal_the_data_stream():
    src = make()
    ds = SequenceDataset.open(domain="text", split="train", seq_len=L, manifest=MANIFEST)
    ref = StreamSource(ds, seed=0, global_batch=G)
    for t in range(4):
        assert src.peek_global_batch() == [int(x) for x in ref.batch_at(t).sample_ids]
        assert src.next_global_batch() == [int(x) for x in ref.batch_at(t).sample_ids]


def test_sample_fields_and_single_shift():
    src = make()
    ids = src.next_global_batch()
    s = src.get(ids[0])
    assert s.sample_id == ids[0]
    assert s.input_ids.dtype == torch.int64 and s.input_ids.shape == (L,)
    assert torch.equal(s.input_ids[1:], s.targets[:-1])
    assert bool((s.loss_mask == 1).all())
    assert s.domain_id == 0
    mb = collate([src.get(i) for i in ids[:2]], L)
    assert mb.n_tokens == 2 * L and not mb.is_dummy


def test_cursor_round_trip_and_peek():
    a = make()
    for _ in range(3):
        a.next_global_batch()
    state = a.state_dict()
    peek = a.peek_global_batch()
    b = make()
    b.load_state_dict(state)
    assert b.peek_global_batch() == peek
    assert b.next_global_batch() == a.next_global_batch() == peek


def test_fingerprint_identifies_seed_split_domain():
    base = make().fingerprint()
    assert make().fingerprint() == base
    assert make(seed=1).fingerprint() != base
    assert make(split="dev").fingerprint() != base
    assert make(domain="code").fingerprint() != base


def test_final_test_split_stays_closed():
    with pytest.raises(FinalTestAccessError):
        make(split="test")


def test_vocabulary_check():
    with pytest.raises(ValueError):
        open_fixed_tokens(
            domain="text",
            split="train",
            sequence_length=L,
            seed=0,
            global_batch=G,
            manifest=MANIFEST,
            vocab_size=512,
        )
    assert isinstance(
        open_fixed_tokens(
            domain="text",
            split="train",
            sequence_length=L,
            seed=0,
            global_batch=G,
            manifest=MANIFEST,
            vocab_size=32000,
        ),
        FixedTokenSource,
    )
