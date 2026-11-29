"""Adapter from the fixed-token data stream (task T-0003) to the runtime's SequenceSource protocol
(task T-0004, ``physopt.runtime.data.SequenceSource``).

The data stream gives world-size-independent global batches of sample ids with a resumable cursor;
the runtime asks for ``next_global_batch() -> list[int]`` and ``get(sample_id) -> Sample`` and does
the rank/microbatch slicing itself. This adapter only renames; it adds no state of its own, so the
cursor in a checkpoint is exactly the data stream's ``state_dict()``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import torch

from physopt.data.dataset import SampleReader, SequenceDataset
from physopt.data.source import SequenceSource as StreamSource
from physopt.runtime.data import Sample


class FixedTokenSource:
    """``physopt.runtime.data.SequenceSource`` over one ``SequenceDataset`` (one domain, one split)."""

    def __init__(self, dataset: SequenceDataset, *, seed: int, global_batch: int) -> None:
        self.dataset = dataset
        self.sequence_length = int(dataset.seq_len)
        self.global_batch_sequences = int(global_batch)
        self.seed = int(seed)
        self._stream = StreamSource(
            dataset, seed=self.seed, global_batch=self.global_batch_sequences
        )
        self._reader = SampleReader([dataset])

    # ---- identity ---------------------------------------------------------------------
    def fingerprint(self) -> str:
        blob = json.dumps(
            [
                "fixed_tokens-v1",
                self.dataset.fingerprint,
                self.dataset.split,
                int(self.dataset.domain_id),
                self.sequence_length,
                self.global_batch_sequences,
                self.seed,
            ]
        )
        return hashlib.blake2b(blob.encode(), digest_size=16).hexdigest()

    # ---- batches ----------------------------------------------------------------------
    def next_global_batch(self) -> list[int]:
        return [int(s) for s in self._stream.next_batch().sample_ids]

    def peek_global_batch(self) -> list[int]:
        """The ids the next ``next_global_batch()`` call will return (no cursor change)."""
        return [int(s) for s in self._stream.batch_at(self._stream.step).sample_ids]

    def get(self, sample_id: int) -> Sample:
        d = self._reader.read([int(sample_id)])
        return Sample(
            input_ids=torch.from_numpy(d["input_ids"][0].copy()),
            targets=torch.from_numpy(d["targets"][0].copy()),
            loss_mask=torch.from_numpy(d["loss_mask"][0].copy()),
            domain_id=int(d["domain_id"][0]),
            group_id=int(d["group_id"][0]),
            sample_id=int(d["sample_id"][0]),
        )

    # ---- cursor -----------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return self._stream.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._stream.load_state_dict(state)


def open_fixed_tokens(
    *,
    domain: str,
    split: str,
    sequence_length: int,
    seed: int,
    global_batch: int,
    manifest: str | None = None,
    vocab_size: int | None = None,
) -> FixedTokenSource:
    """Open one domain/split of the pinned data (the final test split stays closed)."""
    ds = SequenceDataset.open(
        domain=domain, split=split, seq_len=sequence_length, manifest=manifest
    )
    if vocab_size is not None:
        hi = int(ds.tokens.max()) if ds.n_tokens else -1
        if hi >= vocab_size:
            raise ValueError(f"data token id {hi} does not fit the model vocabulary {vocab_size}")
    return FixedTokenSource(ds, seed=seed, global_batch=global_batch)
