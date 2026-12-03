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

from physopt.data.dataset import SequenceDataset
from physopt.data.source import MixedSequenceSource
from physopt.data.source import SequenceSource as StreamSource
from physopt.runtime.data import Sample


class _FixedTokenAdapter:
    _stream: MixedSequenceSource
    sequence_length: int

    # ---- batches ----------------------------------------------------------------------
    def next_global_batch(self) -> list[int]:
        return [int(s) for s in self._stream.next_batch().sample_ids]

    def peek_global_batch(self) -> list[int]:
        """The ids the next ``next_global_batch()`` call will return (no cursor change)."""
        return self.global_batch_at(self._stream.step)

    def global_batch_at(self, step: int) -> list[int]:
        """Read a zero-based absolute batch index without advancing the cursor."""
        return self._stream.batch_at(step).sample_ids.tolist()

    def get(self, sample_id: int) -> Sample:
        d = self._stream.reader.read([int(sample_id)])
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

    def exposure(self) -> dict[int, dict[str, int]]:
        """Cumulative exposed and re-exposed targets, including any rejected batches.

        Packed fixed sequences have all-one masks. Each epoch visits every sequence exactly once.
        Deriving counts from the cursor makes them resume and roll back with it.
        """
        out = {}
        for c in self.state_dict()["components"]:
            size = c["n_sequences"]
            visited = c["epoch"] * size + c["position"]
            out[c["domain_id"]] = {
                "tokens_per_batch": c["quota"] * self.sequence_length,
                "exposed_tokens": visited * self.sequence_length,
                "repeated_tokens": max(0, visited - size) * self.sequence_length,
            }
        return out


class FixedTokenSource(_FixedTokenAdapter):
    """Runtime adapter over one fixed domain and split."""

    def __init__(self, dataset: SequenceDataset, *, seed: int, global_batch: int) -> None:
        self.dataset = dataset
        self.sequence_length = int(dataset.seq_len)
        self.global_batch_sequences = int(global_batch)
        self.seed = int(seed)
        self._stream = StreamSource(
            dataset, seed=self.seed, global_batch=self.global_batch_sequences
        )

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


class MixedFixedTokenSource(_FixedTokenAdapter):
    """Exactly half text A and half code B sequences, with independent shuffled cursors."""

    def __init__(
        self, text: SequenceDataset, code: SequenceDataset, *, seed: int, global_batch: int
    ) -> None:
        if global_batch < 2 or global_batch % 2:
            raise ValueError("an equal A/B batch needs an even global_batch >= 2")
        if (text.domain_id, code.domain_id) != (0, 1) or text.seq_len != code.seq_len:
            raise ValueError("expected text A (0) and code B (1) of identical sequence length")
        self.sequence_length = text.seq_len
        quota = global_batch // 2
        self._stream = MixedSequenceSource(
            [(text, quota), (code, quota)], seed=seed, global_batch=global_batch
        )
        self._identity = self.state_dict()

    def fingerprint(self) -> str:
        blob = json.dumps(self._identity, sort_keys=True)
        return hashlib.blake2b(blob.encode(), digest_size=16).hexdigest()


def _open_dataset(
    domain: str, split: str, sequence_length: int, manifest: str | None, vocab_size: int | None
) -> SequenceDataset:
    ds = SequenceDataset.open(
        domain=domain, split=split, seq_len=sequence_length, manifest=manifest
    )
    if vocab_size is not None:
        hi = int(ds.tokens.max()) if ds.n_tokens else -1
        if hi >= vocab_size:
            raise ValueError(f"data token id {hi} does not fit the model vocabulary {vocab_size}")
    return ds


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
    return FixedTokenSource(
        _open_dataset(domain, split, sequence_length, manifest, vocab_size),
        seed=seed,
        global_batch=global_batch,
    )


def open_mixed_fixed_tokens(
    *,
    split: str,
    sequence_length: int,
    seed: int,
    global_batch: int,
    manifest: str | None = None,
    vocab_size: int | None = None,
) -> MixedFixedTokenSource:
    return MixedFixedTokenSource(
        _open_dataset("text", split, sequence_length, manifest, vocab_size),
        _open_dataset("code", split, sequence_length, manifest, vocab_size),
        seed=seed,
        global_batch=global_batch,
    )
