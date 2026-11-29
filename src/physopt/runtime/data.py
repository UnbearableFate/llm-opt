"""The data interface the Runner consumes (plan.md section 4) and a synthetic implementation.

``SequenceSource`` is implemented for real data by the data-stream task (T-B); the Runner and its
tests only depend on this protocol. Contract:

* ``next_global_batch()`` returns the sequence IDs of the *next* global batch (``G`` sequences,
  independent of ``W`` and the microbatch layout) and advances the cursor; every rank holds its own
  copy of the source and calls it once per step, so the copies stay in lock-step;
* ``get(sample_id)`` returns the :class:`Sample` (pure function of the ID);
* ``state_dict() / load_state_dict()`` save and restore the cursor (epoch, position, ...).

Each sample carries ``input_ids``, ``targets`` (already causally shifted once), ``loss_mask``
(0/1), ``domain_id``, ``group_id`` and ``sample_id``. The Runner never shifts anything again.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch


@dataclass
class Sample:
    input_ids: Any  # (L,) integer tensor / array
    targets: Any  # (L,) integer tensor / array, already shifted
    loss_mask: Any  # (L,) 0/1
    domain_id: int
    group_id: Any
    sample_id: int


@runtime_checkable
class SequenceSource(Protocol):
    sequence_length: int

    def next_global_batch(self) -> list[int]: ...

    def get(self, sample_id: int) -> Sample: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


@dataclass
class MicroBatch:
    input_ids: torch.Tensor  # (B, L) int64
    targets: torch.Tensor  # (B, L) int64
    loss_mask: torch.Tensor  # (B, L) float32, values in {0, 1}
    sample_ids: list[int]
    domain_ids: list[int]
    group_ids: list[Any]
    is_dummy: bool  # a scheduled empty batch: runs forward/backward with an all-zero mask
    n_tokens: int  # valid (mask == 1) positions

    def to(self, device: torch.device | str) -> MicroBatch:
        return MicroBatch(
            self.input_ids.to(device),
            self.targets.to(device),
            self.loss_mask.to(device),
            self.sample_ids,
            self.domain_ids,
            self.group_ids,
            self.is_dummy,
            self.n_tokens,
        )


def _as_long(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(torch.int64)
    return torch.as_tensor(np.asarray(x).astype(np.int64))


def collate(samples: Sequence[Sample], sequence_length: int) -> MicroBatch:
    """Stack samples (right-padding with mask 0 if lengths differ). No samples -> dummy batch."""
    if not samples:
        z = torch.zeros(1, sequence_length, dtype=torch.int64)
        return MicroBatch(z, z.clone(), torch.zeros(1, sequence_length), [], [], [], True, 0)
    width = max(int(_as_long(s.input_ids).shape[0]) for s in samples)
    ids = torch.zeros(len(samples), width, dtype=torch.int64)
    tgt = torch.zeros(len(samples), width, dtype=torch.int64)
    mask = torch.zeros(len(samples), width, dtype=torch.float32)
    for i, s in enumerate(samples):
        a, b, m = _as_long(s.input_ids), _as_long(s.targets), _as_long(s.loss_mask)
        n = a.shape[0]
        if not (b.shape[0] == n and m.shape[0] == n):
            raise ValueError(f"sample {s.sample_id}: input_ids/targets/loss_mask lengths differ")
        if bool(((m != 0) & (m != 1)).any()):
            raise ValueError(f"sample {s.sample_id}: loss_mask must be 0/1")
        ids[i, :n], tgt[i, :n], mask[i, :n] = a, b, m.to(torch.float32)
    return MicroBatch(
        ids,
        tgt,
        mask,
        [int(s.sample_id) for s in samples],
        [int(s.domain_id) for s in samples],
        [s.group_id for s in samples],
        False,
        int(mask.sum().item()),
    )


# ---------------------------------------------------------------------------------------------
# synthetic source
# ---------------------------------------------------------------------------------------------
class SyntheticSource:
    """Deterministic synthetic sequences with variable loss masks, same cursor semantics as T-B.

    Tokens follow ``x[i+1] = (3 * x[i] + 1) mod V`` with probability 0.9 (random otherwise), so a
    small model can actually reduce the loss. ``loss_mask`` is a prefix of length
    ``valid_len(sample_id)`` in ``[min_valid_fraction * L, L]``; ``empty_ids`` get an all-zero mask
    (used to build a microbatch with no valid token).
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        sequence_length: int,
        global_batch_sequences: int,
        num_sequences: int = 4096,
        seed: int = 0,
        min_valid_fraction: float = 0.25,
        empty_ids: Sequence[int] = (),
        num_domains: int = 2,
    ) -> None:
        if global_batch_sequences > num_sequences:
            raise ValueError("global batch larger than the epoch")
        self.vocab_size = vocab_size
        self.sequence_length = sequence_length
        self.global_batch_sequences = global_batch_sequences
        self.num_sequences = num_sequences
        self.seed = seed
        self.min_valid_fraction = min_valid_fraction
        self.empty_ids = frozenset(int(i) for i in empty_ids)
        self.num_domains = num_domains
        self._epoch = 0
        self._position = 0
        self._perm_cache: dict[int, np.ndarray] = {}

    # ---- identity ---------------------------------------------------------------------
    def fingerprint(self) -> str:
        blob = json.dumps(
            [
                self.vocab_size,
                self.sequence_length,
                self.global_batch_sequences,
                self.num_sequences,
                self.seed,
                self.min_valid_fraction,
                sorted(self.empty_ids),
                self.num_domains,
            ]
        )
        return hashlib.blake2b(blob.encode(), digest_size=16).hexdigest()

    # ---- sequences --------------------------------------------------------------------
    def _perm(self, epoch: int) -> np.ndarray:
        if epoch not in self._perm_cache:
            self._perm_cache = {
                epoch: np.random.default_rng([self.seed, 7, epoch]).permutation(self.num_sequences)
            }
        return self._perm_cache[epoch]

    def next_global_batch(self) -> list[int]:
        out: list[int] = []
        while len(out) < self.global_batch_sequences:
            perm = self._perm(self._epoch)
            take = min(self.global_batch_sequences - len(out), self.num_sequences - self._position)
            out.extend(int(i) for i in perm[self._position : self._position + take])
            self._position += take
            if self._position == self.num_sequences:
                self._epoch += 1
                self._position = 0
        return out

    def valid_len(self, sample_id: int) -> int:
        if sample_id in self.empty_ids:
            return 0
        rng = np.random.default_rng([self.seed, 11, sample_id])
        lo = int(self.min_valid_fraction * self.sequence_length)
        return int(rng.integers(lo, self.sequence_length + 1))

    def get(self, sample_id: int) -> Sample:
        L, V = self.sequence_length, self.vocab_size
        rng = np.random.default_rng([self.seed, 13, sample_id])
        w = np.empty(L + 1, dtype=np.int64)
        w[0] = rng.integers(0, V)
        noise = rng.random(L) < 0.1
        rand = rng.integers(0, V, size=L)
        for i in range(L):
            w[i + 1] = rand[i] if noise[i] else (3 * w[i] + 1) % V
        mask = np.zeros(L, dtype=np.int64)
        mask[: self.valid_len(sample_id)] = 1
        return Sample(
            input_ids=torch.from_numpy(w[:-1].copy()),
            targets=torch.from_numpy(w[1:].copy()),  # the single causal shift
            loss_mask=torch.from_numpy(mask),
            domain_id=sample_id % self.num_domains,
            group_id=sample_id // 4,
            sample_id=sample_id,
        )

    # ---- cursor -----------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "epoch": self._epoch,
            "position": self._position,
            "seed": self.seed,
            "fingerprint": self.fingerprint(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["fingerprint"] != self.fingerprint():
            raise ValueError("data cursor belongs to a different synthetic source")
        self._epoch = int(state["epoch"])
        self._position = int(state["position"])
