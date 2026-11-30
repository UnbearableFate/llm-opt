"""Pre-tokenised shards of the original recipe as a runtime ``SequenceSource`` (``reference_reproduction`` only).

The shards are the ones of ``tfg.data`` (one-dimensional ``uint16`` ``.npy`` arrays of token ids of the 16,384-
token BPE; FineWeb-Edu sample-10BT). Layout and order follow tfg's ``Windows`` / ``Batches``: a split is cut
into consecutive windows of ``seq_len + 1`` tokens that never cross a shard boundary (the tail of a shard is
dropped); epoch ``e`` is the permutation ``default_rng([seed, e]).permutation(W)`` of the windows and the batch
of an epoch's ``j``-th slot is ``order[j*G:(j+1)*G]`` (a batch never straddles an epoch; the ``W mod G``
leftover windows of an epoch are not used), so global batch ``t`` of this source is bit-identical to
``tfg.data.Batches[t]`` (tested). ``tfg.data`` itself is not imported here (it needs ``tiktoken`` and the
Hub client, neither is a dependency of this project).

The default location is the read-only copy that bb-muon downloaded (revision 62fe597...); nothing is written.
``group_id`` is the window index (these shards carry no document boundaries): hash routing is not meaningful
on this recipe and is not used with it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from physopt.runtime.data import Sample

DEFAULT_DATA_DIR = Path("/home/yu/workspace/bb-muon/.local-data/timing")
VOCAB_SIZE = 16_384  # tfg.data.VOCAB_SIZE


class TfgShardSource:
    """``SequenceSource`` over tfg-format shards. ``sample_id`` = global window index of the split."""

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        split: str = "train",
        *,
        sequence_length: int,
        global_batch_sequences: int,
        seed: int = 0,
        revision: str | None = None,
    ) -> None:
        if split not in (
            "train",
            "validation",
        ):  # the split is spliced into a file glob: exact names only
            raise ValueError(f"tfg shard split must be 'train' or 'validation', got {split!r}")
        self.data_dir = Path(data_dir)
        self.revision = (
            revision  # the dataset revision the shards were downloaded at (identity only)
        )
        self.split = split
        self.sequence_length = sequence_length
        self.global_batch_sequences = global_batch_sequences
        self.seed = seed
        self.paths = sorted(self.data_dir.glob(f"{split}_*.npy"))
        if not self.paths:
            raise FileNotFoundError(f"no {split}_*.npy shards in {self.data_dir}")
        self.shards = [np.load(p, mmap_mode="r") for p in self.paths]
        for p, s in zip(self.paths, self.shards, strict=True):
            if s.ndim != 1 or s.dtype != np.uint16:
                raise ValueError(f"{p}: expected a 1-D uint16 array, got {s.dtype}{s.shape}")
        window = sequence_length + 1
        counts = [len(s) // window for s in self.shards]
        self._first = np.cumsum([0, *counts])
        self.num_windows = int(self._first[-1])
        if self.num_windows < global_batch_sequences:
            raise ValueError(
                f"{self.num_windows} windows cannot fill a batch of {global_batch_sequences}"
            )
        self.batches_per_epoch = self.num_windows // global_batch_sequences
        self._step = 0
        self._order_cache: tuple[int, np.ndarray] | None = None

    # ---- identity -----------------------------------------------------------------------------
    def fingerprint(self) -> str:
        meta = [[p.name, int(s.shape[0])] for p, s in zip(self.paths, self.shards, strict=True)] + [
            self.sequence_length,
            self.global_batch_sequences,
            self.seed,
            self.split,
        ]
        if (
            self.revision is not None
        ):  # directory and revision are part of the identity (RunSpec data.*)
            meta += [str(self.data_dir), self.revision]
        return hashlib.blake2b(json.dumps(meta).encode(), digest_size=16).hexdigest()

    # ---- batches ------------------------------------------------------------------------------
    def _order(self, epoch: int) -> np.ndarray:
        if self._order_cache is None or self._order_cache[0] != epoch:
            self._order_cache = (
                epoch,
                np.random.default_rng([self.seed, epoch]).permutation(self.num_windows),
            )
        return self._order_cache[1]

    def batch_ids(self, step: int) -> list[int]:
        epoch, offset = divmod(step, self.batches_per_epoch)
        g = self.global_batch_sequences
        return [int(i) for i in self._order(epoch)[offset * g : (offset + 1) * g]]

    def next_global_batch(self) -> list[int]:
        ids = self.batch_ids(self._step)
        self._step += 1
        return ids

    def window(self, index: int) -> np.ndarray:
        if not 0 <= index < self.num_windows:
            raise IndexError(f"window {index} of {self.num_windows}")
        shard = int(np.searchsorted(self._first, index, side="right")) - 1
        w = self.sequence_length + 1
        start = (index - int(self._first[shard])) * w
        return np.asarray(self.shards[shard][start : start + w], dtype=np.int64)

    def get(self, sample_id: int) -> Sample:
        w = self.window(int(sample_id))
        return Sample(
            input_ids=torch.from_numpy(w[:-1].copy()),
            targets=torch.from_numpy(w[1:].copy()),  # the single causal shift
            loss_mask=torch.ones(self.sequence_length, dtype=torch.int64),
            domain_id=0,
            group_id=int(sample_id),
            sample_id=int(sample_id),
        )

    # ---- cursor -------------------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        epoch, position = divmod(self._step, self.batches_per_epoch)
        return {
            "step": self._step,
            "epoch": epoch,
            "position": position,
            "fingerprint": self.fingerprint(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["fingerprint"] != self.fingerprint():
            raise ValueError(
                "data cursor belongs to different shards / sequence length / batch / seed"
            )
        self._step = int(state["step"])
