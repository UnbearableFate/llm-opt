"""Resumable, world-size-independent sequence sources (interface of plan.md §4).

Global batch ``t`` is defined by ``(seed, G, t)`` alone: the seeded permutation of the epoch,
sliced ``[t*G, (t+1)*G)``, continuing into the next epoch's permutation when a batch crosses the
epoch end. Rank ``r`` / microbatch ``j`` take a fixed contiguous slice *inside* that batch, so the
set of samples of a global batch never depends on the world size or microbatch count.
No worker processes, no stateful collator: the whole state is ``(epoch, position)``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from physopt.data.dataset import SampleReader, SequenceDataset


@dataclass(frozen=True)
class Batch:
    """A global batch: ``sample_ids[k]`` is the k-th sequence of global step ``step``."""

    step: int
    sample_ids: np.ndarray  # int64 [G]

    @property
    def batch_id(self) -> int:
        """Stable int63 identifier of the batch content (and nothing else)."""
        digest = hashlib.blake2b(self.sample_ids.astype("<i8").tobytes(), digest_size=8).digest()
        return int.from_bytes(digest, "big") & ((1 << 63) - 1)

    def slice(
        self, rank: int = 0, world_size: int = 1, microbatch: int = 0, num_microbatches: int = 1
    ) -> np.ndarray:
        return microbatch_slice(self.sample_ids, rank, world_size, microbatch, num_microbatches)


def microbatch_slice(
    sample_ids: np.ndarray, rank: int, world_size: int, microbatch: int, num_microbatches: int
) -> np.ndarray:
    """Rank-major contiguous layout: rank ``r`` owns ``[r*G/W, (r+1)*G/W)``; inside it
    microbatch ``j`` owns the ``j``-th of ``num_microbatches`` equal blocks."""
    G = int(sample_ids.shape[0])
    if not (0 <= rank < world_size and 0 <= microbatch < num_microbatches):
        raise ValueError("rank/microbatch out of range")
    if G % (world_size * num_microbatches):
        raise ValueError(
            f"global batch {G} is not divisible by world_size*microbatches = "
            f"{world_size}*{num_microbatches}"
        )
    per_rank = G // world_size
    b = per_rank // num_microbatches
    lo = rank * per_rank + microbatch * b
    return sample_ids[lo : lo + b]


class SequenceSourceProtocol(Protocol):
    """What the runtime consumes. Synthetic sources used in tests implement the same surface."""

    global_batch: int
    reader: SampleReader

    def batch_at(self, step: int) -> Batch: ...
    def next_batch(self) -> Batch: ...
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...


class _EpochStream:
    """Concatenated seeded permutations of ``range(n)``, one per epoch."""

    def __init__(self, n: int, seed: int, key: Sequence[int] = ()):
        if n <= 0:
            raise ValueError("empty dataset")
        self.n, self.seed, self.key = int(n), int(seed), tuple(int(k) for k in key)
        self._epoch = -1
        self._perm: np.ndarray | None = None

    def perm(self, epoch: int) -> np.ndarray:
        if epoch != self._epoch:
            ss = np.random.SeedSequence([self.seed, epoch, *self.key])
            self._perm = np.random.Generator(np.random.PCG64(ss)).permutation(self.n)
            self._epoch = epoch
        assert self._perm is not None
        return self._perm

    def take(self, epoch: int, position: int, count: int) -> tuple[np.ndarray, int, int]:
        out = []
        while count > 0:
            p = self.perm(epoch)
            k = min(count, self.n - position)
            out.append(p[position : position + k])
            position += k
            count -= k
            if position == self.n:
                epoch, position = epoch + 1, 0
        return (np.concatenate(out) if out else np.empty(0, dtype=np.int64)), epoch, position


class _Component:
    def __init__(self, dataset: SequenceDataset, seed: int, quota: int, key: Sequence[int]):
        self.dataset, self.quota = dataset, int(quota)
        self.stream = _EpochStream(dataset.n_sequences, seed, key)
        self.epoch = 0
        self.position = 0

    def ids_at(self, step: int) -> np.ndarray:
        epoch, pos = divmod(step * self.quota, self.stream.n)
        idx, _, _ = self.stream.take(epoch, pos, self.quota)
        return self.dataset._base_id + idx

    def advance(self) -> np.ndarray:
        idx, self.epoch, self.position = self.stream.take(self.epoch, self.position, self.quota)
        return self.dataset._base_id + idx

    def state(self) -> dict[str, Any]:
        d = self.dataset
        return {
            "epoch": self.epoch,
            "position": self.position,
            "n_sequences": d.n_sequences,
            "split": d.split,
            "domain_id": d.domain_id,
            "seq_len": d.seq_len,
            "quota": self.quota,
            "manifest_fingerprint": d.fingerprint,
        }

    def check(self, st: Mapping[str, Any], step: int) -> tuple[int, int]:
        """Validate a saved cursor against this component and ``step``; return (epoch, position).

        Nothing is modified, so a rejected state leaves the source exactly as it was.
        """
        d = self.dataset
        expect = {
            "n_sequences": d.n_sequences,
            "split": d.split,
            "domain_id": d.domain_id,
            "seq_len": d.seq_len,
            "quota": self.quota,
            "manifest_fingerprint": d.fingerprint,
        }
        for k, v in expect.items():
            if k not in st or st[k] != v:
                raise ValueError(f"cannot resume: state {k}={st.get(k)!r} but source has {v!r}")
        epoch, position = st["epoch"], st["position"]
        if not (isinstance(epoch, int) and isinstance(position, int)):
            raise ValueError("corrupt cursor in state")  # noqa: TRY004 - one error type for bad states
        if not (0 <= position < d.n_sequences and epoch >= 0):
            raise ValueError("corrupt cursor in state")
        if epoch * d.n_sequences + position != step * self.quota:
            raise ValueError(
                f"cannot resume: cursor (epoch {epoch}, position {position}) does not match "
                f"step {step} with {self.quota} sequences per step"
            )
        return epoch, position


def interleave_pattern(quotas: Sequence[int]) -> np.ndarray:
    """Component index for each slot of a global batch, spread as evenly as the quotas allow
    (largest deficit first, ties to the lower index): equal halves give 0,1,0,1,..."""
    G = sum(quotas)
    counts = [0] * len(quotas)
    out = np.empty(G, dtype=np.int64)
    for k in range(G):
        deficit = [q * (k + 1) / G - c for q, c in zip(quotas, counts, strict=True)]
        c = int(np.argmax(deficit))
        out[k] = c
        counts[c] += 1
    return out


class MixedSequenceSource:
    """Fixed per-domain quota of every global batch; each domain has its own cursor."""

    def __init__(
        self,
        components: Sequence[tuple[SequenceDataset, int]],
        *,
        seed: int,
        global_batch: int,
    ):
        quotas = [q for _, q in components]
        if sum(quotas) != global_batch or any(q <= 0 for q in quotas):
            raise ValueError(f"quotas {quotas} must be positive and sum to {global_batch}")
        keys = {(d.split, d.domain_id, d.seq_len) for d, _ in components}
        if len(keys) != len(components):
            raise ValueError("each component must be a distinct (split, domain, seq_len)")
        self.seed, self.global_batch, self.step = int(seed), int(global_batch), 0
        self._comps = [_Component(d, seed, q, key=(d.domain_id + 1,)) for d, q in components]
        self._pattern = interleave_pattern(quotas)
        self.reader = SampleReader([d for d, _ in components])

    def _assemble(self, parts: list[np.ndarray]) -> np.ndarray:
        out = np.empty(self.global_batch, dtype=np.int64)
        for c, ids in enumerate(parts):
            out[self._pattern == c] = ids
        return out

    def batch_at(self, step: int) -> Batch:
        return Batch(step, self._assemble([c.ids_at(step) for c in self._comps]))

    def next_batch(self) -> Batch:
        b = Batch(self.step, self._assemble([c.advance() for c in self._comps]))
        self.step += 1
        return b

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "mixed_sequence_source",
            "seed": self.seed,
            "global_batch": self.global_batch,
            "step": self.step,
            "components": [c.state() for c in self._comps],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("kind") != "mixed_sequence_source":
            raise ValueError("not a MixedSequenceSource state")
        if state["seed"] != self.seed or state["global_batch"] != self.global_batch:
            raise ValueError("cannot resume: seed or global batch differs")
        if len(state["components"]) != len(self._comps):
            raise ValueError("cannot resume: component count differs")
        step = state["step"]
        if not (isinstance(step, int) and step >= 0):
            raise ValueError("corrupt step in state")
        # validate everything first, commit only if every component accepts the state
        cursors = [
            c.check(st, step) for c, st in zip(self._comps, state["components"], strict=True)
        ]
        for c, (epoch, position) in zip(self._comps, cursors, strict=True):
            c.epoch, c.position = epoch, position
        self.step = step


class SequenceSource(MixedSequenceSource):
    """Single-domain source: global batch ``t`` = ``perm_epoch[(t*G) : (t+1)*G]`` of one dataset.

    The permutation of epoch ``e`` is ``PCG64(SeedSequence([seed, e])).permutation(n)``; a batch that
    crosses the epoch end continues with the next epoch's permutation (no sample is dropped).
    """

    def __init__(self, dataset: SequenceDataset, *, seed: int, global_batch: int):
        self.seed, self.global_batch, self.step = int(seed), int(global_batch), 0
        self._comps = [_Component(dataset, seed, global_batch, key=())]
        self._pattern = np.zeros(global_batch, dtype=np.int64)
        self.reader = SampleReader([dataset])
        self.dataset = dataset

    def state_dict(self) -> dict[str, Any]:
        d = super().state_dict()
        d["kind"] = "sequence_source"
        c = d["components"][0]
        d.update(
            epoch=c["epoch"], position=c["position"], manifest_fingerprint=c["manifest_fingerprint"]
        )
        return d

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("kind") != "sequence_source":
            raise ValueError("not a SequenceSource state")
        super_state = {**state, "kind": "mixed_sequence_source"}
        super().load_state_dict(super_state)


def fetch(
    source: SequenceSourceProtocol,
    batch: Batch,
    rank: int = 0,
    world_size: int = 1,
    microbatch: int = 0,
    num_microbatches: int = 1,
) -> dict[str, np.ndarray]:
    """Samples of ``(rank, microbatch)`` inside ``batch``."""
    return source.reader.read(batch.slice(rank, world_size, microbatch, num_microbatches))
