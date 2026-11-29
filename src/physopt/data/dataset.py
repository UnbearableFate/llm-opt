"""Read access to the packed token arrays: fixed-length sequences with the causal shift applied once."""

from __future__ import annotations

import json
import os
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from physopt.data.manifest import data_root, fingerprint, load_manifest, version_dir
from physopt.data.splits import (
    DOMAIN_IDS,
    SPLIT_CODES,
    decode_sample_id,
    hash63,
)

SAMPLE_FIELDS = ("input_ids", "targets", "loss_mask", "domain_id", "group_id", "sample_id")


class FinalTestAccessError(PermissionError):
    """Raised on any attempt to read the final test split without ``allow_final_test=True``."""


# --- events -------------------------------------------------------------------------------------

_event_sinks: list[Callable[[dict[str, Any]], None]] = []


def add_event_sink(sink: Callable[[dict[str, Any]], None]) -> None:
    """Register a callback (e.g. the Runner's ledger) that receives every data event."""
    _event_sinks.append(sink)


def remove_event_sink(sink: Callable[[dict[str, Any]], None]) -> None:
    _event_sinks.remove(sink)


class EventRecordError(RuntimeError):
    """An event that must be recorded could not be recorded anywhere."""


def emit_event(
    event: dict[str, Any],
    root: str | os.PathLike[str] | None = None,
    *,
    required: bool = False,
) -> dict[str, Any]:
    """Deliver ``event`` to the registered sinks and append it to ``<data root>/events.jsonl``.

    A recorder that fails is skipped with a warning as long as another one succeeded. With
    ``required=True`` it is an error (:class:`EventRecordError`) if *no* recorder succeeded.
    """
    event = {"time": time.time(), "pid": os.getpid(), **event}
    recorded, errors = 0, []
    for sink in _event_sinks:
        try:
            sink(event)
            recorded += 1
        except Exception as e:  # noqa: BLE001 - a broken sink must not hide the others
            errors.append(f"sink {sink!r}: {e}")
    try:
        path = data_root(root) / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")
        recorded += 1
    except OSError as e:
        errors.append(f"event log: {e}")
    if required and not recorded:
        raise EventRecordError(
            "could not record event " + event.get("event", "?") + ": " + "; ".join(errors)
        )
    for err in errors:
        warnings.warn(f"event recorder failed: {err}", stacklevel=2)
    return event


# --- dataset ------------------------------------------------------------------------------------


class SequenceDataset:
    """Sequences of one split × domain at one length ``L``.

    Sequence ``i`` is ``w = tokens[i*L : i*L + L + 1]`` with ``input_ids = w[:-1]``,
    ``targets = w[1:]`` (the one and only causal shift), ``loss_mask = 1``. Sequences are packed
    across document boundaries (EOS between documents); the unused tail is dropped.
    """

    def __init__(
        self,
        tokens: np.ndarray,
        offsets: np.ndarray,
        group_idx: np.ndarray,
        groups: Sequence[str],
        *,
        split: str,
        domain_id: int,
        seq_len: int,
        fingerprint: str,
        allow_final_test: bool = False,
        event_root: str | os.PathLike[str] | None = None,
        _access_recorded: bool = False,
    ):
        if split not in SPLIT_CODES:
            raise ValueError(f"unknown split {split!r}")
        if split == "test":
            if not allow_final_test:
                raise FinalTestAccessError(
                    "the final test split is closed; pass allow_final_test=True to read it "
                    "(the access is recorded as an event)"
                )
            if not _access_recorded:
                emit_event(
                    {
                        "event": "final_test_access",
                        "domain_id": int(domain_id),
                        "seq_len": int(seq_len),
                        "manifest_fingerprint": fingerprint,
                    },
                    event_root,
                    required=True,
                )
        self.tokens, self.offsets, self.group_idx = tokens, offsets, group_idx
        self.groups = list(groups)
        self.split, self.domain_id, self.seq_len = split, int(domain_id), int(seq_len)
        self.fingerprint = fingerprint
        self.n_tokens = int(tokens.shape[0])
        self.n_sequences = max(0, (self.n_tokens - 1) // self.seq_len)
        self._group_hash = np.array([hash63(g) for g in self.groups], dtype=np.int64)
        self._base_id = (SPLIT_CODES[split] << 56) | (self.domain_id << 48) | (self.seq_len << 32)

    @classmethod
    def open(
        cls,
        *,
        domain: str,
        split: str,
        seq_len: int,
        manifest: Mapping[str, Any] | str | os.PathLike[str] | None = None,
        data_root_dir: str | os.PathLike[str] | None = None,
        allow_final_test: bool = False,
        mmap: bool = True,
    ) -> SequenceDataset:
        if split == "test" and not allow_final_test:
            # refuse before any file (manifest included) is touched
            raise FinalTestAccessError(
                "the final test split is closed; pass allow_final_test=True to read it "
                "(the access is recorded as an event)"
            )
        m = manifest if isinstance(manifest, Mapping) else load_manifest(manifest)
        fp = fingerprint(dict(m))
        try:
            info = m["result"]["domains"][domain]["splits"][split]
        except KeyError as e:
            raise KeyError(f"manifest has no {domain}/{split}") from e
        base = version_dir(m, data_root_dir)
        if split == "test":
            # authorised: record the access *before* any token file is opened; fail if it cannot be
            emit_event(
                {
                    "event": "final_test_access",
                    "domain": domain,
                    "domain_id": DOMAIN_IDS[domain],
                    "seq_len": seq_len,
                    "manifest_fingerprint": fp,
                },
                data_root_dir,
                required=True,
            )
        mode = "r" if mmap else None
        tokens = np.load(base / info["files"]["tokens"]["path"], mmap_mode=mode, allow_pickle=False)
        offsets = np.load(base / info["files"]["offsets"]["path"], allow_pickle=False)
        group_idx = np.load(base / info["files"]["group_idx"]["path"], allow_pickle=False)
        groups = json.loads((base / info["files"]["groups"]["path"]).read_text(encoding="utf-8"))
        if tokens.shape[0] != info["n_tokens"]:
            raise ValueError(
                f"{domain}/{split}: {tokens.shape[0]} tokens on disk, manifest says {info['n_tokens']}"
            )
        return cls(
            tokens,
            offsets,
            group_idx,
            groups,
            split=split,
            domain_id=DOMAIN_IDS[domain],
            seq_len=seq_len,
            fingerprint=fp,
            allow_final_test=allow_final_test,
            event_root=data_root_dir,
            _access_recorded=True,
        )

    # -- access -------------------------------------------------------------------------------
    def __len__(self) -> int:
        return self.n_sequences

    def sample_id(self, index: int) -> int:
        if not 0 <= index < self.n_sequences:
            raise IndexError(index)
        return self._base_id + int(index)

    def read(self, indices: Sequence[int] | np.ndarray) -> dict[str, np.ndarray]:
        """Batch of samples (numpy): ``input_ids``/``targets`` int64 ``[b, L]``, ``loss_mask``
        float32 ``[b, L]`` (all ones), ``domain_id``/``group_id``/``sample_id`` int64 ``[b]``.

        ``group_id`` is the stable int63 hash of the group of the sequence's first token; a packed
        sequence can span several documents/groups (see :meth:`spanned_groups`).
        """
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        if idx.size and (idx.min() < 0 or idx.max() >= self.n_sequences):
            raise IndexError(f"sequence index out of range [0, {self.n_sequences})")
        L = self.seq_len
        starts = idx * L
        w = np.asarray(self.tokens[starts[:, None] + np.arange(L + 1)[None, :]], dtype=np.int64)
        doc = np.searchsorted(self.offsets, starts, side="right") - 1
        return {
            "input_ids": w[:, :-1].copy(),
            "targets": w[:, 1:].copy(),
            "loss_mask": np.ones((idx.size, L), dtype=np.float32),
            "domain_id": np.full(idx.size, self.domain_id, dtype=np.int64),
            "group_id": self._group_hash[self.group_idx[doc]],
            "sample_id": self._base_id + idx,
        }

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        out = self.read([index])
        return {k: v[0] for k, v in out.items()}

    def spanned_groups(self, index: int) -> list[str]:
        """group_id strings of every document the sequence touches (first to last token)."""
        a = index * self.seq_len
        first = int(np.searchsorted(self.offsets, a, side="right")) - 1
        last = int(np.searchsorted(self.offsets, a + self.seq_len, side="right")) - 1
        return [self.groups[int(self.group_idx[d])] for d in range(first, last + 1)]

    def documents(self) -> int:
        return int(self.offsets.shape[0] - 1)

    def eval_ids(self, k: int) -> np.ndarray:
        """Sample ids of the first ``k`` sequences in fixed (unshuffled) order."""
        if not 0 <= k <= self.n_sequences:
            raise ValueError(f"k={k} outside [0, {self.n_sequences}]")
        return self._base_id + np.arange(k, dtype=np.int64)


def iter_eval_batches(dataset: SequenceDataset, k: int, batch_size: int):
    """Yield the first ``k`` sequences of ``dataset`` in order, ``batch_size`` at a time."""
    if not 0 <= k <= dataset.n_sequences:
        raise ValueError(f"k={k} outside [0, {dataset.n_sequences}]")
    for start in range(0, k, batch_size):
        yield dataset.read(np.arange(start, min(k, start + batch_size)))


class SampleReader:
    """Materialises samples from sample ids; knows the datasets a source draws from."""

    def __init__(self, datasets: Sequence[SequenceDataset]):
        self._by_key = {(d.split, d.domain_id, d.seq_len): d for d in datasets}

    def read(self, sample_ids: Sequence[int] | np.ndarray) -> dict[str, np.ndarray]:
        ids = np.asarray(sample_ids, dtype=np.int64).reshape(-1)
        decoded = [decode_sample_id(int(s)) for s in ids]
        keys = [(sp, dom, L) for sp, dom, L, _ in decoded]
        if len(set(keys)) == 1:
            return self._by_key[keys[0]].read([i for *_, i in decoded])
        parts: dict[str, list[np.ndarray]] = {k: [None] * len(ids) for k in SAMPLE_FIELDS}  # type: ignore
        for key in dict.fromkeys(keys):
            pos = [p for p, k in enumerate(keys) if k == key]
            chunk = self._by_key[key].read([decoded[p][3] for p in pos])
            for name in SAMPLE_FIELDS:
                for j, p in enumerate(pos):
                    parts[name][p] = chunk[name][j]
        return {name: np.stack(rows) for name, rows in parts.items()}


def to_torch(sample: Mapping[str, np.ndarray], device: Any = None) -> dict[str, Any]:
    """numpy sample dict -> torch tensors (same dtypes)."""
    import torch

    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in sample.items()}
