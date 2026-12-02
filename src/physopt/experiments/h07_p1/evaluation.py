"""Per-sequence dev evaluation: ``Runner.evaluate`` with one NLL sum and token count per sequence.

The forward pass is ``Runner.evaluate``'s own: the same microbatch slicing (``Runner._local_slots``),
EVAL mode, autocast, ``current_microbatch`` binding, FP32-or-better ``token_nll`` and masked sum.
What differs is only the bookkeeping: the NLL of each sequence is summed separately (FP64 over
its FP32 per-token values) and the microbatch sum that ``Runner.evaluate`` would add up is
recorded too (``runner_style_sum``), so ``sum(runner_style_sum over microbatches)`` is bitwise
the Runner's ``loss_sum``. Results are deterministic whenever the model forward is (the run's
``deterministic: true``): the arrays of two evaluations at one state are identical.

Samples come from the data's own dev split (``SequenceDataset``), not from the training source:
the dev split is never part of a stream, and the Runner's training source cannot read it.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from physopt.data.dataset import SequenceDataset
from physopt.data.splits import decode_sample_id
from physopt.models.spec import ModelMode, model_mode
from physopt.runtime.checkpoint import file_digest
from physopt.runtime.data import MicroBatch, Sample, collate
from physopt.runtime.runner import Runner, masked_sum, token_nll


class DevSource:
    """Read access to every sequence of one dev split, in the ``SequenceSource`` shape that
    ``Runner`` reads samples through (``get`` and ``sequence_length``)."""

    def __init__(self, dataset: SequenceDataset, limit: int | None = None) -> None:
        if dataset.split == "test":
            raise ValueError("the final test split is closed")
        self.dataset = dataset
        self.sequence_length = int(dataset.seq_len)
        self.limit = limit  # evaluate only the first `limit` sequences (smoke tests); None = all

    @classmethod
    def open(
        cls,
        manifest: str | Path,
        *,
        domain: str = "text",
        split: str = "dev",
        sequence_length: int = 1024,
        limit: int | None = None,
    ) -> DevSource:
        dataset = SequenceDataset.open(
            domain=domain, split=split, seq_len=sequence_length, manifest=str(manifest)
        )
        return cls(dataset, limit)

    def ids(self) -> list[int]:
        """Sample ids of every sequence (the first ``limit`` if a limit was given), unshuffled."""
        n = len(self.dataset) if self.limit is None else min(self.limit, len(self.dataset))
        return [int(i) for i in self.dataset.eval_ids(n)]

    def get(self, sample_id: int) -> Sample:
        split, domain, length, index = decode_sample_id(int(sample_id))
        if (split, domain, length) != (
            self.dataset.split,
            self.dataset.domain_id,
            self.dataset.seq_len,
        ):
            raise KeyError(f"sample id {sample_id} is not in this dev split")
        row = self.dataset.read([index])
        return Sample(
            input_ids=torch.from_numpy(row["input_ids"][0].copy()),
            targets=torch.from_numpy(row["targets"][0].copy()),
            loss_mask=torch.from_numpy(row["loss_mask"][0].copy()),
            domain_id=int(row["domain_id"][0]),
            group_id=int(row["group_id"][0]),
            sample_id=int(row["sample_id"][0]),
        )

    def fingerprint(self) -> str:
        return f"{self.dataset.fingerprint}:{self.dataset.split}:{self.dataset.seq_len}"


@dataclass
class PerSequenceEval:
    sample_ids: np.ndarray  # int64 (N,)
    nll_sum: np.ndarray  # float64 (N,)
    n_tokens: np.ndarray  # int64 (N,)
    runner_style_sum: (
        float  # what Runner.evaluate returns as loss_sum (FP32 microbatch sums, FP64 total)
    )
    seconds: float
    forward_passes: int

    @property
    def total_nll(self) -> float:
        return float(self.nll_sum.sum())

    @property
    def total_tokens(self) -> int:
        return int(self.n_tokens.sum())

    @property
    def mean_nll(self) -> float:
        return self.total_nll / self.total_tokens if self.total_tokens else float("nan")

    def save(self, path: Path, **meta: Any) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        with open(tmp, "wb") as f:
            np.savez(
                f,
                sample_ids=self.sample_ids,
                nll_sum=self.nll_sum,
                n_tokens=self.n_tokens,
                runner_style_sum=np.float64(self.runner_style_sum),
                **{k: np.asarray(v) for k, v in meta.items()},
            )
        tmp.replace(path)
        return file_digest(path)


def load_eval(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@torch.no_grad()
def evaluate_per_sequence(
    runner: Runner, source: DevSource, ids: Sequence[int] | None = None
) -> PerSequenceEval:
    """Evaluate ``ids`` (default: every dev sequence). No clock, cursor or optimizer change."""
    ids = list(source.ids() if ids is None else ids)
    if not ids:
        raise ValueError("no sequences to evaluate")
    device = runner.env.device
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    _, slots = runner._local_slots(ids)
    length = source.sequence_length
    order: list[int] = []
    sums: list[np.ndarray] = []
    counts: list[np.ndarray] = []
    runner_style = 0.0
    passes = 0
    was_training = runner.adapter.model.training
    runner.adapter.model.eval()
    try:
        with model_mode(ModelMode.EVAL):
            for slot in slots:
                batch: MicroBatch = collate([source.get(i) for i in slot], length).to(device)
                if batch.n_tokens == 0:
                    continue
                runner.current_microbatch = batch
                try:
                    with runner._autocast():
                        logits = runner._raw_fwd(batch.input_ids)
                finally:
                    runner.current_microbatch = None
                nll = token_nll(logits, batch.targets)
                masked = torch.where(batch.loss_mask > 0, nll, torch.zeros_like(nll))
                runner_style += float(masked_sum(nll, batch.loss_mask))
                sums.append(masked.to(torch.float64).sum(dim=1).cpu().numpy())
                counts.append((batch.loss_mask > 0).sum(dim=1).cpu().numpy().astype(np.int64))
                order.extend(batch.sample_ids)
                passes += 1
                del logits, nll, masked
    finally:
        runner.adapter.model.train(was_training)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return PerSequenceEval(
        np.asarray(order, dtype=np.int64),
        np.concatenate(sums),
        np.concatenate(counts),
        runner_style,
        time.perf_counter() - t0,
        passes,
    )


@contextlib.contextmanager
def dev_source_bound(runner: Runner, source: DevSource) -> Iterator[None]:
    """Temporarily let the Runner read dev sequences (to run ``Runner.evaluate`` itself on them).

    The training cursor is not touched: only ``Runner.source`` is swapped for ``get`` and
    ``sequence_length``, and restored on exit."""
    original = runner.source
    runner.source = source  # type: ignore[assignment]
    try:
        yield
    finally:
        runner.source = original


def runner_evaluate(runner: Runner, source: DevSource, ids: Sequence[int] | None = None):
    """``Runner.evaluate`` itself over the dev ids (the reference for the per-sequence totals)."""
    with dev_source_bound(runner, source):
        return runner.evaluate(list(source.ids() if ids is None else ids))
