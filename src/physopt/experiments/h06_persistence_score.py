"""H06-C development scoring, with packed targets attributed to their document group."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from physopt.data.dataset import SequenceDataset, iter_eval_batches
from physopt.experiments.h06_p1 import log_eval
from physopt.experiments.h06_p1_runner import digest
from physopt.experiments.runspec import RunSpec
from physopt.models.spec import ModelMode, model_mode
from physopt.runtime.runner import Runner, masked_sum, token_nll

DOMAINS = ("text", "code")
WEIGHTS = (0.2, 0.8)
DRAWS = 10_000
SEED = 91
GUARD = 0.00002


def target_group_indices(dataset: SequenceDataset, indices: np.ndarray) -> np.ndarray:
    positions = indices[:, None] * dataset.seq_len + np.arange(1, dataset.seq_len + 1)
    docs = np.searchsorted(dataset.offsets, positions, side="right") - 1
    return dataset.group_idx[docs]


class DevScorer:
    def __init__(self, spec: RunSpec, rows: tuple[int, int], out: Path) -> None:
        self.datasets = [
            SequenceDataset.open(
                domain=domain,
                split="dev",
                seq_len=spec.data.sequence_length,
                manifest=spec.data.manifest,
            )
            for domain in DOMAINS
        ]
        self.rows = rows
        self.microbatch = spec.runtime.microbatch_size
        self.out = out
        if any(not 0 < n <= len(d) for d, n in zip(self.datasets, rows, strict=True)):
            raise ValueError("development data cannot provide the requested rows")

    @torch.no_grad()
    def __call__(self, runner: Runner, arm: str, step: int, charge) -> dict:
        model = runner.adapter.logits_module()
        device = runner.env.device
        was_training = runner.adapter.model.training
        runner.adapter.model.eval()
        scores = {}
        try:
            with model_mode(ModelMode.EVAL):
                for domain, dataset, n in zip(DOMAINS, self.datasets, self.rows, strict=True):
                    sums = np.zeros(len(dataset.groups), dtype=np.float64)
                    counts = np.zeros(len(dataset.groups), dtype=np.int64)
                    original_sum, offset, tokens = 0.0, 0, 0
                    for batch in iter_eval_batches(dataset, n, self.microbatch):
                        mask = batch["loss_mask"] > 0
                        size = int(mask.sum())
                        charge(size)
                        stop = offset + len(mask)
                        assigned = target_group_indices(dataset, np.arange(offset, stop))[mask]
                        x = torch.from_numpy(batch["input_ids"]).to(device, dtype=torch.long)
                        y = torch.from_numpy(batch["targets"]).to(device, dtype=torch.long)
                        with runner._autocast():
                            logits = model(x)
                        nll = token_nll(logits, y)
                        del logits
                        original_sum += float(masked_sum(nll, torch.from_numpy(mask).to(device)))
                        sums += np.bincount(
                            assigned,
                            weights=nll.cpu().numpy()[mask],
                            minlength=len(sums),
                        )
                        counts += np.bincount(assigned, minlength=len(counts))
                        offset, tokens = stop, tokens + size
                    groups = {
                        dataset.groups[i]: [float(sums[i]), int(counts[i])]
                        for i in np.flatnonzero(counts)
                    }
                    grouped_sum = float(sums.sum())
                    if (
                        offset != n
                        or tokens != n * dataset.seq_len
                        or sum(x[1] for x in groups.values()) != tokens
                        or not math.isclose(
                            grouped_sum, original_sum, abs_tol=1e-6 * tokens, rel_tol=0
                        )
                    ):
                        raise ValueError(
                            f"{arm} step {step} {domain}: grouped scoring audit failed"
                        )
                    scores[domain] = {
                        "rows": n,
                        "tokens": tokens,
                        "nll_sum": original_sum,
                        "mean_nll": original_sum / tokens,
                        "group_nll_sum": grouped_sum,
                        "sum_delta": grouped_sum - original_sum,
                        "groups": groups,
                        "input_digest": digest(
                            {
                                "data": dataset.fingerprint,
                                "sample_ids": dataset.eval_ids(n).tolist(),
                                "microbatch_size": self.microbatch,
                            }
                        ),
                    }
                    log_eval(
                        self.out, {"arm": arm, "step": step, "domain": domain, **scores[domain]}
                    )
        finally:
            runner.adapter.model.train(was_training)
        return scores


def weighted_mean(scores: dict) -> float:
    return sum(w * scores[d]["mean_nll"] for d, w in zip(DOMAINS, WEIGHTS, strict=True))


def paired_interval(slow: dict, fast: dict, *, bootstrap: bool = True) -> dict:
    rng = np.random.Generator(np.random.PCG64(SEED))
    interval_draws = np.zeros(DRAWS)
    diagnostics = {}
    for domain, w in zip(DOMAINS, WEIGHTS, strict=True):
        a, b = slow[domain], fast[domain]
        names = sorted(a["groups"])
        if (
            not names
            or a["groups"].keys() != b["groups"].keys()
            or (a["input_digest"], a["tokens"]) != (b["input_digest"], b["tokens"])
        ):
            raise ValueError(f"{domain}: evaluation inputs or groups differ")
        a_sums, counts = np.array([a["groups"][k] for k in names], dtype=np.float64).T
        b_sums, other_counts = np.array([b["groups"][k] for k in names], dtype=np.float64).T
        if (
            not np.array_equal(counts, other_counts)
            or np.any(counts <= 0)
            or counts.sum() != a["tokens"]
        ):
            raise ValueError(f"{domain}: group token counts differ")
        if bootstrap:
            delta = b_sums - a_sums
            for start in range(0, DRAWS, 256):
                size = min(256, DRAWS - start)
                selection = rng.integers(0, len(names), (size, len(names)))
                interval_draws[start : start + size] += (
                    w * delta[selection].sum(axis=1) / counts[selection].sum(axis=1)
                )
        diagnostics[domain] = {
            "groups": len(names),
            "max_group_token_share": float(counts.max() / counts.sum()),
        }
    result = {
        "fast_minus_slow": weighted_mean(fast) - weighted_mean(slow),
        "domains": diagnostics,
    }
    if bootstrap:
        result.update(
            interval=np.quantile(interval_draws, (0.025, 0.975)).tolist(),
            draws=DRAWS,
            pcg64_seed=SEED,
        )
    return result
