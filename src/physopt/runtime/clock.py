"""Clocks, schedule, cost counters, timers and RNG capture.

The :class:`Clock` holds the *real* training clocks (H00 section 6.1/6.2). Only the Runner mutates
it. ``committed_main_tokens`` is the one the LR schedule is a function of.
"""

from __future__ import annotations

import hashlib
import math
import random
import resource
import time
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
import torch


@dataclass
class Clock:
    successful_steps: int = 0  # accepted optimizer steps
    consumed_tokens: int = 0  # valid tokens read by real steps, accepted or rejected
    committed_main_tokens: int = 0  # valid tokens of accepted steps: the LR clock
    rejected_steps: int = 0
    shadow_steps: int = 0
    macro_steps: int = 0
    param_version: int = 0  # +1 per committed parameter change (optimizer step or macro step)
    cumulative_decay: float = 0.0  # sum of lr * weight_decay over accepted steps (per group 0)

    INT_FIELDS = (
        "successful_steps",
        "consumed_tokens",
        "committed_main_tokens",
        "rejected_steps",
        "shadow_steps",
        "macro_steps",
        "param_version",
    )

    def as_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def load_dict(self, d: dict[str, Any]) -> None:
        for f in fields(self):
            setattr(self, f.name, type(getattr(self, f.name))(d[f.name]))

    def to_tensors(self) -> dict[str, torch.Tensor]:
        out = {k: torch.tensor(getattr(self, k), dtype=torch.int64) for k in self.INT_FIELDS}
        out["cumulative_decay"] = torch.tensor(self.cumulative_decay, dtype=torch.float64)
        return out

    def load_tensors(self, t: dict[str, torch.Tensor]) -> None:
        for k in self.INT_FIELDS:
            setattr(self, k, int(t[k].item()))
        self.cumulative_decay = float(t["cumulative_decay"].item())


@dataclass(frozen=True)
class CosineSchedule:
    """Linear warmup over the first ``warmup_fraction`` of the target tokens, then cosine to
    ``min_ratio * base_lr``. A pure function of ``committed_main_tokens`` (the very first step of
    a run therefore has LR 0, as in the usual token-linear warmup)."""

    base_lr: float
    target_tokens: int
    warmup_fraction: float = 0.02
    min_ratio: float = 0.1

    def lr(self, committed_main_tokens: int) -> float:
        t = float(committed_main_tokens)
        target = float(self.target_tokens)
        warm = self.warmup_fraction * target
        if warm > 0 and t < warm:
            return self.base_lr * t / warm
        span = max(target - warm, 1.0)
        progress = min(max((t - warm) / span, 0.0), 1.0)
        floor = self.min_ratio
        return self.base_lr * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))

    def to_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "base_lr": torch.tensor(self.base_lr, dtype=torch.float64),
            "target_tokens": torch.tensor(self.target_tokens, dtype=torch.int64),
            "warmup_fraction": torch.tensor(self.warmup_fraction, dtype=torch.float64),
            "min_ratio": torch.tensor(self.min_ratio, dtype=torch.float64),
        }

    @classmethod
    def from_tensors(cls, t: dict[str, torch.Tensor]) -> CosineSchedule:
        return cls(
            float(t["base_lr"].item()),
            int(t["target_tokens"].item()),
            float(t["warmup_fraction"].item()),
            float(t["min_ratio"].item()),
        )


@dataclass
class CostCounters:
    """Work done, including work that is rolled back (shadow steps) and rejected steps."""

    forward_passes: int = 0  # microbatch forwards
    backward_passes: int = 0
    microbatches: int = 0
    dummy_microbatches: int = 0
    forward_tokens: int = 0  # valid tokens pushed through forward/backward (local rank)
    shadow_tokens: int = 0  # the part of forward_tokens done inside shadow()
    shadow_microbatches: int = 0
    time_s: dict[str, float] = field(default_factory=dict)

    def add_time(self, segment: str, seconds: float) -> None:
        self.time_s[segment] = self.time_s.get(segment, 0.0) + seconds


class Timer:
    """Interval timer. CUDA is synchronised at every interval boundary so asynchronous kernel
    launches are not mistaken for finished work (H00 section 7.3)."""

    def __init__(self, device: torch.device | str, enabled: bool = True) -> None:
        self.cuda = torch.device(device).type == "cuda"
        self.enabled = enabled
        self._mark = self._now()

    def _now(self) -> float:
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def reset(self) -> None:
        if self.enabled:
            self._mark = self._now()

    def lap(self) -> float:
        if not self.enabled:
            return 0.0
        now = self._now()
        dt = now - self._mark
        self._mark = now
        return dt


def cpu_peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024  # KiB on Linux


def cuda_peaks(device: torch.device | str) -> dict[str, int]:
    d = torch.device(device)
    if d.type != "cuda":
        return {"max_allocated": 0, "max_reserved": 0}
    return {
        "max_allocated": int(torch.cuda.max_memory_allocated(d)),
        "max_reserved": int(torch.cuda.max_memory_reserved(d)),
    }


# ---------------------------------------------------------------------------------------------
# RNG
# ---------------------------------------------------------------------------------------------
def capture_rng(device: torch.device | str = "cpu") -> dict[str, Any]:
    """python / numpy / torch CPU / torch CUDA (the rank's own device) generator states."""
    d = torch.device(device)
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(d) if d.type == "cuda" else None,
    }


def restore_rng(state: dict[str, Any], device: torch.device | str = "cpu") -> None:
    d = torch.device(device)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state.get("torch_cuda") is not None and d.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], d)


def rng_digests(state: dict[str, Any]) -> dict[str, str]:
    """Hex digest of every generator state, for equality checks and the manifest."""
    py = repr(state["python"]).encode()
    npy = state["numpy"]
    npy_bytes = repr((npy[0], npy[2], npy[3], npy[4])).encode() + np.asarray(npy[1]).tobytes()
    out = {
        "python": hashlib.blake2b(py, digest_size=16).hexdigest(),
        "numpy": hashlib.blake2b(npy_bytes, digest_size=16).hexdigest(),
        "torch_cpu": hashlib.blake2b(
            state["torch_cpu"].numpy().tobytes(), digest_size=16
        ).hexdigest(),
    }
    cuda = state.get("torch_cuda")
    out["torch_cuda"] = (
        hashlib.blake2b(cuda.numpy().tobytes(), digest_size=16).hexdigest()
        if cuda is not None
        else ""
    )
    return out
