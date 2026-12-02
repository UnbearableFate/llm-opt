"""Synthetic population, feature-only schedules, and residual randomization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np


@dataclass(frozen=True)
class Cell:
    seed: int
    dimension: int = 16
    condition_number: float = 100.0
    r2: float = 0.1
    curvature_contrast: float = 0.0
    gradient_scale: float = 1.0
    residual_law: str = "fixed-buffer-mean"
    buffers: int = 1
    batches_per_buffer: int = 256
    batch_size: int = 8
    optimizer: str = "momentum"
    learning_rate: float | None = None
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    initial_displacement: float = 0.0
    probe_displacement: float = 0.0
    band_periods: tuple[float, float] = (16.0, 128.0)
    predictor_replicates: int = 16
    outcome_replicates: int = 16

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in (
            "dimension",
            "buffers",
            "batches_per_buffer",
            "batch_size",
            "predictor_replicates",
            "outcome_replicates",
        ):
            value = getattr(self, name)
            minimum = 2 if name.endswith("replicates") else 1
            if not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        for name in (
            "condition_number",
            "r2",
            "curvature_contrast",
            "gradient_scale",
            "beta1",
            "beta2",
            "epsilon",
            "initial_displacement",
            "probe_displacement",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.condition_number < 1 or (self.dimension == 1 and self.condition_number != 1):
            raise ValueError("condition_number must be at least 1 (exactly 1 in one dimension)")
        if not 0 <= self.r2 <= 1 or not 0 <= self.curvature_contrast < 1:
            raise ValueError("r2 must be in [0, 1] and curvature_contrast in [0, 1)")
        if self.gradient_scale < 0 or self.epsilon <= 0:
            raise ValueError("gradient_scale must be nonnegative and epsilon positive")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        if self.optimizer not in ("momentum", "adam"):
            raise ValueError("optimizer must be momentum or adam")
        if self.residual_law not in ("fixed-buffer-mean", "iid"):
            raise ValueError("residual_law must be fixed-buffer-mean or iid")
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("learning_rate must be finite and positive")
        low, high = self.band_periods
        if not 2 <= low <= high <= self.batches_per_buffer:
            raise ValueError("band periods must be ordered within [2, batches_per_buffer]")
        if not self.band_bins.size:
            raise ValueError("band periods contain no nonzero Fourier bin")

    @property
    def band_bins(self) -> np.ndarray:
        bins = np.arange(1, self.batches_per_buffer // 2 + 1)
        periods = self.batches_per_buffer / bins
        low, high = self.band_periods
        return bins[(periods >= low) & (periods <= high)]

    @property
    def step_size(self) -> float:
        if self.learning_rate is not None:
            return self.learning_rate
        return 0.5 / self.condition_number if self.optimizer == "momentum" else 0.01

    @property
    def examples_per_buffer(self) -> int:
        return self.batches_per_buffer * self.batch_size

    @property
    def feature_scale(self) -> float:
        return self.gradient_scale * math.sqrt(self.r2)

    @property
    def residual_scale(self) -> float:
        return self.gradient_scale * math.sqrt(1 - self.r2)

    @property
    def curvature(self) -> np.ndarray:
        return np.geomspace(1, self.condition_number, self.dimension)


class Stream(IntEnum):
    FEATURES = 1
    FIXED_BATCHES = 2
    MATCHED_RANDOM_ORDER = 3
    TIE_ORDER = 4
    SHUFFLED_FEATURES = 5
    STRATIFIED_BATCHES = 6
    ORDINARY_RANDOM_BATCHES = 7
    PREDICTOR_RESIDUALS = 8
    OUTCOME_RESIDUALS = 9


def rng(cell: Cell, stream: Stream, replicate: int = 0) -> np.random.Generator:
    seed = np.random.SeedSequence(cell.seed, spawn_key=(int(stream), replicate))
    return np.random.Generator(np.random.PCG64(seed))


@dataclass(frozen=True)
class Layout:
    kind: str
    members: np.ndarray  # [buffer, batch, example], in canonical within-batch ID order
    feature_sums: np.ndarray  # [buffer, batch], one sum of signed cluster labels per batch


@dataclass(frozen=True)
class Schedule:
    layout: Layout
    order: np.ndarray  # [buffer, time], indexing its layout's batch axis


@dataclass(frozen=True)
class Instance:
    labels: np.ndarray  # indexed by example ID, signed cluster feature
    schedules: dict[str, Schedule]


def _readonly(values: np.ndarray) -> np.ndarray:
    values.setflags(write=False)
    return values


def imbalance_order(
    feature_sums: np.ndarray, tie_order: np.ndarray, *, red: bool = False
) -> np.ndarray:
    """Greedily minimize (blue) or maximize (red) the absolute cumulative imbalance."""
    count = len(feature_sums)
    # Center on the buffer mean. Scaling by count keeps exact integer ties.
    centered = count * feature_sums - feature_sums.sum()
    remaining = tie_order.copy()
    selected = np.empty(count, dtype=np.int64)
    imbalance = 0
    for t in range(count):
        scores = np.abs(imbalance + centered[remaining])
        index = np.argmax(scores) if red else np.argmin(scores)
        batch = remaining[index]
        selected[t] = batch
        imbalance += centered[batch]
        remaining = np.delete(remaining, index)
    return selected


def make_instance(cell: Cell) -> Instance:
    """Build all six schedules without constructing or seeing any residual values."""
    n = cell.examples_per_buffer
    labels = _readonly(2 * rng(cell, Stream.FEATURES).integers(0, 2, cell.buffers * n) - 1)
    fixed_rng = rng(cell, Stream.FIXED_BATCHES)
    order_rng = rng(cell, Stream.MATCHED_RANDOM_ORDER)
    tie_rng = rng(cell, Stream.TIE_ORDER)
    shuffle_rng = rng(cell, Stream.SHUFFLED_FEATURES)
    stratified_rng = rng(cell, Stream.STRATIFIED_BATCHES)
    ordinary_rng = rng(cell, Stream.ORDINARY_RANDOM_BATCHES)

    steps = cell.batches_per_buffer
    layouts = {"fixed": [], "stratified": [], "ordinary_random": []}
    orders = {"blue": [], "same_batch_random": [], "red": [], "shuffled_feature_blue": []}
    for window in range(cell.buffers):
        ids = np.arange(window * n, (window + 1) * n)
        fixed = fixed_rng.permutation(ids).reshape(steps, cell.batch_size)
        layouts["fixed"].append(fixed)
        sums = labels[fixed].sum(axis=1)
        ties = tie_rng.permutation(steps)
        orders["blue"].append(imbalance_order(sums, ties))
        orders["red"].append(imbalance_order(sums, ties, red=True))
        orders["same_batch_random"].append(order_rng.permutation(steps))
        orders["shuffled_feature_blue"].append(imbalance_order(shuffle_rng.permutation(sums), ties))

        shuffled_ids = stratified_rng.permutation(ids)
        # Randomize within each cluster, then place contiguous runs round robin across batches.
        clustered = shuffled_ids[np.argsort(labels[shuffled_ids], kind="stable")]
        stratified = clustered.reshape(cell.batch_size, steps).T
        layouts["stratified"].append(stratified[stratified_rng.permutation(steps)])
        layouts["ordinary_random"].append(
            ordinary_rng.permutation(ids).reshape(steps, cell.batch_size)
        )

    by_kind = {}
    for kind, batches in layouts.items():
        members = _readonly(np.sort(np.asarray(batches), axis=-1))
        by_kind[kind] = Layout(kind, members, _readonly(labels[members].sum(axis=-1)))
    schedules = {
        name: Schedule(by_kind["fixed"], _readonly(np.asarray(order)))
        for name, order in orders.items()
    }
    natural_order = _readonly(np.tile(np.arange(steps), (cell.buffers, 1)))
    for kind in ("stratified", "ordinary_random"):
        schedules[kind] = Schedule(by_kind[kind], natural_order)
    return Instance(labels, schedules)


def draw_residuals(cell: Cell, stream: Stream, replicate: int) -> np.ndarray:
    """Draw a fresh example field, shared by arms but independent of the instance features."""
    if stream not in (Stream.PREDICTOR_RESIDUALS, Stream.OUTCOME_RESIDUALS):
        raise ValueError("residuals require a predictor or outcome stream")
    n = cell.examples_per_buffer
    residuals = rng(cell, stream, replicate).standard_normal((cell.buffers, n, cell.dimension))
    if cell.residual_law == "fixed-buffer-mean":
        residuals -= residuals.mean(axis=1, keepdims=True)
        residuals *= math.sqrt(n / (n - 1))
    return residuals.reshape(-1, cell.dimension) * cell.residual_scale
