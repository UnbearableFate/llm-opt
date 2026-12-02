"""Independent endpoint samples from the actual projected SGD recurrence."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .stationary import Cell


@dataclass(frozen=True)
class Sample:
    seed: int
    pairs: int
    steps: int
    mean: float
    mean_se: float
    mean_initialization_bound: float
    second_moment: float
    second_moment_se: float
    second_moment_initialization_bound: float
    boundary_mass_left: float
    boundary_mass_right: float
    seconds: float


def sample(cell: Cell, pairs: int, seed: int, steps: int | None = None) -> Sample:
    """Pair opposite noise within each pair and keep just its two endpoints."""
    if pairs < 2 or seed < 0 or (steps is not None and steps < 1):
        raise ValueError("require at least two sample pairs, a nonnegative seed and steps >= 1")
    start = time.perf_counter()
    log_q = math.log1p(-cell.gap)
    if steps is None:
        # Bound the initialization error relative to a typical state scale.
        steps = (
            max(1, math.ceil(math.log(1e-5 * (cell.harmonic_sd / cell.radius)) / log_q))
            if cell.sigma
            else 1
        )

    rng = np.random.default_rng(seed)
    states = np.zeros((2, pairs))
    noises = np.empty_like(states)
    for _ in range(steps):
        rng.standard_normal(out=noises[0])
        noises[1] = -noises[0]
        gradient = states + 0.5 * cell.g * np.square(states) + cell.sigma * noises
        np.clip(states - cell.eta * gradient, -cell.radius, cell.radius, out=states)

    # Pairs, rather than individual endpoints or trajectory steps, are iid.
    pair_means = states.mean(axis=0)
    pair_seconds = np.square(states).mean(axis=0)
    burn_bound = cell.radius * math.exp(steps * log_q) if cell.sigma else 0.0
    return Sample(
        seed=seed,
        pairs=pairs,
        steps=steps,
        mean=float(pair_means.mean()),
        mean_se=float(pair_means.std(ddof=1) / math.sqrt(pairs)),
        mean_initialization_bound=burn_bound,
        second_moment=float(pair_seconds.mean()),
        second_moment_se=float(pair_seconds.std(ddof=1) / math.sqrt(pairs)),
        second_moment_initialization_bound=2 * cell.radius * burn_bound,
        boundary_mass_left=float(np.mean(states == -cell.radius)),
        boundary_mass_right=float(np.mean(states == cell.radius)),
        seconds=time.perf_counter() - start,
    )
