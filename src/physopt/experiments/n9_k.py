"""N9-K synthetic online SGD and fixed-window specialization measurements."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field
from math import isfinite, sqrt
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

Initialization = Literal["near_symmetric", "specialized"]


def _jittered(
    rng: np.random.Generator,
    reference: np.ndarray,
    shared: np.ndarray,
    mode: Initialization,
    jitter: float,
) -> np.ndarray:
    if not isfinite(jitter) or jitter < 0:
        raise ValueError("jitter must be finite and nonnegative")
    if mode == "near_symmetric" and jitter > 0:
        start = shared
    elif mode == "specialized":
        start = reference
    else:
        raise ValueError("use 'specialized' or 'near_symmetric' with positive jitter")
    return start + rng.standard_normal(reference.shape) * (jitter / sqrt(reference.shape[1]))


def _unit_rows(rows: np.ndarray, norms: np.ndarray) -> np.ndarray:
    return np.divide(rows, norms[:, None], out=np.zeros_like(rows), where=norms[:, None] > 0)


@dataclass(frozen=True)
class Committee:
    """K student tanh units and K unit coordinate-vector teachers in R^N.

    Inputs are N(0, I_N). Readout is sum(tanh(w_i @ x)) / sqrt(K) and the
    observed target adds N(0, output_noise**2). Eta multiplies the gradient of
    half the squared error for one sample, with no further rescaling by N or K.
    """

    k: int
    n: int
    output_noise: float = 0.1
    _scale: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not 1 <= self.k <= self.n:
            raise ValueError("require 1 <= K <= N")
        if not isfinite(self.output_noise) or self.output_noise < 0:
            raise ValueError("output_noise must be finite and nonnegative")
        object.__setattr__(self, "_scale", 1 / sqrt(self.k))

    @property
    def shape(self) -> tuple[int, int]:
        return self.k, self.n

    def initialize(
        self, rng: np.random.Generator, mode: Initialization, jitter: float
    ) -> np.ndarray:
        shared = rng.standard_normal(self.n)
        shared /= np.linalg.norm(shared)
        return _jittered(rng, np.eye(*self.shape), shared, mode, jitter)

    def teacher(self, x: np.ndarray) -> np.ndarray:
        return self._scale * np.tanh(x[..., : self.k]).sum(axis=-1)

    def predict(self, weights: np.ndarray, x: np.ndarray) -> np.ndarray:
        return self._scale * np.tanh(x @ weights.T).sum(axis=-1)

    def sample(self, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        x = rng.standard_normal(self.n)
        y = self.teacher(x) + self.output_noise * rng.standard_normal()
        return x, float(y)

    def gradient(self, weights: np.ndarray, x: np.ndarray, y: float) -> np.ndarray:
        hidden = np.tanh(weights @ x)
        residual = self._scale * hidden.sum() - y
        slopes = (self._scale * residual) * (1 - hidden**2)
        return slopes[:, None] * x

    def step(self, weights: np.ndarray, rng: np.random.Generator, eta: float) -> None:
        x, y = self.sample(rng)
        if eta:
            weights -= eta * self.gradient(weights, x, y)

    def evaluation_inputs(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.standard_normal((size, self.n))

    def generalization_error(self, weights: np.ndarray, x: np.ndarray) -> float:
        return float(np.mean((self.predict(weights, x) - self.teacher(x)) ** 2))

    def _measure(
        self, weights: np.ndarray, norms: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cosine = _unit_rows(weights, norms)[:, : self.k]
        return cosine, cosine, cosine > 0.5, cosine


@dataclass(frozen=True)
class GaussianMixture:
    """K equiprobable isotropic components at centered simplex vertices in R^K.

    Center separation and RMS sample displacement sigma are fixed in input
    units. The per-coordinate standard deviation is sigma/sqrt(K).
    Eta is the fraction of x - prototype applied to the nearest prototype.
    """

    k: int
    sigma: float = 1.0
    separation: float = 4.0
    centers: np.ndarray = field(init=False, repr=False, compare=False)
    _center_directions: np.ndarray = field(init=False, repr=False, compare=False)
    _coordinate_std: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("K must be positive")
        if not isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be finite and positive")
        if not isfinite(self.separation) or self.separation <= 0:
            raise ValueError("separation must be finite and positive")
        simplex = np.eye(self.k) - 1 / self.k
        centers = (self.separation / sqrt(2)) * simplex
        directions = _unit_rows(simplex, np.linalg.norm(simplex, axis=1))
        centers.setflags(write=False)
        directions.setflags(write=False)
        object.__setattr__(self, "centers", centers)
        object.__setattr__(self, "_center_directions", directions)
        object.__setattr__(self, "_coordinate_std", self.sigma / sqrt(self.k))

    @property
    def shape(self) -> tuple[int, int]:
        return self.k, self.k

    def initialize(
        self, rng: np.random.Generator, mode: Initialization, jitter: float
    ) -> np.ndarray:
        return _jittered(rng, self.centers, np.zeros(self.k), mode, jitter * self.sigma)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        center = self.centers[rng.integers(self.k)]
        return center + self._coordinate_std * rng.standard_normal(self.k)

    def update(self, weights: np.ndarray, x: np.ndarray, eta: float) -> None:
        """Update the closest prototype in place. Exact distance ties use the first row."""
        delta = x - weights
        winner = np.einsum("ij,ij->i", delta, delta).argmin()
        weights[winner] += eta * delta[winner]

    def step(self, weights: np.ndarray, rng: np.random.Generator, eta: float) -> None:
        x = self.sample(rng)
        if eta:
            self.update(weights, x, eta)

    def evaluation_inputs(self, rng: np.random.Generator, size: int) -> np.ndarray:
        centers = self.centers[rng.integers(self.k, size=size)]
        return centers + self._coordinate_std * rng.standard_normal((size, self.k))

    def generalization_error(self, weights: np.ndarray, x: np.ndarray) -> float:
        return float(cdist(x, weights, metric="sqeuclidean").min(axis=1).mean())

    def _measure(
        self, weights: np.ndarray, norms: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        responses = _unit_rows(weights, norms) @ self._center_directions.T
        distance = cdist(weights, self.centers)
        radius = 0.5 * self.sigma
        feasible = distance <= radius
        # Normalize only feasible distances. Their tie-break scores lie in [0, 1].
        quality = 1 - np.divide(
            distance, radius, out=np.zeros_like(distance), where=feasible & (radius > 0)
        )
        return responses, distance, feasible, quality


def _qualified_matching(feasible: np.ndarray, quality: np.ndarray) -> np.ndarray:
    """Maximize feasible count, then feasible quality, with -1 for unmatched rows."""
    k = len(feasible)
    # The bonus for one extra feasible edge exceeds the total tie-break score.
    scores = np.where(feasible, k + 1 + quality, 0.0)
    rows, columns = linear_sum_assignment(scores, maximize=True)
    return np.where(feasible[rows, columns], columns, -1)


@dataclass(frozen=True)
class Observation:
    """One trajectory point. Assignment arrays map student/prototype rows to reference IDs."""

    step: int
    finite: bool
    row_norms: np.ndarray
    generalization_error: float | None = None
    specialization: float | None = None
    specialization_assignment: np.ndarray | None = None
    defect: int | None = None
    defect_assignment: np.ndarray | None = None
    responses: np.ndarray | None = None
    pair_measure: np.ndarray | None = None


class Simulation:
    """Continue constant-eta segments and fork with common training and evaluation samples."""

    def __init__(
        self,
        toy: Committee | GaussianMixture,
        *,
        seed: int,
        initialization: Initialization = "near_symmetric",
        jitter: float = 0.01,
        eval_size: int = 256,
        weights: np.ndarray | None = None,
    ) -> None:
        if eval_size < 1:
            raise ValueError("eval_size must be positive")
        init_seed, train_seed, eval_seed = np.random.SeedSequence(seed).spawn(3)
        self._toy = toy
        if weights is None:
            weights = toy.initialize(np.random.default_rng(init_seed), initialization, jitter)
        self._weights = np.array(weights, dtype=np.float64, copy=True)
        if self._weights.shape != toy.shape:
            raise ValueError(f"weights must have shape {toy.shape}")
        self._rng = np.random.default_rng(train_seed)
        self._eval_x = toy.evaluation_inputs(np.random.default_rng(eval_seed), eval_size)
        self._eval_x.setflags(write=False)
        self._step = 0

    @property
    def state(self) -> np.ndarray:
        """Return a snapshot of the current input weights or prototypes."""
        return self._weights.copy()

    def fork(self) -> Simulation:
        """Copy the training cursor and state, sharing the fixed, read-only evaluation set."""
        branch = copy(self)
        branch._weights = self.state
        branch._rng = deepcopy(self._rng)
        return branch

    def advance(
        self, steps: int, *, eta: float, observe_every: int | None = None
    ) -> list[Observation]:
        """Run `steps` updates and return observations at absolute multiples of `observe_every`."""
        if steps < 0 or not isfinite(eta) or eta < 0:
            raise ValueError("steps and finite eta must be nonnegative")
        if observe_every is not None and observe_every < 1:
            raise ValueError("observe_every must be positive")
        trajectory = []
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(steps):
                self._toy.step(self._weights, self._rng, eta)
                self._step += 1
                if observe_every is not None and self._step % observe_every == 0:
                    trajectory.append(self.observe())
        return trajectory

    def observe(self) -> Observation:
        """Measure the current state and fixed held-out inputs without advancing training."""
        with np.errstate(over="ignore", invalid="ignore"):
            norms = np.linalg.norm(self._weights, axis=1)
            if not np.isfinite(norms).all():
                return Observation(self._step, False, norms)
            error = self._toy.generalization_error(self._weights, self._eval_x)
            responses, measure, feasible, quality = self._toy._measure(self._weights, norms)
            if not (
                isfinite(error) and np.isfinite(measure).all() and np.isfinite(responses).all()
            ):
                return Observation(self._step, False, norms)
        rows, columns = linear_sum_assignment(responses, maximize=True)
        specialization = float((responses[rows, columns] - responses.mean(axis=1)).mean())
        matching = _qualified_matching(feasible, quality)
        return Observation(
            step=self._step,
            finite=True,
            row_norms=norms,
            generalization_error=error,
            specialization=specialization,
            specialization_assignment=columns,
            defect=self._toy.k - int(np.count_nonzero(matching >= 0)),
            defect_assignment=matching,
            responses=responses,
            pair_measure=measure,
        )
