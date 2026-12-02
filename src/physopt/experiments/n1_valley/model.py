"""A strongly convex river valley with a locally polynomial fast potential."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

STRUCTURE_SEED = 88430
ETA = 0.2
BATCH = 4
SLOW_CURVATURE = 0.004
POLYNOMIAL_RADIUS = 0.5
TAYLOR_RELATIVE_ERROR = 0.1
STRONG_PROBE_RADIUS = 0.25
STRONG_THRESHOLD = 0.5


@dataclass(frozen=True)
class Cell:
    id: str
    cubic: float
    cold_quartic: float
    sigma: float
    steps: int
    shared_noise: bool
    fast_dim: int = 64
    batch: int = BATCH

    def __post_init__(self) -> None:
        if not (2 <= self.fast_dim <= 64 and self.steps >= 2 and self.steps % 2 == 0):
            raise ValueError("require 2–64 fast coordinates and a positive even step count")
        if not self.batch >= 1 or not np.isfinite(self.sigma) or self.sigma < 0:
            raise ValueError("require positive batch size and nonnegative finite noise")
        if not np.isfinite(self.cubic) or not np.isfinite(self.cold_quartic):
            raise ValueError("require finite coupling coefficients")
        if self.cold_quartic < 0 or ETA * (1 + self.curvature_change(POLYNOMIAL_RADIUS)) > 1:
            raise ValueError(
                "require nonnegative cold quartic and ETA times the Hessian bound <= 1"
            )

    @property
    def quartic(self) -> float:
        return self.cubic**2 + self.cold_quartic

    def curvature_change(self, radius: float) -> float:
        return 2 * abs(self.cubic) * radius + 3 * self.quartic * radius**2

    @property
    def strong(self) -> bool:
        return self.curvature_change(STRONG_PROBE_RADIUS) >= STRONG_THRESHOLD

    @property
    def taylor_radius(self) -> float:
        linear = 2 * abs(self.cubic) / 3
        quadratic = self.quartic / 2
        denominator = linear + np.sqrt(linear**2 + 4 * quadratic * TAYLOR_RELATIVE_ERROR)
        if denominator == 0:
            return POLYNOMIAL_RADIUS
        return float(min(POLYNOMIAL_RADIUS, 2 * TAYLOR_RELATIVE_ERROR / denominator))


def grid(split: str) -> tuple[Cell, ...]:
    if split == "development":
        return (
            Cell("dev-harmonic", 0.0, 0.0, 0.25, 128, False),
            Cell("dev-positive", 0.9, 0.5, 0.32, 256, True),
            Cell("dev-negative", -1.1, 0.4, 0.37, 128, False),
        )
    if split != "holdout":
        raise ValueError(f"unknown split {split!r}")

    return tuple(
        Cell(f"hold-{coupling}-q{q_code}-s{s_code}-n{steps}", cubic, quartic, sigma, steps, True)
        for (coupling, cubic), (q_code, quartic), (s_code, sigma), steps in product(
            (
                ("zero", 0.0),
                ("weak-p", 0.45),
                ("weak-m", -0.45),
                ("strong-p", 1.2),
                ("strong-m", -1.2),
            ),
            (("0", 0.0), ("8", 0.8)),
            (("18", 0.18), ("45", 0.45)),
            (512, 1024),
        )
    )


def reduce_development(cell: Cell, fast_dim: int | None, steps: int | None) -> Cell:
    if not cell.id.startswith("dev-"):
        raise ValueError("size overrides are available for development only")
    return replace(
        cell,
        fast_dim=cell.fast_dim if fast_dim is None else fast_dim,
        steps=cell.steps if steps is None else steps,
    )


class Valley:
    def __init__(self, cell: Cell, structure_seed: int = STRUCTURE_SEED):
        self.cell = cell
        rng = np.random.Generator(np.random.PCG64(structure_seed))
        q, r = np.linalg.qr(rng.standard_normal((cell.fast_dim, cell.fast_dim)))
        orthogonal = q * np.where(np.diag(r) < 0, -1, 1)
        self.curvatures = np.geomspace(0.01, 1.0, cell.fast_dim)
        scale = np.sqrt(self.curvatures)
        self.transform = orthogonal * scale
        # A fixed signed displacement in mode space also breaks exact reflected-start symmetry.
        start_modes = np.linspace(0.08, -0.04, cell.fast_dim)
        self.fork = np.r_[start_modes @ orthogonal / scale, 1.0]

    def max_mode(self, point: Array) -> Array:
        return np.max(np.abs(point[..., :-1] @ self.transform.T), axis=-1)

    def reference(self) -> Array:
        """Fast valley floor at the noiseless slow-flow mean over the matched tail."""
        half_time = ETA * self.cell.steps / 2
        decay = SLOW_CURVATURE * half_time
        slow = np.exp(-decay) * (-np.expm1(-decay)) / decay
        return np.r_[np.zeros(self.cell.fast_dim), slow]

    def _mode_terms(self, point: Array) -> tuple[Array, Array, Array]:
        mode = point[..., :-1] @ self.transform.T
        edge = np.clip(mode, -POLYNOMIAL_RADIUS, POLYNOMIAL_RADIUS)
        return edge, mode - edge, 1 + edge * (2 * self.cell.cubic + 3 * self.cell.quartic * edge)

    def loss(self, point: Array) -> Array:
        edge, residual, curvature = self._mode_terms(point)
        slope = edge * (1 + edge * (self.cell.cubic + self.cell.quartic * edge))
        potential = edge**2 * (0.5 + edge * (self.cell.cubic / 3 + self.cell.quartic * edge / 4))
        potential += residual * (slope + 0.5 * curvature * residual)
        return potential.sum(axis=-1) + 0.5 * SLOW_CURVATURE * point[..., -1] ** 2

    def gradient(self, point: Array) -> Array:
        edge, residual, curvature = self._mode_terms(point)
        slope = edge * (1 + edge * (self.cell.cubic + self.cell.quartic * edge))
        grad = np.empty_like(point, dtype=np.float64)
        grad[..., :-1] = (slope + curvature * residual) @ self.transform
        grad[..., -1] = SLOW_CURVATURE * point[..., -1]
        return grad

    def hessian(self, point: Array) -> Array:
        _, _, curvature = self._mode_terms(point)
        hessian = np.zeros((self.cell.fast_dim + 1, self.cell.fast_dim + 1))
        hessian[:-1, :-1] = self.transform.T @ (curvature[:, None] * self.transform)
        hessian[-1, -1] = SLOW_CURVATURE
        return hessian
