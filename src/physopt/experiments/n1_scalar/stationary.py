"""Mass-conserving discretization of a projected Gaussian SGD transition."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

DEFAULT_ETAS = (0.01, 0.02, 0.04, 0.08)
DEFAULT_SIGMAS = (0.1, 0.3)
DEFAULT_GS = (0.5, 1.0, 2.0)
DEFAULT_POINTS_PER_SD = 16
DEFAULT_TOL = 2e-10
DEFAULT_MAX_ITERATIONS = 50_000


@dataclass(frozen=True)
class Cell:
    """k=1, V(x)=x²/2+g*x³/6 on [-radius, radius]."""

    eta: float
    sigma: float
    g: float
    radius: float | None = None

    def __post_init__(self) -> None:
        if not (
            0 < self.eta < 1
            and math.isfinite(self.sigma)
            and self.sigma >= 0
            and math.isfinite(self.g)
        ):
            raise ValueError("require 0 < eta < 1, finite sigma >= 0 and finite g")
        radius = self.radius
        if radius is None:
            radius = 0.9 / abs(self.g) if self.g else 12 * self.harmonic_sd
            if self.g == 0 and self.sigma == 0:
                radius = 1.0
        if not (0 < radius < math.inf and abs(self.g) * radius < 1):
            raise ValueError("require a finite radius > 0 with abs(g) * radius < 1")
        object.__setattr__(self, "radius", radius)
        if self.sigma and (self.noise_sd == 0 or not math.isfinite(2 * radius / self.noise_sd)):
            raise ValueError("radius and Gaussian step scale exceed float64 range")

    @property
    def noise_sd(self) -> float:
        return self.eta * self.sigma

    @property
    def harmonic_sd(self) -> float:
        return math.sqrt(self.eta / (2 - self.eta)) * self.sigma

    @property
    def gap(self) -> float:
        """1 minus the uniform synchronous-coupling contraction factor."""
        return self.eta * (1 - abs(self.g) * self.radius)

    @property
    def reference_mean(self) -> float:
        return -0.5 * self.g * self.harmonic_sd**2


@dataclass
class Transition:
    matrix: np.ndarray
    left_tail: np.ndarray
    right_tail: np.ndarray
    left_overshoot: np.ndarray
    right_overshoot: np.ndarray


def grid(cell: Cell, points_per_sd: int, level: int) -> np.ndarray:
    """Refine every interval by 2**level, keeping both physical endpoints."""
    sd = cell.harmonic_sd
    core = min(cell.radius, 10 * sd)
    factor = 2**level
    count = max(1, math.ceil((core / sd) * points_per_sd)) * factor
    positive = [np.linspace(0, core, count + 1)]
    edge, width = core, sd
    while edge < cell.radius:
        next_edge = min(cell.radius, edge + width)
        positive.append(np.linspace(edge, next_edge, factor + 1)[1:])
        edge, width = next_edge, 2 * width
    nodes = np.concatenate(positive)
    return np.concatenate((-nodes[:0:-1], nodes))


def _normal_density(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * np.square(z)) / math.sqrt(2 * math.pi)


def transition(cell: Cell, nodes: np.ndarray) -> Transition:
    """Return source rows, exact projection tails and conditional overshoots.

    Interior draws are rounded randomly to their two neighboring nodes. The
    weights integrate the Gaussian against linear basis functions, so rounding
    preserves the projected draw's conditional mean.
    """
    drift = nodes * (1 - cell.eta * (1 + 0.5 * cell.g * nodes))
    z = (nodes[None, :] - drift[:, None]) / cell.noise_sd
    tail = ndtr(-np.abs(z))
    density = _normal_density(z)
    low, high = z[:, :-1], z[:, 1:]
    tail_low, tail_high = tail[:, :-1], tail[:, 1:]
    # Use the small tail of the CDF on each side to preserve tiny probabilities.
    interval = np.where(
        high <= 0,
        tail_high - tail_low,
        np.where(low >= 0, tail_low - tail_high, 1 - tail_low - tail_high),
    )
    right_weight = (density[:, :-1] - density[:, 1:] - low * interval) / (
        np.diff(nodes) / cell.noise_sd
    )
    right_weight = np.clip(right_weight, 0, interval)
    matrix = np.zeros_like(z)
    matrix[:, :-1] = interval - right_weight
    matrix[:, 1:] += right_weight
    left_z, right_z = z[:, 0], z[:, -1]
    left_tail, right_tail = ndtr(left_z), ndtr(-right_z)
    matrix[:, 0] += left_tail
    matrix[:, -1] += right_tail
    matrix /= matrix.sum(axis=1, keepdims=True)
    # E[(a-Z)+] and E[(Z-b)+] for Z before projection.
    left = cell.noise_sd * np.maximum(0, density[:, 0] + left_z * left_tail)
    right = cell.noise_sd * np.maximum(0, density[:, -1] - right_z * right_tail)
    return Transition(matrix, left_tail, right_tail, left, right)


@dataclass(frozen=True)
class Level:
    nodes: int
    core_spacing: float
    max_spacing: float
    mean: float
    variance: float
    residual_l1: float
    residual_w1: float
    mean_iteration_bound: float
    boundary_mass_left: float
    boundary_mass_right: float
    overshoot_left: float
    overshoot_right: float
    iterations: int
    seconds: float


def solve_level(cell: Cell, nodes: np.ndarray, tol: float, max_iterations: int) -> Level:
    start = time.perf_counter()
    kernel = transition(cell, nodes)
    mass = np.zeros_like(nodes)
    mid = len(nodes) // 2
    mass[mid] = 1
    widths = np.diff(nodes)
    for iteration in range(1, max_iterations + 1):
        # A single-thread dense row-vector product avoids per-step BLAS dispatch.
        updated = np.einsum("i,ij->j", mass, kernel.matrix)
        updated /= updated.sum()
        delta = updated - mass
        residual_w1 = float(np.abs(np.cumsum(delta)[:-1]) @ widths)
        bound = residual_w1 / cell.gap
        if bound <= tol * cell.harmonic_sd:
            break
        mass = updated
    else:
        raise RuntimeError(f"stationary iteration did not converge in {max_iterations} steps")

    mean = float(mass @ nodes)
    return Level(
        nodes=len(nodes),
        core_spacing=float(widths[mid]),
        max_spacing=float(widths.max()),
        mean=mean,
        variance=float(mass @ np.square(nodes - mean)),
        residual_l1=float(np.abs(delta).sum()),
        residual_w1=residual_w1,
        mean_iteration_bound=bound,
        boundary_mass_left=float(mass @ kernel.left_tail),
        boundary_mass_right=float(mass @ kernel.right_tail),
        overshoot_left=float(mass @ kernel.left_overshoot),
        overshoot_right=float(mass @ kernel.right_overshoot),
        iterations=iteration,
        seconds=time.perf_counter() - start,
    )


@dataclass(frozen=True)
class Estimate:
    value: float
    abs_uncertainty: float
    spatial_converged: bool


def _estimate(values: list[float], bounds: list[float]) -> Estimate:
    coarse, middle, fine = values
    coarse_change, fine_change = middle - coarse, fine - middle
    # Halving should reduce the error of linear rounding by roughly four.
    below_iteration_error = abs(fine_change) <= bounds[1] + bounds[2]
    shrinking = fine_change * coarse_change > 0 and abs(fine_change) <= abs(coarse_change) / 2
    if not (below_iteration_error or shrinking):
        return Estimate(fine, max(abs(fine_change), abs(coarse_change)) + bounds[2], False)
    extrapolated = fine + fine_change / 3
    previous = middle + coarse_change / 3
    current_bound = (4 * bounds[2] + bounds[1]) / 3
    previous_bound = (4 * bounds[1] + bounds[0]) / 3
    error = abs(extrapolated - previous) + current_bound + previous_bound
    return Estimate(extrapolated, error, True)


@dataclass(frozen=True)
class Stationary:
    mean: Estimate
    variance: Estimate
    levels: list[Level]


def solve(
    cell: Cell,
    points_per_sd: int = DEFAULT_POINTS_PER_SD,
    tol: float = DEFAULT_TOL,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> Stationary:
    if points_per_sd < 1 or not (0 < tol < 1) or max_iterations < 1:
        raise ValueError("require positive grid resolution, 0 < tol < 1 and max_iterations >= 1")
    if cell.sigma == 0:
        # The map contracts on the physical interval and has a fixed point at zero.
        zero = Estimate(0.0, 0.0, True)
        return Stationary(zero, zero, [])
    levels = [
        solve_level(cell, grid(cell, points_per_sd, level), tol, max_iterations)
        for level in range(3)
    ]
    bounds = [level.mean_iteration_bound for level in levels]
    return Stationary(
        _estimate([level.mean for level in levels], bounds),
        _estimate(
            [level.variance for level in levels],
            [4 * cell.radius * bound for bound in bounds],
        ),
        levels,
    )
