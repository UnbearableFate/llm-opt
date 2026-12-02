"""Optimizer paths, conditional endpoint moments, and fixed-parameter spectra."""

from __future__ import annotations

import numpy as np

from .design import Cell


def excess_loss(x: np.ndarray, curvature: np.ndarray) -> float:
    return float(0.5 * np.sum(curvature * x**2))


def endpoint(cell: Cell, curvature_scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Run one path with fresh zero optimizer state at the common initial point."""
    curvature = cell.curvature
    x = np.full(cell.dimension, cell.initial_displacement, dtype=float)
    m = np.zeros(cell.dimension)
    lr = cell.step_size
    beta1 = cell.beta1
    scales = curvature_scale.ravel()
    offsets = offset.reshape(-1, cell.dimension)
    if cell.optimizer == "momentum":
        for scale, noise in zip(scales, offsets, strict=True):
            m = beta1 * m + scale * curvature * x + noise
            x -= lr * m
    else:
        v = np.zeros(cell.dimension)
        beta2 = cell.beta2
        for t, (scale, noise) in enumerate(zip(scales, offsets, strict=True), start=1):
            grad = scale * curvature * x + noise
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * grad**2
            x -= lr * (m / (1 - beta1**t)) / (np.sqrt(v / (1 - beta2**t)) + cell.epsilon)
    return x


def momentum_prediction(
    cell: Cell, curvature_scale: np.ndarray, signal: np.ndarray
) -> dict[str, float | str]:
    """Exact conditional moments, including when known labels vary the batch curvature."""
    curvature = cell.curvature
    scales = curvature_scale.ravel()
    lr = cell.step_size
    position = np.ones(cell.dimension)
    momentum = np.zeros(cell.dimension)
    impulse = np.empty((len(scales), cell.dimension))
    for t in range(len(scales) - 1, -1, -1):
        # Propagate the row mapping the state after t to the final position.
        impulse[t] = momentum - lr * position
        position = position + scales[t] * curvature * impulse[t]
        momentum = cell.beta1 * impulse[t]

    mean = position * cell.initial_displacement + np.sum(impulse * signal.reshape(-1, 1), axis=0)
    residual_var = cell.residual_scale**2
    scale = residual_var / cell.batch_size
    if cell.residual_law == "fixed-buffer-mean":
        # Cov(u_t, u_s) = sigma² N/(N-1) * (delta_ts/b - 1/N) in the same buffer.
        # Centering the impulse per buffer computes w^T Cov(u) w without cancellation.
        n = cell.examples_per_buffer
        scale *= n / (n - 1)
        by_buffer = impulse.reshape(*curvature_scale.shape, cell.dimension)
        centered = by_buffer - by_buffer.mean(axis=1, keepdims=True)
        variance = scale * np.sum(centered**2, axis=(0, 1))
        diagonals = (1 - 1 / cell.batches_per_buffer) * scale * np.sum(impulse**2, axis=0)
    else:
        variance = diagonals = scale * np.sum(impulse**2, axis=0)

    return {
        "method": "exact_conditional_finite_impulse_response",
        "excess_loss_mean": float(0.5 * np.sum(curvature * (mean**2 + variance))),
        "slow_coordinate_mean": float(mean[0]),
        "slow_coordinate_variance": float(variance[0]),
        "slow_noise_diagonal_contribution": float(diagonals[0]),
        "slow_noise_cross_time_contribution": float(variance[0] - diagonals[0]),
    }


def fixed_gradient_power(
    gradients: np.ndarray, bins: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return band and all nonzero power per buffer, using a one-sided Parseval convention."""
    steps = gradients.shape[1]
    centered = gradients - gradients.mean(axis=1, keepdims=True)
    fourier = np.fft.rfft(centered, axis=1) / steps
    power = np.sum(np.abs(fourier) ** 2 * weights, axis=2)
    power[:, 0] = 0
    power[:, 1 : (steps + 1) // 2] *= 2
    return power[:, bins].sum(axis=1), power.sum(axis=1)
