from itertools import product

import numpy as np
import pytest

from physopt.experiments.n3_p0.design import Cell, imbalance_order
from physopt.experiments.n3_p0.dynamics import (
    endpoint,
    fixed_gradient_power,
    momentum_prediction,
)


@pytest.mark.parametrize("residual_law", ["fixed-buffer-mean", "iid"])
@pytest.mark.parametrize("contrast", [0.0, 0.4])
def test_exact_impulse_response_matches_enumerated_dynamics(residual_law, contrast):
    cell = Cell(
        seed=65001,
        dimension=1,
        condition_number=1,
        batches_per_buffer=3,
        batch_size=2,
        band_periods=(2, 3),
        r2=0.1,
        curvature_contrast=contrast,
        beta1=0.3,
        learning_rate=0.2,
        initial_displacement=0.4,
        residual_law=residual_law,
    )
    labels = np.array([[1, 1], [-1, -1], [1, -1]])
    scales = (1 + contrast * labels.mean(axis=1))[None, :]
    signal = (cell.feature_scale * labels.mean(axis=1))[None, :]
    prediction = momentum_prediction(cell, scales, signal)

    # Exhaust independent raw signs. This distribution has the same first two moments
    # as the Gaussian experiment, which are sufficient for the linear path and its loss.
    endpoints = []
    for signs in product((-1.0, 1.0), repeat=6):
        mean = sum(signs) / 6 if residual_law == "fixed-buffer-mean" else 0
        multiplier = (6 / 5) ** 0.5 if residual_law == "fixed-buffer-mean" else 1
        x = cell.initial_displacement
        v = 0
        for t in range(3):
            a, b = signs[2 * t : 2 * t + 2]
            residual = ((a + b) / 2 - mean) * multiplier * cell.residual_scale
            grad = scales[0, t] * x + signal[0, t] + residual
            v = 0.3 * v + grad
            x = x - 0.2 * v
        offsets = signal + (
            (np.array(signs).reshape(1, 3, 2).mean(axis=-1) - mean)
            * multiplier
            * cell.residual_scale
        )
        np.testing.assert_allclose(endpoint(cell, scales, offsets[..., None]), [x], atol=1e-15)
        endpoints.append(x)
    assert prediction["slow_coordinate_mean"] == pytest.approx(np.mean(endpoints))
    assert prediction["slow_coordinate_variance"] == pytest.approx(np.var(endpoints))
    assert prediction["excess_loss_mean"] == pytest.approx(np.mean(np.square(endpoints)) / 2)
    if residual_law == "fixed-buffer-mean":
        assert prediction["slow_noise_cross_time_contribution"] < 0
    else:
        assert prediction["slow_noise_cross_time_contribution"] == 0


def test_adam_two_step_bias_correction():
    cell = Cell(
        seed=65001,
        dimension=1,
        condition_number=1,
        batches_per_buffer=2,
        band_periods=(2, 2),
        optimizer="adam",
        learning_rate=0.1,
        beta1=0.5,
        beta2=0.5,
        epsilon=0.01,
    )
    # First gradient is 2. Choose zero curvature only in this path fixture so the
    # second gradient is exactly -1 and bias-corrected m is exactly zero.
    x = endpoint(cell, np.zeros((1, 2)), np.array([[[2.0], [-1.0]]]))
    np.testing.assert_allclose(x, [-0.1 * 2 / 2.01], atol=1e-15)


@pytest.mark.parametrize("steps", [7, 8])
def test_spectral_power_parseval_and_dc_rejection(steps):
    t = np.arange(steps)
    y = np.stack((3 + 2 * np.cos(2 * np.pi * t / steps), 9 + (-1.0) ** t), axis=-1)
    weights = np.array([0.3, 0.7])
    band, total = fixed_gradient_power(y[None, :], np.arange(1, steps // 2 + 1), weights)
    target = y.var(axis=0) @ weights
    np.testing.assert_allclose(band, [target])
    np.testing.assert_allclose(total, [target])
    dc, total_dc = fixed_gradient_power(np.ones((1, steps, 2)), np.array([1]), weights)
    np.testing.assert_array_equal(dc, [0])
    np.testing.assert_array_equal(total_dc, [0])
    isolated, _ = fixed_gradient_power(y[None, :, :1], np.array([1]), np.ones(1))
    np.testing.assert_allclose(isolated, [2.0])


def test_constructed_blue_and_red_reverse_effects_in_one_dimension():
    cell = Cell(
        seed=65001,
        dimension=1,
        condition_number=1,
        batches_per_buffer=8,
        batch_size=1,
        band_periods=(4, 8),
        learning_rate=0.25,
        beta1=0.0,
    )
    signs = np.array([1, -1] * 4)
    ids = np.arange(8)
    blue = imbalance_order(signs, ids)
    random = np.array([0, 2, 1, 3, 4, 5, 6, 7])
    red = imbalance_order(signs, ids, red=True)
    powers = []
    losses = []
    for order in (blue, random, red):
        offsets = signs[order].reshape(1, 8, 1)
        band, total = fixed_gradient_power(offsets, cell.band_bins, np.ones(1))
        powers.append(band[0])
        assert total[0] == pytest.approx(1)
        losses.append(float(endpoint(cell, np.ones((1, 8)), offsets)[0] ** 2 / 2))
    assert powers[0] < powers[1] < powers[2]
    assert losses[0] < losses[1] < losses[2]
