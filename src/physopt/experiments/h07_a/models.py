"""Blind forecast and action-value models. Their only input at issue is a branch history."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from physopt.p0.h05.core import fit_affine

from .system import ACTIONS, FULL, HISTORY, RESPONSE, Observation, ema

RIDGES = (1e-4, 1e-2, 1.0)
CORE = ("S1", "S4", "A1", "A4", "S-random", "A-random")
ORDINARY = ("persistence", "linear", "ema")
NAMES = (*CORE, *ORDINARY)
CURRENT = ("S1", "A1", "S-random", "A-random")
HISTORICAL = ("S4", "A4")
RANDOM_SEED = 77103
Window = tuple[Observation, ...]


def _history(window: Window) -> np.ndarray:
    if len(window) != HISTORY or any(b.step != a.step + 1 for a, b in pairwise(window)):
        raise ValueError("features require four consecutive completed updates")
    return np.asarray([row.u for row in window])


def baseline(name: str, u: np.ndarray) -> np.ndarray:
    if name == "linear":
        return u[-1] + np.arange(1, RESPONSE + 1) * (u[-1] - u[-2])
    recent = ema(tuple(u)) if name == "ema" else u[-1]
    return np.full(RESPONSE, recent)


def _random_features(x: np.ndarray, width: int) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_SEED)
    w = rng.standard_normal((x.size, width)) / np.sqrt(x.size)
    return np.cos(np.arctan(x) @ w + rng.uniform(0.0, 2 * np.pi, width))


def features(name: str, window: Window, *, action: bool) -> np.ndarray:
    u = _history(window)
    row = window[-1]
    if action:
        # Rank-one simultaneous basis sign flips cancel in all products.
        x = [row.x**2, row.x * row.u, row.u**2, *row.log_rms, row.log_lr, row.step]
        if name[0] == "A" or name in ORDINARY:
            x.extend((row.m_hat**2, row.m_hat * row.u, row.inv_scale))
        gram = u[:, None] * u[None, :]
        triangle = np.triu_indices(HISTORY)
        extra = gram[triangle][:-1]  # the current u squared is already present
        if name in ORDINARY:
            extrapolation = baseline(name, u)[0]
            # Equal candidate and coefficient budgets for ordinary action baselines.
            t = extrapolation * row.u
            extra = t ** np.arange(1, extra.size + 1)
    else:
        x = [row.x, row.u, *row.log_rms, row.log_lr, row.step]
        if name[0] == "A":
            x.extend((row.m_hat, row.inv_scale))
        extra = u[:-1]
    x = np.asarray(x)
    if name.endswith("-random"):
        extra = _random_features(x, extra.size)
    if name in ("S1", "A1"):
        return x
    return np.concatenate((x, extra))


def _design(x: np.ndarray) -> np.ndarray:
    phi = np.column_stack((np.ones(len(x)), x))
    a = np.asarray(ACTIONS)[None, :, None] - 1
    return np.concatenate((a * phi[:, None, :], a**2 * phi[:, None, :]), axis=2)


@dataclass(frozen=True)
class Model:
    name: str
    action: bool
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    bias: np.ndarray

    def predict(self, window: Window) -> np.ndarray:
        if not self.action and self.name in ORDINARY:
            return baseline(self.name, _history(window))
        x = (features(self.name, window, action=self.action) - self.mean) / self.scale
        if self.action:
            prediction = _design(x[None, :])[0] @ self.weight
        else:
            prediction = x @ self.weight + self.bias
        if not np.isfinite(prediction).all():
            raise FloatingPointError(f"nonfinite prediction: {self.name}")
        return prediction


@dataclass(frozen=True)
class Fit:
    model: Model
    ridge: float | None
    tune_mse: dict[float, float]
    threshold: float | None
    tune_group_error: tuple[float, ...]

    def choose(self, prediction: np.ndarray) -> int:
        if self.threshold is None:
            raise ValueError("no frozen action rule for a response model")
        return choose(prediction, self.threshold)


def choose(prediction: np.ndarray, threshold: float) -> int:
    minimum = float(np.min(prediction))
    if prediction[FULL] - minimum <= threshold:
        return FULL
    return max(i for i, loss in enumerate(prediction) if loss <= minimum + 1e-12)


def fit(
    name: str,
    fit_windows: tuple[Window, ...],
    y: np.ndarray,
    tune_windows: tuple[Window, ...],
    tune_y: np.ndarray,
    *,
    action: bool,
) -> Fit:
    if not action and name in ORDINARY:
        empty = np.empty(0)
        return Fit(Model(name, False, empty, empty, empty, empty), None, {}, None, ())

    x = np.stack([features(name, window, action=action) for window in fit_windows])
    tune = np.stack([features(name, window, action=action) for window in tune_windows])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    x, tune = (x - mean) / scale, (tune - mean) / scale
    if action:
        x, tune = _design(x), _design(tune)
        flat = x.reshape(-1, x.shape[-1])
        gram = flat.T @ flat
        rhs = flat.T @ y.ravel()
        ridge_scale = float(np.trace(gram) / len(gram))

    candidates = {}
    models = {}
    for ridge in RIDGES:
        if action:
            weights = np.linalg.solve(gram + ridge * ridge_scale * np.eye(len(gram)), rhs)
            bias = np.asarray(0.0)
        else:
            weights, bias = fit_affine(x, y, ridge * len(x))
            weights = weights.T
        residual = tune @ weights + bias - tune_y
        mse = float(np.mean(residual**2))
        if not np.isfinite(mse):
            raise FloatingPointError(f"nonfinite tuning error: {name}/{ridge}")
        candidates[ridge] = mse
        models[ridge] = (Model(name, action, mean, scale, weights, bias), residual)
    ridge = min(RIDGES, key=candidates.__getitem__)
    model, residual = models[ridge]
    group_error = (
        tuple(float(e) for e in np.max(np.abs(residual[:, :FULL]), axis=1)) if action else ()
    )
    threshold = float(np.quantile(group_error, 0.95, method="higher")) if action else None
    return Fit(model, ridge, candidates, threshold, group_error)
