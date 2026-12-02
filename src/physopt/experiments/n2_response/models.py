"""Estimators receive scalar time series only. Every prediction is an open-loop rollout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physopt.p0.h05.core import fit_affine

from .design import FIR_LAGS, lagged, rms
from .systems import validate_input

PRIMARY = "kernel"
MEMORYLESS = ("zero", "affine", "smooth_instantaneous")
MODELS = (PRIMARY, "fir", "dmdc", *MEMORYLESS)
RIDGES = (1e-8, 1e-5, 1e-3)
DECAYS = (0.0, *(2.0 ** (-1 / half_life) for half_life in (1, 2, 4, 8, 16, 32, 64)))
DMD_ORDER = 4
# Cap both the fit and prediction workload independently of a caller's machine.
MAX_STEPS = 4096


@dataclass(frozen=True)
class InputWindow:
    epsilon: np.ndarray
    initial_offset: float

    def __post_init__(self) -> None:
        validate_input(self.epsilon)
        if self.epsilon.size > MAX_STEPS or not np.isfinite(self.initial_offset):
            raise ValueError("window exceeds the step bound or initial offset is nonfinite")


@dataclass(frozen=True)
class Observation:
    window: InputWindow
    response: np.ndarray  # (step + 1,), including the launch observation

    def __post_init__(self) -> None:
        if self.response.shape != (self.window.epsilon.size + 1,):
            raise ValueError("response must include the launch value followed by one row per input")
        if self.response[0] != self.window.initial_offset:
            raise ValueError("observed and known launch offsets differ")


def _input_features(name: str, u: np.ndarray) -> np.ndarray:
    if name == "kernel":
        decay = np.asarray(DECAYS)
        z = np.zeros_like(decay)
        features = np.empty((u.size, z.size))
        for t, value in enumerate(u):
            z = decay * z + value
            features[t] = z
        return features
    if name == "fir":
        return lagged(u, FIR_LAGS)
    if name == "dmdc":
        return lagged(u, DMD_ORDER)
    if name == "smooth_instantaneous":
        return np.column_stack((u, u**2, u**3))
    return u[:, None]


@dataclass(frozen=True)
class Model:
    name: str
    weights: np.ndarray
    intercept: float

    def predict(self, window: InputWindow) -> np.ndarray:
        u, y0 = window.epsilon, window.initial_offset
        out = np.empty(u.size + 1)
        out[0] = y0
        if self.name == "zero":
            out[1:] = y0
        elif self.name == "dmdc":
            input_term = _input_features(self.name, u) @ self.weights[DMD_ORDER:]
            state = np.zeros(DMD_ORDER)
            for t, value in enumerate(input_term):
                out[t + 1] = self.intercept + self.weights[:DMD_ORDER] @ state + value
                state[1:] = state[:-1]
                state[0] = out[t + 1]
            out[1:] += y0
        else:
            out[1:] = y0 + self.intercept + _input_features(self.name, u) @ self.weights
        return out


@dataclass(frozen=True)
class Fit:
    model: Model | None
    ridge: float | None
    candidates: list[dict]


def _fit_candidate(name: str, x: np.ndarray, y: np.ndarray, ridge: float) -> Model:
    if name == "zero":
        return Model(name, np.empty(0), 0.0)
    # Scale on identification rows alone. H05 provides the centered affine ridge solver.
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    coef, intercept = fit_affine(x / scale, y, ridge * len(y))
    weights = coef / scale
    if not (np.isfinite(weights).all() and np.isfinite(intercept)):
        raise FloatingPointError("nonfinite ridge coefficients")
    if name == "dmdc":
        transition = np.eye(DMD_ORDER, k=-1)
        transition[0] = weights[:DMD_ORDER]
        radius = float(np.max(np.abs(np.linalg.eigvals(transition))))
        if radius >= 1.0:
            raise FloatingPointError(f"unstable DMDc companion spectral radius {radius}")
    return Model(name, weights, float(intercept))


def fit_models(train: Observation, tune: Observation) -> dict[str, Fit]:
    """Choose from the same ridge grid on the same independent tuning trajectory."""
    y, tuning_y = train.response[1:], tune.response[1:]
    finite = np.isfinite(y).all() and np.isfinite(tuning_y).all()
    result = {}
    for name in MODELS:
        candidates = []
        best = (float("inf"), None, None)
        if finite:
            x = _input_features(name, train.window.epsilon)
            if name == "dmdc":
                histories = lagged(train.response[:-1] - train.window.initial_offset, DMD_ORDER)
                x = np.column_stack((histories, x))
        for ridge in RIDGES:
            candidate = {"ridge": ridge, "tuning_rmse": None, "failure": None}
            try:
                if not finite:
                    raise FloatingPointError("nonfinite identification or tuning response")
                with np.errstate(over="raise", invalid="raise"):
                    model = _fit_candidate(name, x, y - train.window.initial_offset, ridge)
                    err = rms(model.predict(tune.window)[1:] - tuning_y)
                if not np.isfinite(err):
                    raise FloatingPointError("nonfinite tuning RMSE")
                candidate["tuning_rmse"] = err
                if err <= best[0]:
                    best = (err, ridge, model)
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                candidate["failure"] = str(exc)
            candidates.append(candidate)
        result[name] = Fit(best[2], best[1], candidates)
    return result


def predict_all(fits: dict[str, Fit], window: InputWindow) -> tuple[dict, dict]:
    """Retain raw outputs and numerical failures with the time axis intact."""
    predictions, failures = {}, {}
    for name, fit in fits.items():
        if fit.model is None:
            predictions[name] = np.full(window.epsilon.size + 1, np.nan)
            failures[name] = "all fit candidates rejected"
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            predictions[name] = fit.model.predict(window)
        if not np.isfinite(predictions[name]).all():
            failures[name] = "nonfinite blind rollout"
    return predictions, failures
