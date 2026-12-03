"""Exact diagonal Gaussian moments, independent of staircase calibration."""

from dataclasses import dataclass
from math import lgamma

import numpy as np

SPECTRA = ("single", "log_uniform", "inverse_sqrt")
KAPPAS = (0.0, 0.5, 1.0)
ETA0 = 1.0


@dataclass(frozen=True)
class Modes:
    curvature: np.ndarray
    noise_variance: np.ndarray
    weight: np.ndarray

    def loss(self, variance):
        return variance @ (0.5 * self.weight * self.curvature)

    def equilibrium(self, eta):
        return eta * self.noise_variance / (self.curvature * (2 - eta * self.curvature))

    def log_contraction(self, eta):
        scaled = eta * self.curvature
        # log((1 - scaled)**2), retaining precision near zero and at complete contraction.
        with np.errstate(divide="ignore"):
            return 2 * np.log1p(np.where(scaled <= 1, -scaled, scaled - 2))

    def survival(self, eta, steps):
        steps = np.asarray(steps)
        exponent = np.zeros((*steps.shape, len(self.curvature)))
        np.multiply(
            steps[..., None],
            self.log_contraction(eta),
            out=exponent,
            where=steps[..., None] != 0,
        )
        return np.exp(exponent)

    def constant_fork(self, eta, steps):
        equilibrium = self.equilibrium(eta)
        if steps == 0:
            return equilibrium, np.zeros_like(equilibrium)
        exponent = steps * self.log_contraction(eta)
        return equilibrium * np.exp(exponent), equilibrium * -np.expm1(exponent)

    def record(self):
        return {
            "curvature": self.curvature.tolist(),
            "noise_variance": self.noise_variance.tolist(),
            "weight": self.weight.tolist(),
        }


def make_modes(spectrum, kappa, mode_count):
    if spectrum == "single":
        if kappa is not None or mode_count != 1:
            raise ValueError("single requires one mode and no kappa")
        return Modes(np.array([0.05]), np.ones(1), np.ones(1))
    if kappa not in KAPPAS or mode_count < 2:
        raise ValueError("multimode spectra require at least two modes and kappa in {0, 0.5, 1}")
    if spectrum == "log_uniform":
        curvature = np.geomspace(1e-5, 0.5, mode_count)
    elif spectrum == "inverse_sqrt":
        quantiles = (np.arange(mode_count) + 0.5) / mode_count
        curvature = (np.sqrt(1e-5) + quantiles * (np.sqrt(0.5) - np.sqrt(1e-5))) ** 2
    else:
        raise ValueError(f"unknown spectrum {spectrum!r}")
    return Modes(curvature, curvature**kappa, np.full(mode_count, 1 / mode_count))


def power_tail(power, steps):
    """Rates applied at t=0,...,D-1. The terminal rate at t=D is zero."""
    if not np.isfinite(power) or power <= 0 or steps < 1:
        raise ValueError("power and step count must be positive")
    return ETA0 * (np.arange(steps, 0, -1) / steps) ** power


def propagate(modes, rates, shared, fresh):
    """Carry covariance shared across replicas separately from independent noise."""
    for eta in rates:
        contraction = (1 - eta * modes.curvature) ** 2
        shared = contraction * shared
        fresh = contraction * fresh + eta**2 * modes.noise_variance
    return shared, fresh


def product_sum(modes, rates, shared, fresh):
    """Evaluate surviving products and the noise sum backwards through the schedule."""
    suffix = np.ones_like(shared)
    noise = np.zeros_like(fresh)
    for eta in reversed(rates):
        noise += eta**2 * modes.noise_variance * suffix
        suffix *= (1 - eta * modes.curvature) ** 2
    return suffix * shared, suffix * fresh + noise


def continuum_prefactor(modes, power):
    """Per-mode variance prefactor A in V(D) ~ A D**(-p/(p+1))."""
    index = (2 * power + 1) / (power + 1)
    scale = 2 * modes.curvature * ETA0 / (power + 1)
    return (
        ETA0**2
        * modes.noise_variance
        * np.exp(lgamma(index) - np.log(power + 1) - index * np.log(scale))
    )


def endpoint(modes, shared, fresh):
    total = float(modes.loss(shared + fresh))
    replica = float(modes.loss(fresh))
    midpoint = float(modes.loss(shared + fresh / 2))
    return {
        "total_loss": total,
        "replica_loss": replica,
        "shared_loss": float(modes.loss(shared)),
        "midpoint_loss": midpoint,
        "midpoint_replica_loss": 2 * (total - midpoint),
        "capture_fraction": replica / total,
        "shared_variance": shared.tolist(),
        "fresh_variance": fresh.tolist(),
    }
