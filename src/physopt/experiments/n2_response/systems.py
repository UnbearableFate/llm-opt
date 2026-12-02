"""Full-dimensional translating quadratics and analytic controls."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from physopt.p0.h05.core import random_orthogonal

ETA = 0.25
MAX_EPSILON = 0.1
POSITIVE_FAMILIES = ("slow", "multiscale", "inverse")
FAMILIES = (*POSITIVE_FAMILIES, "switch", "memoryless", "null", "no_benefit")

# (nominal discrete poles, signed first-order probe impulse weights)
_MODES = {
    "slow": ((0.976,), (0.09,)),
    "multiscale": ((0.954, 0.827, 0.572), (0.07, 0.12, 0.14)),
    "inverse": ((0.965, 0.60), (-0.075, 0.165)),
}


@dataclass(frozen=True)
class System:
    family: str
    dimension: int
    hessians: tuple[np.ndarray, ...] = ()
    offset: np.ndarray | None = None
    probe_center: np.ndarray | None = None
    noise_sd: float = 0.006
    feedthrough: float = 0.0


def make_system(family: str, dimension: int, rng: np.random.Generator) -> System:
    if dimension not in (16, 128) or family not in FAMILIES:
        raise ValueError("require a development family and dimension 16 or 128")
    if family in ("null", "memoryless", "no_benefit"):
        gain = rng.uniform(0.7, 1.3) if family == "memoryless" else 0.0
        return System(family, dimension, feedthrough=gain)

    basis = random_orthogonal(rng, dimension)
    poles, weights = _MODES["inverse" if family == "switch" else family]
    rates = np.geomspace(0.2, 0.85, dimension)
    rates[: len(poles)] = 1 - np.array(poles) + rng.uniform(-0.003, 0.003, len(poles))
    gradient = rng.uniform(0.1, 0.3, dimension) / np.sqrt(dimension)
    gradient[: len(poles)] = rng.uniform(0.45, 0.65, len(poles))
    probe = np.zeros(dimension)
    probe[: len(poles)] = (
        np.array(weights) * rng.uniform(0.9, 1.1, len(poles)) / (ETA * gradient[: len(poles)])
    )
    hessians = ((basis * (rates / ETA)) @ basis.T,)
    if family == "switch":
        changed = rates.copy()
        changed[:2] = (0.65, 0.045)
        hessians += ((basis * (changed / ETA)) @ basis.T,)
    return System(family, dimension, hessians, basis @ (ETA * gradient / rates), basis @ probe)


@dataclass(frozen=True)
class Usage:
    steps: int
    gradient_calls: int
    draw_count: int
    draw_digest: str
    total_lr: float
    epsilon_sum: float


@dataclass(frozen=True)
class Trace:
    loss: np.ndarray  # (steps + 1,), index zero is the launch observation
    usage: Usage
    states: np.ndarray | None = None  # (steps + 1, dimension), if requested


@dataclass(frozen=True)
class Pair:
    intervention: Trace
    twin: Trace

    @property
    def response(self) -> np.ndarray:
        return self.intervention.loss - self.twin.loss


def validate_input(epsilon: np.ndarray) -> None:
    if (
        epsilon.ndim != 1
        or epsilon.size == 0
        or not np.isfinite(epsilon).all()
        or np.max(np.abs(epsilon)) > MAX_EPSILON
    ):
        raise ValueError(f"epsilon must be a finite nonempty vector bounded by {MAX_EPSILON}")


def simulate(
    system: System, epsilon: np.ndarray, draws: np.ndarray, *, record_states: bool = False
) -> Trace:
    """Run one branch from the nominal reference. Draws are standard normal (step, state)."""
    validate_input(epsilon)
    if draws.shape != (epsilon.size, system.dimension) or not np.isfinite(draws).all():
        raise ValueError("draws must be finite with shape (steps, dimension)")
    steps = epsilon.size
    loss = np.empty(steps + 1)
    states = np.zeros((steps + 1, system.dimension)) if record_states else None
    gradient_calls = draw_count = 0
    digest = ""
    if system.family in ("memoryless", "null"):
        # Algebraic readout; no optimizer state changes or gradient/noise calls.
        loss[0] = 1.0
        loss[1:] = 1.0 + system.feedthrough * epsilon
    elif system.family == "no_benefit":
        # Unit gradient in coordinate zero, in the frame translating at the nominal rate.
        # The realized probe objective depends only on cumulative extra step length.
        displacement = 0.0
        loss[0] = 0.5
        for t, u in enumerate(epsilon):
            displacement -= ETA * u
            gradient_calls += 1
            loss[t + 1] = 0.5 * (1.0 + displacement) ** 2
            if states is not None:
                states[t + 1, 0] = displacement
    else:
        state = np.zeros(system.dimension)
        loss[0] = 0.5 * (system.probe_center @ system.probe_center)
        gradients = tuple(hessian @ system.offset for hessian in system.hessians)
        draw_count = draws.size
        digest = hashlib.sha256(np.ascontiguousarray(draws, dtype="<f8").tobytes()).hexdigest()
        with np.errstate(over="ignore", invalid="ignore"):
            for t, u in enumerate(epsilon):
                regime = int(len(gradients) == 2 and t >= steps // 2)
                nominal = gradients[regime]
                direction = system.hessians[regime] @ state + nominal + system.noise_sd * draws[t]
                state -= ETA * ((1.0 + u) * direction - nominal)
                gradient_calls += 1
                residual = state - system.probe_center
                loss[t + 1] = 0.5 * (residual @ residual)
                if states is not None:
                    states[t + 1] = state

    epsilon_sum = math.fsum(epsilon)
    total_lr = ETA * (steps + epsilon_sum)
    return Trace(
        loss, Usage(steps, gradient_calls, draw_count, digest, total_lr, epsilon_sum), states
    )


def paired(
    system: System, epsilon: np.ndarray, draws: np.ndarray, *, record_states: bool = False
) -> Pair:
    return Pair(
        simulate(system, epsilon, draws, record_states=record_states),
        simulate(system, np.zeros_like(epsilon), draws, record_states=record_states),
    )
