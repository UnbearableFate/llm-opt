"""The controlled plant, its real optimizer, and the evaluator-only analytic reference."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from math import hypot, sqrt

import numpy as np

ACTIONS = (0.0, 0.5, 1.0)
FULL = len(ACTIONS) - 1
WARMUP = 4
HISTORY = 4
ISSUE = WARMUP + HISTORY
RESPONSE = 5
BLOCK = 16
PROBES = ("visible", "hidden", "optimizer")
STRATA = {
    "constant": ("nominal", "length"),
    "current": ("nominal", "smoothing"),
    "hidden": ("nominal", "zero", "fast"),
    "null": ("nominal", "white"),
}
B1, B2, EPS = 0.6, 0.8, 0.07
EMA = 0.8
Y_DECAY = 0.03
BASE_LOAD = 0.48
WHITE_SD = 0.35


@dataclass(frozen=True)
class State:
    theta: tuple[float, float]
    m: tuple[float, float] = (0.0, 0.0)
    v: tuple[float, float] = (0.0, 0.0)
    step: int = 0
    error: float = 0.0


@dataclass(frozen=True)
class Observation:
    """One completed real update. No state reference, group key or evaluator fields."""

    step: int
    x: float
    u: float
    log_rms: tuple[float, float, float]
    log_lr: float
    m_hat: float
    inv_scale: float


@dataclass(frozen=True)
class Step:
    state: State
    gradient: tuple[float, float]
    proposal: tuple[float, float]
    applied: tuple[float, float]
    observation: Observation
    target_norm: float


@dataclass(frozen=True)
class System:
    family: str
    setting: str
    lr: float
    stiffness: float
    decay: tuple[float, float]
    pulse: tuple[float, ...]


@dataclass(frozen=True)
class Launch:
    state: State
    history: tuple[Observation, ...]
    visible: float
    hidden: float
    smooth: float


@dataclass(frozen=True)
class Forcing:
    gradient: float
    demand: float


def moment(g: float, m: float, v: float, n: int) -> tuple[float, float, float, float]:
    m = B1 * m + (1 - B1) * g
    v = B2 * v + (1 - B2) * g * g
    corrected = m / (1 - B1**n)
    inverse = 1 / (sqrt(v / (1 - B2**n)) + EPS)
    return m, v, corrected, inverse


def step(
    s: State,
    gradient: tuple[float, float],
    lr: float,
    a: float = 1.0,
    *,
    decay: tuple[float, float],
    norm: bool = False,
) -> Step:
    if a not in ACTIONS:
        raise ValueError("action outside the sealed menu")
    n = s.step + 1
    x, y = (moment(g, m, v, n) for g, m, v in zip(gradient, s.m, s.v, strict=True))
    m, v = (x[0], y[0]), (x[1], y[1])
    dx, dy = -lr * x[2] * x[3], -lr * y[2] * y[3]
    target_norm = hypot(a * dx, dy)
    if norm:
        raw_norm = hypot(dx, dy)
        scale = target_norm / raw_norm if raw_norm else 0.0
        applied = (scale * dx, scale * dy)
    else:
        applied = (a * dx, dy)
    theta = tuple(
        (1 - lr * wd) * value + delta
        for wd, value, delta in zip(decay, s.theta, applied, strict=True)
    )
    logs = tuple(0.5 * np.log((a0 * a0 + a1 * a1) / 2 + 1e-24) for a0, a1 in (gradient, m, v))
    observation = Observation(n, theta[0], dx / lr, logs, np.log(lr), x[2], x[3])
    return Step(
        State(theta, m, v, n, s.error), gradient, (dx, dy), applied, observation, target_norm
    )


def ema(values: tuple[float, ...]) -> float:
    out = 0.0
    for value in values:
        out = EMA * out + (1 - EMA) * value
    return out


def balanced_pulse(decay: float) -> tuple[float, ...]:
    """Opposite-sign twins return to the same projected x, m, v after three pulses."""
    first = 0.6
    m1, v1, mh1, inv1 = moment(first, 0.0, 0.0, WARMUP + 1)
    low, high = -8.0, 0.0
    for _ in range(53):
        middle = (low + high) / 2
        _, _, mh2, inv2 = moment(middle, m1, v1, WARMUP + 2)
        if mh2 * inv2 + decay * mh1 * inv1 > 0.0:
            high = middle
        else:
            low = middle
    second = (low + high) / 2
    third = -B1 * (B1 * m1 + (1 - B1) * second) / (1 - B1)
    return first, second, third


def system(family: str, setting: str, rng: np.random.Generator) -> System:
    if setting not in STRATA.get(family, ()):
        raise ValueError(f"unknown family/setting: {family}/{setting}")
    lr = float(rng.uniform(0.09, 0.11))
    retention = 0.98 if setting == "smoothing" else EMA
    decay = ((1 - retention) / lr, Y_DECAY)
    return System(
        family, setting, lr, float(rng.uniform(0.25, 0.45)), decay, balanced_pulse(retention)
    )


def y_gradient(plant: System, y: float) -> float:
    return -0.4 if plant.setting == "length" else plant.stiffness * (y - 1.0)


def warm(plant: System, theta: tuple[float, float]) -> State:
    state = State(theta)
    for _ in range(WARMUP):
        state = step(
            state, (0.0, y_gradient(plant, state.theta[1])), plant.lr, decay=plant.decay
        ).state
    return state


def prefix(plant: System, state: State, hidden: float, probe: str | None = None) -> Launch:
    """Perturb between updates. Only completed real steps enter the history."""
    if state.step != WARMUP:
        raise ValueError("prefix requires the pre-intervention checkpoint")
    if probe == "visible":
        state = replace(state, theta=(state.theta[0] + 0.45, state.theta[1]))
    elif probe == "hidden":
        hidden = -hidden
    elif probe == "optimizer":
        state = replace(state, m=(state.m[0] + 0.08, state.m[1]))
    elif probe is not None:
        raise ValueError(f"unknown probe: {probe}")
    history = []
    pulse = 0.0 if plant.setting == "zero" else hidden
    for drive in (*(pulse * g for g in plant.pulse), -0.5):
        result = step(
            state, (drive, y_gradient(plant, state.theta[1])), plant.lr, decay=plant.decay
        )
        state = result.state
        history.append(result.observation)
    retention = 1 - plant.lr * plant.decay[0]
    visible = float(np.clip(state.theta[0] / retention**ISSUE, -1.0, 1.0))
    u = tuple(row.u for row in history)
    smooth = float(np.tanh(100 * (ema(u) - (1 - EMA) * u[-1])))
    return Launch(state, tuple(history), visible, hidden, smooth)


def forcing(plant: System, launch: Launch, j: int, white: float) -> Forcing:
    """The sampled sensor drives the projected gradient and the physical load."""
    coupling = 0.0
    demand = BASE_LOAD
    if plant.setting == "smoothing":
        coupling = launch.smooth
        demand += 0.39 * coupling
    elif plant.setting == "fast":
        coupling = launch.hidden * (-1) ** j
        demand += 0.39 * coupling
    elif plant.setting == "white":
        coupling = white
    elif plant.family == "hidden" and plant.setting != "zero":
        coupling = launch.hidden
        demand += 0.39 * coupling
    elif plant.family == "current":
        demand += 0.42 * launch.visible
    elif plant.family == "null":
        demand = 1.35
    if plant.setting == "length":
        demand = 0.933
    return Forcing(-0.48 + 0.09 * launch.visible + 0.16 * coupling, plant.lr * demand)


def white_gate(plant: System, applied_x: float) -> int:
    """An actuator-controlled sign of an independent, symmetric load impulse."""
    return 1 if abs(applied_x) >= 0.35 * plant.lr else -1


def actuator(plant: System, applied: tuple[float, float], disturbance: float) -> float:
    if plant.setting == "zero":
        return 0.0
    if plant.setting == "white":
        return WHITE_SD * plant.lr * white_gate(plant, applied[0]) * disturbance
    if plant.setting == "length":
        return hypot(*applied)
    return applied[0] + 0.08 * applied[1]


def rollout(
    plant: System, launch: Launch, draws: np.ndarray, a: float = 1.0, *, norm: bool = False
) -> tuple[Step, ...]:
    state = launch.state
    records = []
    for j, (white, disturbance) in enumerate(draws):
        inputs = forcing(plant, launch, j, float(white))
        real = step(
            state,
            (inputs.gradient, y_gradient(plant, state.theta[1])),
            plant.lr,
            a,
            decay=plant.decay,
            norm=norm,
        )
        state = replace(
            real.state,
            error=state.error + actuator(plant, real.applied, float(disturbance)) - inputs.demand,
        )
        records.append(replace(real, state=state))
    return tuple(records)


def projected(trace: tuple[Step, ...]) -> np.ndarray:
    return np.asarray([row.observation.u for row in trace])


def reference_response(plant: System, launch: Launch) -> np.ndarray:
    """Exact conditional mean of five full real proposals, given the complete prefix state."""
    paths = product((-1, 1), repeat=RESPONSE) if plant.setting == "white" else [(0,) * RESPONSE]
    return np.mean(
        [
            projected(rollout(plant, launch, np.column_stack((bits, np.zeros(RESPONSE)))))
            for bits in paths
        ],
        axis=0,
    )


def analytic(plant: System, launch: Launch, probe_sd: float) -> np.ndarray:
    """Expected terminal loss of every projected action, independent of rollout and probes."""
    if plant.setting in ("zero", "white"):
        mean_error = launch.state.error - BLOCK * plant.lr * BASE_LOAD
        variance = BLOCK * (WHITE_SD * plant.lr) ** 2 if plant.setting == "white" else 0.0
        return np.full(len(ACTIONS), mean_error**2 + variance + probe_sd**2)

    # Projected actions leave the complementary coordinate and both gradient drivers unchanged.
    # Compute those two open-loop proposal sequences once, independently of the branch executor.
    state = launch.state
    yg = state.theta[1]
    mx, my = state.m
    vx, vy = state.v
    dx, dy, demand = [], [], []
    for j in range(BLOCK):
        inputs = forcing(plant, launch, j, 0.0)
        t = state.step + j + 1
        mx, vx, mh, inv = moment(inputs.gradient, mx, vx, t)
        my, vy, nh, jnv = moment(y_gradient(plant, yg), my, vy, t)
        dx.append(-plant.lr * mh * inv)
        dy.append(-plant.lr * nh * jnv)
        yg = (1 - plant.lr * plant.decay[1]) * yg + dy[-1]
        demand.append(inputs.demand)
    dx, dy = np.asarray(dx), np.asarray(dy)
    a = np.asarray(ACTIONS)
    increments = (
        np.hypot(a[:, None] * dx, dy).sum(axis=1)
        if plant.setting == "length"
        else a * dx.sum() + 0.08 * dy.sum()
    )
    error = launch.state.error + increments - sum(demand)
    return error**2 + probe_sd**2
