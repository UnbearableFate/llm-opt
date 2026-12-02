"""Paired noise, deterministic budgets, and candidate positions for one valley cell."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .model import ETA, Array, Cell, Valley

DOMAINS = {
    "prediction": 101,
    "label": 102,
    "calibration": 103,
    "mechanism": 104,
    "third_point": 105,
    "third_calibration": 106,
    "iid_curve_fit": 108,
    "iid_curve_third": 109,
    "antithetic_curve_fit": 110,
    "antithetic_curve_third": 111,
}
EMA_DECAY = 0.98
CHUNK_SIZE = 32

PRIMARY_CONTROLS = ("hot_tail", "cold_tail")
ARMS = (
    "hot_branch",
    "cold_branch",
    "extrapolate",
    "hot_tail",
    "cold_tail",
    "cooldown",
    "hot_ema",
    "cold_ema",
    "hot_wsm",
    "cold_wsm",
    "random_direction",
    "trajectory_direction",
)


@dataclass(frozen=True)
class Seed:
    root: int
    domain: str
    index: int


@dataclass
class Replicate:
    seed: Seed
    positions: dict[str, Array]


def seed_entropy(cell: Cell, seed: Seed) -> list[int]:
    if seed.root < 0 or seed.index < 0:
        raise ValueError("seed root and repeat index must be nonnegative")
    tag = sha256(cell.id.encode()).digest()[:16]
    return [seed.root, DOMAINS[seed.domain], seed.index] + [
        int.from_bytes(tag[i : i + 4], "little") for i in range(0, len(tag), 4)
    ]


def noise(cell: Cell, seed: Seed) -> tuple[Array, Array, Array]:
    """Each draw models exactly the mean of B independent Gaussian sample gradients."""
    children = np.random.SeedSequence(seed_entropy(cell, seed)).spawn(3)
    cold_rng, hot_rng, direction_rng = (np.random.Generator(np.random.PCG64(s)) for s in children)
    n = cell.steps
    cold = cold_rng.standard_normal((3 * n, cell.fast_dim))
    hot = hot_rng.standard_normal((3 * n, cell.fast_dim))
    if cell.shared_noise:
        hot[:n] = (cold[: 2 * n : 2] + cold[1 : 2 * n : 2]) / np.sqrt(2)
    scale = cell.sigma / np.sqrt(cell.batch)
    return hot * scale, cold * scale, direction_rng.standard_normal(cell.fast_dim + 1)


def cooldown_rates(n: int, eta: float = ETA) -> Array:
    return np.linspace(eta, 0, 3 * n)


def weights(n: int) -> dict[str, Array]:
    return checkpoint_weights(3 * n)


def checkpoint_weights(steps: int) -> dict[str, Array]:
    """Checkpoint weights, including checkpoint 0."""
    ema = np.r_[EMA_DECAY**steps, (1 - EMA_DECAY) * EMA_DECAY ** np.arange(steps - 1, -1, -1)]
    lr_fraction = np.linspace(1, 0, steps)
    wsm = np.r_[1 - lr_fraction[0], lr_fraction[:-1] - lr_fraction[1:], lr_fraction[-1]]
    return {"ema": ema, "wsm": wsm}


def cost_plan(cell: Cell) -> dict:
    n = cell.steps

    def trajectory(steps: int, rate: float, tail_start: int | None = None) -> dict:
        result = {
            "gradient_steps": steps,
            "gradient_samples": steps * cell.batch,
            "cumulative_step_size": steps * rate,
        }
        if tail_start is not None:
            result["tail"] = {
                "first_post_update_step": tail_start + 1,
                "last_post_update_step": steps,
                "count": steps - tail_start,
                "time_interval": [tail_start * rate, steps * rate],
            }
        return result

    paths = {
        "hot_branch": trajectory(n, ETA, n // 2),
        "cold_branch": trajectory(2 * n, ETA / 2, n),
        "hot_full": trajectory(3 * n, ETA, 3 * n // 2),
        "cold_full": trajectory(3 * n, ETA / 2, 3 * n // 2),
        "cooldown": {
            "gradient_steps": 3 * n,
            "gradient_samples": 3 * n * cell.batch,
            "cumulative_step_size": float(cooldown_rates(n).sum()),
            "nonzero_updates": 3 * n - 1,
        },
    }
    by_arm = {}
    for arm in ARMS:
        readout = {}
        if arm in ("extrapolate", "random_direction", "trajectory_direction"):
            used = ("hot_branch", "cold_branch")
            readout["branch_tails"] = list(used)
            if arm == "extrapolate":
                readout["coefficients"] = {"hot_branch": -1, "cold_branch": 2}
        elif arm == "cooldown":
            used = (arm,)
            readout["last_post_update_step"] = 3 * n
        elif arm in ("hot_branch", "cold_branch"):
            used = (arm,)
            readout["tail"] = paths[arm]["tail"]
        else:
            temperature, method = arm.split("_")
            used = (temperature + "_full",)
            if method == "tail":
                readout["tail"] = paths[used[0]]["tail"]
            else:
                readout["checkpoint_weights"] = method
        by_arm[arm] = {
            key: sum(paths[path][key] for path in used)
            for key in ("gradient_steps", "gradient_samples", "cumulative_step_size")
        }
        by_arm[arm]["paths"] = list(used)
        by_arm[arm]["readout"] = readout
    return {
        "paths": paths,
        "arms": by_arm,
        "executed_unique_gradient_steps_per_repeat": 9 * n,
        "executed_unique_gradient_samples_per_repeat": 9 * n * cell.batch,
    }


def _path(valley: Valley, draws: Array, rates: Array) -> Array:
    steps, count, fast_dim = draws.shape
    path = np.empty((steps + 1, count, fast_dim + 1))
    path[0] = valley.fork
    for i, eta in enumerate(rates):
        grad = valley.gradient(path[i])
        grad[:, :-1] += draws[i]
        path[i + 1] = path[i] - eta * grad
    if not np.isfinite(path).all():
        raise FloatingPointError(f"nonfinite trajectory in {valley.cell.id}")
    return path


def _constant_arms(path: Array, branch: str, branch_steps: int, coefficients: dict) -> dict:
    return {
        f"{branch}_branch": path[branch_steps // 2 + 1 : branch_steps + 1].mean(axis=0),
        f"{branch}_tail": path[(len(path) - 1) // 2 + 1 :].mean(axis=0),
        f"{branch}_ema": np.einsum("t,tij->ij", coefficients["ema"], path),
        f"{branch}_wsm": np.einsum("t,tij->ij", coefficients["wsm"], path),
    }


def _equal_displacement(base: Array, direction: Array, radius: Array) -> Array:
    norm = np.linalg.norm(direction, axis=-1)
    if np.any((norm == 0) & (radius != 0)):
        raise ValueError("nonzero displacement requires a nonzero control direction")
    scale = np.divide(radius, norm, out=np.zeros_like(radius), where=norm != 0)
    return base + direction * scale[:, None]


def simulate(valley: Valley, seeds: list[Seed]) -> list[Replicate]:
    """Simulate trajectories without evaluating any candidate's objective."""
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate repeat seeds")
    cell = valley.cell
    n = cell.steps
    coefficients = weights(n)
    repeats = []
    for start in range(0, len(seeds), CHUNK_SIZE):
        chunk = seeds[start : start + CHUNK_SIZE]
        hot, cold, directions = zip(*(noise(cell, seed) for seed in chunk), strict=True)
        hot_path = _path(valley, np.stack(hot, axis=1), np.full(3 * n, ETA))
        arms = _constant_arms(hot_path, "hot", n, coefficients)
        del hot_path

        cold_draws = np.stack(cold, axis=1)
        cold_path = _path(valley, cold_draws, np.full(3 * n, ETA / 2))
        arms.update(_constant_arms(cold_path, "cold", 2 * n, coefficients))
        c, h = arms["cold_branch"], arms["hot_branch"]
        displacement = c - h
        arms["extrapolate"] = 2 * c - h
        radius = np.linalg.norm(displacement, axis=-1)
        arms["random_direction"] = _equal_displacement(c, np.stack(directions), radius)
        arms["trajectory_direction"] = _equal_displacement(c, cold_path[2 * n] - c, radius)
        del cold_path

        arms["cooldown"] = _path(valley, cold_draws, cooldown_rates(n))[-1].copy()
        repeats.extend(
            Replicate(seed, {arm: arms[arm][i].copy() for arm in ARMS})
            for i, seed in enumerate(chunk)
        )
    return repeats
