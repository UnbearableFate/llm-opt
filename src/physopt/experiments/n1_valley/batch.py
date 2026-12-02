"""Fixed-step-size batch forks and their full-gradient-sample controls."""

from dataclasses import dataclass, replace

import numpy as np

from .model import ETA, Array, Cell, Valley, reduce_development
from .simulation import (
    Replicate,
    Seed,
    _equal_displacement,
    _path,
    checkpoint_weights,
    seed_entropy,
)

FAMILIES = {
    "weak": (0.45, 0.8, "positive"),
    "strong": (1.2, 0.8, "positive"),
    "harmonic": (0.0, 0.0, "zero_bias"),
    "reversed": (1.2, 0.8, "wrong_direction"),
    "no_noise": (1.2, 0.8, "unidentifiable"),
}
BATCH_NAMES = ("cold", "hot")
AVERAGES = tuple(f"{name}_{average}" for name in BATCH_NAMES for average in ("tail", "ema", "wsm"))
COOLDOWNS = tuple(f"{name}_cooldown" for name in BATCH_NAMES)
CONTROLS = (*AVERAGES, *COOLDOWNS)


@dataclass(frozen=True)
class Instance:
    cell: Cell
    family: str
    structure_seed: int
    anisotropic: bool

    @property
    def reversed(self) -> bool:
        return self.family == "reversed"


def instances(split: str) -> tuple[Instance, ...]:
    if split not in ("development", "holdout"):
        raise ValueError(f"unknown split {split!r}")
    dev = split == "development"
    return tuple(
        Instance(
            Cell(
                f"{'dev' if dev else 'hold'}-batch-{family}-{i:02d}",
                a if i % 2 == 0 else -a,
                q,
                0.0 if family == "no_noise" else (0.30 if i % 8 < 4 else 0.45),
                128 if dev else (512 if i % 4 < 2 else 1024),
                True,
            ),
            family,
            (91000 if dev else 92000) + 100 * j + i,
            i % 16 < 8,
        )
        for j, (family, (a, q, _)) in enumerate(FAMILIES.items())
        for i in range(1 if dev else 20)
    )


def resize(instance: Instance, fast_dim: int | None, steps: int | None) -> Instance:
    return replace(instance, cell=reduce_development(instance.cell, fast_dim, steps))


def batch_sizes(cell: Cell) -> tuple[int, int, int]:
    if cell.batch < 4 or cell.batch % 4:
        raise ValueError("batch must be a positive multiple of four")
    return cell.batch, cell.batch // 2, cell.batch // 4


def cost_plan(instance: Instance, calibration_draws: int) -> dict:
    """Charge the deployed pair for frozen-state calibration and both trajectories."""
    if calibration_draws < 4 or calibration_draws % 2:
        raise ValueError("calibration draws per batch must be even and at least four")
    cell = instance.cell
    cold, hot, third = batch_sizes(cell)
    calibration_samples = calibration_draws * (cold + hot)
    pair_samples = cell.steps * (cold + hot)
    total = calibration_samples + pair_samples
    cold_steps, hot_steps = (total // b for b in (cold, hot))
    branch_time = [ETA * (cell.steps // 2), ETA * cell.steps]
    controls = {}
    for name, batch, steps in zip(BATCH_NAMES, (cold, hot), (cold_steps, hot_steps), strict=True):
        controls[name] = {
            "batch": batch,
            "gradient_steps": steps,
            "gradient_samples": steps * batch,
            "constant_cumulative_step_size": steps * ETA,
            "cooldown_cumulative_step_size": steps * ETA / 2,
            "constant_tail": [steps // 2 + 1, steps],
        }
    return {
        "matching_unit": "gradient_samples",
        "calibration_update_draws": 2 * calibration_draws,
        "calibration_gradient_samples": calibration_samples,
        "deployed_pair_gradient_samples": pair_samples,
        "deployment_total_gradient_samples": total,
        "deployment_branch_gradient_steps": cell.steps,
        "deployment_branch_tail": [cell.steps // 2 + 1, cell.steps],
        "deployment_branch_time_interval": branch_time,
        "controls": controls,
        "unique_gradient_steps_per_prediction_or_label_repeat": (
            2 * (cold_steps + hot_steps) + 2 * cell.steps
        ),
        "unique_gradient_samples_per_prediction_or_label_repeat": 4 * total + cell.steps * cold,
        "third_point_calibration_gradient_samples": calibration_draws * third,
        "third_point_trajectory_gradient_samples_per_repeat": cell.steps * third,
        "mechanism_fit_gradient_samples_per_repeat": pair_samples,
        "noiseless_reference_gradient_steps": cell.steps,
        "matched_temperature_lr": {
            "eta": ETA / 2,
            "batch": hot,
            "gradient_steps": 2 * cell.steps,
            "gradient_samples": cell.steps * cold,
            "cumulative_step_size": ETA * cell.steps,
            "tail": [cell.steps + 1, 2 * cell.steps],
            "time_interval": branch_time,
        },
    }


def noise_scale(instance: Instance) -> Array:
    d = instance.cell.fast_dim
    variance = np.geomspace(0.25, 4.0, d) if instance.anisotropic else np.ones(d)
    return instance.cell.sigma * np.sqrt(variance / variance.mean())


def _rng(cell: Cell, seed: Seed, child: int) -> np.random.Generator:
    root = np.random.SeedSequence(seed_entropy(cell, seed), spawn_key=(child,))
    return np.random.Generator(np.random.PCG64(root))


def batch_noise(
    instance: Instance, seed: Seed, steps: tuple[int, int, int], shared: bool
) -> tuple[Array, Array, Array]:
    """One Gaussian mean per batch, including exact shared-prefix sample means."""
    cell = instance.cell
    dims = cell.fast_dim
    cold_batch, hot_batch, third_batch = batch_sizes(cell)
    cold, hot, third = steps
    scale = noise_scale(instance)
    if not shared:
        return tuple(
            _rng(cell, seed, child).standard_normal((length, dims)) * (scale / np.sqrt(b))
            for child, (length, b) in enumerate(zip(steps, (cold_batch, hot_batch, third_batch)))
        )

    if cold > hot:
        raise ValueError("shared batches require cold steps <= hot steps")
    scale = scale / np.sqrt(third_batch)
    first = _rng(cell, seed, 0).standard_normal((max(hot, third), dims)) * scale
    second = _rng(cell, seed, 1).standard_normal((hot, dims)) * scale
    remainder = _rng(cell, seed, 2).standard_normal((cold, dims)) * (scale * np.sqrt(2))
    hot_draws = (first[:hot] + second) / 2
    cold_draws = (2 * hot_draws[:cold] + remainder) / 4
    return cold_draws, hot_draws, first[:third]


def _tail(path: Array) -> Array:
    return path[(len(path) - 1) // 2 + 1 :].mean(axis=0)


def simulate(
    instance: Instance, valley: Valley, seeds: list[Seed], shared: bool, c: float, costs: dict
) -> list[Replicate]:
    if c <= 1 or not np.isfinite(c):
        raise ValueError("require an identifiable calibrated ratio greater than one")
    n = instance.cell.steps
    steps = tuple(costs["controls"][name]["gradient_steps"] for name in BATCH_NAMES)
    coefficients = {name: checkpoint_weights(length) for name, length in zip(BATCH_NAMES, steps)}
    sign = -1 if instance.reversed else 1
    coefficient = sign / (c - 1)
    results = []
    for start in range(0, len(seeds), 16):
        chunk = seeds[start : start + 16]
        draws = zip(
            *(batch_noise(instance, seed, (*steps, 0), shared)[:2] for seed in chunk), strict=True
        )
        positions = {}
        for name, length, noise in zip(BATCH_NAMES, steps, draws, strict=True):
            noise = np.stack(noise, axis=1)
            path = _path(valley, noise, np.full(length, ETA))
            ema, wsm = (coefficients[name][key] for key in ("ema", "wsm"))
            positions[f"{name}_tail"] = _tail(path)
            positions[f"{name}_ema"] = np.einsum("t,tij->ij", ema, path)
            positions[f"{name}_wsm"] = np.einsum("t,tij->ij", wsm, path)
            if name in ("cold", "hot"):
                positions[f"{name}_branch"] = _tail(path[: n + 1])
            if name == "cold":
                direction = path[n] - positions["cold_branch"]
            del path
            positions[f"{name}_cooldown"] = _path(valley, noise, np.linspace(ETA, 0, length))[
                -1
            ].copy()

        cold, hot = positions["cold_branch"], positions["hot_branch"]
        shift = coefficient * (cold - hot)
        positions["extrapolate"] = cold + shift
        radius = np.linalg.norm(shift, axis=-1)
        random = np.stack(
            [_rng(instance.cell, seed, 3).standard_normal(cold.shape[-1]) for seed in chunk]
        )
        positions["random_direction"] = _equal_displacement(cold, random, radius)
        positions["trajectory_direction"] = _equal_displacement(cold, direction, radius)

        # Same integrated time and nominal eta/B as (eta, B, N), separate random numbers.
        half_eta = ETA / 2
        equal_temperature = np.stack(
            [
                _rng(instance.cell, seed, 4).standard_normal((2 * n, instance.cell.fast_dim))
                for seed in chunk
            ],
            axis=1,
        ) * (noise_scale(instance) / np.sqrt(instance.cell.batch // 2))
        positions["matched_temperature_lr"] = _tail(
            _path(valley, equal_temperature, np.full(2 * n, half_eta))
        )

        results.extend(
            Replicate(seed, {arm: points[i].copy() for arm, points in positions.items()})
            for i, seed in enumerate(chunk)
        )
    return results


def branch_means(
    instance: Instance,
    valley: Valley,
    seeds: list[Seed],
    shared: bool,
    *,
    third_only: bool = False,
    antithetic: bool = False,
) -> tuple[Array, ...]:
    """Collect verification tails, averaging two full trajectories per antithetic seed."""
    n = instance.cell.steps
    draws = [
        batch_noise(instance, seed, (0, 0, n), shared)[2:]
        if third_only
        else batch_noise(instance, seed, (n, n, 0), shared)[:2]
        for seed in seeds
    ]
    rates = np.full(n, ETA)
    means = []
    for branch in zip(*draws, strict=True):
        noise = np.stack(branch, axis=1)
        if antithetic:
            noise = np.concatenate((noise, -noise), axis=1)
        tail = _tail(_path(valley, noise, rates))
        if antithetic:
            positive, negative = np.split(tail, 2)
            tail = (positive + negative) / 2
        means.append(tail)
    return tuple(means)


def coefficients(costs: dict) -> dict:
    return {
        name: {
            kind: values.tolist()
            for kind, values in checkpoint_weights(row["gradient_steps"]).items()
        }
        for name, row in costs["controls"].items()
    }
