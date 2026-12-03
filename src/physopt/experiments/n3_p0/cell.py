"""Run and report one paired instance. Replicates estimate within-instance moments."""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict
from time import perf_counter, process_time

import numpy as np

from .design import Cell, Layout, Schedule, Stream, draw_residuals, make_instance
from .dynamics import endpoint, excess_loss, fixed_gradient_power, momentum_prediction


def _digest(values: np.ndarray, dtype: str) -> str:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
    digest.update(np.asarray(values, dtype=dtype).tobytes())
    return digest.hexdigest()


def _ordered(values: np.ndarray, order: np.ndarray) -> np.ndarray:
    return values[np.arange(len(order))[:, None], order]


def _canonical_rows(layout: Layout) -> np.ndarray:
    # Each canonical member row has a unique first example ID within its buffer.
    return np.argsort(layout.members[..., 0], axis=1)


def _audit(schedule: Schedule) -> dict:
    layout = schedule.layout
    exposure = np.sort(layout.members.reshape(len(layout.members), -1), axis=1)
    return {
        "batch_layout": layout.kind,
        "batch_reconstituted": layout.kind != "fixed",
        "per_buffer_exposure_digest": _digest(exposure, "<i8"),
        "batch_membership_multiset_digest": _digest(
            _ordered(layout.members, _canonical_rows(layout)), "<i8"
        ),
        "batch_order_digest": _digest(_ordered(layout.members, schedule.order), "<i8"),
    }


def _curvature_scale(cell: Cell, layout: Layout) -> np.ndarray:
    return 1 + cell.curvature_contrast * layout.feature_sums / cell.batch_size


def _signals(cell: Cell, layout: Layout) -> np.ndarray:
    return layout.feature_sums * (cell.feature_scale / cell.batch_size)


def _offsets(cell: Cell, layouts: dict[str, Layout], residuals: np.ndarray) -> dict:
    return {
        name: _signals(cell, layout)[..., None] + residuals[layout.members].mean(axis=2)
        for name, layout in layouts.items()
    }


def _endpoint_observation(
    cell: Cell, scale: np.ndarray, offset: np.ndarray, name: str, stream: Stream, index: int
) -> dict:
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            x = endpoint(cell, scale, offset)
            return {
                "replicate": index,
                "excess_loss": excess_loss(x, cell.curvature),
                "slow_coordinate": float(x[0]),
            }
    except FloatingPointError as exc:
        raise ValueError(f"nonfinite endpoint in {stream.name} replicate {index}, {name}") from exc


def _endpoint_summary(rows: list[dict]) -> dict:
    slow = np.array([row["slow_coordinate"] for row in rows])
    loss = np.array([row["excess_loss"] for row in rows])
    return {
        "replicates": rows,
        "excess_loss_mean": float(loss.mean()),
        "excess_loss_mean_mc_se": float(loss.std(ddof=1) / np.sqrt(len(rows))),
        "slow_coordinate_mean": float(slow.mean()),
        "slow_coordinate_variance": float(slow.var(ddof=1)),
    }


def _r2(signal: np.ndarray, offsets: np.ndarray) -> float | None:
    signal = signal.reshape(-1, 1)
    offsets = offsets.reshape(len(signal), -1)
    centered = offsets - offsets.mean(axis=0)
    tss = float(np.sum(centered**2))
    if tss == 0:
        return None
    residual = offsets - signal
    return 1 - float(np.sum((residual - residual.mean(axis=0)) ** 2)) / tss


def _variance_fraction(signal: float, residual: float) -> float | None:
    total = signal + residual
    return signal / total if total > 0 else None


def _fractional_reduction(value: float, baseline: float) -> float | None:
    return float(1 - value / baseline) if baseline else None


@np.errstate(over="raise", invalid="raise", divide="raise")
def run_cell(cell: Cell) -> dict:
    """Return JSON-compatible results for one public feature and batch/order instance."""
    wall_start, cpu_start = perf_counter(), process_time()
    instance = make_instance(cell)
    layouts = {schedule.layout.kind: schedule.layout for schedule in instance.schedules.values()}
    scales_by_layout = {name: _curvature_scale(cell, layout) for name, layout in layouts.items()}
    scales = {
        name: _ordered(scales_by_layout[schedule.layout.kind], schedule.order)
        for name, schedule in instance.schedules.items()
    }
    bins = cell.band_bins
    curvature = cell.curvature
    weights = curvature / curvature.sum()
    setup_wall, setup_cpu = perf_counter(), process_time()

    if cell.optimizer == "momentum":
        predictions = {
            name: momentum_prediction(
                cell, scales[name], _ordered(_signals(cell, schedule.layout), schedule.order)
            )
            for name, schedule in instance.schedules.items()
        }
    else:
        predictor_rows = {name: [] for name in instance.schedules}
        for index in range(cell.predictor_replicates):
            stream = Stream.PREDICTOR_RESIDUALS
            offsets = _offsets(cell, layouts, draw_residuals(cell, stream, index))
            for name, schedule in instance.schedules.items():
                predictor_rows[name].append(
                    _endpoint_observation(
                        cell,
                        scales[name],
                        _ordered(offsets[schedule.layout.kind], schedule.order),
                        name,
                        stream,
                        index,
                    )
                )
        predictions = {
            name: {"method": "independent_conditional_monte_carlo", **_endpoint_summary(rows)}
            for name, rows in predictor_rows.items()
        }
    prediction_wall, prediction_cpu = perf_counter(), process_time()

    observations = {name: [] for name in instance.schedules}
    example_r2 = []
    example_signal = cell.feature_scale * instance.labels
    batch_r2 = {kind: [] for kind in layouts}
    for index in range(cell.outcome_replicates):
        stream = Stream.OUTCOME_RESIDUALS
        residuals = draw_residuals(cell, stream, index)
        offsets = _offsets(cell, layouts, residuals)
        example_r2.append(_r2(example_signal, residuals + example_signal[:, None]))
        gradients = {}
        gradient_digests = {}
        for kind, layout in layouts.items():
            batch_r2[kind].append(_r2(_signals(cell, layout), offsets[kind]))
            gradients[kind] = (
                offsets[kind]
                + scales_by_layout[kind][..., None] * curvature * cell.probe_displacement
            )
            gradient_digests[kind] = _digest(
                _ordered(gradients[kind], _canonical_rows(layout)), "<f8"
            )
        for name, schedule in instance.schedules.items():
            kind = schedule.layout.kind
            row = _endpoint_observation(
                cell, scales[name], _ordered(offsets[kind], schedule.order), name, stream, index
            )
            power, total = fixed_gradient_power(
                _ordered(gradients[kind], schedule.order), bins, weights
            )
            observations[name].append(
                {
                    **row,
                    "band_power_by_buffer": power.tolist(),
                    "nonzero_power_by_buffer": total.tolist(),
                    "band_power_mean": float(power.mean()),
                    "nonzero_power_mean": float(total.mean()),
                    "fixed_gradient_multiset_digest": gradient_digests[kind],
                }
            )
    measurement_wall, measurement_cpu = perf_counter(), process_time()

    batch_residual_var = cell.residual_scale**2 / cell.batch_size
    if cell.residual_law == "fixed-buffer-mean":
        n = cell.examples_per_buffer
        batch_residual_var *= (n - cell.batch_size) / (n - 1)
    arms = {}
    for name, schedule in instance.schedules.items():
        measured = _endpoint_summary(observations[name])
        for field in ("band_power_mean", "nonzero_power_mean"):
            measured[field] = float(np.mean([row[field] for row in observations[name]]))
        arms[name] = {
            "audit": _audit(schedule),
            "prediction": predictions[name],
            "measurement": measured,
            "r2_at_minimizer": {
                "oracle_batch_given_layout": _variance_fraction(
                    float(_signals(cell, schedule.layout).var()), batch_residual_var
                ),
                "measured_batch_by_outcome_replicate": batch_r2[schedule.layout.kind],
            },
        }
    baseline = arms["same_batch_random"]["measurement"]
    reductions = {}
    for name, arm in arms.items():
        if name != "same_batch_random":
            reductions[name] = {
                field: _fractional_reduction(arm["measurement"][field], baseline[field])
                for field in ("excess_loss_mean", "slow_coordinate_variance", "band_power_mean")
            }
    return {
        "schema_version": 1,
        "status": "complete",
        "config": {
            **asdict(cell),
            "band_periods": list(cell.band_periods),
            "resolved_learning_rate": cell.step_size,
        },
        "seed": {
            "instance": cell.seed,
            "generator": "NumPy PCG64",
            "spawn_key": ["namespace", "zero_based_replicate"],
            "namespaces": {stream.name.lower(): int(stream) for stream in Stream},
        },
        "features_digest": _digest(instance.labels, "<i8"),
        "population": {
            "minimizer": [0.0] * cell.dimension,
            "curvature_diagonal": curvature.tolist(),
            "slow_coordinate_index": 0,
            "feature_offset_scale": cell.feature_scale,
            "example_residual_sd": cell.residual_scale,
            "r2_at_minimizer": {
                "nominal_example": cell.r2,
                "nominal_random_batch": _variance_fraction(
                    cell.feature_scale**2 / cell.batch_size, batch_residual_var
                ),
                "measured_example_by_outcome_replicate": example_r2,
            },
        },
        "spectrum": {
            "fixed_probe": [cell.probe_displacement] * cell.dimension,
            "sample_interval_steps": 1,
            "bins": bins.tolist(),
            "frequencies_cycles_per_step": (bins / cell.batches_per_buffer).tolist(),
            "coordinate_weights": weights.tolist(),
        },
        "arms": arms,
        "measured_fractional_reduction_vs_same_batch_random": reductions,
        "runtime": {
            "wall_seconds": {
                "setup": setup_wall - wall_start,
                "prediction": prediction_wall - setup_wall,
                "measurement": measurement_wall - prediction_wall,
                "total": perf_counter() - wall_start,
            },
            "process_cpu_seconds": {
                "setup": setup_cpu - cpu_start,
                "prediction": prediction_cpu - setup_cpu,
                "measurement": measurement_cpu - prediction_cpu,
                "total": process_time() - cpu_start,
            },
            "numpy_version": np.__version__,
            "thread_environment": {
                name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
            },
        },
    }
