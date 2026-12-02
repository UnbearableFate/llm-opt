"""Outcome-only prediction scoring and audited realized terminal oracle."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from .design import TEST_STEPS, rms
from .systems import System, Trace, simulate

ZERO_RMS = 1e-12
MIN_DIRECTION = 1e-6
DIRECTION_SIGMAS = 3.0
MIN_BASE_EXCESS = 1e-8


def contrast(response: np.ndarray) -> float:
    """Mean signed paired loss change in the first quarter of post-update samples."""
    steps = response.size - 1
    return float(np.mean(response[1 : 1 + max(1, steps // 4)]))


def direction_gold(response: np.ndarray, replicates: np.ndarray) -> dict:
    if replicates.ndim != 2 or replicates.shape[0] < 2 or replicates.shape[1:] != response.shape:
        raise ValueError("require at least two replicate response vectors on the scoring time axis")
    realized = contrast(response)
    replicated = [contrast(row) for row in replicates]
    with np.errstate(over="ignore", invalid="ignore"):
        noise_sd = float(np.std(replicated, ddof=1))
        threshold = max(MIN_DIRECTION, DIRECTION_SIGMAS * noise_sd)
    if (
        not np.isfinite(response).all()
        or not np.isfinite(replicates).all()
        or not np.isfinite(realized)
        or not np.isfinite(noise_sd)
        or not np.isfinite(threshold)
    ):
        return {
            "contrast": None,
            "replicate_contrasts": [v if np.isfinite(v) else None for v in replicated],
            "noise_sd": None,
            "threshold": None,
            "resolvable": False,
            "status": "nonfinite_observation",
        }
    resolvable = abs(realized) > threshold
    return {
        "contrast": realized,
        "replicate_contrasts": replicated,
        "noise_sd": noise_sd,
        "threshold": threshold,
        "resolvable": resolvable,
        "status": "resolved" if resolvable else "below_threshold",
    }


def error_metrics(prediction: np.ndarray, response: np.ndarray) -> dict:
    if not np.isfinite(response).all():
        return {
            "status": "nonfinite_observation",
            "rmse": None,
            "response_rms": None,
            "nrmse": None,
        }
    scale = rms(response)
    if not np.isfinite(prediction).all():
        return {
            "status": "nonfinite_prediction",
            "rmse": None,
            "response_rms": scale,
            "nrmse": None,
        }
    with np.errstate(over="ignore", invalid="ignore"):
        rmse = rms(prediction - response)
    if not np.isfinite((scale, rmse)).all():
        return {"status": "nonfinite_metric", "rmse": None, "response_rms": None, "nrmse": None}
    if scale <= ZERO_RMS:
        status = "zero_response" if rmse <= ZERO_RMS else "false_nonzero"
        normalized = 0.0 if rmse <= ZERO_RMS else None
    else:
        status, normalized = "scored", rmse / scale
    return {"status": status, "rmse": rmse, "response_rms": scale, "nrmse": normalized}


def prediction_score(prediction: np.ndarray, response: np.ndarray, gold: dict) -> dict:
    score = error_metrics(prediction[1:], response[1:])
    predicted = contrast(prediction) if np.isfinite(prediction).all() else None
    if predicted is not None and not np.isfinite(predicted):
        predicted = None
    agrees = None
    if gold["resolvable"]:
        agrees = predicted is not None and np.sign(predicted) == np.sign(gold["contrast"])
        agrees = bool(agrees)
    return {**score, "predicted_contrast": predicted, "direction_correct": agrees}


def action_menu() -> dict[str, np.ndarray]:
    baseline = np.zeros(TEST_STEPS)
    early = baseline.copy()
    early[:32] = 0.0625
    early[32:64] = -0.0625
    late = np.roll(early, TEST_STEPS - 64)
    return {"baseline": baseline, "early": early, "late": late, "reverse_late": -late}


def audit_oracle(traces: dict[str, Trace], *, floor: float = 0.0) -> dict:
    """Check realized budgets before comparing a menu that includes baseline/no action."""
    if not np.isfinite(floor):
        raise ValueError("objective floor must be finite")
    baseline = traces["baseline"]
    reference = asdict(baseline.usage)
    rows = {}
    for name, trace in traces.items():
        usage = asdict(trace.usage)
        mismatches = {
            key: {"baseline": reference[key], "actual": val}
            for key, val in usage.items()
            if val != reference[key]
        }
        terminal = float(trace.loss[-1])
        rows[name] = {
            "usage": usage,
            "mismatches": mismatches,
            "terminal_loss": terminal if np.isfinite(terminal) else None,
        }
    base = rows["baseline"]["terminal_loss"]
    denominator = base - floor if base is not None else None
    result = {
        "actions": rows,
        "objective_floor": floor,
        "reference_terminal_excess": denominator,
        "best_action": None,
        "fraction_improvement": None,
    }
    if any(row["mismatches"] for row in rows.values()):
        return {**result, "status": "budget_mismatch"}
    if any(row["terminal_loss"] is None for row in rows.values()):
        return {**result, "status": "nonfinite_terminal"}
    if denominator <= MIN_BASE_EXCESS:
        return {**result, "status": "insufficient_terminal_excess"}
    winner = min(rows, key=lambda name: (rows[name]["terminal_loss"], name != "baseline", name))
    return {
        **result,
        "status": "scored",
        "best_action": winner,
        "fraction_improvement": (base - rows[winner]["terminal_loss"]) / denominator,
    }


def evaluate_oracle(
    system: System, draws: np.ndarray, actions: dict[str, np.ndarray]
) -> tuple[dict, dict[str, Trace]]:
    if "baseline" not in actions or np.any(actions["baseline"] != 0):
        raise ValueError("the menu must include a zero-input baseline")
    # Each arm uses one branch. No model is given extra branches, observations or oracle internals.
    traces = {name: simulate(system, u, draws[: u.size]) for name, u in actions.items()}
    return audit_oracle(traces), traces
