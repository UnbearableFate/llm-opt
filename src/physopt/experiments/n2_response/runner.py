"""Run a development cell and collect arrays plus an auditable scoring report."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .design import (
    FIR_CONDITION_LIMIT,
    FIR_LAGS,
    REPLICATES,
    STREAMS,
    TEST_STEPS,
    TRAIN_STEPS,
    TUNE_STEPS,
    Cell,
    excitation,
    excitation_report,
    held_out,
)
from .models import (
    DECAYS,
    DMD_ORDER,
    MEMORYLESS,
    MODELS,
    PRIMARY,
    RIDGES,
    InputWindow,
    Observation,
    fit_models,
    predict_all,
)
from .scoring import (
    DIRECTION_SIGMAS,
    MIN_DIRECTION,
    ZERO_RMS,
    action_menu,
    direction_gold,
    error_metrics,
    evaluate_oracle,
    prediction_score,
)
from .systems import ETA, MAX_EPSILON, Pair, make_system, paired


@dataclass(frozen=True)
class CellResult:
    report: dict
    arrays: dict[str, np.ndarray]


def _record_pair(arrays: dict, prefix: str, u: np.ndarray, pair: Pair) -> None:
    arrays[f"{prefix}/epsilon"] = u
    arrays[f"{prefix}/intervention_loss"] = pair.intervention.loss
    arrays[f"{prefix}/twin_loss"] = pair.twin.loss
    arrays[f"{prefix}/response"] = pair.response


def _observation(u: np.ndarray, pair: Pair) -> Observation:
    return Observation(InputWindow(u, initial_offset=0.0), pair.response)


def _summary(cases: list[dict]) -> dict:
    models = {}
    for name in MODELS:
        scores = [case["scores"][name] for case in cases]
        errors = [score["nrmse"] for score in scores if score["nrmse"] is not None]
        directions = [
            score["direction_correct"] for score in scores if score["direction_correct"] is not None
        ]
        models[name] = {
            "mean_nrmse": float(np.mean(errors)) if errors else None,
            "nrmse_count": len(errors),
            "direction_correct": sum(directions),
            "direction_resolved": len(directions),
            "direction_abstained": len(cases) - len(directions),
            "numerical_failures": sum(score["status"].startswith("nonfinite") for score in scores),
        }
    eligible = [name for name in MEMORYLESS if models[name]["nrmse_count"] == len(cases)]
    best = min(eligible, key=lambda name: models[name]["mean_nrmse"]) if eligible else None
    reference = models[best]["mean_nrmse"] if best else None
    gain = None
    if reference and models[PRIMARY]["nrmse_count"] == len(cases):
        gain = 1.0 - models[PRIMARY]["mean_nrmse"] / reference
    return {
        "waveform_count": len(cases),
        "models": models,
        "strongest_memoryless": best,
        "primary_nrmse_reduction": gain,
    }


def run_cell(cell: Cell) -> CellResult:
    """Fit on development data, freeze blind predictions, then generate scoring outputs."""
    arrays = {}
    system = make_system(cell.family, cell.dimension, cell.rng("system"))
    identification, paired_usages = {}, {}
    for role, steps in (("train", TRAIN_STEPS), ("tune", TUNE_STEPS)):
        signals, bins = excitation(cell.rng(f"{role}_input"), steps)
        u = signals["excitation"]
        diagnostics = excitation_report(u, bins)
        condition = diagnostics["fir_design_condition"]
        if (
            diagnostics["resolved_tone_count"] < 3
            or condition is None
            or condition > FIR_CONDITION_LIMIT
        ):
            raise ValueError(f"{role} excitation does not identify the requested lag design")
        pair = paired(system, u, cell.noise(f"{role}_noise", steps))
        _record_pair(arrays, role, u, pair)
        identification[role] = (_observation(u, pair), diagnostics)
        paired_usages[role] = {
            "intervention": asdict(pair.intervention.usage),
            "twin": asdict(pair.twin.usage),
        }

    train, tune = (identification[role][0] for role in ("train", "tune"))
    fits = fit_models(train, tune)
    waves = held_out(cell)
    blind = {}
    for wave in waves:
        blind[wave.name] = predict_all(fits, InputWindow(wave.epsilon, initial_offset=0.0))

    cases = []
    for index, wave in enumerate(waves):
        prefix = f"held_out/{wave.name}"
        u = wave.epsilon
        predictions, prediction_failures = blind[wave.name]
        pair = paired(system, u, cell.noise("test_noise", u.size, index))
        _record_pair(arrays, prefix, u, pair)
        replicates = [
            paired(system, u, cell.noise("direction_noise", u.size, index, rep))
            for rep in range(REPLICATES)
        ]
        replicate_response = np.stack([rep.response for rep in replicates])
        arrays[f"{prefix}/direction_response"] = replicate_response
        arrays[f"{prefix}/direction_intervention_loss"] = np.stack(
            [rep.intervention.loss for rep in replicates]
        )
        arrays[f"{prefix}/direction_twin_loss"] = np.stack([rep.twin.loss for rep in replicates])
        response = pair.response
        gold = direction_gold(response, replicate_response)
        scores = {}
        for name, prediction in predictions.items():
            arrays[f"{prefix}/prediction/{name}"] = prediction
            scores[name] = prediction_score(prediction, response, gold)
            if cell.family == "switch":
                cut = 1 + u.size // 2
                scores[name]["before_switch"] = error_metrics(prediction[1:cut], response[1:cut])
                scores[name]["after_switch"] = error_metrics(prediction[cut:], response[cut:])
        cases.append(
            {
                "waveform": wave.name,
                "shape": wave.shape,
                "sign": wave.sign,
                "amplitude_epsilon": wave.amplitude,
                "raw_prefix": prefix,
                "gold_direction": gold,
                "observation_failure": None if np.isfinite(response).all() else "nonfinite pair",
                "prediction_failures": prediction_failures,
                "scores": scores,
            }
        )

    diagnostic_inputs, bins = excitation(cell.rng("diagnostic_input"), TRAIN_STEPS)
    diagnostic_draws = cell.noise("diagnostic_noise", TRAIN_STEPS)
    diagnostics = {}
    for name in ("white", "smooth"):
        u = diagnostic_inputs[name]
        pair = paired(system, u, diagnostic_draws)
        _record_pair(arrays, f"diagnostics/{name}", u, pair)
        error = error_metrics(np.zeros_like(u), pair.response[1:])
        diagnostics[name] = {
            **excitation_report(u, bins),
            "response_rms": error["response_rms"],
            "failure": error["status"] if error["status"].startswith("nonfinite") else None,
        }

    actions = action_menu()
    oracle, traces = evaluate_oracle(system, cell.noise("oracle_noise", TEST_STEPS), actions)
    for name, trace in traces.items():
        arrays[f"oracle/{name}/epsilon"] = actions[name]
        arrays[f"oracle/{name}/loss"] = trace.loss

    report = {
        "cell": asdict(cell),
        "split": "development",
        "rng_owners": STREAMS,
        "nominal_lr": ETA,
        "max_epsilon": MAX_EPSILON,
        "primary": PRIMARY,
        "memoryless": MEMORYLESS,
        "ridge_grid": RIDGES,
        "kernel_poles": DECAYS,
        "fir_taps": FIR_LAGS,
        "fir_design_condition_limit": FIR_CONDITION_LIMIT,
        "dmdc_delay_order": DMD_ORDER,
        "known_initial_offset": 0.0,
        "identification": {
            role: {**diagnostic, "budget": paired_usages[role]}
            for role, (_, diagnostic) in identification.items()
        },
        "per_estimator_budget": {
            "identification_rows": TRAIN_STEPS,
            "tuning_rows": TUNE_STEPS,
            "candidate_evaluations": len(RIDGES),
            "identification_and_tuning_paired_branches": 4,
            "held_out_observation_rows_used": 0,
        },
        "fits": {
            name: {
                "ridge": fit.ridge,
                "candidates": fit.candidates,
                "intercept": fit.model.intercept if fit.model else None,
            }
            for name, fit in fits.items()
        },
        "scoring_rules": {
            "zero_response_rms_tolerance": ZERO_RMS,
            "direction_absolute_floor": MIN_DIRECTION,
            "direction_sd_multiplier": DIRECTION_SIGMAS,
            "direction_replicates": REPLICATES,
            "direction_contrast": "mean signed post-update response in first quarter",
        },
        "held_out": cases,
        "summary": _summary(cases),
        "equal_power_diagnostics": diagnostics,
        "terminal_oracle": oracle,
    }
    for name, fit in fits.items():
        if fit.model is not None:
            arrays[f"fits/{name}/weights"] = fit.model.weights
    return CellResult(report, arrays)
