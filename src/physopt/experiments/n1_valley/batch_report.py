"""Execution and instance-level summaries for the fixed-eta protocol."""

from dataclasses import asdict
from time import perf_counter

import numpy as np

from . import batch
from .batch_diagnostics import (
    EXCESS_REDUCTION,
    calibrate,
    curve,
    loss_labels,
    prediction,
    third_temperature,
)
from .diagnostics import LabelPolicy, summarize
from .model import ETA, Valley
from .simulation import Seed, _path, seed_entropy

MODES = {"shared": True, "independent": False}


def describe(instance: batch.Instance) -> dict:
    data = asdict(instance)
    del data["cell"]["shared_noise"]
    return {
        **data,
        "expected_case": batch.FAMILIES[instance.family][2],
        "strong": instance.cell.strong,
        "batch_sizes": batch.batch_sizes(instance.cell),
        "noise_modes": list(MODES),
        "local_taylor_radius": instance.cell.taylor_radius,
    }


def bill(costs: dict, label_n: int, mechanism_n: int, modes: int) -> dict:
    repeats = 2 + label_n
    deployment = costs["calibration_gradient_samples"]
    comparison = modes * repeats * costs["unique_gradient_samples_per_prediction_or_label_repeat"]
    fit = modes * mechanism_n * costs["mechanism_fit_gradient_samples_per_repeat"]
    reference_steps = costs["noiseless_reference_gradient_steps"] if mechanism_n else 0
    third_probes = costs["calibration_update_draws"] // 2 if mechanism_n else 0
    validation = (
        costs["third_point_calibration_gradient_samples"] if mechanism_n else 0
    ) + modes * mechanism_n * costs["third_point_trajectory_gradient_samples_per_repeat"]
    return {
        "calibration_gradient_samples": deployment,
        "comparison_gradient_samples": comparison,
        "mechanism_fit_gradient_samples": fit,
        "third_validation_gradient_samples": validation,
        "total_stochastic_gradient_samples": deployment + comparison + fit + validation,
        "extra_exact_noiseless_gradient_evaluations": reference_steps,
        "total_update_or_update_probe_count": (
            costs["calibration_update_draws"]
            + third_probes
            + modes * repeats * costs["unique_gradient_steps_per_prediction_or_label_repeat"]
            + 3 * mechanism_n * modes * costs["deployment_branch_gradient_steps"]
            + reference_steps
        ),
    }


def _seed(instance: batch.Instance, seed: Seed) -> dict:
    return {**asdict(seed), "seed_sequence_entropy": seed_entropy(instance.cell, seed)}


def run_instance(
    instance: batch.Instance,
    *,
    prediction_seed: int,
    label_seed: int,
    calibration_seed: int,
    mechanism_seed: int,
    third_seed: int,
    label_n: int,
    mechanism_n: int,
    calibration_draws: int,
    shape_limit: float,
    bias_tolerance: float,
    label_policy: LabelPolicy,
    calibration_critical: float | None = None,
) -> dict:
    start = perf_counter()
    cell = instance.cell
    valley = Valley(cell, instance.structure_seed)
    costs = batch.cost_plan(instance, calibration_draws)
    measured = calibrate(
        instance,
        valley,
        calibration_seed,
        calibration_draws,
        label_policy.critical_value if calibration_critical is None else calibration_critical,
        shape_limit,
    )
    c = measured["c"]
    output = {
        "instance": describe(instance),
        "cost_plan": costs,
        "calibration": measured,
        "scheduled_cost": bill(costs, label_n, mechanism_n, len(MODES)),
        "completed_cost": {"calibration_gradient_samples": costs["calibration_gradient_samples"]},
        "modes": {},
    }
    if c is None:
        for mode in MODES:
            output["modes"][mode] = {
                "mechanism": {"status": "insufficient", "reason": measured["status"]},
                "prediction": {"primary": {"sign": "insufficient"}},
                "label": {
                    "primary": {"status": "insufficient"},
                    "excess_loss": {"status": "insufficient"},
                },
            }
        return {**output, "elapsed_seconds": perf_counter() - start}

    factor = (-1 if instance.reversed else 1) / (c - 1)
    output["weights"] = {"hot": -factor, "cold": 1 + factor}
    output["fork"] = valley.fork.tolist()
    output["reference"] = valley.reference().tolist()
    output["checkpoint_coefficients"] = batch.coefficients(costs)

    pred_seeds = [Seed(prediction_seed, "prediction", i) for i in range(2)]
    for mode, shared in MODES.items():
        repeats = batch.simulate(instance, valley, pred_seeds, shared, c, costs)
        output["modes"][mode] = {
            "prediction": prediction(repeats, valley, -factor, 1 + factor),
            "prediction_repeats": [
                {
                    "seed": _seed(instance, repeat.seed),
                    "positions": {arm: value.tolist() for arm, value in repeat.positions.items()},
                    "max_fast_mode": {
                        arm: float(valley.max_mode(value))
                        for arm, value in repeat.positions.items()
                    },
                }
                for repeat in repeats
            ],
        }

    label_seeds = [Seed(label_seed, "label", i) for i in range(label_n)]
    for mode, shared in MODES.items():
        repeats = batch.simulate(instance, valley, label_seeds, shared, c, costs)
        statistics, rows = loss_labels(repeats, valley, label_policy)
        output["modes"][mode].update(
            label=statistics,
            label_repeats=[
                {
                    "seed": _seed(instance, seed),
                    "losses": losses,
                    "max_fast_mode": {
                        arm: float(valley.max_mode(value)) for arm, value in r.positions.items()
                    },
                }
                for (seed, losses), r in zip(rows, repeats, strict=True)
            ],
        )

    if mechanism_n == 0:
        for mode in MODES:
            output["modes"][mode]["mechanism"] = {"status": "unmeasured", "reason": "loss_only"}
        return {
            **output,
            "completed_cost": output["scheduled_cost"],
            "elapsed_seconds": perf_counter() - start,
        }

    reference_path = _path(
        valley, np.zeros((cell.steps, 1, cell.fast_dim)), np.full(cell.steps, ETA)
    )
    noiseless = batch._tail(reference_path)[0]
    verification = third_temperature(
        instance, valley, third_seed, calibration_draws, label_policy.critical_value, measured
    )
    output["noiseless_tail"] = noiseless.tolist()
    output["third_temperature"] = verification
    fit_seeds = [Seed(mechanism_seed, "mechanism", i) for i in range(mechanism_n)]
    third_seeds = [Seed(third_seed, "third_point", i) for i in range(mechanism_n)]
    for mode, shared in MODES.items():
        cold, hot = batch.branch_means(instance, valley, fit_seeds, shared)
        (third,) = batch.branch_means(instance, valley, third_seeds, shared, third_only=True)
        output["modes"][mode].update(
            mechanism=curve(
                valley,
                noiseless,
                cold,
                hot,
                third,
                measured,
                verification,
                instance.reversed,
                label_policy.critical_value,
                bias_tolerance,
            ),
            mechanism_fit_repeats=[
                {"seed": _seed(instance, seed), "cold": h_c.tolist(), "hot": h_h.tolist()}
                for seed, h_c, h_h in zip(fit_seeds, cold, hot, strict=True)
            ],
            third_repeats=[
                {"seed": _seed(instance, seed), "third": point.tolist()}
                for seed, point in zip(third_seeds, third, strict=True)
            ],
        )
    return {
        **output,
        "completed_cost": output["scheduled_cost"],
        "elapsed_seconds": perf_counter() - start,
    }


def _percentile(values: np.ndarray, confidence: float) -> list[float]:
    alpha = (1 - confidence) / 2
    return np.quantile(values, [alpha, 1 - alpha]).tolist()


def _correct_signs(ids: list[str], observed: dict) -> np.ndarray:
    signs = []
    for cell_id in ids:
        result = observed.get(cell_id)
        if result is None:
            signs.append(False)
        else:
            actual = result["label"]["primary"]["status"]
            predicted = result["prediction"]["primary"]["sign"]
            signs.append(actual in ("positive", "negative") and actual == predicted)
    return np.array(signs, dtype=bool)


def _instance_summary(
    ids: list[str],
    observed: dict,
    expected_case: str,
    draws: np.ndarray,
    confidence: float,
    policy: LabelPolicy,
) -> dict:
    signs = summarize(ids, observed, "primary")
    signs["bootstrap_interval"] = (
        _percentile(_correct_signs(ids, observed)[draws].mean(axis=1), confidence)
        if len(observed) == len(ids)
        else None
    )
    mechanisms = {key: value["mechanism"] for key, value in observed.items()}
    reasons = {}
    for record in mechanisms.values():
        reason = record["reason"]
        reasons[reason] = reasons.get(reason, 0) + 1

    if expected_case != "positive":
        expected_reason = {
            "zero_bias": "zero_bias",
            "wrong_direction": "wrong_direction",
            "unidentifiable": "unidentifiable_ratio",
        }[expected_case]
        expected_status = "insufficient" if expected_case == "unidentifiable" else "rejected"
        rejected = np.array(
            [
                mechanisms.get(i, {}).get("reason") == expected_reason
                and mechanisms[i]["status"] == expected_status
                for i in ids
            ]
        )
        return {
            "sign": signs,
            "mechanism_reason_counts": reasons,
            "planned_instances": len(ids),
            "expected_rejection": expected_reason,
            "correct_rejections": int(rejected.sum()),
            "rejection_bootstrap_interval": (
                _percentile(rejected[draws].mean(axis=1), confidence)
                if len(observed) == len(ids)
                else None
            ),
        }

    output = {
        "sign": signs,
        "mechanism_reason_counts": reasons,
        "planned_instances": len(ids),
        "mechanism_passes": sum(item["status"] == "passed" for item in mechanisms.values()),
        "excess_loss": {"status": "insufficient"},
    }
    if len(observed) != len(ids) or any(
        item["label"]["excess_loss"]["status"] == "insufficient" for item in observed.values()
    ):
        return output

    excess = [observed[i]["label"]["excess_loss"] for i in ids]
    denominator = np.array([item["denominator"] for item in excess])
    gain = np.array([observed[i]["label"]["primary"]["gain"] for i in ids])
    # Propagate the simultaneous within-instance bounds before bootstrapping instances.
    sampled_denominator = np.array([item["denominator_interval"] for item in excess])[draws].mean(
        axis=1
    )
    sampled_contrast = np.array([item["interval"] for item in excess])[draws].mean(axis=1)
    alpha = (1 - confidence) / 2
    denominator_interval = [
        float(np.quantile(sampled_denominator[:, 0], alpha)),
        float(np.quantile(sampled_denominator[:, 1], 1 - alpha)),
    ]
    if denominator_interval[0] <= policy.zero_tolerance:
        return output
    ratios = sampled_contrast[:, :, None] / sampled_denominator[:, None, :]
    interval = [
        EXCESS_REDUCTION + float(np.quantile(ratios.min(axis=(1, 2)), alpha)),
        EXCESS_REDUCTION + float(np.quantile(ratios.max(axis=(1, 2)), 1 - alpha)),
    ]
    if interval[0] >= EXCESS_REDUCTION:
        status = "supports_5_percent"
    elif interval[1] < EXCESS_REDUCTION:
        status = "below_5_percent"
    else:
        status = "indistinguishable"
    output["excess_loss"] = {
        "status": status,
        "target_reduction": EXCESS_REDUCTION,
        "optimal_loss": 0.0,
        "denominator": float(denominator.mean()),
        "denominator_interval": denominator_interval,
        "gain": float(gain.mean()),
        "relative_reduction": float(gain.mean() / denominator.mean()),
        "interval": interval,
    }
    return output


def summarize_instances(
    planned: tuple[batch.Instance, ...],
    results: dict,
    seed: int,
    bootstrap_n: int,
    confidence: float,
    policy: LabelPolicy,
) -> dict:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 107])))
    positive_ids = [
        item.cell.id for item in planned if batch.FAMILIES[item.family][2] == "positive"
    ]
    summary = {
        mode: {
            "families": {},
            "positive_sign": summarize(
                positive_ids,
                {i: results[i]["modes"][mode] for i in positive_ids if i in results},
                "primary",
            ),
        }
        for mode in MODES
    }
    positive_counts = {mode: np.zeros(bootstrap_n, dtype=int) for mode in MODES}
    for family, (_, _, expected_case) in batch.FAMILIES.items():
        ids = [item.cell.id for item in planned if item.family == family]
        if not ids:
            continue
        draws = rng.integers(len(ids), size=(bootstrap_n, len(ids)))
        for mode in MODES:
            data = {i: results[i]["modes"][mode] for i in ids if i in results}
            summary[mode]["families"][family] = _instance_summary(
                ids, data, expected_case, draws, confidence, policy
            )
            if expected_case == "positive":
                positive_counts[mode] += _correct_signs(ids, data)[draws].sum(axis=1)
    complete_positive = positive_ids and set(positive_ids).issubset(results)
    for mode, report in summary.items():
        report["positive_sign"]["bootstrap_interval"] = (
            _percentile(positive_counts[mode] / len(positive_ids), confidence)
            if complete_positive
            else None
        )
        report["positive_sign"]["target_accuracy"] = 0.9
        report["strengths_supporting_5_percent"] = [
            abs(batch.FAMILIES[family][0])
            for family, result in report["families"].items()
            if result.get("excess_loss", {}).get("status") == "supports_5_percent"
        ]
    return summary
