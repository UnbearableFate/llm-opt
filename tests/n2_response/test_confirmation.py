import numpy as np
import pytest

from physopt.experiments.n2_response.confirmation import WAVES, analyze_group, classify, negative_status, summarize_waveforms
from physopt.experiments.n2_response.scoring import direction_gold
from physopt.experiments.n2_response.models import MODELS


def observation(error, correct, reference):
    return {
        "scores": {
            m: {"nrmse": error if m == "kernel" else reference.get(m, 1.0),
                "direction_correct": correct, "response_rms": .1, "status": "scored"}
            for m in MODELS
        },
        "gold_direction": {"resolvable": correct is not None, "status": "resolved" if correct is not None else "below_threshold"},
    }


def test_instance_scoring_uses_best_paired_baseline_and_all_resolved_signs():
    first = observation(.2, True, {"affine": .5})
    second = observation(.2, False, {"affine": .5})
    third = observation(.1, None, {"smooth_instantaneous": .25})
    draws = np.array([[0, 0], [1, 1], [0, 1]])
    result = summarize_waveforms([[first, second], [third, third]], draws)
    assert result["resolvable_waveforms"] == 2
    assert result["resolvable_instances"] == 1
    assert result["correct_instances"] == 0
    assert np.isclose(result["relative_reduction"]["mean"], .6)
    assert result["direction"]["ci95"][1] > 0
    third["scores"]["affine"]["nrmse"] = None
    assert summarize_waveforms([[first, second], [third, third]], draws)["relative_reduction"] is None


def test_resolved_boundary_and_uncertain_crossing():
    gain = {"mean": .40, "ci95": [.30, .50]}
    sign = {"mean": 1., "ci95": [.83, 1.]}
    def gate(mean, lower, upper):
        return classify({"error": {"mean": mean, "ci95": [lower, upper]}, "gain": gain, "sign": sign})
    assert gate(.20, .18, .22) == "passes_points"
    assert gate(.21, .19, .23) == "inconclusive"
    assert gate(.23, .21, .25) == "challenged"


def test_exact_memoryless_control_uses_absolute_units():
    case = observation(2e-8, True, {"affine": 5e-8})
    assert negative_status("memoryless", [{"held_out": [case]}]) == "passes_negative"
    case["scores"]["affine"]["nrmse"] = .1
    assert negative_status("memoryless", [{"held_out": [case]}]) == "challenged"


def report():
    return {
        "held_out": [dict(observation(.1, True, {}), waveform=name) for name in WAVES],
        "terminal_oracle": {"status": "scored", "fraction_improvement": 0., "best_action": "baseline"},
    }


def test_nonfinite_replicate_prevents_stratum_pass_but_abstention_is_valid():
    group = [report() for _ in range(20)]
    draws = np.random.default_rng(2).integers(20, size=(128, 20))
    case = group[0]["held_out"][0]
    response = np.ones(65)
    reps = np.ones((8, 65))
    reps[-1, -1] = np.nan
    case["gold_direction"] = direction_gold(response, reps)
    result = analyze_group(group, "slow", draws)
    assert result["status"] == "inconclusive"
    for name in ("pooled", WAVES[0]):
        assert result["prediction"][name]["gate"] == "inconclusive"
        assert result["prediction"][name]["invalid_direction_waveforms"] == 1
    case["gold_direction"] = direction_gold(response * 0, np.zeros_like(reps))
    result = analyze_group(group, "slow", draws)
    assert result["status"] == "passes_points"
    assert result["prediction"][WAVES[0]]["below_threshold_waveforms"] == 1


@pytest.mark.parametrize("family,expected", [("slow", "passes_points"), ("no_benefit", "inconclusive")])
def test_invalid_oracle_affects_only_required_control(family, expected):
    row = report()
    row["terminal_oracle"].update(status="budget_mismatch", fraction_improvement=None)
    result = analyze_group([row], family, np.zeros((8, 1), dtype=int))
    assert result["status"] == expected
    assert result["oracle_status"] == "inconclusive"
    assert result["oracle_valid_instances"] == 0
    assert result["oracle_fraction_improvement"] is None


def test_missing_transient_and_real_control_violation():
    row = report()
    draws = np.zeros((8, 1), dtype=int)
    row["held_out"][0]["scores"]["kernel"]["response_rms"] = None
    assert analyze_group([row], "no_benefit", draws)["status"] == "inconclusive"
    row["terminal_oracle"].update(fraction_improvement=.09, best_action="late")
    assert analyze_group([row], "no_benefit", draws)["status"] == "challenged"


def test_unavailable_and_false_nonzero_null_predictions():
    row = report()
    draws = np.zeros((8, 1), dtype=int)
    for case in row["held_out"]:
        case["gold_direction"] = {"status": "below_threshold", "resolvable": False}
        case["scores"]["kernel"].update(nrmse=0., status="zero_response")
    row["held_out"][0]["scores"]["kernel"].update(nrmse=None, status="nonfinite_prediction")
    assert analyze_group([row], "null", draws)["status"] == "inconclusive"
    row["held_out"][-1]["scores"]["kernel"].update(nrmse=None, status="false_nonzero")
    assert analyze_group([row], "null", draws)["status"] == "challenged"


def test_missing_cell_preserves_verified_negative_violation():
    failed = {"cell": {"seed": 1}, "failure": "missing cell"}
    observed = {**report(), "cell": {"seed": 2}}
    for case in observed["held_out"]:
        case["gold_direction"] = {"status": "below_threshold", "resolvable": False}
        case["scores"]["kernel"].update(nrmse=0., status="zero_response")
    draws = np.array([[0, 1], [1, 0]])
    group = [failed, observed]
    assert analyze_group(group, "null", draws)["status"] == "inconclusive"
    observed["held_out"][0]["scores"]["kernel"].update(nrmse=None, status="false_nonzero")
    result = analyze_group(group, "null", draws)
    assert result["status"] == "challenged"
    assert result["failed_cells"] == [failed]
    assert result["violating_cells"] == [observed["cell"]]
