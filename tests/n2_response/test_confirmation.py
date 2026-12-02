import numpy as np

from physopt.experiments.n2_response.confirmation import classify, negative_ok, summarize_waveforms
from physopt.experiments.n2_response.models import MODELS


def observation(error, correct, reference):
    return {
        "scores": {
            m: {"nrmse": error if m == "kernel" else reference.get(m, 1.0),
                "direction_correct": correct}
            for m in MODELS
        },
        "gold_direction": {"resolvable": correct is not None},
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
    assert negative_ok("memoryless", [{"held_out": [case]}])
    case["scores"]["affine"]["nrmse"] = .1
    assert not negative_ok("memoryless", [{"held_out": [case]}])
