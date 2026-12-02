from dataclasses import replace

import numpy as np
import pytest

from physopt.experiments.n2_response.design import TEST_STEPS, Cell
from physopt.experiments.n2_response.scoring import action_menu, audit_oracle, evaluate_oracle
from physopt.experiments.n2_response.systems import ETA, make_system, paired, simulate


def fixture(family, dimension=16):
    cell = Cell(family, dimension, seed=55)
    return cell, make_system(family, dimension, cell.rng("system"))


@pytest.mark.parametrize("dimension", (16, 128))
def test_global_lr_scales_the_full_noisy_direction_in_original_coordinates(dimension):
    cell, system = fixture("multiscale", dimension)
    noise = cell.noise("test_noise", 9)
    epsilon = np.array([0.05, 0, -0.05] * 3)
    pair = paired(system, epsilon, noise, record_states=True)
    hessian = system.hessians[0]
    assert np.linalg.norm(hessian - np.diag(hessian.diagonal())) > 0.1
    assert np.max(np.abs(np.linalg.eigvalsh(np.eye(dimension) - ETA * 1.1 * hessian))) < 1
    for u, branch in ((epsilon, pair.intervention), (epsilon * 0, pair.twin)):
        theta = np.zeros(dimension)
        reference = np.zeros(dimension)
        for step, change in enumerate(u):
            minimizer = reference - system.offset
            gradient = hessian @ (theta - minimizer) + system.noise_sd * noise[step]
            theta -= ETA * (1 + change) * gradient
            reference -= ETA * (hessian @ system.offset)
            np.testing.assert_allclose(theta - reference, branch.states[step + 1], atol=8e-16)
        assert branch.usage.gradient_calls == u.size
        assert branch.usage.draw_count == u.size * dimension
    assert pair.intervention.usage.draw_digest == pair.twin.usage.draw_digest
    assert np.any(pair.response != 0)
    np.testing.assert_array_equal(paired(system, epsilon, noise).response, pair.response)
    np.testing.assert_array_equal(paired(system, epsilon * 0, noise).response, 0)


@pytest.mark.parametrize("family", ("slow", "multiscale", "inverse"))
def test_centered_finite_difference_matches_independent_analytic_impulse(family):
    _, system = fixture(family)
    system = replace(system, noise_sd=0)
    epsilon = np.zeros(96)
    epsilon[3] = 1e-5
    draws = np.zeros((epsilon.size, system.dimension))
    plus = paired(system, epsilon, draws).response
    minus = paired(system, -epsilon, draws).response
    derivative = (plus - minus) / (2 * epsilon[3])

    hessian = system.hessians[0]
    transition = np.eye(system.dimension) - ETA * hessian
    kick = ETA * hessian @ system.offset
    expected = [
        system.probe_center @ np.linalg.matrix_power(transition, lag) @ kick
        for lag in range(epsilon.size - 3)
    ]
    np.testing.assert_array_equal(derivative[:4], 0)
    np.testing.assert_allclose(derivative[4:], expected, atol=6e-10, rtol=1e-7)
    assert derivative[4] > 0
    if family == "slow":
        assert derivative[44] / derivative[4] > 0.32
    if family == "inverse":
        assert derivative[24] < 0


def test_switch_changes_the_impulse_regime_inside_the_window():
    _, system = fixture("switch")
    system = replace(system, noise_sd=0)
    u = np.zeros(64)
    early = u.copy()
    late = u.copy()
    early[12] = late[44] = 1e-5
    draws = np.zeros((u.size, system.dimension))
    assert paired(system, early, draws).response[13] > 0
    assert paired(system, late, draws).response[45] < 0


def test_memoryless_control_is_nonzero_direct_feedthrough_and_null_is_exact():
    u = np.array([0.0, 0.02, -0.01, 0.0, 0.0, 0.04, 0.0])
    cell, system = fixture("memoryless")
    noise = cell.noise("test_noise", u.size)
    memoryless = paired(system, u, noise)
    np.testing.assert_allclose(memoryless.response[1:], system.feedthrough * u, atol=2e-16)
    assert memoryless.response[2] != 0 and memoryless.response[4] == 0
    assert memoryless.intervention.usage.gradient_calls == 0
    _, system = fixture("null")
    np.testing.assert_array_equal(paired(system, u, noise).response, 0)


def test_no_benefit_has_independent_nonzero_transient_exact_endpoint_and_positive_reference():
    cell, system = fixture("no_benefit")
    actions = action_menu()
    report, traces = evaluate_oracle(system, cell.noise("oracle_noise", TEST_STEPS), actions)
    assert report["status"] == "scored"
    assert report["reference_terminal_excess"] == 0.5
    assert report["best_action"] == "baseline"
    assert report["fraction_improvement"] == 0
    for name, trace in traces.items():
        assert trace.usage == traces["baseline"].usage
        assert trace.usage.steps == trace.usage.gradient_calls == TEST_STEPS
        assert trace.usage.total_lr == ETA * TEST_STEPS
        assert trace.loss[-1] == 0.5
        if name != "baseline":
            assert np.max(np.abs(trace.loss - 0.5)) > 0.1


def test_oracle_surfaces_exact_lr_steps_calls_and_draw_mismatches():
    cell, system = fixture("slow")
    u = action_menu()
    draws = cell.noise("oracle_noise", TEST_STEPS)
    report, traces = evaluate_oracle(system, draws, u)
    assert report["status"] == "scored"
    baseline = traces["baseline"]
    assert baseline.usage.gradient_calls == TEST_STEPS
    assert baseline.usage.draw_count == TEST_STEPS * cell.dimension
    winner = min(traces.values(), key=lambda trace: trace.loss[-1])
    assert report["fraction_improvement"] == pytest.approx(
        (baseline.loss[-1] - winner.loss[-1]) / baseline.loss[-1]
    )
    modified = draws.copy()
    modified[0, 0] += 1
    unbalanced = u["baseline"].copy()
    unbalanced[0] = 1e-16  # LR total rounds to the same float, but epsilon sum differs.
    noisy = simulate(system, u["late"], modified)
    short = simulate(system, u["early"][:-1], draws[:-1])
    calls = replace(noisy, usage=replace(noisy.usage, gradient_calls=TEST_STEPS + 1))
    audit = audit_oracle(
        {
            "baseline": baseline,
            "different_draw": noisy,
            "short": short,
            "different_calls": calls,
            "unbalanced": simulate(system, unbalanced, draws),
        }
    )
    assert audit["status"] == "budget_mismatch"
    assert audit["fraction_improvement"] is None
    assert set(audit["actions"]["different_draw"]["mismatches"]) == {"draw_digest"}
    assert set(audit["actions"]["short"]["mismatches"]) == {
        "steps",
        "gradient_calls",
        "draw_count",
        "draw_digest",
        "total_lr",
    }
    assert audit["actions"]["different_calls"]["mismatches"]["gradient_calls"] == {
        "baseline": TEST_STEPS,
        "actual": TEST_STEPS + 1,
    }
    assert set(audit["actions"]["unbalanced"]["mismatches"]) == {"epsilon_sum"}
    assert audit_oracle(traces, floor=float(baseline.loss[-1]))["status"] == (
        "insufficient_terminal_excess"
    )
    with pytest.raises(ValueError, match="zero-input baseline"):
        evaluate_oracle(system, draws, {"baseline": u["late"]})
