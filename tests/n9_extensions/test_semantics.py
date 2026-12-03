import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from physopt.experiments.n9_extensions import adam, gaussian, shape
from physopt.experiments.n9_extensions.response import (
    cooling_slopes,
    fit_response,
    response_prediction,
)
from physopt.experiments.n9_harmonic.moments import Modes, make_modes
from physopt.experiments.n9_harmonic.staircase import ResponseModel
from physopt.experiments.n9_harmonic.study import PRIMARY_STEPS

GOLDEN = json.loads(Path(__file__).with_name("golden.json").read_text())


def scalar(curvature=0.5):
    values = np.array([curvature])
    return Modes(values, values.copy(), np.ones(1))


def test_river_golden_recovers_progress_and_thermal_separately():
    known = GOLDEN["river"]
    dynamics = gaussian.Dynamics(scalar())
    rows = gaussian.staircase(dynamics, known["r"], (8, 12, 16), 2)
    small, half, quarter = rows
    assert small["branch_loss"][1] == pytest.approx(known["first_step_branch_loss"])
    assert small["twin_loss"][1] == pytest.approx(known["first_step_twin_loss"])
    assert small["corrected_delta_loss"][1] == pytest.approx(known["first_step_thermal_contrast"])
    assert quarter["start_variance"] == half["end_branch_variance"]
    assert quarter["branch_area"][0] == half["branch_area"][-1]
    for row in rows:
        assert row["river_slope_hat"] == pytest.approx(known["r"])
        assert row["corrected_delta_loss"] == pytest.approx(
            row["exact_audit"]["actual_thermal_contrast"]
        )
    late = gaussian.measure_cooling(dynamics, np.array([1.0, 0.5]), 0, known["r"])
    early = gaussian.measure_cooling(dynamics, np.array([1.0, 0.5]), 2, known["r"])
    assert late["measured"]["total_loss"] == pytest.approx(known["cooling_total_thermal"])
    assert late["R_hat"] == pytest.approx(known["cooling_replica_thermal"])
    assert late["L_a"] == late["L_b"] == pytest.approx(known["cooling_raw_endpoint"])
    assert late["L_mid"] == pytest.approx(known["cooling_raw_midpoint"])
    assert late["L_river_hat"] == pytest.approx(known["cooling_residual_river_estimator"])
    assert early["L_a"] == pytest.approx(late["L_a"])
    assert early["R_hat"] > late["R_hat"]


def test_edge_fixed_score_and_independent_decay_benchmarks():
    edge = gaussian.Dynamics(scalar(1.8), edge=True)
    fixed = gaussian.Dynamics(scalar(1.8))
    assert float(edge.equilibrium(0.25)[0]) == pytest.approx(0.25 * 1.8 / 0.36)
    assert float(edge.update(0)[0][0]) == pytest.approx(-0.8)
    assert float(edge.update(0)[1][0]) == 0
    for rate in (0.8, 0.5, 0.25):
        assert float(edge.update(rate)[0][0]) == pytest.approx(-0.8)
        assert float(fixed.update(rate)[0][0]) == pytest.approx(1 - 1.8 * rate)
    rows = gaussian.staircase(edge, 0.0, (48, 64, 96), 8)
    oracle = rows[0]["exact_audit"]
    assert oracle["stationary_tau_integral"] == pytest.approx(-1 / np.log(0.64))
    assert oracle["stationary_tau_discrete_sum_t_ge_0"] == pytest.approx(1 / 0.36)
    model, _, _ = fit_response(rows)
    for row in rows:
        row["exact_audit"] = {"stationary_tau_integral": 123456.0}
    assert fit_response(rows)[0].record() == model.record()
    rows[0]["corrected_delta_loss"] = np.zeros_like(rows[0]["times"])
    missing, fits, reasons = fit_response(rows)
    assert missing is None and fits[0] == [] and "no observed thermal decrement" in reasons[0]
    probe = gaussian.measure_cooling(edge, np.array([1.0, 0.5]), 0, 0.0)
    v0 = 1.8 / 0.36
    assert probe["measured"]["total_loss"] == pytest.approx(0.9 * (0.64**2 * v0 + 0.64 * 1.8 + 0.9))


@pytest.mark.parametrize(("case", "gradient_curvature"), [("edge", 1.8), ("fixed", 0.05)])
def test_scalar_primary_gamma_against_independent_discrete_benchmark(case, gradient_curvature):
    dynamics = gaussian.sharpness_conditions()[case]
    result = gaussian.run(dynamics, durations=(9, 17), scalar_sharpness=True)
    eta = np.array([0.8, 0.5, 0.25])
    scaled_curvature = gradient_curvature * (np.ones_like(eta) if case == "edge" else eta)
    expected_tau = -1 / np.log((1 - scaled_curvature) ** 2)
    expected_gamma = -np.polyfit(np.log(eta), np.log(expected_tau), 1)[0]
    assert result["response_reasons"] == []
    assert result["primary_components"] == 1
    assert result["response_model"]["gamma"] == pytest.approx(expected_gamma, abs=1e-7)
    assert result["exact_discrete_gamma_audit"] == pytest.approx(expected_gamma)
    assert result["fixed_score_modes"]["curvature"] == [1.8]
    for row, expected in zip(result["staircase"], expected_tau, strict=True):
        assert [fit["components"] for fit in row["fits"]] == [1, 2, 3]
        assert row["fits"][0]["tau_integral"] == pytest.approx(expected, rel=0.10)
        assert abs(row["exact_audit"]["primary_integral_signed_relative_error"]) < 0.10


def test_high_curvature_fixed_case_is_ineligible_for_decision():
    dynamics = gaussian.sharpness_conditions()["fixed_high_diagnostic"]
    result = gaussian.run(dynamics, durations=(9, 17), scalar_sharpness=True, diagnostic_only=True)
    assert result["response_model"] is not None
    assert "high-curvature fixed comparator is diagnostic only" in result["response_reasons"]
    assert all(
        row["observables"]["replica_loss"]["status"] == "ineligible" for row in result["slopes"]
    )


def test_reduced_prediction_matches_accepted_harmonic_recurrence():
    model = ResponseModel(0.81, 2.3, 5.0, np.array([0.6, 0.4]), np.array([3.0, 8.0]), np.zeros(3))
    for rates in (np.array([1.0]), np.array([1.0, 0.6, 0.3, 0.01])):
        for hold in (0, 10):
            assert response_prediction(model, rates, hold) == pytest.approx(
                model.predict(rates, hold)
            )


def test_six_duration_rule_keeps_failed_forecasts_and_both_slopes():
    cells = []
    for duration in PRIMARY_STEPS:
        values = {"total_loss": duration**-0.5, "replica_loss": duration**-0.6}
        cells.append(
            {"power": 1.0, "steps": duration, "late": {"measured": values, "prediction": None}}
        )
    report = cooling_slopes(cells, -1.0, ["probe timing unresolved"])[1]
    assert report["steps"] == list(PRIMARY_STEPS)
    assert report["beta"] is None
    assert report["observables"]["total_loss"]["measured"][
        "negative_log_log_slope"
    ] == pytest.approx(0.5)
    assert report["observables"]["replica_loss"]["measured"][
        "negative_log_log_slope"
    ] == pytest.approx(0.6)
    assert report["observables"]["replica_loss"]["status"] == "ineligible"
    assert "incomplete six-duration convention" in cooling_slopes(cells[:-1], 1.0, [])[1]["reasons"]


def test_adam_diagonal_recurrence_has_optimizer_memory():
    state = np.array([[[0.25, -1.0, 2.0]]]), np.array([[[0.04, 1.0, 2.0]]])
    kick = np.array([[[0.2, -0.1, 0.3]]])
    x, v = adam.update(state, 0.04, kick)
    grad = np.array([[[0.2125, -0.3, 1.2]]])
    expected_v = np.array([[[0.0402578125, 0.9545, 1.972]]])
    np.testing.assert_allclose(v, expected_v)
    np.testing.assert_allclose(x, state[0] - 0.04 * grad / (np.sqrt(expected_v) + 1e-8))
    x2, v2 = adam.update((x, v), 0.04, np.zeros_like(kick))
    np.testing.assert_allclose(v2, 0.95 * expected_v + 0.05 * (adam.CURVATURE * x) ** 2)
    assert np.any(x2 != x)


def test_adam_common_noise_and_independent_replica_contract():
    setting = adam.Setting(ensembles=4, paths=8, burn=8, sample=8, resamples=100)
    start = adam.burn_in(setting, 0.04, 64, setting.rng(0))
    _, branch, twin = adam.step_twins(start, 0.04, 0.04, 64, 8, setting.rng(1))
    np.testing.assert_array_equal(branch, twin)
    replicate = adam.cooling_cell(setting, start, 1.0, 8, 0, None, setting.bootstrap(), (3, 0))
    raw = replicate["by_ensemble"]
    assert np.any(np.array(raw["L_a"]) != raw["L_b"])
    assert np.array(raw["replica_loss"]) == pytest.approx(
        2 * (np.array(raw["total_loss"]) - raw["L_mid"])
    )
    assert replicate == adam.cooling_cell(
        setting, start, 1.0, 8, 0, None, setting.bootstrap(), (3, 0)
    )


def test_finite_window_response_signed_untruncated():
    # Tail average is 4 and the trapezoidal integral is -27 with these probe values.
    trace = np.array([0.0, -2.0, -3.0, -4.0, -5.0, -4.0, -3.0, -4.0, -4.0])
    amplitude, tau = adam.finite_response(trace)
    assert amplitude == 4.0
    assert tau == pytest.approx(8 - 27 / 4)
    # An overshooting trace can make the integral negative. That is evidence of an invalid time.
    assert adam.finite_response(np.array([0.0, -20.0, -20.0, -1.0, -1.0]))[1] < 0


def test_factorial_scaling_separates_rate_and_batch_and_has_equal_freedom():
    scaling_rows = [
        {
            "eta": eta,
            "batch": batch,
            "excess_loss_by_ensemble": (eta / np.sqrt(batch) * np.array([0.9, 1.0, 1.1])).tolist(),
            "relative_drift": {"resolved_within_limit": True},
        }
        for eta in adam.RATES
        for batch in adam.BATCHES
    ]
    indices = np.array([[0, 1, 2], [1, 1, 2], [0, 1, 1]])
    output = adam.scaling(scaling_rows, indices)
    assert output["factorial_exponents"]["batch_exponent_at_fixed_rate"][
        "estimate"
    ] == pytest.approx(-0.5)
    assert output["factorial_exponents"]["rate_exponent_at_fixed_batch"][
        "estimate"
    ] == pytest.approx(1)
    assert len(output["fixed_axis_slices"]) == 6
    assert output["fixed_models"]["eta_over_sqrt_batch"]["mean_squared_log_error"] < 1e-25
    assert output["mse_eta_over_batch_minus_eta_over_sqrt_batch"]["interval_95"][0] > 0


def test_adam_short_full_runner_writes_unresolved_forecasts():
    setting = adam.Setting(ensembles=6, paths=8, burn=12, sample=12, resamples=100)
    result = adam.run(setting, (8, 16), (8, 12, 16))
    json.dumps(result, allow_nan=False)
    assert len(result["stationary"]) == 9
    assert len(result["cooling"]) == 6
    assert len({tuple(cell["rng_key"]) for cell in result["stationary"]}) == 9
    assert len({tuple(row["late"]["rng_keys"][0]) for row in result["cooling"]}) == 6
    for row in result["slopes"]:
        assert "incomplete six-duration convention" in row["reasons"]
        for observable in row["observables"].values():
            assert observable["slope_uncertainty"]["valid_draws"] == 100
            assert observable["interval_decision"] == "ineligible"


@pytest.mark.parametrize("kind", ["interior", "boundary"])
def test_reference_solves_analytic_single_free_knot(kind):
    known = GOLDEN["shape"]
    ref = shape.reference(scalar(), 2, known[f"{kind}_r"], knots=3)
    assert ref["knot_rates"] == pytest.approx([1.0, known[f"{kind}_eta"], 0.0], abs=1e-7)
    assert ref["objective"]["J"] == pytest.approx(known[f"{kind}_J"])
    assert ref["first_order_resolved"]
    assert {row["start"] for row in ref["starts"]} == {"d2z", "fast", "slow", "plateau"}


def test_objective_gradient_by_polynomial_and_independent_finite_difference():
    modes = scalar()
    eta, r = 0.4, 0.05
    value, grad = shape.objective(modes, np.array([1.0, eta]), r, gradient=True)
    assert value == pytest.approx(0.25 * (2 / 3 * (1 - eta / 2) ** 2 + eta**2 / 2) - r * (1 + eta))
    assert grad[1] == pytest.approx(-1 / 6 + eta / 3 - r)
    # Include a mode with exactly zero contraction to audit the division-free adjoint.
    modes = Modes(np.array([1.0, 0.2]), np.array([1.0, 0.3]), np.array([0.7, 0.3]))
    rates = np.array([1.0, 0.85, 0.1, 0.75, 0.004])
    value, grad = shape.objective(modes, rates, r, gradient=True)
    assert value == pytest.approx(shape.objective(modes, rates, r)["J"])
    for i, direction in enumerate(np.eye(len(rates))):
        high, low = [
            shape.objective(modes, rates + sign * 1e-6 * direction, r)["J"] for sign in (1, -1)
        ]
        assert grad[i] == pytest.approx((high - low) / 2e-6, abs=1e-9)


def test_reference_polishes_a_long_low_progress_case():
    modes = make_modes("inverse_sqrt", 1.0, 32)
    result = shape.reference(modes, 960, 0.05 * shape.RIVER_RATE_UNIT)
    assert result["first_order_resolved"]
    assert result["objective"]["J"] == pytest.approx(
        shape.objective(modes, np.asarray(result["rates"][:-1]), 0.05 * shape.RIVER_RATE_UNIT)["J"]
    )


def test_schedule_ramp_and_actual_discrete_area_matching():
    steps = 101
    rates = shape.reciprocal(steps, 0.1)
    assert rates[0] == 1.0 and rates[-1] == 0.0
    assert rates[1] == pytest.approx(0.5 / (1 + 1 / 10.1))
    assert np.diff(rates[-4:]) == pytest.approx(np.full(3, -rates[-4] / 3))
    target = shape.plateau_to_zero(steps, 27.4)[:-1].sum()
    matched, status = shape.match_area(steps, target)
    assert matched[:-1].sum() == pytest.approx(target)
    assert status["hold_updates"] == pytest.approx(27.4)
    assert shape.match_area(steps, 3.0)[0] is None
    assert shape.match_area(steps, 3.0)[1]["status"] == "infeasible"


def test_shape_small_case_records_all_comparators_and_constraints():
    result = shape.run(scalar(), 36, (0.2,), (24, 32, 64), 4)
    cell = result["cells"][0]
    assert cell["r_hat"] == pytest.approx(cell["r"])
    assert len(cell["reference"]["knot_rates"]) == 32
    assert (
        cell["reference"]["objective"]["J"] <= cell["comparators"]["d2z"]["objective"]["J"] + 1e-15
    )
    assert result["development"]["steps"] != cell["steps"]
    comparators = cell["comparators"]
    assert set(comparators) == {
        "d2z",
        "one_minus_sqrt",
        "cosine",
        "power",
        "reciprocal",
        "ns",
        "sc",
        "predicted_p_star",
        "s1_matched",
    }
    for row in comparators.values():
        if row["feasible"]:
            assert len(row["rates"]) == 37 and row["rates"][0] == 1 and row["rates"][-1] == 0
            assert all(0 <= rate <= 1 for rate in row["rates"])
            assert row["objective"]["S1"] == pytest.approx(sum(row["rates"][:-1]))
        else:
            assert row["design"]["status"] == "infeasible"


def test_feasible_better_schedule_suppresses_reference_gain_fraction(monkeypatch):
    modes = scalar()
    steps = 36
    baseline = shape.objective(modes, shape.scheduled_power(steps, 1)[:-1], 0.0)
    monkeypatch.setattr(
        shape, "reference", lambda *_: {"objective": baseline, "first_order_resolved": True}
    )
    model = ResponseModel(1.0, 0.15, 1.0, np.ones(1), np.ones(1), np.zeros(3))
    cell = shape.evaluated_cell(modes, model, [], shape.develop(), steps, 0.0, 0.0)
    assert "one_minus_sqrt" in cell["feasible_comparators_better_than_reference"]
    assert not cell["headroom_resolved"]
    assert cell["source_50_percent_any"] is None
    assert cell["comparators"]["one_minus_sqrt"]["fraction_of_reference_gain"] is None


def test_cli_raw_artifact_and_early_fork(tmp_path):
    output = tmp_path / "river.json"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "physopt.experiments.n9_extensions",
            "river",
            "--modes",
            "3",
            "--durations",
            "9",
            "1000",
            "--staircase-windows",
            "8",
            "12",
            "16",
            "--probe-stride",
            "4",
            "--out",
            str(output),
        ],
        check=True,
    )
    record = json.loads(output.read_text())
    assert record["schema"] == "n9-extensions-v1"
    cells = record["result"]["cooling"]
    assert len(cells) == 6
    assert cells[0]["early"] is None and cells[1]["early"]["hold_steps_at_eta0"] == 1000
