import json
import math

import numpy as np
import pytest
from scipy.special import ndtr

from physopt.experiments.n1_scalar.__main__ import main
from physopt.experiments.n1_scalar.report import cell_report, richardson, summarize
from physopt.experiments.n1_scalar.sampling import sample
from physopt.experiments.n1_scalar.stationary import Cell, grid, solve, transition


def test_transition_preserves_mass_and_projected_first_moment():
    cell = Cell(eta=0.08, sigma=0.3, g=-2, radius=0.1)
    nodes = np.array([-0.1, -0.077, -0.02, 0.0, 0.02, 0.077, 0.1])
    kernel = transition(cell, nodes)
    assert np.all(kernel.matrix >= 0)
    np.testing.assert_allclose(kernel.matrix.sum(axis=1), 1, rtol=0, atol=5e-16)

    # Independent tail integral of the clipped draw's survival function.
    points, weights = np.polynomial.legendre.leggauss(64)
    centers = nodes - cell.eta * (nodes + cell.g / 2 * nodes**2)
    expected = -cell.radius + cell.radius * (
        ndtr((centers[:, None] - cell.radius * points) / (cell.eta * cell.sigma)) @ weights
    )
    np.testing.assert_allclose(kernel.matrix @ nodes, expected, rtol=0, atol=3e-16)


def test_projection_atom_probabilities_include_both_gaussian_tails():
    cell = Cell(eta=0.1, sigma=0.7, g=1.5, radius=0.09)
    nodes = np.array([-cell.radius, 0.0, cell.radius])
    kernel = transition(cell, nodes)
    for index, x in enumerate(nodes):
        center = x - cell.eta * (x + cell.g * x**2 / 2)
        scale = math.sqrt(2) * cell.eta * cell.sigma
        left = math.erfc((center + cell.radius) / scale) / 2
        right = math.erfc((cell.radius - center) / scale) / 2
        assert kernel.left_tail[index] == pytest.approx(left, rel=1e-13)
        assert kernel.right_tail[index] == pytest.approx(right, rel=1e-13)
        assert kernel.matrix[index, 0] > left
        assert kernel.matrix[index, -1] > right


def test_grid_refines_a_common_physical_interval():
    cell = Cell(eta=0.01, sigma=0.1, g=0.5)
    coarse = grid(cell, points_per_sd=6, level=0)
    fine = grid(cell, points_per_sd=6, level=1)
    assert (coarse[0], coarse[-1]) == (-cell.radius, cell.radius)
    assert np.array_equal(coarse, fine[::2])
    assert np.array_equal(fine, -fine[::-1])


def test_harmonic_symmetry_and_finite_step_variance():
    cell = Cell(eta=0.08, sigma=0.3, g=0)
    result = solve(cell, points_per_sd=6)
    ar_variance = (cell.eta * cell.sigma) ** 2 / (1 - (1 - cell.eta) ** 2)
    assert abs(result.mean.value) < 5e-16
    assert result.variance.value == pytest.approx(ar_variance, rel=2e-6)


def test_sign_change_reflects_the_stationary_law_and_boundary_atoms():
    kwargs = {"points_per_sd": 6}
    plus = cell_report(Cell(0.08, 0.3, 2.0, 0.1), **kwargs)
    minus = cell_report(Cell(0.08, 0.3, -2.0, 0.1), **kwargs)
    assert plus["mean"] < 0
    assert plus["mean"] == pytest.approx(-minus["mean"], abs=2e-14)
    assert plus["variance"] == pytest.approx(minus["variance"], abs=2e-14)
    assert plus["boundary"]["mass_left"] > plus["boundary"]["mass_right"] > 0
    assert plus["boundary"]["mass_left"] == pytest.approx(minus["boundary"]["mass_right"])
    assert plus["boundary"]["mean_drift_adjustment"] == pytest.approx(
        -minus["boundary"]["mean_drift_adjustment"]
    )
    assert abs(plus["boundary"]["mean_balance_residual"]) < 2e-10


def _quadrature_reference(cell):
    # Solve a separate continuous-density quadrature plus two explicit atoms.
    x, w = np.polynomial.legendre.leggauss(32)
    # Four panels resolve the Gaussian on both the narrow and expanded intervals.
    midpoint = cell.radius * np.array([-0.75, -0.25, 0.25, 0.75])
    x = (midpoint[:, None] + (cell.radius / 4) * x).ravel()
    w = (cell.radius / 4) * np.tile(w, len(midpoint))
    nodes = np.r_[-cell.radius, x, cell.radius]
    centers = nodes - cell.eta * (nodes + cell.g * nodes**2 / 2)
    sd = cell.eta * cell.sigma
    interior = w * np.exp(-0.5 * ((x - centers[:, None]) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    kernel = np.column_stack(
        (ndtr((-cell.radius - centers) / sd), interior, ndtr((centers - cell.radius) / sd))
    )
    np.testing.assert_allclose(kernel.sum(axis=1), 1, atol=1e-14, rtol=0)
    system = np.eye(len(nodes)) - kernel.T
    system[-1] = 1
    mass = np.linalg.solve(system, np.eye(len(nodes))[-1])
    return mass @ nodes, mass @ nodes**2, mass[[0, -1]]


def test_clipped_stationary_reference_and_independent_sampling_agree():
    cell = Cell(eta=0.08, sigma=0.3, g=2, radius=0.1)
    ref_mean, ref_second, ref_atoms = _quadrature_reference(cell)
    result = solve(cell, points_per_sd=12)
    assert result.mean.value == pytest.approx(ref_mean, abs=result.mean.abs_uncertainty)
    assert result.variance.value + result.mean.value**2 == pytest.approx(ref_second, rel=3e-6)
    fine = result.levels[-1]
    np.testing.assert_allclose(
        [fine.boundary_mass_left, fine.boundary_mass_right], ref_atoms, rtol=1e-3
    )
    assert fine.residual_l1 < 1e-9
    assert fine.boundary_mass_left > 0.01

    sampled = sample(cell, pairs=8192, seed=57, steps=512)
    assert sampled.mean_se > 0
    assert abs(sampled.mean - ref_mean) <= (4 * sampled.mean_se + sampled.mean_initialization_bound)
    assert abs(sampled.second_moment - ref_second) <= (
        4 * sampled.second_moment_se + sampled.second_moment_initialization_bound
    )
    assert sampled.boundary_mass_left == pytest.approx(ref_atoms[0], abs=0.01)


def test_report_bounds_the_boundary_effect_when_expanding_the_interval():
    cell = Cell(0.08, 0.3, 2.0)
    row = cell_report(cell, points_per_sd=6)
    boundary = row["boundary"]
    bounds = boundary["log10_upper_bounds"]
    assert boundary["wider_radius"] == pytest.approx(0.475)
    assert 0 < boundary["mass_left"] + boundary["mass_right"] < 10 ** bounds["mass_total"]
    assert 0 < boundary["mean_drift_adjustment"] < 10 ** bounds["abs_mean_drift_adjustment"]
    expanded = Cell(cell.eta, cell.sigma, cell.g, boundary["wider_radius"])
    true_mean = _quadrature_reference(cell)[0]
    expanded_mean = _quadrature_reference(expanded)[0]
    assert abs(true_mean - expanded_mean) < 10 ** bounds["abs_mean_change_at_wider_radius"]


def test_noiseless_cli_reports_zero(tmp_path):
    output = tmp_path / "cell.json"
    assert (
        main(
            [
                "cell",
                "--eta",
                "0.01",
                "--sigma",
                "0",
                "--g",
                "-2",
                "--sample-pairs",
                "3",
                "--out",
                str(output),
            ]
        )
        == 0
    )
    result = json.loads(output.read_text())
    assert result["schema_version"] == 1
    (row,) = result["cells"]
    assert row["mean"] == row["variance"] == row["reference_mean"] == 0
    assert row["relative_error"] is None
    assert row["sampling"]["mean"] == row["sampling"]["mean_se"] == 0
    assert row["boundary"]["mass_left"] == row["boundary"]["mass_right"] == 0


@pytest.mark.parametrize("ratio", [2, 3, 5])
def test_extrapolation_removes_linear_temperature_bias(ratio):
    intercept, slope, cold_temperature = 0.7, -2.6, 0.16
    cold = intercept + slope * cold_temperature
    hot = intercept + slope * cold_temperature * ratio
    assert richardson(cold, hot, ratio) == pytest.approx(intercept)


def test_adjacent_step_summary_exposes_worst_cell_and_unresolved_pairs():
    def row(eta, mean, uncertainty, relative_error):
        return {
            "cell": {"eta": eta, "g": 1, "sigma": 0.3, "radius": 0.9},
            "mean": mean,
            "relative_error": {
                "value": relative_error,
                "interval": [relative_error, relative_error],
                "status": "outside" if relative_error > 0.1 else "within",
            },
            "convergence": {"mean_abs_uncertainty": uncertainty, "mean_spatial_converged": True},
        }

    report = summarize(
        [
            row(0.01, -0.01, 1e-10, 0.01),
            row(0.02, -0.021, 1e-10, 0.02),
            row(0.04, -0.046, 1e-10, 0.03),
            row(0.08, -0.108, 0.03, 0.12),
        ]
    )
    assert report["max_relative_error"]["cell"]["eta"] == 0.08
    (series,) = report["richardson_series"]
    first, second, third = series["pairs"]
    assert first["residual"] == pytest.approx(0.001)
    assert second["order_from_preceding_pair"] == pytest.approx(2)
    assert not third["resolved"] and third["order_interval"] is None
    assert report["unresolved_richardson"][0]["eta_hot"] == 0.08


def test_radius_outside_local_convex_domain_is_rejected():
    with pytest.raises(ValueError, match=r"abs\(g\) \* radius < 1"):
        Cell(eta=0.08, sigma=0.3, g=2, radius=0.5)
