import json
import subprocess
import sys
from math import prod
from pathlib import Path

import numpy as np
import pytest

from physopt.experiments.n9_harmonic.study import summarize


def test_cli_reproduces_raw_fixture_and_summarizes_existing_cell(tmp_path):
    example = Path("research/work/n9-harmonic/example.json")
    example_cell = json.loads(example.read_text())
    out = tmp_path / "cell.json"
    command = [sys.executable, "-m", "physopt.experiments.n9_harmonic"]
    subprocess.run(
        [
            *command,
            "run",
            "--spectrum",
            "single",
            "--power",
            "1",
            "--steps",
            "12",
            "--early-hold",
            "12",
            "--staircase-windows",
            "24",
            "32",
            "48",
            "--probe-stride",
            "4",
            "--out",
            str(out),
        ],
        check=True,
    )
    result = json.loads(out.read_text())
    assert result["input"] == example_cell["input"]
    assert result["modes"]["curvature"] == [0.05]
    assert result["river_slope"] == 0
    assert [row["eta_to"] for row in result["staircase"]] == [0.8, 0.5, 0.25]
    assert all(
        row["cadence_only_fit"]["first_positive_probe_steps"] == 4 for row in result["staircase"]
    )
    assert result["cadence_only_response_model"]["gamma"] == pytest.approx(
        example_cell["cadence_only_response_model"]["gamma"]
    )
    assert all(
        [fit["components"] for fit in row["fits"]] == [1, 2, 3] for row in result["staircase"]
    )
    assert result["cooling"]["terminal_eta"] == 0
    q = [(1 - 0.05 * (1 - t / 12)) ** 2 for t in range(12)]
    late_fresh = sum((1 - t / 12) ** 2 * prod(q[t + 1 :]) for t in range(12))
    late_shared = prod(q) / 0.0975
    early_shared = late_shared * 0.95**24
    total = 0.025 * (late_fresh + late_shared)
    for name, fresh in (("late", late_fresh), ("early", late_fresh + late_shared - early_shared)):
        fork = result["cooling"][name]
        predicted = fork["prediction"]
        assert fork["measured"]["total_loss"] == pytest.approx(total)
        assert fork["product_sum_audit"]["total_loss"] == pytest.approx(total)
        assert fork["measured"]["replica_loss"] == pytest.approx(0.025 * fresh)
        assert fork["measured"]["midpoint_replica_loss"] == pytest.approx(0.025 * fresh)
        assert fork["measured"]["capture_fraction"] == pytest.approx(0.025 * fresh / total)
        assert (
            fork["measured"]["total_loss"]
            == example_cell["cooling"][name]["measured"]["total_loss"]
        )
        for observable in ("total_loss", "replica_loss"):
            expected_error = abs(predicted[observable] / fork["measured"][observable] - 1)
            assert predicted["absolute_relative_error"][observable] == pytest.approx(expected_error)
    continuum = result["cooling"]["continuum_total_audit"]
    assert continuum["late_replica_product_sum_to_asymptotic_ratio"] == pytest.approx(
        0.025 * late_fresh / continuum["asymptotic_loss_at_steps"]
    )

    summary = tmp_path / "summary.json"
    subprocess.run([*command, "summarize", "--out", str(summary), str(out)], check=True)
    (row,) = json.loads(summary.read_text())["slopes"]
    assert row["primary"] is None
    assert row["available"] is None
    assert (
        row["endpoints"][0]["early_capture_fraction"] > row["endpoints"][0]["late_capture_fraction"]
    )


def reduced_cell(spectrum, kappa, steps, ratio, stationary_ratio):
    total, replica = 2 * steps**-0.42, 0.16 * steps**-0.22

    def comparison(ratio):
        return {
            "replica_loss": ratio,
            "c_eta0": 1.0,
            "ratio": ratio,
            "signed_relative_gap": ratio - 1,
            "relative_gap": abs(ratio - 1),
        }

    return {
        "schema": "n9-harmonic-cell-v1",
        "input": {
            "spectrum": spectrum,
            "kappa": kappa,
            "mode_count": 400,
            "power": 1.0,
            "steps": steps,
            "staircase_windows": [2000, 4000, 8000],
            "probe_stride": 64,
        },
        "response_model": {"gamma": 1},
        "thermometers": {
            "elapsed_steps": 10,
            "tau_integral_eta0": 3.2,
            "finite": comparison(ratio),
            "infinite": comparison(stationary_ratio),
            "finite_fraction_missing": 1 - ratio / stationary_ratio,
            "exact_derivative_c_eta0": 1.1,
        },
        "cooling": {
            "response_only_beta": 0.5,
            "late": {
                "measured": {
                    "total_loss": total,
                    "replica_loss": replica,
                    "capture_fraction": replica / total,
                },
                "prediction": {
                    "total_loss": total * 1.1,
                    "replica_loss": replica * 0.8,
                    "absolute_relative_error": {"total_loss": 0.1, "replica_loss": 0.2},
                },
            },
            "early": None,
        },
    }


def test_summary_keeps_both_slopes_and_pairs_flat_vs_aligned_within_spectrum():
    steps = (250, 500, 1000, 2000, 4000, 8000)
    cells = [reduced_cell("log_uniform", 0.0, step, 0.6, 1.1) for step in reversed(steps)]
    cells += [
        reduced_cell("log_uniform", 1.0, 250, 0.9, 0.95),
        reduced_cell("inverse_sqrt", 1.0, 250, 0.7, 0.99),
    ]
    result = summarize(cells)
    flat = next(row for row in result["slopes"] if row["kappa"] == 0)
    assert flat["primary"]["steps"] == list(steps)
    for name, slope, error in (("total_loss", 0.42, 0.1), ("replica_loss", 0.22, 0.2)):
        fit = flat["primary"]["observables"][name]["measured"]
        assert fit["negative_log_log_slope"] == pytest.approx(slope)
        assert fit["slope_minus_response_only_beta"] == pytest.approx(slope - 0.5)
        assert fit["median_absolute_relative_prediction_error"] == pytest.approx(error)
        np.testing.assert_allclose(fit["log_residuals"], 0, atol=1e-12)
    (pair,) = result["flat_aligned_identification"]
    assert pair["spectrum"] == "log_uniform"
    assert (pair["flat_kappa"], pair["aligned_kappa"]) == (0, 1)
    assert (pair["flat_ratio"], pair["aligned_ratio"]) == (0.6, 0.9)
    assert pair["flat_minus_aligned_relative_gap"] == pytest.approx(0.3)
    assert pair["flat_minus_aligned_infinite_relative_gap"] == pytest.approx(0.05)
    assert all(row["primary"] is None for row in result["slopes"] if row["kappa"] == 1)
    with pytest.raises(ValueError, match="duplicate endpoint"):
        summarize([cells[0], cells[0]])
