import json
import sys
from collections import Counter

import numpy as np
import pytest

from physopt.experiments.n1_valley import __main__ as cli
from physopt.experiments.n1_valley.diagnostics import LabelPolicy, label, predict, summarize
from physopt.experiments.n1_valley.model import grid, reduce_development
from physopt.experiments.n1_valley.simulation import ARMS, Replicate, Seed


def _branch_fixture(correlation):
    pairs = []
    for i, delta in enumerate((-1, 1)):
        h = np.array([1.0 + correlation * delta, 3.0])
        c = np.array([0.5 + delta, 3.0])
        positions = {arm: np.array([0.0, 1.0]) for arm in ARMS}
        positions.update(hot_branch=h, cold_branch=c, extrapolate=2 * c - h)
        pairs.append(Replicate(Seed(1, "prediction", i), positions))
    return pairs


@pytest.mark.parametrize(("correlation", "variance"), [(1, 2), (-1, 18)])
def test_two_seed_bias_linear_progress_and_covariance(correlation, variance):
    estimate = predict(
        _branch_fixture(correlation), np.array([0.0, 2.0]), np.array([0.0, 2.0]), np.diag([2, 4])
    )
    terms = estimate["arms"]["extrapolate"]
    assert terms["linear_progress"] == 2
    assert terms["quadratic_bias"] == 2 - variance / 2
    assert terms["quadratic_variance"] == variance
    assert terms["predicted_relative_loss"] == 4 + variance / 2
    h = estimate["arms"]["hot_branch"]["quadratic_variance"]
    c = estimate["arms"]["cold_branch"]["quadratic_variance"]
    cross = estimate["half_hessian_trace_hot_cold_covariance"]
    assert cross == 2 * correlation
    assert 4 * c + h - 4 * cross == variance
    assert estimate["primary"]["gain"] == -(4 + variance / 2)
    assert estimate["primary"]["sign"] == "negative"


def test_prediction_finishes_before_labels_and_reads_only_prediction_domain(monkeypatch):
    calls = []

    def simulated(_valley, seeds):
        calls.append((seeds[0].domain, seeds[0].root, len(seeds)))
        return [
            Replicate(
                seed,
                {
                    arm: np.full(4, 0.1 if seed.domain == "prediction" else 0.2 + seed.root / 100)
                    for arm in ARMS
                },
            )
            for seed in seeds
        ]

    valuation = cli.Valley.loss

    def only_labels_loss(valley, point):
        assert point[0] > 0.2
        return valuation(valley, point)

    monkeypatch.setattr(cli, "simulate", simulated)
    monkeypatch.setattr(cli.Valley, "loss", only_labels_loss)
    cell = reduce_development(grid("development")[0], 3, 8)
    first = cli._run_cell(cell, 23, 4, 3, LabelPolicy(2, 2, 0))
    second = cli._run_cell(cell, 23, 6, 4, LabelPolicy(2, 1, 1e-4))
    assert calls == [("prediction", 23, 2), ("label", 4, 3), ("prediction", 23, 2), ("label", 6, 4)]
    assert first["prediction"] == second["prediction"]
    assert first["prediction_repeats"] == second["prediction_repeats"]
    assert first["label"]["arm_mean_losses"] != second["label"]["arm_mean_losses"]

    wrong_seeds = [
        Replicate(Seed(1, "label", i), rep.positions) for i, rep in enumerate(_branch_fixture(1))
    ]
    with pytest.raises(ValueError, match="prediction repeats"):
        predict(wrong_seeds, None, None, None)
    with pytest.raises(ValueError, match="label repeats"):
        label([(Seed(1, "prediction", 0), {})], LabelPolicy(2, 2, 0))


def _rows(values):
    rows = []
    for i, (hot, cold, cooling, ex) in enumerate(values):
        losses = dict.fromkeys(ARMS, 0.0)
        losses.update(hot_tail=hot, cold_tail=cold, cooldown=cooling, extrapolate=ex)
        rows.append((Seed(2, "label", i), losses))
    return rows


def test_best_temperature_after_mean_with_paired_uncertainty():
    rows = _rows([(0, 5, 0.5, 1), (6, 0, 0.5, 1)] * 2)
    stats = label(rows, LabelPolicy(4, 0.1, 0))
    assert stats["primary"]["comparator"] == "cold_tail"
    assert stats["primary"]["gain"] == 1.5
    assert [row["cold_tail"] for row in stats["raw_paired_gains"]] == [4, -1, 4, -1]
    assert stats["pairs"]["cold_tail"]["paired_se"] == pytest.approx(2.5 / np.sqrt(3))
    assert stats["primary"]["status"] == "positive"
    assert stats["cooldown"]["status"] == "negative"

    # Across both controls the interval minimum can involve different arms at each end.
    stats = label(rows, LabelPolicy(4, 2.0, 0))
    h, c = (stats["pairs"][arm]["interval"] for arm in ("hot_tail", "cold_tail"))
    assert stats["primary"]["interval"] == [min(h[0], c[0]), min(h[1], c[1])]
    assert stats["primary"]["status"] == "indistinguishable"
    assert label(rows, LabelPolicy(5, 2, 0))["primary"]["status"] == "insufficient"
    assert label([], LabelPolicy(2, 2, 0))["primary"]["status"] == "insufficient"
    assert label(_rows([(1, 1, 1, 1)] * 2), LabelPolicy(2, 2, 0))["primary"]["status"] == "zero"


def test_grid_diversity_and_all_planned_denominator():
    holdout = grid("holdout")
    assert len(holdout) == 40
    assert sum(cell.strong for cell in holdout) == 16
    assert Counter((cell.cubic, cell.cold_quartic) for cell in holdout) == {
        (a, q): 4 for a in (0.0, 0.45, -0.45, 1.2, -1.2) for q in (0.0, 0.8)
    }
    assert all(cell.fast_dim == 64 for cell in holdout)
    assert not {cell.id for cell in holdout} & {cell.id for cell in grid("development")}

    ids = [cell.id for cell in holdout]
    cases = [
        ("positive", "positive"),
        ("negative", "positive"),
        ("zero", "zero"),
        ("insufficient", "negative"),
        ("indistinguishable", "negative"),
    ]
    results = {
        cell_id: {
            "label": {"primary": {"status": status}},
            "prediction": {"primary": {"sign": sign}},
        }
        for cell_id, (status, sign) in zip(ids, cases)
    }
    summary = summarize(ids, results, "primary")
    assert summary["denominator"] == 40
    assert summary["accuracy_all_planned"] == 1 / 40
    assert summary["constant_sign_correct"] == {"positive": 1, "negative": 1}
    assert summary["label_counts"] == {
        "positive": 1,
        "negative": 1,
        "zero": 1,
        "insufficient": 1,
        "indistinguishable": 1,
        "missing": 35,
    }
    estimates = cli.budget(holdout, 128)
    assert estimates["gradient_steps"] == 35_942_400
    assert estimates["gradient_samples"] == 143_769_600


def test_holdout_plan_reads_only_configuration(monkeypatch, capsys):
    def forbidden(*_args, **_kwargs):
        pytest.fail("holdout plan attempted to construct a valley or run a cell")

    monkeypatch.setattr(cli, "Valley", forbidden)
    monkeypatch.setattr(cli, "_run_cell", forbidden)
    monkeypatch.setattr(
        sys, "argv", ["n1_valley", "plan", "--split", "holdout", "--label-repeats", "128"]
    )
    cli.main()
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["configs"]) == 40
    assert sum(row["strong"] for row in plan["configs"]) == 16
    assert plan["budget"]["gradient_steps"] == 35_942_400

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "n1_valley",
            "run",
            "--split",
            "holdout",
            "--label-repeats",
            "2",
            "--steps",
            "8",
            "--prediction-seed",
            "1",
            "--label-seed",
            "2",
            "--min-label-repeats",
            "2",
            "--critical-value",
            "2",
            "--zero-tolerance",
            "0",
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "size overrides are available for development only" in capsys.readouterr().err
