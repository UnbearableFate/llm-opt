import json
import os
from dataclasses import replace
from math import hypot
from pathlib import Path

import numpy as np
import pytest

from physopt.experiments.h07_a import models, study
from physopt.experiments.h07_a import system as sim


@pytest.fixture
def plant():
    def make(family, setting="nominal"):
        return sim.system(family, setting, np.random.default_rng(6061))

    return make


def launch(plant, visible=0.0, hidden=1.0):
    return sim.prefix(plant, sim.warm(plant, (visible, -0.2)), hidden)


def test_real_step_preserves_moments_clocks_complement_and_group_decay():
    state = sim.State((0.7, -0.8), (0.04, -0.15), (0.07, 0.18), 9)
    gradient, lr = (0.13, 0.81), 0.09
    theta = np.array(state.theta)
    decay = (0.08, 0.03)
    m = sim.B1 * np.array(state.m) + (1 - sim.B1) * np.array(gradient)
    v = sim.B2 * np.array(state.v) + (1 - sim.B2) * np.square(gradient)
    d = -lr * (m / (1 - sim.B1**10)) / (np.sqrt(v / (1 - sim.B2**10)) + sim.EPS)
    for a in sim.ACTIONS:
        record = sim.step(state, gradient, lr, a, decay=decay)
        np.testing.assert_allclose(record.state.m, m)
        np.testing.assert_allclose(record.state.v, v)
        np.testing.assert_allclose(record.proposal, d)
        np.testing.assert_allclose(
            record.state.theta, (1 - lr * np.array(decay)) * theta + d * [a, 1]
        )
        assert record.state.step == record.observation.step == 10
        assert record.observation.u == pytest.approx(d[0] / lr)
    zero = sim.step(sim.State((1.0, 2.0)), (0.0, 0.0), lr, 0.5, decay=decay, norm=True)
    assert zero.applied == (0.0, 0.0)
    assert zero.state.theta == (1 - lr * decay[0], 2 * (1 - lr * decay[1]))


@pytest.mark.parametrize(
    "family,setting", [(f, s) for f, settings in sim.STRATA.items() for s in settings]
)
def test_analytic_values_from_independent_branch_enumeration(plant, family, setting):
    p = plant(family, setting)
    start, sd = launch(p, 0.7), 0.17
    draws = np.zeros((sim.BLOCK, 2))
    errors = np.array([sim.rollout(p, start, draws, a)[-1].state.error for a in sim.ACTIONS])
    expected = errors**2 + sd**2
    if setting == "white":
        expected += (0.35 * p.lr) ** 2 * sim.BLOCK
        stochastic = sim.rollout(p, start, np.ones((sim.BLOCK, 2)), 1.0)[-1].state.error
        assert abs(stochastic - errors[0]) > 0.4
    np.testing.assert_allclose(sim.analytic(p, start, sd), expected, atol=1e-13)
    if setting in ("zero", "white"):
        assert study.winners(expected) == (0, 1, 2)


def test_action_optima_follow_current_and_historical_information(plant):
    def best(p, start):
        return study.winners(sim.analytic(p, start, 0.0))

    for x in (-1.2, 0.0, 1.2):
        p = plant("constant")
        assert best(p, launch(p, x)) == (1,)
        p = plant("null")
        assert best(p, launch(p, x)) == (2,)
    p = plant("current")
    assert best(p, launch(p, -1.2)) == (0,)
    assert best(p, launch(p, 1.2)) == (2,)

    p = plant("hidden")
    low, high = launch(p, hidden=-1), launch(p, hidden=1)
    assert best(p, low) == (0,)
    assert best(p, high) == (2,)
    for action in (False, True):
        np.testing.assert_allclose(
            models.features("A1", low.history, action=action),
            models.features("A1", high.history, action=action),
            atol=1e-13,
        )
        assert not np.allclose(
            models.features("A4", low.history, action=action),
            models.features("A4", high.history, action=action),
        )
        for base in "SA":
            assert (
                models.features(f"{base}4", low.history, action=action).shape
                == models.features(f"{base}-random", low.history, action=action).shape
            )
    for name in models.ORDINARY:
        np.testing.assert_allclose(
            models.features(name, low.history, action=True),
            models.features(name, high.history, action=True),
            atol=1e-13,
        )
    smooth = plant("current", "smoothing")
    s0, s1 = launch(smooth, hidden=-1), launch(smooth, hidden=1)
    assert best(smooth, s0) != best(smooth, s1)
    assert not np.allclose(
        models.features("ema", s0.history, action=True),
        models.features("ema", s1.history, action=True),
    )


def test_action_features_are_basis_sign_invariant(plant):
    window = launch(plant("hidden"), 0.3).history
    reversed_basis = tuple(replace(o, x=-o.x, u=-o.u, m_hat=-o.m_hat) for o in window)
    for name in models.NAMES:
        np.testing.assert_array_equal(
            models.features(name, window, action=True),
            models.features(name, reversed_basis, action=True),
        )


def test_matched_norm_uses_own_real_proposal_and_matches_length_control(plant):
    draws = np.zeros((sim.BLOCK, 2))
    for p in (plant("hidden"), plant("constant", "length")):
        start = launch(p, 0.6)
        projected = sim.rollout(p, start, draws, 0.5)
        matched = sim.rollout(p, start, draws, 0.5, norm=True)
        previous = start.state
        for row, reference in zip(matched, projected, strict=True):
            own_y_gradient = sim.y_gradient(p, previous.theta[1])
            assert row.gradient[1] == own_y_gradient
            assert hypot(*row.applied) == pytest.approx(
                hypot(0.5 * row.proposal[0], row.proposal[1])
            )
            assert row.state.step == reference.state.step
            previous = row.state
        assert matched[-1].state.theta != projected[-1].state.theta
        if p.setting == "length":
            assert matched[-1].state.error == pytest.approx(projected[-1].state.error)
        else:
            assert matched[-1].proposal != projected[-1].proposal


@pytest.mark.parametrize("visible", [-1.25, 0.0, 1.25])
def test_length_control_has_a_beneficial_shortening_explained_by_norm(plant, visible):
    p = plant("constant", "length")
    start = launch(p, visible)
    draws = np.zeros((sim.BLOCK, 2))
    expected = sim.analytic(p, start, probe_sd=0.1)
    assert study.winners(expected) == (1,)
    full = sim.rollout(p, start, draws)[-1].state.error
    shortened = sim.rollout(p, start, draws, 0.5)[-1].state.error
    norm = sim.rollout(p, start, draws, 0.5, norm=True)[-1].state.error
    assert full**2 - shortened**2 > 0.02
    assert full**2 - norm**2 == pytest.approx(full**2 - shortened**2)


def test_white_null_independent_dynamics_break_selection_on_noise(plant):
    p = plant("null", "white")
    start = launch(p)
    selection = np.column_stack((np.zeros(sim.BLOCK), -np.ones(sim.BLOCK)))
    scoring = selection.copy()
    scoring[:, 1] *= -1
    selector_errors = np.array(
        [sim.rollout(p, start, selection, a)[-1].state.error for a in sim.ACTIONS]
    )
    score_errors = np.array(
        [sim.rollout(p, start, scoring, a)[-1].state.error for a in sim.ACTIONS]
    )
    probes = np.array([-0.1, 0.1])
    chosen = study.probe_oracle(selector_errors, probes)
    assert chosen != sim.FULL
    selection_gain = study.losses(selector_errors[sim.FULL], probes) - study.losses(
        selector_errors[chosen], probes
    )
    scoring_gain = study.losses(score_errors[sim.FULL], probes) - study.losses(
        score_errors[chosen], probes
    )
    assert selection_gain.mean() > 0.1
    assert scoring_gain.mean() < -0.1
    assert (selection_gain + scoring_gain).mean() == pytest.approx(0.0, abs=1e-12)
    assert study.winners(sim.analytic(p, start, 0.1)) == (0, 1, 2)


def test_empirical_claim_can_be_wrong_on_a_tied_white_null(plant):
    p = plant("null", "white")
    start = launch(p)
    cfg = study.fixture()
    choices = dict.fromkeys(study.CLASSES, sim.FULL)
    choices["history"] = 0
    rows = []
    for group in range(8):
        draws = np.zeros((sim.BLOCK, 2))
        draws[:, 1] = -1
        draws[group, 1] = 1
        traces = [sim.rollout(p, start, draws, a) for a in sim.ACTIONS]
        errors = np.array([trace[-1].state.error for trace in traces])
        signs = [[sim.white_gate(p, row.applied[0]) for row in trace] for trace in traces]
        samples = study.losses(errors, np.tile([-cfg.probe_sd, cfg.probe_sd], cfg.probes // 2))
        rows.append(
            {
                "choices": choices,
                "loss_means": {name: samples[index].mean() for name, index in choices.items()},
                "white_action_noise": {
                    "drift": -sim.BLOCK * sim.BASE_LOAD * p.lr,
                    "sd": sim.WHITE_SD * p.lr,
                    "projected_signs": signs,
                    "norm_signs": signs[sim.FULL],
                },
            }
        )
    # These atypical score draws make history look favorable. Truth is intentionally absent.
    selected, claim, _ = study.empirical_decision(rows, cfg)
    assert selected == "history"
    assert claim
    truth = sim.analytic(p, start, cfg.probe_sd)
    for row in rows:
        row.update(analytic_expected_losses=truth, analytic_norm_loss=truth[sim.FULL])
    assert all(regret == 0.0 for regret in study._analytic_regrets(rows).values())
    assert study.empirical_decision(rows, cfg)[:2] == (selected, claim)


def test_future_blindness_and_no_jump_contamination(plant):
    p = plant("null", "white")
    checkpoint = sim.warm(p, (0.2, -0.1))
    twin = sim.prefix(p, checkpoint, -1)
    perturbed = sim.prefix(p, checkpoint, -1, "visible")
    other_future = np.ones((sim.RESPONSE, 2))
    future = -other_future
    assert all(o.step == sim.WARMUP + j for j, o in enumerate(perturbed.history, start=1))
    np.testing.assert_array_equal([o.u for o in twin.history], [o.u for o in perturbed.history])
    assert perturbed.state.theta[0] - twin.state.theta[0] == pytest.approx(
        0.45 * (1 - p.lr * p.decay[0]) ** sim.HISTORY
    )
    t1 = sim.rollout(p, perturbed, future)
    t2 = sim.rollout(p, perturbed, other_future)
    assert t1[0].state.step == sim.ISSUE + 1
    assert t1[0].observation.u == t1[0].proposal[0] / p.lr
    assert not np.allclose(sim.projected(t1), sim.projected(t2))
    windows = (twin.history, perturbed.history)
    y = np.stack([sim.projected(sim.rollout(p, b, future)) for b in (twin, perturbed)])
    fit = models.fit("A4", windows, y, windows, y, action=False)
    before = fit.model.predict(perturbed.history)
    r1 = study.Pair("fixture-future", "visible", twin, perturbed, future, future, y, y, y[0])
    changed_target = np.stack((y[0], sim.projected(t2)))
    r2 = replace(r1, target=changed_target, draws=other_future)
    np.testing.assert_array_equal(study._predicted_pair(fit, r1), study._predicted_pair(fit, r2))
    np.testing.assert_array_equal(study._predicted_pair(fit, r2)[1], before)
    with pytest.raises(ValueError, match="consecutive"):
        fit.model.predict((*perturbed.history[:-1], t1[0].observation))


def test_noisy_selector_has_no_gain_on_independent_scoring_and_ties_are_kept():
    errors = np.array([-0.2, 0.2, 0.2])
    selection = np.array([-1.0, -1.0])
    scoring = np.array([-1.0, 1.0])
    winner = study.probe_oracle(errors, selection)
    assert winner == 0
    assert (
        np.mean(study.losses(errors[-1], selection) - study.losses(errors[winner], selection)) > 0.7
    )
    assert np.mean(study.losses(errors[-1], scoring) - study.losses(errors[winner], scoring)) == 0.0
    assert study.winners(errors**2) == (0, 1, 2)
    assert study.probe_oracle(np.zeros(3), selection) == sim.FULL
    assert study.ratio(0.0, 0.0) is None
    assert study.ratio(3.0, 2.0) == 1.5
    assert study.simplest({"full": {"lower95": 0, "upper95": 0}}, 0.0) == "full"
    assert study.simplest({"full": {"lower95": 0, "upper95": 1}}, 0.1) == "unresolved"
    interval = study.paired_interval(errors[:1], errors[-1:], 0.1, 4)
    assert interval["measurement_se"] == pytest.approx(0.04)
    assert study.wilson(0, 20)[1] > 0.05


def test_probe_domains_and_stage_namespaces_are_independent():
    instance = study.Instance("fixture-domains", "null", "white", 6061)
    keys = study.Keys("fixture", instance)
    ids = [keys.group(s, 0, "action") for s in study.SPLITS]
    vectors = [keys.rng(i, "score-probe").normal(size=8) for i in ids]
    assert all(not np.array_equal(a, b) for i, a in enumerate(vectors) for b in vectors[i + 1 :])
    np.testing.assert_array_equal(keys.rng(ids[-1], "score-probe").normal(size=8), vectors[-1])
    for domain in ("oracle-probe", "response", "response-repeat"):
        assert not np.array_equal(keys.rng(ids[-1], domain).normal(size=8), vectors[-1])
    assert not np.array_equal(
        study.Keys("confirmation", instance).rng(ids[-1], "score-probe").normal(size=8), vectors[-1]
    )
    with pytest.raises(ValueError, match="unique"):
        study.Config("fixture", (instance, instance), {s: 2 for s in study.SPLITS})
    with pytest.raises(ValueError, match="begin with confirmation"):
        study.Config("confirmation", (instance,), {s: 2 for s in study.SPLITS})


def test_recompute_cli_artifact():
    path = os.environ.get("H07_A_FIXTURE_REPORT")
    if path is None:
        pytest.skip("run the task check to validate the CLI artifact")
    report = json.loads(Path(path).read_text())
    c = report["config"]
    assert c["stage"] == "fixture"
    assert len(report["summary"]) == sum(map(len, sim.STRATA.values()))
    ids = set()
    probe_evaluations = 0
    for instance in report["instances"]:
        for split in study.SPLITS:
            actions, response = instance["action"][split], instance["response"][split]
            assert len(actions) == c["groups"][split]
            assert len(response) == len(sim.PROBES) * c["groups"][split]
            for row in (*actions, *response):
                assert row["id"] not in ids
                ids.add(row["id"])
                assert row["id"].split("/")[1] == split
            for row in actions:
                probe_evaluations += np.size(row["loss_samples"])
                probe_evaluations += np.size(row.get("matched_norm_loss_samples", []))
                probe_evaluations += np.size(row.get("oracle_selection_loss_samples", []))
                assert row["probe_draw_id"].endswith(f"/{split}-probe")
                error, score = np.array(row["terminal_errors"]), np.array(row["probe_draws"])
                np.testing.assert_allclose(row["loss_samples"], (error[:, None] - score) ** 2)
                if split != "score":
                    continue
                oracle = np.array(row["oracle_probe_draws"])
                oracle_errors = np.array(row["oracle_terminal_errors"])
                assert not np.array_equal(oracle, score)
                if instance["system"]["setting"] == "white":
                    assert row["oracle_dynamics_id"] != row["dynamics_draw_id"]
                    assert not np.array_equal(row["oracle_dynamics_draws"], row["dynamics_draws"])
                else:
                    np.testing.assert_array_equal(oracle_errors, error)
                np.testing.assert_allclose(
                    row["oracle_selection_loss_samples"], (oracle_errors[:, None] - oracle) ** 2
                )
                selection_means = np.mean((oracle_errors[:, None] - oracle) ** 2, axis=1)
                tied = np.flatnonzero(selection_means <= selection_means.min() + 1e-12)
                assert row["choices"]["oracle"] == tied[-1]
                assert row["loss_means"]["oracle"] == pytest.approx(
                    np.mean((error[row["choices"]["oracle"]] - score) ** 2)
                )
                assert row["choices"]["fixed"] == instance["frozen"]["fixed"]
                assert row["matched_norm"]["action"] == row["choices"]["history"]
                for name in models.NAMES:
                    assert row["predictions"][name][sim.FULL] == 0.0
            for probe in sim.PROBES:
                fit = [row for row in instance["response"]["fit"] if row["probe"] == probe]
                denom = np.sqrt(
                    np.mean(np.array([np.diff(row["targets"], axis=0)[0] for row in fit]) ** 2)
                )
                scoring = [row for row in instance["response"]["score"] if row["probe"] == probe]
                rmse = np.sqrt(
                    np.mean(
                        np.array(
                            [
                                np.diff(row["predictions"]["A4"], axis=0)[0]
                                - np.diff(row["targets"], axis=0)[0]
                                for row in scoring
                            ]
                        )
                        ** 2
                    )
                )
                summary = instance["response_summary"][probe]
                assert summary["fit_response_rms"] == pytest.approx(denom)
                assert summary["models"]["A4"]["rmse"] == pytest.approx(rmse)
                if summary["status"] == "identified":
                    assert summary["models"]["A4"]["E5"] == pytest.approx(rmse / denom)
                else:
                    assert summary["models"]["A4"]["E5"] is None
    assert probe_evaluations == sum(
        n for key, n in report["counts"].items() if key.endswith("_probe_losses")
    )
