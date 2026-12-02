"""Semantic tests of the E-0018 analysis (physopt.experiments.h08_p1a) on synthetic window tables."""

from __future__ import annotations

import numpy as np
import pytest

from physopt.experiments import h08_p1a as E

RANKS = (8, 16, 32, 64)


def table(cos_fn, n_t0=40, *, e_now_fn=None, e4_fn=None, seed=0):
    """Full (matrix, rank, t0) grid; cos_fn(m, r, i) gives the window cosine of decision point i."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("matrix", "rank", "t0", "e_now", "e_4", "dsk", "log2rho", "gnorm", "cos_w", "rel_w")}
    for m in range(3):
        for r in RANKS:
            for i in range(n_t0):
                c = cos_fn(m, r, i)
                cols["matrix"].append(m)
                cols["rank"].append(r)
                cols["t0"].append(512 + 128 * i)
                cols["e_now"].append(e_now_fn(m, r, i) if e_now_fn else 1 - c + 0.01 * rng.standard_normal())
                cols["e_4"].append(e4_fn(m, r, i) if e4_fn else 1 - c + 0.01 * rng.standard_normal())
                cols["dsk"].append(0.9 + 0.01 * rng.standard_normal())
                cols["log2rho"].append(np.log2(r / 512))
                cols["gnorm"].append(0.05 * (1 + m) * np.exp(0.05 * rng.standard_normal()))
                cols["cos_w"].append(c)
                cols["rel_w"].append(1 - c)
    return {k: np.asarray(v) for k, v in cols.items()}


def concave(m, r, i):  # equal across layers, concave in rank: uniform is the best allocation
    return 0.45 + 0.05 * np.log2(r / 8)


def test_feasible_allocations_are_uniform_and_8_8_32():
    assert sorted(E.feasible_allocations(3)) == sorted([(16, 16, 16), (8, 8, 32), (8, 32, 8), (32, 8, 8)])


def test_no_headroom_when_layers_equal_and_concave():
    h = E.headroom(table(concave))
    assert h["G_cos"] == pytest.approx(0.0, abs=1e-12)
    assert h["G_fail"] == 0.0
    assert h["best_static"] == [16, 16, 16]
    assert not h["headroom"]


def test_headroom_when_one_layer_gains_much_from_rank_32():
    def het(m, r, i):
        if m == 0:
            return {8: 0.3, 16: 0.4, 32: 0.9, 64: 0.95}[r]
        return {8: 0.84, 16: 0.85, 32: 0.86, 64: 0.87}[r]

    h = E.headroom(table(het))
    # (32, 8, 8): mean (0.9 + 0.84 + 0.84) / 3 = 0.86 vs uniform (0.4 + 0.85 + 0.85) / 3 = 0.70
    assert h["G_cos"] == pytest.approx(0.86 - 0.70, abs=1e-9)
    assert h["best_static"] == [32, 8, 8]
    # failures at 0.8: uniform 1 of 3 (layer 0), (32, 8, 8) none
    assert h["G_fail"] == pytest.approx(1 / 3)
    assert h["headroom"]


def test_time_varying_oracle_is_an_upper_bound_on_static():
    def alt(m, r, i):  # the layer that benefits from rank 32 alternates with time
        boost = 0.2 if (m == i % 3 and r >= 32) else 0.0
        return 0.5 + 0.02 * np.log2(r / 8) + boost

    h = E.headroom(table(alt, n_t0=30))
    assert h["G_cos"] >= h["best_static_gain_cos"] - 1e-12
    assert h["G_cos"] > E.DELTA_COS


def test_label_check_degenerate_and_mixed():
    assert E.label_check(table(concave))["degenerate"]  # every controller rank < 0.8
    mixed = table(lambda m, r, i: 0.9 if r == 32 else 0.5)
    lc = E.label_check(mixed)
    assert not lc["degenerate"]
    assert lc["fail_rate"]["m0_r32"] == 0.0 and lc["fail_rate"]["m0_r8"] == 1.0


def test_one_class_calibration_is_not_fitted_and_not_evaluable():
    cal = table(concave)
    fit = E.fit_models(cal)
    assert not fit["fitted"]
    res = E.evaluate_holdout(fit, table(concave, seed=1))
    assert not res["evaluable"]


def test_model_designs_have_at_most_five_coefficients():
    tab = table(concave)
    for kind in E.MODELS:
        assert E._design(tab, kind).shape[1] + 1 <= 5
    assert E._design(tab, "size").shape[1] == 4  # log2rho, log gnorm, 2 layer dummies


def _temporal_world(seed):
    """Failure driven by a slow temporal state visible in e_4 (history), not in e_now (noisy snapshot)."""
    rng = np.random.default_rng(seed)
    n = 60
    state = np.repeat(rng.integers(0, 2, size=n // 4 + 1), 4)[:n]  # persistent blocks of 4 windows

    def cos(m, r, i):
        return 0.9 - 0.25 * state[i] - 0.01 * np.log2(64 / r) + 0.01 * rng.standard_normal()

    noise = np.random.default_rng(seed + 100)
    return table(
        cos,
        n_t0=n,
        e_now_fn=lambda m, r, i: noise.random(),  # uninformative snapshot
        e4_fn=lambda m, r, i: state[i] + 0.1 * noise.standard_normal(),
        seed=seed,
    )


def test_risk_model_beats_residual_and_size_when_history_carries_the_signal():
    fit = E.fit_models(_temporal_world(1))
    assert fit["fitted"]
    res = E.evaluate_holdout(fit, _temporal_world(2))
    assert res["evaluable"]
    assert res["pr_auc"]["risk"] > 0.9
    assert res["diff"]["risk-residual"]["ci95"][0] > 0
    assert res["diff"]["risk-size"]["ci95"][0] > 0
    assert res["g_pred_pass"]


def _rank_world(seed):
    rng = np.random.default_rng(seed)
    return table(lambda m, r, i: (0.9 if r >= 32 else 0.6) + 0.01 * rng.standard_normal(), seed=seed)


def test_risk_model_fails_gate_when_rank_alone_explains_failure():
    fit = E.fit_models(_rank_world(1))
    res = E.evaluate_holdout(fit, _rank_world(2))
    assert res["evaluable"]
    assert not res["g_pred_pass"]  # the size model (log2rho) predicts just as well


def test_bootstrap_is_deterministic():
    fit = E.fit_models(_temporal_world(1))
    a = E.evaluate_holdout(fit, _temporal_world(2))
    b = E.evaluate_holdout(fit, _temporal_world(2))
    assert a["diff"] == b["diff"]


def test_outcome_branches():
    no = {"headroom": False}
    yes = {"headroom": True}
    deg = {"degenerate": True}
    ok = {"degenerate": False}
    assert E.outcome(no, no, deg, {}) == "challenged: no allocation headroom"
    assert E.outcome(yes, no, deg, {"evaluable": False}) == "needs decision: label not evaluable"
    assert E.outcome(no, yes, ok, {"evaluable": True, "g_pred_pass": False}).startswith("challenged: risk")
    assert E.outcome(yes, yes, ok, {"evaluable": True, "g_pred_pass": True}).startswith("continue")


def test_analyze_end_to_end(monkeypatch, tmp_path):
    tabs = {"cal": _temporal_world(1), "hold": _temporal_world(2)}
    monkeypatch.setattr(E, "load_observer", lambda dirs: dirs[0])
    monkeypatch.setattr(E, "window_table", lambda obs: tabs[obs])
    assert E.main(["--cal", "cal", "--hold", "hold", "--out", str(tmp_path)]) == 0
    import json

    out = json.loads((tmp_path / "result.json").read_text())
    assert out["constants"]["TAU"] == 0.8
    assert out["outcome"] in {
        "challenged: no allocation headroom",
        "needs decision: label not evaluable",
        "challenged: risk model not better than simple",
        "continue: forks (experiment B)",
    }
    assert (tmp_path / "summary.md").read_text().startswith("- outcome:")
