"""Semantic tests for H08-P0 (E-0011): the rotating quadratic, settings A and B against plain per-step reference
implementations, the Kalman unit, window features/labels, the indicator, boundaries, FSS test, controller, verdict."""

from __future__ import annotations

import json

import numpy as np
import pytest

from physopt.p0.h08 import alloc as AL
from physopt.p0.h08 import analysis as A
from physopt.p0.h08 import core as C
from physopt.p0.h08 import run as R


def _rot_matrix(d, th):
    h = d // 2
    Rm = np.eye(d)
    c, s = np.cos(th), np.sin(th)
    for i in range(h):
        Rm[i, i], Rm[i, i + h], Rm[i + h, i], Rm[i + h, i + h] = c, -s, s, c
    return Rm


# ----------------------------------------------------------------------------- problem
def test_problem_normalisation_and_spectrum():
    prob = C.make_problem(64, (1, 2), 1e-3, 0.0)
    assert np.allclose(np.linalg.norm(prob.ws0, axis=1), 1.0)  # unit-norm columns of each W*_0
    assert np.isclose(prob.lam.min(), 0.01) and np.isclose(prob.lam.max(), 1.0)
    assert not np.allclose(prob.lam[0], prob.lam[1])  # independent permutations per seed


def test_gradient_matches_explicit_hessian():
    d, om, t = 6, 0.1, 7
    prob = C.make_problem(d, (3,), om, 0.0)
    W = np.random.default_rng(0).standard_normal((1, d, d))
    Rt = _rot_matrix(d, om * t)
    H = Rt @ np.diag(prob.lam[0]) @ Rt.T
    Ws = Rt @ prob.ws0[0]
    g, loss = C.gradient(prob, W, t, [])
    assert np.allclose(g[0], H @ (W[0] - Ws))
    assert np.isclose(loss[0], 0.5 * np.trace((W[0] - Ws).T @ H @ (W[0] - Ws)) / d)


def test_target_distance_is_normalised():
    d, om, t = 8, 0.05, 3
    prob = C.make_problem(d, (2,), om, 0.0)
    W = np.random.default_rng(1).standard_normal((1, d, d))
    _, _, dist = C.gradient_dist(prob, W, t, [])
    Ws = _rot_matrix(d, om * t) @ prob.ws0[0]
    assert np.isclose(dist[0], np.linalg.norm(W[0] - Ws) / np.linalg.norm(Ws))
    _, _, d0 = C.gradient_dist(prob, np.zeros((1, d, d)), 0, [])
    assert np.isclose(d0[0], 1.0)


def test_noise_column_norm_does_not_grow_with_d():
    for d in (64, 256):
        prob = C.make_problem(d, (0,), 0.0, 0.01)
        W = prob.ws0.copy()  # W = W*_0 at t = 0: the gradient is pure noise
        g, _ = C.gradient(prob, W, 0, C.rngs(prob.seeds, C.ST_NOISE, d))
        assert abs(np.mean(np.linalg.norm(g[0], axis=0)) - 0.01) < 0.001


def test_range_basis_orthonormal_and_exact_on_low_rank():
    rng = np.random.default_rng(1)
    G = (rng.standard_normal((32, 5)) @ rng.standard_normal((5, 32)))[None]
    U = C.range_basis(G, 5, [np.random.default_rng(2)])[0]
    assert np.allclose(U.T @ U, np.eye(5), atol=1e-10)
    assert np.linalg.norm(G[0] - U @ (U.T @ G[0])) < 1e-8 * np.linalg.norm(G[0])


# ----------------------------------------------------------------------------- setting B
def _ref_b(prob, r, K, eta, beta, T):
    """Plain per-step reference of source § 2.1: V = (1-b) G + b U M_{t-1}, M = U^T V, transport at refresh."""
    d = prob.d
    out = []
    for i, seed in enumerate(prob.seeds):
        sub = C.Problem(
            d, (seed,), prob.lam[i : i + 1], prob.ws0[i : i + 1], prob.omega, prob.sigma
        )
        noise, basis = C.rngs((seed,), C.ST_NOISE, d), C.rngs((seed,), C.ST_BASIS, d)
        W = np.zeros((1, d, d))
        U = M = None
        vref = np.zeros((d, d))
        cos = []
        for t in range(T):
            g, _ = C.gradient(sub, W, t, noise)
            G = g[0]
            if t % K == 0:
                Un = C.range_basis(g, r, basis)[0]
                M = np.zeros((r, d)) if U is None else Un.T @ U @ M
                U = Un
            V = (1 - beta) * G + beta * U @ M
            M = U.T @ V
            vref = (1 - beta) * G + beta * vref
            cos.append(np.sum(V * vref) / np.linalg.norm(V) / np.linalg.norm(vref))
            W = W - eta * V[None]
        out.append(cos)
    return np.array(out)


def test_setting_b_matches_reference_recursion():
    prob = C.make_problem(8, (5, 6), 2e-2, 0.01)
    tr = C.run_b(prob, 3, 4, 0.2, 0.9, 40)
    assert np.allclose(tr["cos"], _ref_b(prob, 3, 4, 0.2, 0.9, 40), atol=1e-10)


def test_setting_b_anchors():
    prob = C.make_problem(8, (5,), 1e-2, 0.01)
    full = C.run_b(prob, 8, 4, 0.2, 0.9, 30)
    assert np.allclose(full["cos"], 1.0) and np.allclose(full["res"], 0.0)
    none = C.run_b(prob, 0, 4, 0.2, 0.9, 30)
    assert np.allclose(none["res"], 1.0)
    # no history: V = (1 - beta) G; its loss trace equals plain GD with lr eta (1 - beta)
    W = np.zeros((1, 8, 8))
    noise = C.rngs(prob.seeds, C.ST_NOISE, 8)
    for t in range(30):
        g, loss = C.gradient(prob, W, t, noise)
        assert np.isclose(loss[0], none["loss"][0, t])
        W = W - 0.2 * 0.1 * g


def test_setting_b_history_lives_in_current_basis_after_refresh():
    prob = C.make_problem(16, (1,), 1e-2, 0.01)
    run = C.BRun(prob, 4, 8, 0.2, 0.9, 20)
    for t in range(17):
        run.step(t)
    U, M = run.us[0], run.ms[0]
    hist = U @ M
    assert np.linalg.norm(hist - U @ (U.T @ hist)) < 1e-10 * max(np.linalg.norm(hist), 1e-300)
    assert np.all(run.tr["res"][0, :17] <= 1 + 1e-12) and np.all(run.tr["res"][0, :17] >= 0)


def test_rank_change_only_at_refresh():
    prob = C.make_problem(16, (1,), 0.0, 0.0)
    run = C.BRun(prob, 4, 8, 0.2, 0.9, 20)
    run.step(0)
    run.set_ranks([8])
    with pytest.raises(RuntimeError):
        run.step(1)


# ----------------------------------------------------------------------------- setting A
def _ref_a(prob, r, p, eta, beta, T, div_factor=1e4):
    d = prob.d
    taus = []
    for i, seed in enumerate(prob.seeds):
        sub = C.Problem(
            d, (seed,), prob.lam[i : i + 1], prob.ws0[i : i + 1], prob.omega, prob.sigma
        )
        obs = np.random.default_rng([seed, C.ST_OBS, d])
        skr = np.random.default_rng([seed, C.ST_SKETCH, d])
        noi = [np.random.default_rng([seed, C.ST_NOISE, d])]
        hits = obs.random(T) < p
        W = np.zeros((1, d, d))
        V = np.zeros((1, d, d))
        l0, tau, tail = None, -1, []
        for t in range(T):
            g, loss = C.gradient(sub, W, t, noi, need_grad=bool(hits[t]))
            l0 = loss[0] if l0 is None else l0
            checked = t % C.A_CHECK_EVERY == 0 or hits[t] or t == T - 1
            if checked and loss[0] > div_factor * l0:
                tau = t
                break
            if checked and t >= T - 1000:
                tail.append(loss[0])
            if hits[t]:
                if r >= d:
                    gt = g / p
                else:
                    sm, _ = np.linalg.qr(skr.standard_normal((d, r)))
                    gt = (d / (p * r)) * (sm @ (sm.T @ g[0]))[None]
            else:
                gt = 0.0
            V = (1 - beta) * gt + beta * V
            W = W - eta * V
        taus.append((tau, float(np.mean(tail)) if tau < 0 else float("nan")))
    return taus


@pytest.mark.parametrize("r,p,om", [(2, 0.3, 1e-2), (8, 0.5, 0.0), (8, 1.0, 1e-2), (2, 0.02, 0.0)])
def test_setting_a_event_driven_equals_per_step(r, p, om):
    prob = C.make_problem(8, (11, 12), om, 0.01)
    out = C.run_a(prob, r, p, 0.2, 0.9, 1300)
    ref = _ref_a(prob, r, p, 0.2, 0.9, 1300)
    for i, (tau, tail) in enumerate(ref):
        assert out["tau"][i] == tau
        if tau < 0:
            assert np.isclose(out["loss_last"][i], tail, rtol=1e-9)
        else:
            assert np.isnan(out["loss_last"][i])


def test_sketch_is_unbiased():
    d, r = 16, 4
    rng = np.random.default_rng(0)
    G = rng.standard_normal((d, d))
    acc = np.zeros_like(G)
    n = 4000
    for _ in range(n):
        sm, _ = np.linalg.qr(rng.standard_normal((d, r)))
        acc += (d / r) * sm @ (sm.T @ G)
    assert np.linalg.norm(acc / n - G) / np.linalg.norm(G) < 0.1


def test_setting_a_negative_and_divergence():
    prob = C.make_problem(16, (1, 2), 0.0, 0.01)
    neg = C.run_a(prob, 16, 0.0, 0.2, 0.9, 200)
    assert np.all(neg["tau"] < 0) and np.all(neg["n_obs"] == 0)
    assert np.allclose(neg["loss_last"], neg["l0"])  # W never moves without drift
    low = C.run_a(prob, 4, 0.02, 0.2, 0.9, 3000)
    assert np.all(low["tau"] >= 0)  # far below the pilot boundary: diverges
    full = C.run_a(prob, 16, 1.0, 0.2, 0.9, 500)
    assert np.all(full["tau"] < 0)


# ----------------------------------------------------------------------------- Kalman unit
def test_kalman_riccati_and_open_loop():
    for a in (0.98, 1.02):
        pf = C.riccati_fixed_point(a, 1.0, 1.0)
        pp = a * a * pf + 1.0
        assert np.isclose(pp / (pp + 1.0), pf)  # fixed point of predict + update
        out = C.run_kalman(a, 1.0, 200, (0,))
        assert np.isclose(out["P"][0, -1], pf)
        out0 = C.run_kalman(a, 0.0, 50, (0,))
        c = 1 / (a * a - 1)
        assert np.isclose(out0["P"][0, -1], a**100 * (1 + c) - c)


def test_kalman_estimator_consistent():
    out = C.run_kalman(0.98, 0.5, 4000, tuple(range(10)))
    assert 0.9 < np.mean(out["err2"][:, 500:]) / np.mean(out["P"][:, 500:]) < 1.1


def test_kalman_unstable_long_horizon_keeps_precision():
    """RV-0031 F1: at a = 1.02, T = 5000, p = 1 the error must not collapse to 0 (x and xhat grow like a^t)."""
    out = C.run_kalman(1.02, 1.0, 5000, tuple(range(20, 30)))
    assert np.all(out["err2"][:, -1000:].mean(1) > 0)
    assert (
        R.U_CONS[0] <= np.mean(out["err2"][:, 1000:]) / np.mean(out["P"][:, 1000:]) <= R.U_CONS[1]
    )


# ----------------------------------------------------------------------------- windows and labels
def test_window_features_use_past_and_labels_use_future():
    T = 1000
    tr = {
        "res": np.tile(np.arange(T, dtype=float), (2, 1)),
        "dsk": np.tile(np.arange(T, dtype=float), (2, 1)),
        "cos": np.ones((2, T)),
        "relerr": np.zeros((2, T)),
    }
    tr["cos"][:, 640:768] = 0.5  # the window [640, 768) fails
    w = A.window_table(tr, 0.25, 32)
    t0 = w["t0"].reshape(2, -1)[0]
    assert t0[0] == 512 and np.all(np.diff(t0) == 128) and t0[-1] + 128 <= T
    e_now = w["e_now"].reshape(2, -1)[0]
    assert np.allclose(e_now, t0 - 1)  # residual at the last step before the decision
    assert np.allclose(
        w["e_4"].reshape(2, -1)[0], t0 - 1 - 192
    )  # mean of t0-1, t0-129, t0-257, t0-385
    assert np.allclose(w["dsk"].reshape(2, -1)[0], t0 - 64.5)  # mean over [t0 - 128, t0)
    fail = w["fail"].reshape(2, -1)[0]
    assert fail[t0 == 640][0] == 1 and fail.sum() == 1
    assert np.isclose(A.RELERR_THR, np.sqrt(0.4))


# ----------------------------------------------------------------------------- indicator and metrics
def test_logistic_recovers_coefficients_and_auc():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20000, 2))
    z = 0.5 + 2.0 * X[:, 0] - 1.0 * X[:, 1]
    y = (rng.random(20000) < 1 / (1 + np.exp(-z))).astype(float)
    m = A.fit_logistic(X, y, 1e-6)
    b = m["b"].copy()
    b[1:] /= m["sd"]
    assert np.allclose(b[1:], [2.0, -1.0], atol=0.1)
    assert A.auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert A.auc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert np.isnan(A.auc(np.array([1, 1]), np.array([0.2, 0.3])))


def test_brackets_and_crossing():
    rh = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4]
    assert A.top_bracket(rh, [1, 1, 1, 0, 0]) == (0.25, 0.5)
    assert A.top_bracket(rh, [0, 1, 1, 1, 0]) == (0.5, 0.75)  # non-monotone: the top crossing
    assert A.top_bracket(rh, [1, 1, 1, 1, 1]) is None
    assert np.isclose(A.crossing(rh, [1, 1, 1, 0, 0]), -1.5)


def _synthetic_rows(width_fn, seed):
    rng = np.random.default_rng(seed)
    rows = {k: [] for k in ("x", "T", "d", "k", "n", "cluster")}
    for d in (64, 128, 256, 512):
        for x in np.linspace(-1, 1, 9):
            for s in range(20):
                pr = 1 / (1 + np.exp(-(0.0 - x) / width_fn(d)))
                rows["x"].append(x)
                rows["T"].append(2500.0)
                rows["d"].append(d)
                rows["k"].append(float(rng.binomial(30, pr)))
                rows["n"].append(30.0)
                rows["cluster"].append(s)
    return {k: np.asarray(v, float) for k, v in rows.items()}


def test_fss_test_detects_scaling_and_rejects_constant_width():
    rows = _synthetic_rows(lambda d: 0.4 * (d / 64) ** -0.5, 0)
    res = A.fss_test(rows, rows["d"] < 512, use_T=False)
    assert res["fss_wins"] and res["resolved"] and res["sharp"]
    assert (
        abs(res["beta_d"] - 0.5) < 0.15
    )  # power exponent of the width (natural-log parameterisation)
    rows = _synthetic_rows(lambda d: 0.3, 1)
    res = A.fss_test(rows, rows["d"] < 512, use_T=False)
    assert not res["fss_wins"] and not res["sharp"]


def test_fss_widening_boundary_is_not_sharp():
    """RV-0031 F2: a held-out win on a boundary that widens with d must not count as a sharp transition."""
    rows = _synthetic_rows(lambda d: 0.10 * (d / 64) ** 1.4, 2)
    res = A.fss_test(rows, rows["d"] < 512, use_T=False)
    assert res["beta_d"] < 0 and not res["narrowing"] and not res["sharp"]


def test_fss_needs_enough_heldout_clusters():
    """RV-0031 F6: fewer than 8 independent held-out clusters cannot support the sharp claim."""
    rows = _synthetic_rows(lambda d: 0.4 * (d / 64) ** -0.5, 3)
    keep = (rows["d"] < 512) | (rows["cluster"] < 3)
    rows = {k: v[keep] for k, v in rows.items()}
    res = A.fss_test(rows, rows["d"] < 512, use_T=False)
    assert res["n_heldout_clusters"] == 3 and not res["replicated"] and not res["sharp"]


def test_pr_auc_ties_are_one_threshold():
    assert np.isclose(A.pr_auc(np.array([1, 1, 0, 0]), np.ones(4)), 0.5)
    assert np.isclose(A.pr_auc(np.array([0, 0, 1, 1]), np.ones(4)), 0.5)
    assert np.isclose(A.pr_auc(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.8, 0.2])), 1.0)


# ----------------------------------------------------------------------------- allocation controller
def test_controller_budget_cooldown_and_hysteresis():
    c = AL.Controller(4)
    ranks = [16, 16, 16, 16]
    hi, lo = 0.9, 0.01
    # block 0 high risk once: no request yet; twice: request, funded by a down-eligible block only
    ranks = c.decide(512, ranks, [hi, lo, lo, lo])
    assert ranks == [16, 16, 16, 16]
    ranks = c.decide(640, ranks, [hi, lo, lo, lo])
    assert (
        ranks == [16, 16, 16, 16] and c.n_rejected == 1
    )  # nobody down-eligible yet (needs 4 lows)
    ranks = c.decide(768, ranks, [hi, lo, lo, lo])
    ranks = c.decide(896, ranks, [hi, lo, lo, lo])
    assert sum(ranks) <= AL.BUDGET and ranks[0] == 32
    t_change = 896
    ranks2 = c.decide(t_change + 128, ranks, [hi, lo, lo, lo])
    assert ranks2 == ranks  # cooldown 256 steps (block 0 is at the top tier anyway)
    for t in range(t_change + 256, t_change + 2000, 128):
        ranks2 = c.decide(t, ranks2, [hi, lo, lo, lo])
        assert sum(ranks2) <= AL.BUDGET
        assert all(r in AL.TIERS for r in ranks2)


def test_feasible_random_allocations_respect_budget():
    assert AL.FEASIBLE and all(sum(v) == AL.BUDGET for v in AL.FEASIBLE)


# ----------------------------------------------------------------------------- verdict and pipeline
def test_heldout_seeds_disjoint_from_calibration():
    """RV-0031 F4: no held-out cell reuses a calibration instance (seed at the same d)."""
    fit, ho = {}, {}
    for f, kw, _ in R.grid(False):
        if f not in ("job_a", "job_b") or kw.get("tag") in (None, "eta", "eta_anchor"):
            continue
        tag = kw["tag"]
        key = (f, kw["d"])
        if tag == "fit" or (tag == "fine" and kw["d"] != R.FINE_HO_D):
            fit.setdefault(key, set()).update(kw["seeds"])
        elif tag in ("ho_omega", "ho_d") or (tag == "fine" and kw["d"] == R.FINE_HO_D):
            ho.setdefault(key, set()).update(kw["seeds"])
    assert ho
    for key, seeds in ho.items():
        assert not seeds & fit.get(key, set()), key
    assert len(R.B_HO_SEEDS[R.FINE_HO_D]) >= A.MIN_CLUSTERS


def test_traces_finite_covers_every_gated_trace():
    prob = C.make_problem(8, (1,), 0.0, 0.01)
    tr = C.run_b(prob, 3, 4, 0.2, 0.9, 20)
    assert R.traces_finite(tr)
    for k in ("loss", "relerr", "dist"):
        bad = {kk: v.copy() for kk, v in tr.items()}
        bad[k][0, 5] = np.nan
        assert not R.traces_finite(bad)


def test_g1_combine_and_g2_rules():
    assert R.g1_combine(["pass", "pass", "pass", "pass"], 4) == "pass"
    assert (
        R.g1_combine(["pass", "pass", "pass", "fail"], 4) == "fail"
    )  # a failed named holdout fails G1
    assert R.g1_combine(["pass", "pass", "pass"], 4) == "unresolved"
    assert R.g1_combine(["pass", "unresolved", "pass", "pass"], 4) == "unresolved"
    c, i, u = "consistent", "inconsistent", "uninformative"
    assert R.g2_of([c] * 8 + [i] * 2) == "pass"
    assert R.g2_of([c] * 4 + [i] * 5) == "fail"
    assert R.g2_of([c] * 6 + [i] * 4) == "unresolved"
    assert (
        R.g2_of([c] * 7 + [u] * 3) == "unresolved"
    )  # uninformative curves count toward neither side
    assert R.g2_of([c] * 2) == "unresolved"  # fewer than G2_MIN_CURVES bracketed curves
    assert R.g2_of([]) == "unresolved"


def test_g2_needs_a_located_crossing():
    # RV-0031 F10: screen bracket (0.25, 0.5), both points fail at both windows -> no crossing located
    rs = [0.25, 0.5]
    b128 = A.top_bracket(rs, [0.9, 0.7])
    b256 = A.top_bracket(rs, [0.95, 0.8])
    assert R.g2_curve_status(b128, b256) == "uninformative"
    assert R.g2_of([R.g2_curve_status(b128, b256)] * 9) == "unresolved"
    rs = [0.125, 0.25, 0.5, 0.75]
    same = A.top_bracket(rs, [1, 0.8, 0.2, 0]), A.top_bracket(rs, [1, 0.9, 0.1, 0])
    assert R.g2_curve_status(*same) == "consistent"
    moved = A.top_bracket(rs, [1, 0.8, 0.2, 0]), A.top_bracket(rs, [1, 0.9, 0.6, 0.1])
    assert R.g2_curve_status(*moved) == "inconsistent"
    left = A.top_bracket(rs, [1, 0.8, 0.2, 0]), A.top_bracket(rs, [1, 1, 0.9, 0.7])
    assert (
        R.g2_curve_status(*left) == "inconsistent"
    )  # crossing left the sampled range at window 256


def test_screen_bracket_reproduced_uses_the_top_bracket():
    def ext(fracs):
        return {r: {"frac_L128_all": f} for r, f in zip([0.125, 0.25, 0.5, 0.75], fracs)}

    # RV-0034 F1: the higher neighbour fails, so the extension has no top bracket at (0.25, 0.5)
    assert not R.screen_bracket_reproduced(ext([1.0, 0.8, 0.2, 0.9]), 0.25, 0.5)
    assert R.screen_bracket_reproduced(ext([1.0, 0.8, 0.2, 0.1]), 0.25, 0.5)
    assert not R.screen_bracket_reproduced(ext([1.0, 0.8, 0.7, 0.1]), 0.25, 0.5)


def test_ext_rhos_add_one_neighbour_each_side():
    grid = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4]
    assert R.ext_rhos(grid, 1 / 4, 1 / 2) == [1 / 8, 1 / 4, 1 / 2, 3 / 4]
    assert R.ext_rhos(grid, 1 / 16, 1 / 8) == [1 / 16, 1 / 8, 1 / 4]
    assert R.ext_rhos(grid, 1 / 2, 3 / 4) == [1 / 4, 1 / 2, 3 / 4]


def test_verdict_mapping():
    assert R.verdict_of(True, "pass", "pass") == "check_code"
    assert R.verdict_of(False, "fail", "pass") == "challenged"
    assert R.verdict_of(False, "pass", "fail") == "challenged"
    assert R.verdict_of(False, "pass", "pass") == "supported"
    assert R.verdict_of(False, "pass", "unresolved") == "inconclusive"


def test_g1_group_thresholds():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 5))
    y = (X[:, 0] > 0).astype(float)
    m = A.fit_logistic(X, y, 1e-4)
    rows = {"X": X, "y": y, "cell": np.array([f"c{i % 10}" for i in range(2000)])}
    sel = np.ones(2000, bool)
    ev = R.g1_group(m, rows, sel, auc_cv=0.99, base=0.5)
    assert ev["status"] == "pass"
    rows_bad = {"X": X, "y": 1 - y, "cell": rows["cell"]}
    assert R.g1_group(m, rows_bad, sel, auc_cv=0.99, base=0.5)["status"] == "fail"


def test_smoke_pipeline(tmp_path):
    R.main(["--out", str(tmp_path), "--workers", "2", "--smoke"])
    res = json.loads((tmp_path / "result.json").read_text())
    assert res["verdict"] in ("supported", "challenged", "inconclusive", "check_code")
    for k in ("U", "G1", "G2", "A", "fss_B", "layer_A", "alloc", "indicator"):
        assert k in res
    assert (tmp_path / "b_windows.csv.gz").exists() and (tmp_path / "a_runs.csv.gz").exists()


def test_runner_nonfinite_calibration_gives_check_code(tmp_path, monkeypatch):
    # RV-0031 F7: every setting-B cosine invalid -> no calibration windows; the runner must stop before the
    # indicator fit and report check_code with the failing cells instead of raising
    run_b = C.run_b

    def nan_run_b(*a, **k):
        tr = run_b(*a, **k)
        tr["cos"][:] = np.nan
        return tr

    monkeypatch.setattr(C, "run_b", nan_run_b)
    R.main(["--out", str(tmp_path), "--workers", "1", "--smoke"])
    res = json.loads((tmp_path / "result.json").read_text())
    assert res["verdict"] == "check_code" and res["short_circuit"]
    assert res["check_code_reasons"]["nonfinite_B"]
    assert any(c.startswith("fit:") for c in res["nonfinite_cells"])
    assert "non-finite: fit:" in (tmp_path / "summary.md").read_text()
