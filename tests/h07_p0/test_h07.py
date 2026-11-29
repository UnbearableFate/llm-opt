"""Semantic tests for H07-P0 (E-0006): system, closures, predictors, data, metrics and the decision rule."""

from __future__ import annotations

import numpy as np
import pytest

from physopt.p0.h07 import predictors as P
from physopt.p0.h07 import run as R
from physopt.p0.h07 import system as S
from physopt.p0.h07.system import DT, NX

# ----------------------------------------------------------------------------- system


@pytest.mark.parametrize("kappa", [1.0, 10.0, 100.0])
@pytest.mark.parametrize("g", [0.1, 1.0])
@pytest.mark.parametrize("norm", ["sqrtC", "spectral"])
def test_system_structure(kappa, g, norm):
    s = S.make_system(kappa, g, norm=norm)
    assert s.evals[0] > 0
    schur = s.A - s.B @ np.linalg.solve(s.C, s.B.T)
    np.testing.assert_allclose(schur, np.eye(NX), atol=1e-10)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(s.C), kappa * np.geomspace(1, S.SPREAD, S.NY), rtol=1e-9
    )
    lam, V = np.linalg.eigh(s.C)
    Cmh = (V / np.sqrt(lam)) @ V.T
    if norm == "sqrtC":
        assert np.linalg.norm(s.B @ Cmh, 2) == pytest.approx(g, rel=1e-9)
        assert np.linalg.norm(s.B @ np.linalg.solve(s.C, s.B.T), 2) == pytest.approx(g**2, rel=1e-9)
    else:
        assert np.linalg.norm(s.B, 2) == pytest.approx(g, rel=1e-9)


def test_system_draws_shared_across_cells():
    a = S.make_system(1.0, 0.1)
    b = S.make_system(100.0, 1.0)
    np.testing.assert_allclose(a.B / np.linalg.norm(a.B), b.B / np.linalg.norm(b.B), atol=1e-12)
    np.testing.assert_allclose(a.C / 1.0, b.C / 100.0, atol=1e-10)
    c = S.make_system(1.0, 0.1, system_seed=2027)
    assert not np.allclose(a.B, c.B)


def test_phi_is_matrix_exponential():
    s = S.make_system(10.0, 1.0)
    sla = pytest.importorskip("scipy.linalg")
    np.testing.assert_allclose(s.Phi, sla.expm(-s.M * DT), atol=1e-12)
    np.testing.assert_allclose(s.Phi @ s.Phi, s.expm(2 * DT), atol=1e-12)
    h = 1e-7
    np.testing.assert_allclose((s.expm(h) - np.eye(s.n)) / h, -s.M, atol=1e-3 * np.abs(s.M).max())


# ----------------------------------------------------------------------------- closures


def _traj(s, steps=30, seed=0):
    z0 = np.random.default_rng(seed).standard_normal(s.n)
    return S.simulate(s, z0, steps)


@pytest.mark.parametrize("kappa", [1.0, 10.0])
def test_plain_and_mori_identities_are_exact(kappa):
    """With all lags and the orthogonal term added back, both discrete MZ forms reproduce x exactly."""
    s = S.make_system(kappa, 1.0)
    Z = _traj(s)
    X, y0 = Z[:, :NX], Z[0, NX:]
    _Pxx, Pxy, _Pyx, Pyy = s.blocks()
    pl = S.plain_closure(s, None)
    mo = S.mori_closure(s, None)
    _Om, Psi, _Gam, _ = S.mori_parts(s)
    yt0 = y0 + s.G @ X[0]
    for n in range(1, 25):
        mem_pl = sum(pl.K[l] @ X[n - 1 - l] for l in range(n))
        mem_mo = sum(mo.K[l] @ X[n - 1 - l] for l in range(n))
        x_pl = pl.F @ X[n] + mem_pl + Pxy @ np.linalg.matrix_power(Pyy, n) @ y0
        x_mo = mo.F @ X[n] + mem_mo + Pxy @ np.linalg.matrix_power(Psi, n) @ yt0
        np.testing.assert_allclose(x_pl, X[n + 1], atol=1e-10)
        np.testing.assert_allclose(x_mo, X[n + 1], atol=1e-10)
    # n = 0 (no lags)
    np.testing.assert_allclose(pl.F @ X[0] + Pxy @ y0, X[1], atol=1e-12)


def test_analytic_predictor_matches_closure_formula():
    s = S.make_system(10.0, 1.0)
    X = _traj(s)[None, :, :NX]
    for lags in (0, 4, None):
        m = P.Analytic(S.mori_closure(s, lags))
        n = 12
        L = n if lags is None else min(lags, n)
        want = m.closure.F @ X[0, n] + sum(m.closure.K[l] @ X[0, n - 1 - l] for l in range(L))
        np.testing.assert_allclose(m.predict_next(X[:, : n + 1])[0], want, atol=1e-13)


def test_mori_markov_adiabatic_limit():
    s = S.make_system(1e4, 1.0)
    Om, *_ = S.mori_parts(s)
    np.testing.assert_allclose(Om, np.exp(-DT) * np.eye(NX), atol=1e-3)


def test_plain_full_exact_for_x_kick_response_but_mori_is_not():
    job = R.Job("main", 10.0, 1.0, 0.0, S.NY, "sqrtC", S.SYSTEM_SEED, 8, 0.0, 0, ("plainfull",))
    s = S.make_system(10.0, 1.0)
    d = R.make_data(job, s)
    Xp, Op = d["kicks"][("x", 1.0)]
    t = R.LAUNCHES["first"]["x"]
    r = Xp - d["X_te"]
    for name, exact in (("plainfull", True), ("morifull", False)):
        m, _, _ = R.build_model(name, s, d["O_tr"])
        rhat = P.free_roll(m, Op, t, 5) - P.free_roll(m, d["O_te"], t, 5)
        err = P.rel_err(rhat[:, 5], r[:, t + 5], r[:, t])
        assert (err.max() < 1e-8) if exact else (np.median(err) > 1e-3)


# ----------------------------------------------------------------------------- predictors


def test_lag_features_order():
    win = np.arange(4 * NX, dtype=float).reshape(1, 4, NX) ** 2  # x_{n-3}, ..., x_n
    f = P.lag_features(win, 3)
    x = win[0]
    want = np.concatenate([x[3], x[3] - x[2], x[2] - x[1], x[1] - x[0]])
    np.testing.assert_allclose(f[0], want)
    np.testing.assert_allclose(P.lag_features(win[:, -1:], 0)[0], x[3])


def test_feature_sizes_rf_equals_mem4():
    obs = np.random.default_rng(0).standard_normal((8, 49, NX))
    m4 = P.fit_ridge(P.ridge_spec("mem4"), obs, 1e-2)
    rf = P.fit_ridge(P.ridge_spec("rf"), obs, 1e-2)
    assert m4.W.shape == rf.W.shape == (5 * NX, NX)


def _arx_data(n_traj=8, T=49, seed=0):
    rng = np.random.default_rng(seed)
    rng_sys = np.random.default_rng(1234)
    F0 = 0.6 * np.linalg.qr(rng_sys.standard_normal((NX, NX)))[0]
    F1 = 0.3 * np.linalg.qr(rng_sys.standard_normal((NX, NX)))[0]
    X = np.zeros((n_traj, T, NX))
    X[:, :2] = rng.standard_normal((n_traj, 2, NX))
    for t in range(1, T - 1):
        X[:, t + 1] = X[:, t] @ F0.T + X[:, t - 1] @ F1.T + 0.05
    return X, F0, F1


def test_ridge_recovers_known_arx():
    X, F0, F1 = _arx_data()
    m = P.fit_ridge(P.ridge_spec("mem1"), X, 1e-12)
    hist = _arx_data(n_traj=5, seed=1)[0][:, 18:21]  # fresh trajectories of the same generator
    want = hist[:, -1] @ F0.T + hist[:, -2] @ F1.T + 0.05
    np.testing.assert_allclose(m.predict_next(hist), want, atol=1e-6)


def test_ridge_relative_lambda_is_scale_invariant():
    X, *_ = _arx_data()
    for name in ("nomem", "mem4"):
        a = P.fit_ridge(P.ridge_spec(name), X, 1e-2)
        b = P.fit_ridge(P.ridge_spec(name), 7.0 * X, 1e-2)
        hist = X[:3, :20]
        np.testing.assert_allclose(
            b.predict_next(7.0 * hist), 7.0 * a.predict_next(hist), rtol=1e-9
        )


def test_fit_window_is_the_declared_one():
    obs = np.random.default_rng(0).standard_normal((8, 49, NX))
    win, Y = P.fit_windows(obs, 5)
    assert win.shape == (8 * 24, 5, NX)
    np.testing.assert_allclose(win[0, -1], obs[0, P.FIT_LO])
    np.testing.assert_allclose(Y[-1], obs[-1, P.FIT_HI] - obs[-1, P.FIT_HI - 1])


def test_select_and_fit_picks_the_cv_minimum():
    X, *_ = _arx_data()
    noisy = X + 0.01 * np.random.default_rng(3).standard_normal(X.shape)
    m, scores = P.select_and_fit(P.ridge_spec("mem2"), noisy)
    assert set(scores) == set(P.LAMS)
    assert scores[m.lam_rel] == min(scores.values())


def test_free_roll_is_causal():
    X, *_ = _arx_data()
    m = P.fit_ridge(P.ridge_spec("mem4"), X, 1e-2)
    a = P.free_roll(m, X, 20, 10)
    Y = X.copy()
    Y[:, 21:] = 1e6
    b = P.free_roll(m, Y, 20, 10)
    np.testing.assert_array_equal(a, b)
    an = P.Analytic(S.mori_closure(S.make_system(10.0, 1.0), None))
    np.testing.assert_array_equal(P.free_roll(an, X, 20, 10), P.free_roll(an, Y, 20, 10))


def test_linext():
    hist = np.random.default_rng(0).standard_normal((3, 4, NX))
    R5 = P.free_roll(P.LinExt(), hist, 3, 5)
    v = hist[:, 3] - hist[:, 2]
    np.testing.assert_allclose(R5[:, 5], hist[:, 3] + 5 * v)


def test_rel_err_reference_points():
    a, b = np.ones((2, NX)), np.zeros((2, NX))
    np.testing.assert_allclose(P.rel_err(b, a, b), 1.0)  # stay put
    np.testing.assert_allclose(P.rel_err(a, a, b), 0.0)  # perfect


# ----------------------------------------------------------------------------- data


def test_observe_relative_noise():
    X = np.random.default_rng(0).standard_normal((2, 5, NX))
    xi = np.ones_like(X)
    O = S.observe(X, 0.1, xi)
    want = 0.1 * np.linalg.norm(X, axis=-1, keepdims=True) / np.sqrt(NX)
    np.testing.assert_allclose(O - X, np.broadcast_to(want, X.shape), rtol=1e-12)
    np.testing.assert_array_equal(S.observe(X, 0.0, xi), X)


def test_kick_vectors():
    s = S.make_system(10.0, 1.0)
    rng = np.random.default_rng(0)
    x = rng.standard_normal(NX)
    dx = S.kick_vector(s, "x", x, 0.1, rng.standard_normal(NX))
    assert np.linalg.norm(dx[:NX]) == pytest.approx(0.1 * np.linalg.norm(x))
    assert not dx[NX:].any()
    dy = S.kick_vector(s, "y", x, 1.0, rng.standard_normal(S.NY))
    assert not dy[:NX].any()
    assert np.linalg.norm(s.B @ np.linalg.solve(s.C, dy[NX:])) == pytest.approx(np.linalg.norm(x))


@pytest.mark.parametrize("nu", [0.0, R.NU])
def test_kick_branches(nu):
    job = R.Job("main", 10.0, 1.0, 0.01, S.NY, "sqrtC", S.SYSTEM_SEED, 8, nu, 3, ("nomem",))
    s = S.make_system(10.0, 1.0)
    d = R.make_data(job, s)
    for (kind, eps), (Xp, Op) in d["kicks"].items():
        np.testing.assert_array_equal(Op[:, : R.T_KICK], d["O_te"][:, : R.T_KICK])
        np.testing.assert_array_equal(Xp[:, : R.T_KICK], d["X_te"][:, : R.T_KICK])
        assert not np.allclose(Op[:, R.T_KICK + 1 :], d["O_te"][:, R.T_KICK + 1 :])
        # the response is deterministic (process noise shared): r_t = (Phi^(t - T_KICK) delta)_x
        delta = S.kick_vector(
            s, kind, d["X_te"][0, R.T_KICK], eps,
            R._rng(3, 5, S.NY, 0 if kind == "x" else 1).standard_normal((R.N_TEST, NX if kind == "x" else S.NY))[0],
        )  # fmt: skip
        for t in (R.T_KICK, R.T_KICK + 7):
            want = (np.linalg.matrix_power(s.Phi, t - R.T_KICK) @ delta)[:NX]
            np.testing.assert_allclose(Xp[0, t] - d["X_te"][0, t], want, atol=1e-10)


def test_training_sets_nest_and_draws_are_common():
    mk = lambda k, nt: R.make_data(R.Job("sweep", k, 1.0, 0.01, S.NY, "sqrtC", S.SYSTEM_SEED, nt, 0.0, 2, ()),
                                   S.make_system(k, 1.0))  # fmt: skip
    a, b, c = mk(10.0, 8), mk(10.0, 32), mk(1.0, 8)
    np.testing.assert_allclose(
        a["O_tr"], b["O_tr"][:8], rtol=0, atol=1e-12
    )  # BLAS batch rounding only
    np.testing.assert_array_equal(
        a["X_tr"][:, 0], c["X_tr"][:, 0]
    )  # same initial states across kappa


def test_process_noise_is_stationary_ou():
    s = S.make_system(10.0, 1.0)
    L = S.process_noise_chol(s, 0.05)
    Q = L @ L.T
    Minv = (s.evecs / s.evals) @ s.evecs.T
    T = 0.05**2 * NX / np.trace(Minv[:NX, :NX])
    Sst = T * Minv
    np.testing.assert_allclose(s.Phi @ Sst @ s.Phi.T + Q, Sst, atol=1e-12)
    assert np.trace(Sst[:NX, :NX]) / NX == pytest.approx(0.05**2)


# ----------------------------------------------------------------------------- runner and rule


def test_job_counts():
    js = R.jobs()
    count = {a: sum(j.arm == a for j in js) for a in R.ARMS}
    assert count == {"main": 270, "literal": 270, "sysrep": 540, "sweep": 720, "procnoise": 60}
    sw = [j for j in js if j.arm == "sweep"]
    assert {j.system_seed for j in sw} == set(R.SWEEP_SYSTEM_SEEDS)
    assert all(set(R.MARKOV_SWEEP) <= set(j.models) for j in sw)
    assert len({j.cell for j in sw}) == len(sw) // len(R.SEEDS)


def test_run_job_deterministic_and_complete():
    job = R.Job("main", 10.0, 1.0, 0.01, S.NY, "sqrtC", S.SYSTEM_SEED, 8, 0.0, 0, R.MAIN_MODELS)
    a, b = R.run_job(job), R.run_job(job)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "wall_s"} for r in rows]
    assert strip(a) == strip(b)
    evals = {(r["model"], r["eval"], r["eps"]) for r in a}
    assert len(evals) == len(R.MAIN_MODELS) * (2 + 8)
    assert all(r["n_nonfinite"] == 0 for r in a)
    lam = {r["model"]: r["lam_rel"] for r in a}
    assert all(lam[m] in P.LAMS for m in ("nomem", "rf", "mem4"))
    assert lam["linext"] == "" and lam["mori4"] == ""


def test_ratio_and_gm():
    a = np.full(10, 0.5)
    r = R.ratio(a, np.ones(10))
    assert r["gm_ratio"] == pytest.approx(0.5) and r["ci_lo"] == pytest.approx(0.5)
    assert np.isnan(R.gm(np.array([1.0, np.nan])))
    assert R.gm(np.array([1.0, 4.0])) == pytest.approx(2.0)


def test_t_quantiles():
    st = pytest.importorskip("scipy.stats")
    for (df, level), q in R.T_QUANTILES.items():
        assert q == pytest.approx(st.t.ppf(level, df), rel=1e-12)
    with pytest.raises(KeyError):
        R.t_quantile(4, 0.975)


def test_set_ratio_is_selection_valid():
    rng = np.random.default_rng(0)
    a = np.exp(rng.normal(0, 0.3, 10))
    b = np.exp(rng.normal(0, 0.3, 10))
    one = R.ratio(a, b)
    st = R.set_ratio(a, {"b": b})
    assert st["gm_ratio"] == pytest.approx(one["gm_ratio"])
    assert st["ci_lo"] == pytest.approx(one["ci_lo"]) and st["ci_hi"] == pytest.approx(one["ci_hi"])
    # three comparators: the point is the largest ratio, the bounds are simultaneous (wider than one 95 % CI)
    c = 2.0 * b
    d = 0.5 * b * np.exp(rng.normal(0, 0.3, 10))
    st3 = R.set_ratio(a, {"b": b, "c": c, "d": d})
    assert st3["binding"] == "d"
    assert st3["gm_ratio"] == pytest.approx(R.gm(a / d))
    per_d = st3["per"]["d"]
    alone = R.ratio(a, d)
    assert per_d["ci_lo"] <= alone["ci_lo"] and per_d["ci_hi"] >= alone["ci_hi"]
    assert st3["ci_lo"] == pytest.approx(max(v["ci_lo"] for v in st3["per"].values()))
    assert st3["ci_hi"] == pytest.approx(max(v["ci_hi"] for v in st3["per"].values()))


MARKOV_KICK = {"nomem": 0.5, "linext": 0.9, "rf": 0.6}


def _fake_rows(
    mem4_test=0.05, mem4_kick=0.1, markov_kick=None, replay=0.01, gain_h=None, test_by_cell=None
):
    """Fabricated rows covering every gated series: main SEP/PRED cells and the kappa-10 sweep (3 systems).
    gain_h[(sigma, system)] = {ny: smallest h whose x_first R5 beats the Markov set, None = never}."""
    rows = []
    mk = markov_kick or MARKOV_KICK
    gain_h = gain_h or {}
    for k, g, s in R.SEP:
        c = R.cell_key("main", k, g, s)
        for m in ("mem4", *R.MARKOV):
            for seed in R.SEEDS:
                base = {"arm": "main", "cell": c, "model": m, "seed": seed}
                t = (test_by_cell or {}).get(c, mem4_test)
                rows.append({**base, "eval": "test", "eps": "", "e5": t if m == "mem4" else 0.2})
                rows.append({**base, "eval": "replay", "eps": "", "e5": replay})
                for ev in R.G2_EVALS:
                    v = (mem4_kick if m == "mem4" else mk[m]) * (1 + 0.01 * seed)
                    rows.append({**base, "eval": ev, "eps": 1.0, "e5": v})
    for s in (0.0, 0.01):
        for ss in R.SWEEP_SYSTEM_SEEDS:
            hm = gain_h.get((s, ss), {32: 2, 64: 2, 128: 2})
            for ny in R.SWEEP_NY:
                c = R.cell_key("sweep", 10.0, 1.0, s, ny, R.N_TRAIN, ss)
                for m in (*(f"mem{h}" for h in R.SWEEP_H), "linext", "rf"):
                    h = int(m[3:]) if m.startswith("mem") else None
                    good = h is not None and hm[ny] is not None and h >= max(1, hm[ny])
                    for seed in R.SEEDS:
                        v = (0.1 if good else 0.5) * (1 + 0.01 * ((seed * 7 + len(m)) % 5))
                        rows.append({"arm": "sweep", "cell": c, "model": m, "seed": seed, "eval": "x_first",
                                     "eps": 1.0, "e5": v})  # fmt: skip
    return rows


def test_decision_rule_mapping():
    d = R.decide(R.Index(_fake_rows()))
    assert d["verdict"] == "supported" and d["challenge_reasons"] == []
    # memory no better than the best Markov comparator: gain excluded -> challenged
    d = R.decide(R.Index(_fake_rows(markov_kick={"nomem": 0.1, "linext": 0.9, "rf": 0.6})))
    assert (
        d["G3_excluded"]
        and d["verdict"] == "challenged"
        and d["challenge_reasons"] == ["G3_excluded"]
    )
    # a comparator that is only slightly better than mem4 blocks the gain even though the others lose badly
    d = R.decide(R.Index(_fake_rows(markov_kick={"nomem": 0.11, "linext": 0.9, "rf": 0.9})))
    assert not d["G3"]
    # accurate on held-out trajectories, fails the kicks -> response_fail (not a replay gap)
    d = R.decide(
        R.Index(_fake_rows(mem4_kick=0.4, markov_kick={"nomem": 0.6, "linext": 0.9, "rf": 0.9}))
    )
    assert (
        d["response_fail"] and not d["replay_gap"] and d["challenge_reasons"] == ["response_fail"]
    )
    # accurate on replay, not on new initial states -> replay_gap
    d = R.decide(R.Index(_fake_rows(mem4_test=0.2)))
    assert d["replay_gap"] and not d["response_fail"] and d["verdict"] == "challenged"
    # inaccurate on replay as well: no pattern -> inconclusive
    assert R.decide(R.Index(_fake_rows(mem4_test=0.2, replay=0.2)))["verdict"] == "inconclusive"
    # history needed for the gain balloons in 2 of 3 systems at one sigma -> challenged
    grow = {32: 1, 64: 3, 128: 4}
    d = R.decide(
        R.Index(_fake_rows(gain_h={(0.0, 2026): grow, (0.0, 2027): {32: 2, 64: 2, 128: None}}))
    )
    assert d["balloon"] and d["challenge_reasons"] == ["balloon"]
    # in only 1 of 3 systems (2 flat): not a balloon, G4 holds
    d = R.decide(R.Index(_fake_rows(gain_h={(0.0, 2026): grow})))
    assert not d["balloon"] and d["G4"] and d["verdict"] == "supported"
    # mixed balloon / not evaluable / flat: G4 inconclusive -> neither supported nor challenged
    none32 = {32: None, 64: None, 128: None}
    d = R.decide(R.Index(_fake_rows(gain_h={(0.0, 2026): grow, (0.0, 2027): none32})))
    assert d["G4_detail"]["by_sigma"]["s0"]["status"] == "inconclusive"
    assert not d["G4"] and not d["balloon"] and d["verdict"] == "inconclusive"
    # RV-0013#F5 boundary: one balloon (2, 4, None) and two not evaluable at both sigmas -> inconclusive
    f5 = {}
    for s in (0.0, 0.01):
        f5[(s, 2026)] = {32: 2, 64: 4, 128: None}
        f5[(s, 2027)] = f5[(s, 2028)] = none32
    d = R.decide(R.Index(_fake_rows(gain_h=f5)))
    assert not d["G4"] and not d["balloon"] and d["verdict"] == "inconclusive"
    assert {v["status"] for v in d["G4_detail"]["by_sigma"].values()} == {"inconclusive"}
    # one-step growth is flat; no gain at the smallest size in every system: not evaluable -> inconclusive
    flat = {32: 1, 64: 2, 128: 2}
    d = R.decide(R.Index(_fake_rows(gain_h={(0.01, ss): flat for ss in R.SWEEP_SYSTEM_SEEDS})))
    assert not d["balloon"] and d["G4"]
    d = R.decide(R.Index(_fake_rows(gain_h={(0.01, ss): none32 for ss in R.SWEEP_SYSTEM_SEEDS})))
    assert not d["balloon"] and not d["G4"] and d["verdict"] == "inconclusive"
    systems = d["G4_detail"]["by_sigma"]["s0.01"]["systems"]
    assert {v["status"] for v in systems.values()} == {"not_evaluable"}
    # numerical failure in a gated series -> check_code
    rows = _fake_rows()
    rows[0]["e5"] = float("nan")
    assert R.decide(R.Index(rows))["verdict"] == "check_code"
    rows = _fake_rows()
    next(r for r in rows if r["arm"] == "sweep")["e5"] = float("nan")
    assert R.decide(R.Index(rows))["verdict"] == "check_code"


def test_analyse_and_render_on_fabricated_rows():
    res = R.analyse(_fake_rows(), R.ARMS)
    assert res["decision"]["verdict"] == "supported"
    prov = {"commit": "x", "dirty": False, "wall_seconds": 1.0, "cpu_seconds": 1.0, "n_jobs": 1}
    md = R.render_md(res, prov)
    assert "verdict: supported" in md and "G4" in md
    R.dump_json(res)  # strict JSON (NaN -> null)
