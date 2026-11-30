"""Semantic tests for H07-P0b (E-0008): excited training data, the closure fits, jobs and the decision rule."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from physopt.p0.h07 import excite as X
from physopt.p0.h07 import predictors as P
from physopt.p0.h07 import run as R
from physopt.p0.h07 import run_b as B
from physopt.p0.h07 import system as S
from physopt.p0.h07.system import NX

# ----------------------------------------------------------------------------- training data


def _parent_data(s, seed, sigma, n_train=8):
    return R.make_data(
        R.Job("main", s.kappa, s.g, sigma, s.ny, "sqrtC", s.system_seed, n_train, 0.0, seed, ()), s
    )


@pytest.mark.parametrize("sigma", [0.0, 0.01])
def test_U_route_is_E0006_training_set(sigma):
    s = S.make_system(10.0, 1.0)
    for n in (8, 32):
        tr = X.kick_train(s, "U", 101, sigma, n)
        d = _parent_data(s, 101, sigma, n)
        np.testing.assert_array_equal(tr.X, d["X_tr"])
        np.testing.assert_array_equal(tr.O, d["O_tr"])
        assert tr.valid[:, : X.STEPS].all()


def test_kx_kicks_only_at_declared_times_and_targets_dropped():
    s = S.make_system(10.0, 1.0)
    tr = X.kick_train(s, "Kx", 100, 0.0, 8)
    for j in range(8):
        for t in range(X.STEPS):
            nxt = tr.Z[j, t] @ s.Phi.T
            jump = tr.Z[j, t + 1] - nxt
            if t + 1 in X.KICK_TIMES:
                assert np.allclose(jump[NX:], 0.0)  # x-kick leaves y untouched
                assert np.linalg.norm(jump[:NX]) == pytest.approx(
                    X.EPS_TRAIN * np.linalg.norm(nxt[:NX]), rel=1e-12
                )
                assert not tr.valid[j, t]
            else:
                assert np.allclose(jump, 0.0, atol=1e-12)
                assert tr.valid[j, t]


def test_ky_kicks_move_only_hidden_state_and_keep_targets():
    s = S.make_system(10.0, 1.0)
    tr = X.kick_train(s, "Ky", 100, 0.0, 8)
    for j, k in itertools.product(range(8), X.KICK_TIMES):
        nxt = tr.Z[j, k - 1] @ s.Phi.T
        jump = tr.Z[j, k] - nxt
        assert np.allclose(jump[:NX], 0.0)
        foot = np.linalg.norm(s.B @ np.linalg.solve(s.C, jump[NX:]))
        assert foot == pytest.approx(np.linalg.norm(nxt[:NX]), rel=1e-12)
    assert tr.valid[:, : X.STEPS].all()


def test_kxy_alternates_and_routes_share_draws():
    s = S.make_system(10.0, 1.0)
    kx = X.kick_train(s, "Kx", 100, 0.01, 8)
    ky = X.kick_train(s, "Ky", 100, 0.01, 8)
    kxy = X.kick_train(s, "Kxy", 100, 0.01, 8)
    u = X.kick_train(s, "U", 100, 0.01, 8)
    # same initial states and identical trajectories before the first kick
    for tr in (kx, ky, kxy):
        np.testing.assert_array_equal(tr.Z[:, : X.KICK_TIMES[0]], u.Z[:, : X.KICK_TIMES[0]])
    # even trajectories: x then y; odd: y then x -> match Kx / Ky up to the second kick
    t1 = X.KICK_TIMES[1]
    np.testing.assert_allclose(kxy.Z[0::2, :t1], kx.Z[0::2, :t1])
    np.testing.assert_allclose(kxy.Z[1::2, :t1], ky.Z[1::2, :t1])
    assert (~kxy.valid[0::2, X.KICK_TIMES[0] - 1]).all() and kxy.valid[0::2, t1 - 1].all()
    assert kxy.valid[1::2, X.KICK_TIMES[0] - 1].all() and (~kxy.valid[1::2, t1 - 1]).all()


@pytest.mark.parametrize("route", ["Kx", "Ky"])
def test_kick_training_sets_nest(route):
    s = S.make_system(100.0, 0.5)
    a = X.kick_train(s, route, 107, 0.01, 8)
    b = X.kick_train(s, route, 107, 0.01, 32)
    # shared draws; the batched matrix products differ only by BLAS rounding across batch sizes
    np.testing.assert_allclose(a.Z, b.Z[:8], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(a.O, b.O[:8], rtol=1e-12, atol=1e-13)
    np.testing.assert_array_equal(a.valid, b.valid[:8])


def test_clean_training_does_not_depend_on_sigma():
    s = S.make_system(10.0, 0.5)
    a = X.kick_train(s, "Kx", 100, 0.0, 8)
    b = X.kick_train(s, "Kx", 100, 0.01, 8)
    np.testing.assert_array_equal(a.Z, b.Z)
    assert not np.array_equal(a.O, b.O)


def test_process_noise_route_nests_and_is_stationary():
    s = S.make_system(10.0, 1.0)
    a = X.proc_train(s, 100, 0.0, 8)
    b = X.proc_train(s, 100, 0.0, 128)
    np.testing.assert_allclose(a.Z, b.Z[:8], rtol=1e-12, atol=1e-13)
    rms = np.sqrt(np.mean(b.X[:, 40:] ** 2))  # deterministic part has decayed by t 40 (e^-4)
    assert rms == pytest.approx(X.NU, rel=0.15)


def test_training_never_touches_test_streams():
    s = S.make_system(10.0, 1.0)
    d1 = _parent_data(s, 100, 0.01)
    X.kick_train(s, "Kx", 100, 0.01, 32)
    X.proc_train(s, 100, 0.01, 8)
    d2 = _parent_data(s, 100, 0.01)
    np.testing.assert_array_equal(d1["O_te"], d2["O_te"])
    for k in d1["kicks"]:
        np.testing.assert_array_equal(d1["kicks"][k][1], d2["kicks"][k][1])
    # Kx training trajectories differ from the test trajectories (different initial-state stream)
    tr = X.kick_train(s, "Kx", 100, 0.01, 8)
    assert not np.allclose(tr.X[:, 0], d1["X_te"][:, 0])


def test_cv_horizons_do_not_cross_kicks():
    for t, k in itertools.product(X.CV_LAUNCHES, X.KICK_TIMES):
        assert not (t < k <= t + X.CV_K)
    assert all(t + X.CV_K < X.STEPS for t in X.CV_LAUNCHES)


# ----------------------------------------------------------------------------- fits


@pytest.mark.parametrize("name", ["nomem", "mem4", "mem8", "rf"])
def test_fit_equals_predictors_fit_ridge_on_unmasked_data(name):
    s = S.make_system(10.0, 1.0)
    tr = X.kick_train(s, "U", 100, 0.01, 8)
    win, Y, _ = X.windows(tr.O, tr.valid, X.need_of(name))
    ref = P.fit_ridge(P.ridge_spec(name), tr.O, 1e-2)
    got = X.fit(name, win, Y, 1e-2)
    np.testing.assert_allclose(got.W, ref.W, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(got.b, ref.b, rtol=1e-10, atol=1e-14)
    hist = tr.O[:, :25]
    np.testing.assert_allclose(
        got.predict_next(hist), ref.predict_next(hist), rtol=1e-10, atol=1e-14
    )


def test_windows_drop_exactly_the_kick_transitions():
    s = S.make_system(10.0, 1.0)
    tr = X.kick_train(s, "Kx", 100, 0.0, 8)
    win, Y, J = X.windows(tr.O, tr.valid, 5)
    assert len(Y) == 8 * (P.FIT_HI - P.FIT_LO) - 8 * len(X.KICK_TIMES)
    ns = [n for n in range(P.FIT_LO, P.FIT_HI) for _ in np.flatnonzero(tr.valid[:, n])]
    assert len(ns) == len(Y)
    for n, j, w, y in zip(ns, J, win, Y):
        assert n + 1 not in X.KICK_TIMES  # no target is a kick jump
        np.testing.assert_array_equal(w, tr.O[j, n - 4 : n + 1])
        # sigma 0: every target is the clean one-step dynamics of the observed coordinates
        np.testing.assert_allclose(y, (tr.Z[j, n] @ s.Phi.T)[:NX] - tr.Z[j, n, :NX], atol=1e-12)


def test_ema_features_definition():
    rng = np.random.default_rng(0)
    win = rng.standard_normal((3, X.EMA_LAGS + 1, NX))
    f = X.ema_features(win)
    u = np.diff(win, axis=1)  # u_{n-L+1} .. u_n
    for i, rho in enumerate(X.EMA_RHOS):
        want = sum(rho**l * u[:, -1 - l] for l in range(X.EMA_LAGS))
        np.testing.assert_allclose(f[:, NX * (i + 1) : NX * (i + 2)], want, atol=1e-14)
    np.testing.assert_array_equal(f[:, :NX], win[:, -1])


def test_cv_holds_out_whole_trajectories(monkeypatch):
    s = S.make_system(10.0, 1.0)
    tr = X.kick_train(s, "Kx", 100, 0.01, 16)
    seen = []
    orig = X.fit

    def spy(name, win, Y, lam):
        seen.append(len(Y))
        return orig(name, win, Y, lam)

    monkeypatch.setattr(X, "fit", spy)
    X.cv_scores("nomem", tr, "one")
    n_all = len(X.windows(tr.O, tr.valid, 1)[1])
    per_group = n_all // X.CV_GROUPS  # 16 trajectories, 2 per group, same valid count each
    assert seen == [n_all - per_group] * (X.CV_GROUPS * len(X.LAMS))


def test_select_picks_cv_minimum_and_ties_go_to_larger_lambda(monkeypatch):
    s = S.make_system(10.0, 1.0)
    tr = X.kick_train(s, "Kx", 100, 0.0, 8)
    monkeypatch.setattr(
        X, "cv_scores", lambda name, tr, crit: {1e-6: 1.0, 1e-4: 0.5, 1e-2: 0.5, 1.0: 2.0}
    )
    m, _ = X.select_and_fit("mem4", tr, "free5")
    assert m.lam_rel == 1e-2


def test_free5_cv_matches_predictors_cv_on_U_with_parent_launches(monkeypatch):
    s = S.make_system(10.0, 1.0)
    tr = X.kick_train(s, "U", 100, 0.01, 8)
    monkeypatch.setattr(X, "CV_LAUNCHES", P.CV_LAUNCHES)
    got = X.cv_scores("mem4", tr, "free5")
    for lam in P.LAMS:
        assert got[lam] == pytest.approx(P.cv_score(P.ridge_spec("mem4"), tr.O, lam), rel=1e-10)


# ----------------------------------------------------------------------------- jobs, stats, decision


def test_job_counts_and_seeds():
    js = B.jobs()
    by = {a: sum(1 for j in js if j.arm == a) for a in B.ARMS}
    assert by == {"main": 27 * 20, "sysrep": 2 * 8 * 20, "data": 160, "crit": 160, "hidden": 160,
                  "procnoise": 160, "ema": 160, "sweep": 3 * 2 * 20}  # fmt: skip
    assert {j.seed for j in js} == set(range(100, 120))
    assert not set(B.SEEDS) & set(range(10))  # disjoint from the pilot seeds


def test_run_job_rows_complete_and_deterministic():
    job = B.Job("main", 10.0, 1.0, 0.01, S.NY, S.SYSTEM_SEED, 100, B.arm_fits("main"), True)
    a, b = B.run_job(job), B.run_job(job)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "wall_s"} for r in rows]
    assert strip(a) == strip(b)
    fits = {(r["route"], r["n_traj"], r["criterion"], r["model"]) for r in a}
    for m in B.FIT_MODELS:
        assert ("U", 8, "free5", m) in fits and ("Kx", 8, "free5", m) in fits
    assert ("Uparent", 8, "parent", "mem4") in fits and ("none", 0, "", "plainfull") in fits
    # replay only for the U-like routes (it is E-0006's U training set)
    assert all(r["route"] in B.REPLAY_ROUTES for r in a if r["eval"] == "replay")
    assert {r["n_fit"] for r in a if r["route"] == "Kx"} == {176}
    assert {r["n_fit"] for r in a if r["route"] == "U"} == {192}


def test_uparent_rows_equal_E0006_fit():
    job = B.Job("main", 10.0, 1.0, 0.0, S.NY, S.SYSTEM_SEED, 100, (), True)
    rows = [r for r in B.run_job(job) if r["route"] == "Uparent" and r["model"] == "mem4"]
    pj = R.Job("main", 10.0, 1.0, 0.0, S.NY, "sqrtC", S.SYSTEM_SEED, 8, 0.0, 100, ("mem4",))
    ref = R.run_job(pj)
    key = lambda r: (r["eval"], r["eps"])
    rr = {key(r): r["e5"] for r in ref}
    for r in rows:
        assert r["e5"] == rr[key(r)]


def test_t_quantiles():
    st = pytest.importorskip("scipy.stats")
    for (df, lv), q in B.T_QUANTILES.items():
        assert q == pytest.approx(st.t.ppf(lv, df), rel=1e-12)


def test_ratio_interval():
    rng = np.random.default_rng(0)
    b = np.exp(rng.standard_normal(20))
    r = B.ratio(0.5 * b, b)
    assert (
        r["gm_ratio"] == pytest.approx(0.5)
        and r["ci_lo"] == pytest.approx(0.5)
        and r["ci_hi"] == pytest.approx(0.5)
    )
    a = b * np.exp(0.1 * rng.standard_normal(20))
    r = B.ratio(a, b)
    lr = np.log(a / b)
    half = B.T_QUANTILES[(19, 0.975)] * lr.std(ddof=1) / np.sqrt(20)
    assert r["ci_hi"] == pytest.approx(np.exp(lr.mean() + half))


def _fake_rows(kx: dict, u: dict, nonfinite=False) -> list[dict]:
    """kx/u: {(eval, eps): (mem4 value, mem4 / nomem ratio on PRED x_first)}; other nomem values equal mem4's."""
    rows = []
    rng = np.random.default_rng(1)
    for (k, g, s), seed in itertools.product(B.SEP, B.SEEDS):
        c = B.cell_key("main", k, g, s)
        pred = (k, g, s) in B.PRED
        for route, spec in (("Kx", kx), ("U", u)):
            jit = np.exp(0.02 * rng.standard_normal())
            for model in ("mem4", "nomem"):
                for (ev, eps), (val, rat) in spec.items():
                    v = (
                        val * jit
                        if model == "mem4"
                        else val * jit / (rat if (pred and ev == "x_first") else 1.0)
                    )
                    if (
                        nonfinite
                        and route == "Kx"
                        and model == "mem4"
                        and ev == "test"
                        and seed == 100
                    ):
                        v = float("nan")
                    rows.append(
                        {
                            "arm": "main",
                            "cell": c,
                            "route": route,
                            "n_traj": 8,
                            "criterion": "free5",
                            "model": model,
                            "eval": ev,
                            "eps": eps,
                            "e5": v,
                            "seed": seed,
                        }
                    )
    return rows


GOOD = {("test", ""): (0.01, 1), ("x_first", 1.0): (0.01, 0.5), ("x_delayed", 1.0): (0.01, 1),
        ("y_delayed", 1.0): (0.05, 1)}  # fmt: skip
BAD_U = {("test", ""): (0.01, 1), ("x_first", 1.0): (2.9, 30.0), ("x_delayed", 1.0): (0.01, 1),
         ("y_delayed", 1.0): (1.1, 1)}  # fmt: skip


def test_decision_rule_mapping():
    dec = B.decide(B.Index(_fake_rows(GOOD, BAD_U)))
    assert dec["verdict"] == "supported" and dec["C"]
    # Kx fails G2 everywhere while accurate -> response_fail
    bad_kx = {**GOOD, ("y_delayed", 1.0): (0.5, 1)}
    dec = B.decide(B.Index(_fake_rows(bad_kx, BAD_U)))
    assert dec["verdict"] == "challenged" and dec["challenge_reasons"] == ["response_fail"]
    # Kx loses accuracy -> accuracy_loss
    dec = B.decide(B.Index(_fake_rows({**GOOD, ("test", ""): (0.5, 1)}, BAD_U)))
    assert dec["verdict"] == "challenged" and "accuracy_loss" in dec["challenge_reasons"]
    # no gain over same-data DMD -> G3_excluded
    dec = B.decide(B.Index(_fake_rows({**GOOD, ("x_first", 1.0): (0.01, 1.5)}, BAD_U)))
    assert dec["verdict"] == "challenged" and dec["challenge_reasons"] == ["G3_excluded"]
    # U also works -> no_contrast
    dec = B.decide(B.Index(_fake_rows(GOOD, GOOD)))
    assert dec["verdict"] == "challenged" and dec["challenge_reasons"] == ["no_contrast"]
    # borderline gain (ratio 0.85: neither passed nor excluded) -> inconclusive
    rows = _fake_rows({**GOOD, ("x_first", 1.0): (0.01, 0.85)}, BAD_U)
    for r in rows:  # spread the per-seed ratio so the interval straddles 0.8 and 1
        if r["route"] == "Kx" and r["model"] == "mem4" and r["eval"] == "x_first":
            r["e5"] *= np.exp(0.3 * ((r["seed"] % 2) * 2 - 1))
    dec = B.decide(B.Index(rows))
    assert dec["verdict"] == "inconclusive" and not dec["G3"] and not dec["G3_excluded"]
    # RV-0021 F1: U passes G2 everywhere and its gain is unresolved (ratio 0.75, interval straddling 1) ->
    # the contrast is not shown, so the rule must not support
    u_unres = {**GOOD, ("x_first", 1.0): (0.01, 0.75)}
    rows = _fake_rows(GOOD, u_unres)
    for r in rows:
        if r["route"] == "U" and r["model"] == "mem4" and r["eval"] == "x_first":
            r["e5"] *= np.exp(1.0 * ((r["seed"] % 2) * 2 - 1))
    dec = B.decide(B.Index(rows))
    assert not dec["U"]["G3"] and not dec["U"]["G3_excluded"] and dec["U"]["G2"]
    assert dec["verdict"] == "inconclusive" and dec["contrast_unresolved"] and not dec["C"]
    # U passes G2 but its gain is excluded -> affirmative contrast
    dec = B.decide(B.Index(_fake_rows(GOOD, {**GOOD, ("x_first", 1.0): (0.01, 1.5)})))
    assert dec["verdict"] == "supported" and dec["C"] and dec["U"]["G3_excluded"]
    # numerical failure -> check_code
    dec = B.decide(B.Index(_fake_rows(GOOD, BAD_U, nonfinite=True)))
    assert dec["verdict"] == "check_code"


def test_analyse_and_render_on_smoke_rows():
    rows = []
    for arm in B.ARMS:
        for job in B.jobs((arm,), (100, 101)):
            if (job.kappa, job.g, job.sigma, job.ny, job.system_seed) in (
                (10.0, 1.0, 0.01, 32, 2026),
                (10.0, 1.0, 0.01, 32, 2027),
            ):
                rows += B.run_job(job)
    res = B.analyse(rows, B.ARMS, (100, 101))
    md = B.render_md(
        res, {"commit": "x", "dirty": False, "wall_seconds": 0, "cpu_seconds": 0, "n_jobs": 0}
    )
    for sec in (
        "S1 data",
        "S2 one-step",
        "S3 hidden",
        "S4 process",
        "S5 structured",
        "S6 system",
        "S7 hidden size",
    ):
        assert sec in md
    R.dump_json(res)  # strict JSON (no NaN)
