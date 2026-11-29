"""Semantic tests for the H02-P0 oscillator experiment (src/physopt/experiments/h02_p0.py)."""

import math
from collections import Counter

import numpy as np
import pytest

from physopt.experiments import h02_p0 as h

RNG = np.random.default_rng(1234)


def _spd(rng):
    a = rng.standard_normal((2, 2))
    return a @ a.T + 0.1 * np.eye(2)


def _one_system(kappa=100.0, phi=30.0, beta=0.9, f=0.8):
    hh = h.hessian(kappa)
    pa, pb = h.preconditioners(kappa, phi)
    eta = f * h.stability_bound(pa, hh, beta)
    return hh, pa, pb, eta, beta


# ------------------------------------------------------------------ matrices
@pytest.mark.parametrize("beta", [0.0, 0.5, 0.9, 0.98])
def test_step_matrix_is_the_recurrence(beta):
    rng = np.random.default_rng(1)
    p, hh = _spd(rng), np.diag([1.0, 37.0])
    eta, sigma = 0.013, 0.3
    th, m, xi = rng.standard_normal(2), rng.standard_normal(2), rng.standard_normal(2)
    m1 = beta * m + (1 - beta) * (hh @ th + sigma * xi)
    th1 = th - eta * p @ m1
    x1 = h.step_matrix(p, hh, eta, beta) @ np.r_[th, m] + h.noise_matrix(p, eta, beta, sigma) @ xi
    np.testing.assert_allclose(x1, np.r_[th1, m1], rtol=1e-13, atol=1e-13)


def test_noise_enters_through_the_gradient_only():
    p, hh, eta, beta, sigma = _spd(np.random.default_rng(2)), np.diag([1.0, 10.0]), 0.1, 0.9, 0.01
    xi = np.array([0.7, -1.3])
    x1 = h.step_matrix(p, hh, eta, beta) @ np.zeros(4) + h.noise_matrix(p, eta, beta, sigma) @ xi
    np.testing.assert_allclose(x1[2:], (1 - beta) * sigma * xi)
    np.testing.assert_allclose(x1[:2], -eta * p @ ((1 - beta) * sigma * xi))


@pytest.mark.parametrize("beta", [0.5, 0.8, 0.98])
def test_normalised_step_matrix_is_symplectic(beta):
    """J(P)/sqrt(beta) = [[I, -eta P], [0, I]] [[I, 0], [(1-beta) H, beta I]] / sqrt(beta) preserves the standard
    symplectic form for every symmetric P: periodic products have Floquet multipliers in pairs (mu, beta^T/mu)."""
    om = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    for kappa, phi in [(10.0, 10.0), (1000.0, 60.0)]:
        hh, pa, pb, eta, _ = _one_system(kappa, phi, beta, 0.8)
        for p in (pa, pb):
            j = h.step_matrix(p, hh, eta, beta) / math.sqrt(beta)
            np.testing.assert_allclose(j.T @ om @ j, om, atol=1e-12)


def test_preconditioners_mirror_and_spectra():
    s = np.diag([1.0, -1.0])
    for kappa in h.KAPPAS:
        for phi in h.PHIS_DEG:
            pa, pb = h.preconditioners(kappa, phi)
            np.testing.assert_allclose(pb, s @ pa @ s, atol=1e-15)
            assert np.all(np.linalg.eigvalsh(pa) > 0)
            np.testing.assert_allclose(
                sorted(np.linalg.eigvalsh(pa)), sorted([1.0 / kappa, 1.0]), rtol=1e-12
            )
            hh = h.hessian(kappa)
            ja = h.step_matrix(pa, hh, 0.01, 0.9)
            jb = h.step_matrix(pb, hh, 0.01, 0.9)
            np.testing.assert_allclose(
                np.sort(np.abs(np.linalg.eigvals(ja))),
                np.sort(np.abs(np.linalg.eigvals(jb))),
                rtol=1e-10,
            )
    pa0, _ = h.preconditioners(50.0, 0.0)
    np.testing.assert_allclose(pa0 @ h.hessian(50.0), np.eye(2), atol=1e-14)


@pytest.mark.parametrize("beta", h.BETAS)
def test_stability_bound_analytic_equals_numerical(beta):
    for kappa, phi in [(10.0, 10.0), (100.0, 30.0), (1000.0, 60.0)]:
        hh = h.hessian(kappa)
        pa, pb = h.preconditioners(kappa, phi)
        es = h.stability_bound(pa, hh, beta)
        assert abs(h.stability_bound_bisect(pa, hh, beta) - es) / es < 1e-9
        assert abs(h.stability_bound(pb, hh, beta) - es) / es < 1e-12
        assert h.spectral_radius(h.step_matrix(pa, hh, 0.999 * es, beta)) < 1.0
        assert h.spectral_radius(h.step_matrix(pa, hh, 1.001 * es, beta)) > 1.0
        for f in h.FRACTIONS:
            assert h.spectral_radius(h.step_matrix(pa, hh, f * es, beta)) < 1.0
    if beta == 0.0:
        hh = h.hessian(100.0)
        pa, _ = h.preconditioners(100.0, 30.0)
        lam = np.linalg.eigvals(pa @ hh).real.max()
        assert abs(h.stability_bound(pa, hh, 0.0) - 2.0 / lam) < 1e-12


# ------------------------------------------------------------------ schedules
def test_gap_tables_and_ages():
    with pytest.raises(ValueError):
        h.delta(2)
    for k in h.KS_PJ:
        d = h.delta(k)
        assert h.gaps_p(k) == [k - d, k + d] and sum(h.gaps_p(k)) == 2 * k == sum(h.gaps_f(k))
        ms = h.window_multiset(k)
        assert sum(ms) == h.WINDOW and len(ms) % 2 == 0
        p_window = h.gaps_p(k) * (h.WINDOW // (2 * k))
        assert Counter(ms) == Counter(p_window)
        f_window = h.gaps_f(k) * (h.WINDOW // (2 * k))
        assert len(f_window) == len(p_window) == len(ms)  # same number of refresh events per window
        for w in h.schedule_j(k, 7, 5):
            assert Counter(w) == Counter(ms)
            _, age_j = h.expand(w)
            _, age_p = h.expand(p_window)
            assert Counter(age_j.tolist()) == Counter(age_p.tolist())  # age histogram matched
            assert age_j.max() == age_p.max() == k + d - 1
        idx, age = h.expand(h.gaps_p(k))
        assert idx[: k - d].tolist() == [0] * (k - d) and idx[k - d :].tolist() == [1] * (k + d)
        assert age[0] == 0 and age[k - d] == 0


def test_j_windows_differ_across_windows_and_seeds():
    a = h.schedule_j(16, 1, 4)
    b = h.schedule_j(16, 2, 4)
    assert a[0] != a[1] and a[0] != b[0]
    assert h.schedule_j(16, 1, 4) == a  # reproducible from the schedule seed


def test_concatenated_j_windows_alternate_from_a_each_window():
    k = 8
    windows = h.schedule_j(k, 3, 3)
    idx, _ = h.expand([g for w in windows for g in w])
    for wi in range(3):
        assert idx[wi * h.WINDOW] == 0


# ------------------------------------------------------------------ products vs recurrence
def _direct(pa, pb, hh, eta, beta, idx, theta0, sigma=0.0, rng=None):
    th, m = theta0.copy(), np.zeros(2)
    norms = []
    for t in range(len(idx)):
        g = hh @ th
        if sigma:
            g = g + sigma * rng.standard_normal(2)
        m = beta * m + (1 - beta) * g
        th = th - eta * (pa if idx[t] == 0 else pb) @ m
        norms.append(math.sqrt(th @ th + m @ m))
    return np.array(norms)


@pytest.mark.parametrize("arm", ["F", "P"])
def test_simulation_matches_period_product(arm):
    k = 8
    hh, pa, pb, eta, beta = _one_system(100.0, 30.0, 0.95, 0.8)
    gaps = h.gaps_f(k) if arm == "F" else h.gaps_p(k)
    ja, jb = h.step_matrix(pa, hh, eta, beta), h.step_matrix(pb, hh, eta, beta)
    mm = h.schedule_product(ja, jb, gaps)
    theta0 = h.initial_thetas(3)
    idx = np.tile(h.expand(gaps)[0], 5)
    logs = h.simulate(
        pa[None],
        pb[None],
        np.diag(hh)[None],
        np.array([eta]),
        np.array([beta]),
        idx,
        2 * k,
        0.0,
        theta0,
        None,
    )
    for s in range(3):
        x = np.r_[theta0[s], 0.0, 0.0]
        for p in range(1, 6):
            x = mm @ x
            assert abs(logs[0, s, p] - math.log(np.linalg.norm(x))) < 1e-9


def test_simulation_per_run_schedule_matches_direct():
    k = 4
    hh, pa, pb, eta, beta = _one_system(10.0, 60.0, 0.9, 0.25)
    theta0 = h.initial_thetas(2)
    idx = np.stack([h.expand(h.schedule_j(k, 10 + s, 1)[0])[0] for s in range(2)])
    logs = h.simulate(
        pa[None],
        pb[None],
        np.diag(hh)[None],
        np.array([eta]),
        np.array([beta]),
        idx,
        64,
        0.0,
        theta0,
        None,
    )
    for s in range(2):
        ref = _direct(pa, pb, hh, eta, beta, idx[s], theta0[s])
        np.testing.assert_allclose(logs[0, s, 1:], np.log(ref[63::64]), atol=1e-9)


def test_renormalised_noisy_simulation_equals_direct():
    k = 4
    hh, pa, pb, eta, beta = _one_system(100.0, 10.0, 0.9, 0.8)
    theta0 = h.initial_thetas(1)
    idx = np.tile(h.expand(h.gaps_f(k))[0], 30)
    logs = h.simulate(
        pa[None],
        pb[None],
        np.diag(hh)[None],
        np.array([eta]),
        np.array([beta]),
        idx,
        2 * k,
        0.1,
        theta0,
        np.random.default_rng(5),
    )
    ref = _direct(pa, pb, hh, eta, beta, idx, theta0[0], 0.1, np.random.default_rng(5))
    np.testing.assert_allclose(
        logs[0, 0, 1:], np.log(ref[2 * k - 1 :: 2 * k]), rtol=1e-9, atol=1e-9
    )


def test_simulation_batches_systems_independently():
    bs = h.base_systems()
    sel = [0, 77, 179]
    theta0 = h.initial_thetas(2)
    idx = np.tile(h.expand(h.gaps_f(4))[0], 3)
    full = h.simulate(
        bs["pa"][sel],
        bs["pb"][sel],
        bs["hdiag"][sel],
        bs["eta"][sel],
        bs["beta"][sel],
        idx,
        8,
        0.0,
        theta0,
        None,
    )
    for i, ci in enumerate(sel):
        one = h.simulate(
            bs["pa"][[ci]],
            bs["pb"][[ci]],
            bs["hdiag"][[ci]],
            bs["eta"][[ci]],
            bs["beta"][[ci]],
            idx,
            8,
            0.0,
            theta0,
            None,
        )
        np.testing.assert_allclose(full[i], one[0], atol=1e-12)
        _, _, beta, f = bs["keys"][ci]
        assert bs["beta"][ci] == beta and abs(bs["eta"][ci] - f * bs["eta_star"][ci]) < 1e-15


def test_fit_slope_recovers_linear_rate():
    y = 0.37 * np.arange(201) + 2.0
    assert abs(h.fit_slope(y[None, :], 100)[0] - 0.37) < 1e-12


def test_lyapunov_of_periodic_windows_equals_floquet():
    k = 8
    hh, pa, pb, eta, beta = _one_system(100.0, 30.0, 0.95, 0.8)
    ja, jb = h.step_matrix(pa, hh, eta, beta), h.step_matrix(pb, hh, eta, beta)
    windows = [h.gaps_p(k) * (h.WINDOW // (2 * k))] * 40
    lam = h.lyapunov_per_step(ja[None], jb[None], windows, 20)[0]
    pred = float(h.log_spectral_radius(h.schedule_product(ja, jb, h.gaps_p(k)))) / (2 * k)
    assert abs(lam - pred) < 1e-3 * max(abs(pred), 1e-3)


def test_floquet_identity_when_switching_is_trivial():
    """phi = 0 makes P_A = P_B: the period product is J^{2K} and the growth equals the fixed system's."""
    hh = h.hessian(100.0)
    pa, pb = h.preconditioners(100.0, 0.0)
    j = h.step_matrix(pa, hh, 0.5, 0.9)
    m = h.schedule_product(j, h.step_matrix(pb, hh, 0.5, 0.9), h.gaps_f(16))
    assert abs(float(h.log_spectral_radius(m)) - 32 * math.log(h.spectral_radius(j))) < 1e-8


# ------------------------------------------------------------------ criteria
def _frow(ki, pi, bi, fi, kk, log_rho, amplified=None, slope=None):
    r = {
        "kappa": h.KAPPAS[ki],
        "phi": h.PHIS_DEG[pi],
        "beta": h.BETAS[bi],
        "f": h.FRACTIONS[fi],
        "K": h.KS[kk],
        "log_rho": log_rho,
        "rho_fixed": 0.9,
        "reliable": True,
        "amplified": (log_rho >= h.AMP) if amplified is None else amplified,
    }
    sl = log_rho if slope is None else slope
    r["traj"] = {"0.0": {"slope": [sl] * h.N_SEEDS, "grew": [log_rho > 0] * h.N_SEEDS}}
    return r


def _grid_f(amp_points, slope_fn=None):
    rows = []
    for ki in range(3):
        for pi in range(3):
            for bi in range(5):
                for fi in range(4):
                    for kk in range(6):
                        lr = 0.5 if (ki, pi, bi, fi, kk) in amp_points else -0.5
                        rows.append(
                            _frow(ki, pi, bi, fi, kk, lr, slope=slope_fn(lr) if slope_fn else None)
                        )
    return rows


def _grid_pj(p_amp=(), j_amp=()):
    p_rows, j_rows = [], []
    for ki in range(3):
        for pi in range(3):
            for bi in range(5):
                for fi in range(4):
                    for kk in range(1, 6):
                        k = h.KS[kk]
                        pt = (ki, pi, bi, fi, kk)
                        lr = 0.5 if pt in p_amp else -0.5
                        p_rows.append(_frow(ki, pi, bi, fi, kk, lr))
                        gj = (0.5 if pt in j_amp else -0.5) / (2 * k)
                        jr = _frow(ki, pi, bi, fi, kk, 0.0)
                        jr["gamma_J"] = [gj] * h.N_SEEDS
                        jr["amplified_J"] = [gj * 2 * k >= h.AMP] * h.N_SEEDS
                        j_rows.append(jr)
    return p_rows, j_rows


def test_clusters_use_axis_adjacency_only():
    pts = {(0, 0, 0, 0, 0), (0, 0, 0, 0, 1), (1, 1, 0, 0, 0)}  # the third is diagonal to the first
    assert sorted(len(c) for c in h.clusters(pts)) == [1, 2]


def test_g1_isolated_and_large_lr_only_fail():
    p_rows, j_rows = _grid_pj()
    isolated = {(0, 0, 1, 0, 0), (2, 2, 4, 3, 5)}
    assert h.criteria(_grid_f(isolated), p_rows, j_rows)["G1"] is False
    large_lr_only = {(1, 1, 2, 2, 3), (1, 1, 2, 3, 3), (1, 1, 3, 3, 3)}  # f in {0.8, 0.95}
    c = h.criteria(_grid_f(large_lr_only), p_rows, j_rows)
    assert c["G1"] is False and c["status_by_rule"] == "challenged"
    with_small = {(1, 1, 2, 1, 3), (1, 1, 2, 2, 3), (1, 1, 2, 3, 3)}  # includes f = 0.5
    assert h.criteria(_grid_f(with_small), p_rows, j_rows)["G1"] is True


def test_g2_requires_trajectory_agreement():
    p_rows, j_rows = _grid_pj()
    pts = {(1, 1, 2, 0, 3), (1, 1, 2, 0, 4), (1, 1, 3, 0, 4)}
    assert h.criteria(_grid_f(pts), p_rows, j_rows)["G2"] is True
    bad = h.criteria(_grid_f(pts, slope_fn=lambda lr: lr * 0.5), p_rows, j_rows)
    assert bad["G1"] is True and bad["G2"] is False and bad["status_by_rule"] == "check"


def test_g3_flip_cluster_and_status():
    pts = {(1, 1, 2, 0, 3), (1, 1, 2, 0, 4), (1, 1, 3, 0, 4)}
    f_rows = _grid_f(pts)
    same_p, same_j = _grid_pj(p_amp=pts, j_amp=pts)
    c = h.criteria(f_rows, same_p, same_j)
    assert c["G3"] is False and c["status_by_rule"] == "challenged"
    p_rows, j_rows = _grid_pj(p_amp=pts, j_amp=())
    c = h.criteria(f_rows, p_rows, j_rows)
    assert c["G3"] is True and c["status_by_rule"] == "supported"
    assert c["G3_detail"]["qualifying_p_more_unstable"] == 3


def test_run_and_summarize_end_to_end(tmp_path, monkeypatch):
    """The whole pipeline on a shrunk grid: every arm writes result.json, summarize writes summary.json/md."""
    for name, val in [
        ("KAPPAS", (100.0,)),
        ("PHIS_DEG", (30.0,)),
        ("BETAS", (0.0, 0.95)),
        ("FRACTIONS", (0.25, 0.8)),
        ("KS", (2, 4, 8)),
        ("KS_PJ", (4, 8)),
        ("N_SEEDS", 3),
        ("PERIODS", 6),
        ("FIT_FROM", 3),
        ("J_WINDOWS", 3),
        ("J_FIT_FROM", 1),
        ("G3_FLIP_SEEDS", 3),
    ]:
        monkeypatch.setattr(h, name, val)
    for arm in h.ARMS:
        res = h.run_arm(arm, tmp_path)
        assert (tmp_path / arm / "result.json").exists() and res["rows"]
        for r in res["rows"]:
            assert set(r["traj"]) == {str(s) for s in h.SIGMAS}
            assert all(len(v["slope"]) == 3 for v in r["traj"].values())
    s = h.summarize(tmp_path)
    assert (tmp_path / "summary.json").exists() and (tmp_path / "summary.md").exists()
    for arm in h.ARMS:
        lines = (tmp_path / f"configs_{arm}.csv").read_text().splitlines()
        assert len(lines) == 1 + len(
            h.json.loads((tmp_path / arm / "result.json").read_text())["rows"]
        )
    assert s["criteria"]["status_by_rule"] in {"supported", "challenged", "check"}
    assert (
        len(h.json.loads((tmp_path / "F" / "result.json").read_text())["rows"]) == 1 * 1 * 2 * 2 * 3
    )


# ------------------------------------------------------------------ review RV-0008 fixes
def test_scaled_product_logs_equal_unscaled_where_finite():
    bs = h.base_systems()
    for gaps in (h.gaps_f(8), h.gaps_p(16), h.gaps_pbal(8)):
        lr, lnm = h.scaled_product_logs(bs["ja"], bs["jb"], gaps)
        m = h.schedule_product(bs["ja"], bs["jb"], gaps)
        np.testing.assert_allclose(lr, h.log_spectral_radius(m), rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(lnm, np.log(np.linalg.norm(m, 2, axis=(-2, -1))), rtol=1e-10)


def test_jrep_window_product_does_not_underflow():
    """RV-0008 F1: (kappa, phi, beta, f, K) = (10, 10, 0, 0.5, 4), schedule seed 10000, first window: the unscaled
    1024-step product underflows to log rho = -inf; the scaled one gives -0.778051 per step."""
    hh = h.hessian(10.0)
    pa, pb = h.preconditioners(10.0, 10.0)
    eta = 0.5 * h.stability_bound(pa, hh, 0.0)
    ja, jb = h.step_matrix(pa, hh, eta, 0.0), h.step_matrix(pb, hh, eta, 0.0)
    w = h.schedule_j(4, h.SCHEDULE_SEED_BASE, 1)[0]
    lr, _ = h.scaled_product_logs(ja[None], jb[None], w)
    assert np.isfinite(lr[0]) and abs(lr[0] / h.WINDOW - (-0.778051)) < 1e-6


def test_floquet_rows_j_are_finite():
    bs = h.base_systems()
    k = 4
    lr_all = []
    for sd in range(2):
        w = h.schedule_j(k, h.SCHEDULE_SEED_BASE + sd, 1)[0]
        lr_all.append(h.scaled_product_logs(bs["ja"], bs["jb"], w)[0])
    assert np.all(np.isfinite(lr_all))


def test_pbal_balances_dwell():
    for k in h.KS_PJ:
        g = h.gaps_pbal(k)
        assert sum(g) == 4 * k and sum(g[0::2]) == sum(g[1::2]) == 2 * k
        assert Counter(g) == Counter(h.gaps_p(k) * 2)


def test_stationary_noise_against_monte_carlo():
    """One-period noise covariance Q (trace = E||x||^2 after a period from x = 0, sigma = 1) against a Monte-Carlo
    run of the recurrence, and the stationary S against iterating S <- M S M^T + Q."""
    bs = h.base_systems()
    ci = bs["keys"].index((100.0, 30.0, 0.9, 0.5))
    sub = {k: (v[[ci]] if isinstance(v, np.ndarray) else v) for k, v in bs.items()}
    k = 4
    gaps = h.gaps_f(k)
    m = h.schedule_product(sub["ja"], sub["jb"], gaps)
    lr = h.log_spectral_radius(m)
    assert lr[0] < 0
    rms, trans = h.stationary_noise(sub, gaps, m, lr)
    # Q by Monte-Carlo
    rng = np.random.default_rng(0)
    n = 40_000
    th, mm = np.zeros((n, 2)), np.zeros((n, 2))
    hd, eta, beta = sub["hdiag"][0], sub["eta"][0], sub["beta"][0]
    idx = h.expand(gaps)[0]
    for t in idx:
        p = sub["pa"][0] if t == 0 else sub["pb"][0]
        mm = beta * mm + (1 - beta) * (hd * th + rng.standard_normal((n, 2)))
        th = th - eta * mm @ p.T
    e_q = float(np.mean(np.sum(th**2, 1) + np.sum(mm**2, 1)))
    # trace Q from the recursion used inside stationary_noise: S after one period from 0 equals Q
    q = np.zeros((4, 4))
    for t in idx:
        j = sub["ja"][0] if t == 0 else sub["jb"][0]
        nn = h.noise_matrix(sub["pa"][0] if t == 0 else sub["pb"][0], eta, beta, 1.0)
        q = j @ q @ j.T + nn @ nn.T
    assert abs(e_q - np.trace(q)) / np.trace(q) < 0.03
    s = np.zeros((4, 4))
    for _ in range(5000):
        s = m[0] @ s @ m[0].T + q
    assert abs(math.sqrt(np.trace(s)) - rms[0]) / rms[0] < 1e-6
    assert trans[0] == pytest.approx(np.linalg.norm(np.linalg.matrix_power(m[0], h.PERIODS), 2))


def _noise_row(log_rho, rms_unit, transient, final_log, slope, grew):
    return {
        "log_rho": log_rho,
        "stationary_rms_unit": rms_unit,
        "transient_end": transient,
        "traj": {"0.1": {"final_log": [final_log] * 4, "slope": [slope] * 4, "grew": [grew] * 4}},
    }


def test_noise_report_classes():
    rows = [
        _noise_row(0.5, None, 1e9, 100.0, 0.5, True),  # amplified, slope matches
        _noise_row(0.005, None, 1.0, 0.0, 0.0, False),  # marginal: never a floor
        _noise_row(
            -0.5, 2.0, 1e-30, math.log(0.2), 0.0, False
        ),  # stationary floor = 0.1 * 2.0 = 0.2
        _noise_row(
            -0.02, 2.0, 0.5, math.log(0.3), -0.02, False
        ),  # decaying but transient too large
    ]
    r = h.noise_report(rows, 0.1)
    assert r["n_amplified"] == 1 and r["n_marginal"] == 1 and r["n_decaying"] == 2
    assert r["amplified"]["divergence_fraction_seeds"] == 1.0
    assert r["amplified"]["share_within_G2_tol"] == 1.0
    assert r["stationary_floor"]["n_cells"] == 1
    assert abs(r["stationary_floor"]["log10_rms_over_pred_median"]) < 1e-12
    assert r["finite_horizon_decaying"]["n_cells"] == 1


def test_run_arm_refuses_existing_result(tmp_path):
    (tmp_path / "F").mkdir()
    (tmp_path / "F" / "result.json").write_text("{}")
    with pytest.raises(FileExistsError):
        h.run_arm("F", tmp_path)
