"""Semantic tests for the H04-P0 experiment (src/physopt/experiments/h04_p0.py)."""

import math

import numpy as np
import pytest

from physopt.experiments import h04_p0 as h


# ------------------------------------------------------------------ instances
@pytest.mark.parametrize("d", [2, 16, 64])
@pytest.mark.parametrize("kappa", [10.0, 1e4])
def test_instance_spectrum_and_blocks(d, kappa):
    for pi, phi in enumerate(h.PHIS):
        hh, _th0, _lam, o = h.instances(d, kappa, phi, first=0, n=3)
        for i in range(3):
            np.testing.assert_allclose(hh[i], hh[i].T, atol=1e-14)
            w = np.linalg.eigvalsh(hh[i])
            np.testing.assert_allclose(
                np.sort(w), np.sort(h.spectrum(d, kappa)), rtol=1e-9, atol=1e-13
            )
            assert math.isclose(w.max(), 1.0, rel_tol=1e-9) and math.isclose(
                w.min(), 1 / kappa, rel_tol=1e-6
            )
            np.testing.assert_allclose(o[i].T @ o[i], np.eye(d), atol=1e-12)
            if pi == 0:  # phi = 0: block-diagonal Hessian
                assert np.abs(hh[i][: d // 2, d // 2 :]).max() < 1e-12


def test_same_index_shares_everything_but_kappa_and_phi():
    """Equal-energy start: 1/2 theta0^T H theta0 = 1/2 |z|^2 for every kappa and phi of the same (d, idx)."""
    losses = []
    for kappa in h.KAPPAS:
        for phi in h.PHIS:
            hh, th0, _, _ = h.instances(16, kappa, phi, first=5, n=2)
            losses.append(0.5 * np.einsum("ni,nij,nj->n", th0, hh, th0))
    np.testing.assert_allclose(
        np.array(losses), np.broadcast_to(losses[0], (len(losses), 2)), rtol=1e-9
    )
    hh0, _, _, _ = h.instances(16, 100.0, h.PHIS[2], first=5, n=1)
    hh1, _, _, _ = h.instances(16, 100.0, h.PHIS[2], first=6, n=1)
    assert np.abs(hh0 - hh1).max() > 1e-3  # different instances differ


def test_cross_angle_mixes_slot_pairs():
    """phi = pi/4: eigenvector of slot i has equal weight in both blocks."""
    d = 16
    _, _, _, o = h.instances(d, 100.0, math.pi / 4, first=0, n=1)
    w1 = (o[0][: d // 2, :] ** 2).sum(0)
    np.testing.assert_allclose(w1, 0.5, atol=1e-12)


# ------------------------------------------------------------------ coupling algebra
def test_rotation_is_antisymmetric_in_parameter_coordinates():
    """Source section 5 item 2: g^T D A_C D^T g = 0, and D A_C D^T is antisymmetric."""
    rng = np.random.default_rng(0)
    d, r, n = 32, 2, 4
    disp = rng.standard_normal((h.DISP_WINDOW, n, d))
    dd = h.basis(disp, d, r)
    c = rng.standard_normal((n, r, r))
    a = dd @ h.build_a(c) @ np.swapaxes(dd, 1, 2)
    np.testing.assert_allclose(a, -np.swapaxes(a, 1, 2), atol=1e-13)
    g = rng.standard_normal((n, d))
    np.testing.assert_allclose(np.einsum("ni,nij,nj->n", g, a, g), 0.0, atol=1e-12)


def test_basis_orthonormal_block_columns():
    rng = np.random.default_rng(1)
    d, r, n = 16, 2, 3
    dd = h.basis(rng.standard_normal((h.DISP_WINDOW, n, d)), d, r)
    np.testing.assert_allclose(
        np.swapaxes(dd, 1, 2) @ dd, np.broadcast_to(np.eye(2 * r), (n, 4, 4)), atol=1e-12
    )
    assert np.abs(dd[:, d // 2 :, :r]).max() == 0 and np.abs(dd[:, : d // 2, r:]).max() == 0


def test_basis_spans_displacement_directions():
    """Displacements confined to a known r-dim subspace per block are recovered exactly."""
    rng = np.random.default_rng(2)
    d, r, n, half = 16, 2, 2, 8
    q1, q2 = (
        np.linalg.qr(rng.standard_normal((half, r)))[0],
        np.linalg.qr(rng.standard_normal((half, r)))[0],
    )
    coef = rng.standard_normal((h.DISP_WINDOW, n, 2 * r))
    disp = np.concatenate([coef[..., :r] @ q1.T, coef[..., r:] @ q2.T], axis=2)
    dd = h.basis(disp, d, r)
    for i in range(n):
        p1 = dd[i, :half, :r] @ dd[i, :half, :r].T
        np.testing.assert_allclose(p1, q1 @ q1.T, atol=1e-10)


@pytest.mark.parametrize("horizon", [8, 64, 512])
def test_covariance_objective_equals_rollout(horizon):
    rng = np.random.default_rng(3)
    n, r = 3, 2
    a = rng.standard_normal((n, 4, 4))
    rr = a @ np.swapaxes(a, 1, 2) * 0.05
    mm = np.linalg.inv(rr + 0.01 * np.eye(4))
    c = rng.standard_normal((n, r, r)) * 0.5
    s0, b0 = rng.standard_normal((n, 12, 4)), rng.standard_normal((n, 12, 4))
    j1 = h.model_objective(c, s0, b0, rr, mm, 0.5, 0.9, horizon)
    j2, _ = h.model_rollout(c, s0, b0, rr, mm, 0.5, 0.9, horizon)
    np.testing.assert_allclose(j1, j2, rtol=1e-9)


def test_model_matches_true_dynamics_inside_the_subspace():
    """If theta lives in span(D) and H keeps span(D) invariant, the projected model reproduces s exactly."""
    rng = np.random.default_rng(4)
    d = 8
    # D picks coordinates 0, 1 (block 1) and 4, 5 (block 2); H keeps span(D) invariant
    hb = np.zeros((d, d))
    hb[:4, :4] = np.diag([1.0, 0.3, 0.0, 0.0])
    hb[4:, 4:] = np.diag([0.05, 0.002, 0.0, 0.0])
    hb[0, 4] = hb[4, 0] = 0.1  # cross-block coupling inside span(D)
    dd = np.zeros((1, d, 4))
    dd[0, 0, 0] = dd[0, 1, 1] = dd[0, 4, 2] = dd[0, 5, 3] = 1.0
    c = np.array([[[0.7, -0.2], [0.1, 1.3]]])
    a = dd[0] @ h.build_a(c)[0] @ dd[0].T
    eta, beta = 0.6, 0.9
    th = dd[0] @ rng.standard_normal(4)
    m = dd[0] @ rng.standard_normal(4)
    s_true = []
    s0 = (dd[0].T @ (hb @ th))[None, None, :]
    b0 = (dd[0].T @ m)[None, None, :]
    for _ in range(5):
        g = hb @ th
        m = beta * m + (1 - beta) * g
        th = th - eta * (m + a @ g)
        s_true.append(dd[0].T @ (hb @ th))
    rr = np.swapaxes(dd, 1, 2) @ hb @ dd
    mm = np.eye(4)[None]
    # rollout with the model, compare the energy sum
    j_model, _ = h.model_rollout(c, s0, b0, rr, mm, eta, beta, 5)
    j_true = sum(float(s @ s) for s in s_true)
    assert math.isclose(j_model[0], j_true, rel_tol=1e-12)


def test_two_d_critical_damping_finishes_in_two_steps():
    """Source section 5 item 1 (2-D exact mode decay): with beta = 0, c = (l1 - l2) / (2 sqrt(l1 l2)) and
    eta = 2 / (l1 + l2), I - eta (I + A_c) H is nilpotent, so theta_2 = 0 for any start. This also fixes the sign
    convention delta_rot = -eta D A_C D^T g."""
    for kappa in (10.0, 1e4):
        l1, l2 = 1.0, 1.0 / kappa
        hh = np.diag([l1, l2])
        c = (l1 - l2) / (2 * math.sqrt(l1 * l2))
        a = h.build_a(np.array([[[c]]]))[0]
        eta = 2 / (l1 + l2)
        th = np.array([0.3, -1.7])
        for _ in range(2):
            g = hh @ th
            th = th - eta * (g + a @ g)
        assert np.abs(th).max() < 1e-9 * kappa


# ------------------------------------------------------------------ response fit and controller
def test_noise_free_probes_recover_projected_hessian():
    rng = np.random.default_rng(5)
    n, r = 4, 2
    a = rng.standard_normal((n, 4, 4))
    rtrue = a @ np.swapaxes(a, 1, 2)
    q = rng.standard_normal((n, 4, 8 * r))
    u = 1e-3 * q / np.linalg.norm(q, axis=1, keepdims=True)
    y = rtrue @ u
    rr, ok, err, cond = h.fit_response(u, y, r)
    assert ok.all() and (err < 1e-2).all() and (cond < h.COND_MAX).all()
    np.testing.assert_allclose(rr, rtrue, rtol=5e-3, atol=5e-3 * np.abs(rtrue).max())


def test_noisy_probes_are_rejected():
    rng = np.random.default_rng(6)
    n, r = 4, 2
    rtrue = np.broadcast_to(np.diag([1e-4, 2e-4, 3e-4, 1e-3]), (n, 4, 4))
    q = rng.standard_normal((n, 4, 8 * r))
    u = 1e-3 * q / np.linalg.norm(q, axis=1, keepdims=True)
    y = rtrue @ u + 1e-3 * rng.standard_normal((n, 4, 8 * r))
    _, ok, err, _ = h.fit_response(u, y, r)
    assert (~ok).all() and (err > h.VAL_ERR_MAX).all()


def _slow_fast_states(rng, n=2, k=48):
    # projected subspace: block 1 holds a slow mode, block 2 its fast partner (phi = 0 coordinates)
    rr = np.broadcast_to(np.diag([1e-3, 2e-3, 0.5, 0.8]), (n, 4, 4)).copy()
    s = rng.standard_normal((n, k, 4)) * np.array([1e-2, 1e-2, 1e-6, 1e-6])
    b = s.copy()
    return rr, s, b


def test_controller_accepts_and_respects_cmax():
    rng = np.random.default_rng(7)
    rr, s, b = _slow_fast_states(rng)
    cmax = 5.0
    c, acc, reason, diag = h.fit_controller(
        s[:, :36], b[:, :36], s[:, 36:], b[:, 36:], rr, 1.0, 0.9, cmax, rng, 512
    )
    assert acc.all() and (reason == 0).all()
    assert (np.linalg.norm(c, ord=2, axis=(1, 2)) <= cmax + 1e-9).all()
    assert (diag["pred_gain"] >= h.IMPROVE_MIN).all()


def test_controller_rejects_when_gain_is_small():
    rng = np.random.default_rng(8)
    rr, s, b = _slow_fast_states(rng)
    c, acc, reason, _ = h.fit_controller(
        s[:, :36], b[:, :36], s[:, 36:], b[:, 36:], rr, 1.0, 0.9, 1e-3, rng, 8
    )
    assert (~acc).all() and (reason == 3).all() and np.abs(c).max() == 0


def test_negative_curvature_is_rejected():
    rng = np.random.default_rng(9)
    rr, s, b = _slow_fast_states(rng)
    rr[:, 2, 2] = -0.5
    _, acc, reason, _ = h.fit_controller(
        s[:, :36], b[:, :36], s[:, 36:], b[:, 36:], rr, 1.0, 0.9, 5.0, rng, 64
    )
    assert (~acc).all() and (reason == 2).all()


# ------------------------------------------------------------------ simulation
def _small_cell(sigma=0.0, d=16, kappa=1e3, phi=math.pi / 4, eta=1.0):
    hh, th0, _, _ = h.instances(d, kappa, phi, first=0, n=3)
    seeds = {"noise": [1, 2], "probe": [1, 3], "rand": [1, 4], "cinit": [1, 5]}
    return hh, th0, {"eta": eta, "sigma": sigma, "seeds": seeds}


def test_base_matches_explicit_recurrence():
    hh, th0, kw = _small_cell(sigma=1e-3)
    res = h.simulate(hh, th0, beta=0.8, mode="base", **kw)
    noise = np.random.default_rng(kw["seeds"]["noise"])
    th, m = th0.copy(), np.zeros_like(th0)
    for _ in range(h.T_MAX):
        g = np.einsum("nij,nj->ni", hh, th) + 1e-3 * noise.standard_normal(th.shape)
        m = 0.8 * m + 0.2 * g
        th = th - 1.0 * m
    rel = (
        0.5
        * np.einsum("ni,nij,nj->n", th, hh, th)
        / (0.5 * np.einsum("ni,nij,nj->n", th0, hh, th0))
    )
    np.testing.assert_allclose(res["log10_final"], np.log10(np.maximum(rel, h.FREEZE)), rtol=1e-9)


@pytest.mark.parametrize("sigma", [0.0, 1e-2])
def test_probes_do_not_move_the_trajectory(sigma):
    """est with every controller rejected (tiny cmax) follows the base run exactly: probes restore the state and
    training noise is shared by the arms."""
    hh, th0, kw = _small_cell(sigma=sigma)
    base = h.simulate(hh, th0, beta=h.BETA_BASE, mode="base", **kw)
    est = h.simulate(hh, th0, beta=h.BETA_BASE, mode="est", cmax=1e-9, horizon=8, **kw)
    assert all(not c["accepted"].any() for c in est["cycles"])
    np.testing.assert_array_equal(base["t_hit"], est["t_hit"])
    np.testing.assert_allclose(base["log10_final"], est["log10_final"], rtol=0, atol=0)
    assert (est["evals_total"] > base["evals_total"]).all()  # probes are counted


def test_rms_without_reference_rotation_is_base():
    hh, th0, kw = _small_cell(sigma=1e-3)
    base = h.simulate(hh, th0, beta=h.BETA_BASE, mode="base", **kw)
    ref = {"rot_on": np.zeros((h.T_MAX, 3), bool), "upd_norm": np.zeros((h.T_MAX, 3))}
    rms = h.simulate(hh, th0, beta=h.BETA_BASE, mode="rms", ref=ref, **kw)
    np.testing.assert_allclose(base["log10_final"], rms["log10_final"], rtol=0, atol=0)


def test_rms_matches_the_reference_update_norm_on_rotating_steps():
    """RV-0016#F1: on every step where the reference rotated, the control moves exactly as far as the reference
    did (along its own -m direction), even after the two trajectories have separated."""
    hh, th0, kw = _small_cell(kappa=1e4)
    est = h.simulate(hh, th0, beta=h.BETA_BASE, mode="est", cmax=5.0, rot_cap=1e9, **kw)
    rms = h.simulate(hh, th0, beta=h.BETA_BASE, mode="rms", ref=est, **kw)
    on = est["rot_on"]
    assert on.sum() > 1000  # at least one active control segment
    np.testing.assert_allclose(rms["upd_norm"][on], est["upd_norm"][on], rtol=1e-12)
    assert np.abs(rms["log10_final"] - est["log10_final"]).max() > 1e-3  # trajectories differ


def test_rms_ratio_scales_its_own_base_step_by_the_reference_factor():
    """Secondary control: on the reference's rotating steps the update is this run's own momentum step times the
    reference's total/base norm factor; elsewhere the plain momentum step."""
    hh, th0, kw = _small_cell(kappa=1e4)
    est = h.simulate(hh, th0, beta=h.BETA_BASE, mode="est", cmax=5.0, rot_cap=1e9, **kw)
    rr = h.simulate(hh, th0, beta=h.BETA_BASE, mode="rms_ratio", ref=est, **kw)
    on = est["rot_on"]
    assert on.sum() > 1000
    fac = est["upd_norm"][on] / est["base_norm"][on]
    assert (fac > 0).all() and np.median(fac) > 1.0  # the rotation may partly cancel the base step
    np.testing.assert_allclose(rr["upd_norm"][on], fac * rr["base_norm"][on], rtol=1e-10)
    np.testing.assert_allclose(rr["upd_norm"][~on], rr["base_norm"][~on], rtol=1e-12)
    assert np.abs(rr["upd_norm"][on] - est["upd_norm"][on]).max() > 1e-6  # not the absolute match


def test_len_gain_counts_only_steps_before_the_endpoint():
    """Mechanism (b) input: sum ||delta|| / sum ||plain momentum step|| over the steps up to the target."""
    hh, th0, kw = _small_cell(kappa=1e4)
    est = h.simulate(hh, th0, beta=h.BETA_BASE, mode="est", cmax=5.0, rot_cap=1e9, **kw)
    base = h.simulate(hh, th0, beta=h.BETA_BASE, mode="base", **kw)
    np.testing.assert_allclose(base["len_gain"], 1.0, rtol=1e-12)
    end = np.where(est["t_hit"] > 0, est["t_hit"], h.T_MAX)
    for i in range(3):
        u, b = est["upd_norm"][: end[i], i], est["base_norm"][: end[i], i]
        np.testing.assert_allclose(est["len_gain"][i], u.sum() / b.sum(), rtol=1e-10)
    assert np.median(est["len_gain"]) > h.NORM_GAIN_MIN
    # kappa = 10: every instance reaches the target before the first control segment -> no enlargement
    hh, th0, kw = _small_cell(kappa=10.0)
    early = h.simulate(hh, th0, beta=h.BETA_BASE, mode="est", cmax=5.0, rot_cap=1e9, **kw)
    assert (early["t_hit"] > 0).all() and (
        early["t_hit"] < h.cycle_starts(h.RANK)[0] + h.W_PER_RANK * h.RANK
    ).all()
    np.testing.assert_allclose(early["len_gain"], 1.0, rtol=1e-12)


def test_exact_and_est_agree_without_noise_and_rand_matches_norms():
    hh, th0, kw = _small_cell(kappa=1e4)
    est = h.simulate(hh, th0, beta=h.BETA_BASE, mode="est", cmax=5.0, rot_cap=1e9, **kw)
    exact = h.simulate(hh, th0, beta=h.BETA_BASE, mode="exact", cmax=5.0, rot_cap=1e9, **kw)
    assert any(c["accepted"].any() for c in est["cycles"])
    for ce, cx in zip(est["cycles"], exact["cycles"], strict=True):
        assert (ce["r_err"] < 0.05).all()  # ridge bias only (threshold 0.25)
        np.testing.assert_array_equal(ce["accepted"], cx["accepted"])
    np.testing.assert_allclose(est["log10_final"], exact["log10_final"], rtol=0.05)
    rand = h.simulate(hh, th0, beta=h.BETA_BASE, mode="rand", cmax=5.0, rot_cap=1e9, ref=est, **kw)
    for ce, cr in zip(est["cycles"], rand["cycles"], strict=True):
        np.testing.assert_array_equal(ce["accepted"], cr["accepted"])
        np.testing.assert_allclose(cr["c_fro"], ce["c_fro"], rtol=1e-12)


def test_rotation_cap_limits_rotation_norm():
    hh, th0, kw = _small_cell(kappa=1e4)
    est = h.simulate(hh, th0, beta=h.BETA_BASE, mode="est", cmax=5.0, rot_cap=0.1, **kw)
    ok = np.isfinite(est["rot_rel"])
    assert ok.any() and (est["rot_rel"][ok] <= 0.1 + 1e-9).all()


def test_cycle_schedule_fits_the_run():
    for r in (1, 2):
        w = h.W_PER_RANK * r
        starts = h.cycle_starts(r)
        assert starts[0] == h.WARMUP and all(s + 2 * w <= h.T_MAX for s in starts)
        assert starts[-1] + 4 * w > h.T_MAX  # no further complete cycle fits


# ------------------------------------------------------------------ decision rule
def _r(t, logf):
    return {"t_hit": np.array(t, float), "log10_final": np.array(logf, float)}


def test_paired_speedup_rules():
    x = _r([100, 100, 400, -1, -1, -1], [-9, -9, -9, -2, -2, 3])
    y = _r([200, -1, 200, -1, 400, -1], [-9, -2, -9, -1, -9, -1])
    s = h.paired_speedup(x, y)
    assert s[0] == 2.0  # both reach: time ratio
    assert math.isclose(s[1], h.P_STAR / (2 * math.log(10)))  # only x reaches: P* / P_y
    assert s[2] == 0.5
    assert math.isclose(s[3], 2.0)  # neither: progress ratio
    assert math.isclose(s[4], 2 * math.log(10) / h.P_STAR)  # only y reaches
    assert s[5] == 0.0  # x diverged, y progressed


def _cell(
    kappa,
    d,
    eta=1.0,
    sigma=0.0,
    est_pass=True,
    exact_pass=True,
    s_ex=1.0,
    rms=1.3,
    none=1.5,
    acc=1.0,
    lg=1.5,
):
    def c(S):
        return {"S": S, "wins": 20 if S > 1 else 0}

    return {
        "kappa": kappa, "d": d, "eta": eta, "sigma": sigma, "est_pass": est_pass, "exact_pass": exact_pass,
        "cmp": {"est:exact": c(s_ex), "est:rms": c(rms), "rms:est": c(1.0 / rms), "est:mom_b0.9": c(none)},
        "accept": {"est": {"accept_rate": acc}},
        "arms": {"est": {"len_gain_median": lg}},
    }  # fmt: skip


def test_gates_status_mapping():
    det = [_cell(1e3, 16), _cell(1e4, 64)]
    noise_ok = [_cell(1e3, 16, sigma=1e-3), _cell(1e4, 16, sigma=1e-3)]
    assert h.gates(det + noise_ok)["status_by_rule"] == "supported"
    # (a): exact passes, est does not and trails exact, in two kappas
    noise_a = [_cell(k, 16, sigma=1e-3, est_pass=False, s_ex=0.7) for k in (1e3, 1e4)]
    g = h.gates(det + noise_a)
    assert g["status_by_rule"] == "challenged" and g["why"].startswith("(a)")
    # noise kills exact as well: not a stop mechanism -> inconclusive
    noise_both = [_cell(k, 16, sigma=1e-3, est_pass=False, exact_pass=False) for k in (1e3, 1e4)]
    g = h.gates(det + noise_both)
    assert g["status_by_rule"] == "inconclusive" and "noise-free only" in g["why"]
    # (b) shown positively: the rotation lengthened est's updates and matched RMS was faster, in two kappas
    det_b = [_cell(k, 16, est_pass=False, exact_pass=False, rms=0.8) for k in (1e3, 1e4)]
    g = h.gates(det_b + noise_both)
    assert g["status_by_rule"] == "challenged" and g["why"].startswith("(b)")
    assert g["mechanism_b"]["kappas"] == [1e3, 1e4]
    # matched RMS within the close margin also reproduces the acceleration
    det_b2 = [_cell(k, 16, est_pass=False, exact_pass=False, rms=1.05) for k in (1e3, 1e4)]
    assert h.gates(det_b2 + noise_both)["status_by_rule"] == "challenged"
    # RV-0016#F2 recheck: est beats matched RMS decisively (1.30) but misses the base threshold (1.09):
    # no (b); the base comparison is reported separately
    det_r = [
        _cell(k, 16, est_pass=False, exact_pass=False, rms=1.30, none=1.09) for k in (1e3, 1e4)
    ]
    noise_r = [
        _cell(k, 16, sigma=1e-3, est_pass=False, exact_pass=False, none=1.09) for k in (1e3, 1e4)
    ]
    g = h.gates(det_r + noise_r)
    assert g["status_by_rule"] == "inconclusive" and not g["mechanism_b"]["shown"]
    assert g["mechanism_b"]["est_better_than_rms_kappas"] == [1e3, 1e4]
    assert g["mechanism_b"]["est_better_than_base_kappas"] == []
    # matched RMS faster, but the rotation did not lengthen the updates before the endpoint: no (b)
    det_n = [_cell(k, 16, est_pass=False, exact_pass=False, rms=0.8, lg=1.05) for k in (1e3, 1e4)]
    g = h.gates(det_n + noise_both)
    assert g["status_by_rule"] == "inconclusive" and g["mechanism_b"]["kappas"] == []
    # shown in one kappa only: no (b)
    det_1 = [_cell(1e3, 16, est_pass=False, exact_pass=False, rms=0.8), _cell(1e4, 16, est_pass=False,
             exact_pass=False, rms=1.3)]  # fmt: skip
    assert h.gates(det_1 + noise_both)["status_by_rule"] == "inconclusive"
    # coverage rules of G1
    one_kappa = [_cell(1e4, 16), _cell(1e4, 64)]
    assert not h.gates(one_kappa + noise_ok)["G1"]["pass"]
    small_eta = [_cell(1e3, 16, eta=0.05), _cell(1e4, 64, eta=0.05)]
    assert not h.gates(small_eta + noise_ok)["G1"]["pass"]
    one_dim = [_cell(1e3, 16), _cell(1e4, 16)]
    assert not h.gates(one_dim + noise_ok)["G1"]["pass"]
    assert not h.gates([_cell(1e3, 2), _cell(1e4, 2)] + noise_ok)["G1"]["pass"]


def test_rank_key_uses_the_conventional_median():
    """RV-0016#F7: ten 100s and ten 120s (median 110) beat twenty 115s."""
    a = {"t_hit": np.array([100] * 10 + [120] * 10), "log10_final": np.zeros(20)}
    b = {"t_hit": np.array([115] * 20), "log10_final": np.zeros(20)}
    assert h.rank_key(a) < h.rank_key(b) and h.median_hit(a["t_hit"]) == 110.0
    c = {"t_hit": np.array([100] * 10 + [-1] * 10), "log10_final": np.zeros(20)}
    assert h.median_hit(c["t_hit"]) == np.inf  # fewer than 11 reached: censored median


def test_better_requires_speedup_and_wins():
    assert h.better({"S": 1.2, "wins": 15})
    assert not h.better({"S": 1.09, "wins": 20})
    assert not h.better({"S": 2.0, "wins": 14})


def test_common_probe_noise_cancels_in_the_pair():
    """A +- probe pair that shares its noise draw (fixed probe batch, the default) measures R exactly and passes
    the perturbation-scale check; independent draws (stress arm) fail both."""
    hh, th0, kw = _small_cell(sigma=1e-2, kappa=1e3)
    com = h.simulate(hh, th0, beta=h.BETA_BASE, mode="est", cmax=5.0, rot_cap=1e9, **kw)
    ind = h.simulate(
        hh, th0, beta=h.BETA_BASE, mode="est", cmax=5.0, rot_cap=1e9, probe_noise="indep", **kw
    )
    assert all((c["r_err"] < 0.05).all() for c in com["cycles"])
    assert all((c["lin_err"] < 1e-6).all() for c in com["cycles"])
    assert np.median(np.concatenate([c["r_err"] for c in ind["cycles"]])) > h.VAL_ERR_MAX
    assert np.median(np.concatenate([c["lin_err"] for c in ind["cycles"]])) > h.LIN_TOL
    assert all(set(np.unique(c["reason"])) <= {1, 6} for c in ind["cycles"])


def test_evaluation_accounting():
    """RV-0016#F6: executed evaluations = steps + executed probes (8r pairs + 2 scale pairs per cycle);
    scheduled drift checks of the control segments are counted separately."""
    hh, th0, kw = _small_cell(kappa=1e4)
    est = h.simulate(hh, th0, beta=h.BETA_BASE, mode="est", cmax=5.0, rot_cap=1e9, **kw)
    r = 2
    n_cyc = len(h.cycle_starts(r))
    per_cycle_exec = 2 * 8 * r + 2 * len(h.LIN_SCALES)
    np.testing.assert_array_equal(est["evals_total"], h.T_MAX + n_cyc * per_cycle_exec)
    np.testing.assert_array_equal(est["evals_sched_total"] - est["evals_total"], n_cyc * 2 * 8 * r)
    base = h.simulate(hh, th0, beta=h.BETA_BASE, mode="base", **kw)
    np.testing.assert_array_equal(base["evals_sched_total"], h.T_MAX)
    np.testing.assert_allclose(base["log10_at_budget"], base["log10_final"])
    assert (
        est["log10_at_budget"] >= est["log10_final"] - 1e-12
    ).all()  # budget reached before the last step


def test_validation_gain_includes_the_fitted_penalty():
    """RV-0016#F4: the reported held-out gain is that of the fitted objective (rollout energy + gamma ||C||^2)."""
    rng = np.random.default_rng(7)
    rr, s, b = _slow_fast_states(rng)
    c, acc, _, diag = h.fit_controller(
        s[:, :36], b[:, :36], s[:, 36:], b[:, 36:], rr, 1.0, 0.9, 5.0, rng, 512
    )
    assert acc.all()
    w = np.linalg.eigvalsh(rr)
    mm = np.linalg.inv(rr + (h.MU_FRAC * np.abs(w).mean(1))[:, None, None] * np.eye(4))
    j0, _ = h.model_rollout(np.zeros_like(c), s[:, 36:], b[:, 36:], rr, mm, 1.0, 0.9, 512)
    j1, _ = h.model_rollout(c, s[:, 36:], b[:, 36:], rr, mm, 1.0, 0.9, 512)
    unpenalised = 1 - j1 / j0
    assert (diag["pred_gain"] < unpenalised).all()


def test_divergence_is_recorded_not_propagated():
    """A run that blows up is parked with L/L0 = DIVERGE; the other instances of the batch are unaffected."""
    hh, th0, kw = _small_cell(sigma=0.0, kappa=100.0, eta=1.0)
    base = h.simulate(hh, th0, beta=0.0, mode="base", **kw)
    hh_bad = hh.copy()
    hh_bad[1] = -hh_bad[1]  # negative definite: gradient steps diverge
    res = h.simulate(hh_bad, th0, beta=0.0, mode="base", **kw)
    assert res["diverged"][1] == 1.0 and res["log10_final"][1] == math.log10(h.DIVERGE)
    np.testing.assert_allclose(
        res["log10_final"][[0, 2]], base["log10_final"][[0, 2]], rtol=0, atol=0
    )
    assert (
        h.paired_speedup(_r([-1] * 3, base["log10_final"]), _r([-1] * 3, res["log10_final"]))[1]
        == np.inf
    )
