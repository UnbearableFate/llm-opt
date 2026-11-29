"""Semantic tests of the H03-P0 core (docs/start/H03 § 2 and § 6 items 1-2), FP64."""

from __future__ import annotations

import numpy as np
import pytest

from physopt.p0.h03 import core


def haar(rng, d):
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    return Q * np.sign(np.diag(R))


def sample_second_moment(rng, m, n, N=64):
    """Samples G_s (non-isotropic, correlated) and C = mean vec(G) vec(G)^T (row-major vec)."""
    A = rng.standard_normal((m * n, m * n)) / np.sqrt(m * n)
    Gs = np.stack([(A @ rng.standard_normal(m * n)).reshape(m, n) for _ in range(N)])
    vec = Gs.reshape(N, -1)
    return Gs, vec.T @ vec / N


# --------------------------------------------------------------------- § 6.1: exact vs diagonal transport


def test_exact_diag_equals_second_moment_of_projected_samples():
    rng = np.random.default_rng(0)
    m, n = 4, 5
    Gs, C = sample_second_moment(rng, m, n)
    QL, QR = haar(rng, m), haar(rng, n)
    Y2 = np.mean([(QL.T @ G @ QR) ** 2 for G in Gs], axis=0)
    np.testing.assert_allclose(core.exact_diag(C, QL, QR), Y2, rtol=1e-12, atol=1e-14)


def test_full_transport_KCK_matches_samples():
    rng = np.random.default_rng(1)
    m, n = 4, 3
    Ys, C_old = sample_second_moment(rng, m, n)  # samples of Y_old and their full second moment
    TL, TR = haar(rng, m), haar(rng, n)
    vec_new = np.stack([(TL @ Y @ TR).reshape(-1) for Y in Ys])
    C_new = vec_new.T @ vec_new / len(Ys)
    np.testing.assert_allclose(
        core.exact_transport_full(C_old, TL, TR), C_new, rtol=1e-11, atol=1e-13
    )


def test_diag_transport_is_exact_without_cross_correlation_and_not_with_it():
    rng = np.random.default_rng(2)
    m, n = 4, 4
    TL, TR = haar(rng, m), haar(rng, n)
    I_m, I_n = np.eye(m), np.eye(n)
    V = rng.uniform(0.1, 2.0, (m, n))
    # uncorrelated old-basis second moment: diag approx = exact
    C_diag = np.diag(V.reshape(-1))
    exact = np.diag(core.exact_transport_full(C_diag, TL, TR)).reshape(m, n)
    approx = core.transport_diag(V, I_m, TL.T, I_n, TR)  # T_L = TL, T_R = TR
    np.testing.assert_allclose(approx, exact, rtol=1e-12)
    # correlated: the diagonal approximation drops the cross terms; quantify the error
    _, C_corr = sample_second_moment(rng, m, n)
    V_corr = np.diag(C_corr).reshape(m, n)
    exact = np.diag(core.exact_transport_full(C_corr, TL, TR)).reshape(m, n)
    approx = core.transport_diag(V_corr, I_m, TL.T, I_n, TR)
    err = np.linalg.norm(approx - exact) / np.linalg.norm(exact)
    assert err > 1e-3
    # and the totals are equal (both transports preserve the trace of the second moment)
    assert approx.sum() == pytest.approx(exact.sum(), rel=1e-12)


def test_transport_composes_with_exact_diag_for_basis_change():
    """exact_diag in a new basis = exact diag transport of the old-basis full moment."""
    rng = np.random.default_rng(3)
    m, n = 4, 4
    _, C = sample_second_moment(rng, m, n)
    QLo, QRo, QLn, QRn = haar(rng, m), haar(rng, n), haar(rng, m), haar(rng, n)
    K_old = np.kron(QLo, QRo)
    C_old_basis = K_old.T @ C @ K_old
    TL, TR = core.transfer_left(QLn, QLo), core.transfer_right(QRn, QRo)
    via_T = np.diag(core.exact_transport_full(C_old_basis, TL, TR)).reshape(m, n)
    np.testing.assert_allclose(via_T, core.exact_diag(C, QLn, QRn), rtol=1e-11)


# --------------------------------------------------------------------- § 6.2: signs, permutations, rotations


def _state(rng, m=4, n=4):
    _, C = sample_second_moment(rng, m, n)
    M = rng.standard_normal((m, n))
    QL, QR = haar(rng, m), haar(rng, n)
    V = core.exact_diag(C, QL, QR)
    return C, M, QL, QR, V


def test_sign_flips_change_no_update():
    rng = np.random.default_rng(4)
    C, M, QL, QR, V = _state(rng)
    d0 = core.soap_direction(M, QL, QR, V)
    sL, sR = np.array([1, -1, -1, 1.0]), np.array([-1, 1, 1, -1.0])
    QLs, QRs = QL * sL, QR * sR
    for Vs in (V, core.transport_diag(V, QL, QLs, QR, QRs), core.exact_diag(C, QLs, QRs)):
        np.testing.assert_allclose(core.soap_direction(M, QLs, QRs, Vs), d0, rtol=1e-12, atol=1e-13)


def test_permutation_needs_transport():
    rng = np.random.default_rng(5)
    _, M, QL, QR, V = _state(rng)
    d0 = core.soap_direction(M, QL, QR, V)
    p = np.array([1, 0, 3, 2])
    QLp = QL[:, p]
    Vt = core.transport_diag(V, QL, QLp, QR, QR)
    np.testing.assert_allclose(core.soap_direction(M, QLp, QR, Vt), d0, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(Vt, V[p], rtol=1e-12)
    # no transport: V rows stay at their old positions -> a different update
    assert core.rel_diff(core.soap_direction(M, QLp, QR, V), d0) > 1e-3


@pytest.mark.parametrize("omega", [1.0])
def test_sharing_is_invariant_to_rotation_inside_two_sided_clusters(omega):
    rng = np.random.default_rng(6)
    m, n = 6, 5
    _, C = sample_second_moment(rng, m, n)
    M = rng.standard_normal((m, n))
    QL, QR = haar(rng, m), haar(rng, n)
    gL = [np.array([0]), np.array([1, 2, 3]), np.array([4, 5])]
    gR = [np.array([0, 1]), np.array([2]), np.array([3, 4])]
    AL, AR = core.averaging_matrix(gL, m), core.averaging_matrix(gR, n)
    V = core.exact_diag(C, QL, QR)
    d0 = core.soap_direction(M, QL, QR, core.shared_V(V, AL, AR, omega))
    # rotate inside every multi-member cluster on both sides
    QL2, QR2 = QL.copy(), QR.copy()
    for g in gL:
        QL2[:, g] = QL[:, g] @ haar(rng, len(g))
    for g in gR:
        QR2[:, g] = QR[:, g] @ haar(rng, len(g))
    for V2 in (
        core.transport_diag(V, QL, QL2, QR, QR2),  # diagonal-approximation transport
        core.exact_diag(C, QL2, QR2),  # exact
        V,  # no transport at all
    ):
        d2 = core.soap_direction(M, QL2, QR2, core.shared_V(V2, AL, AR, omega))
        assert core.rel_diff(d2, d0) < 1e-12
    # without sharing the update does change
    d_noshare = core.soap_direction(M, QL2, QR2, core.transport_diag(V, QL, QL2, QR, QR2))
    assert core.rel_diff(d_noshare, core.soap_direction(M, QL, QR, V)) > 1e-3


def test_group_mean_keeps_block_totals_and_base_V():
    rng = np.random.default_rng(7)
    V = rng.uniform(0.1, 3.0, (6, 5))
    V0 = V.copy()
    gL = [np.array([0, 1]), np.array([2]), np.array([3, 4, 5])]
    gR = [np.array([0, 1, 2]), np.array([3, 4])]
    AL, AR = core.averaging_matrix(gL, 6), core.averaging_matrix(gR, 5)
    for omega in (0.25, 0.5, 1.0):
        Vu = core.shared_V(V, AL, AR, omega)
        for a in gL:
            for b in gR:
                assert Vu[np.ix_(a, b)].sum() == pytest.approx(V[np.ix_(a, b)].sum(), rel=1e-13)
    Vu = core.shared_V(V, AL, AR, 1.0)
    for a in gL:
        for b in gR:
            assert np.ptp(Vu[np.ix_(a, b)]) < 1e-13
    np.testing.assert_array_equal(V, V0)  # base V is not overwritten


# --------------------------------------------------------------------- alignment


def test_alignment_undoes_a_rotation_inside_groups_and_signs():
    rng = np.random.default_rng(8)
    m = 6
    Q_old = haar(rng, m)
    groups = [np.array([0]), np.array([1, 2]), np.array([3, 4, 5])]
    Q_new = Q_old.copy()
    Q_new[:, 0] *= -1
    for g in groups[1:]:
        Q_new[:, g] = Q_old[:, g] @ haar(rng, len(g))
    Qa = core.align_to(Q_new, Q_old, groups)
    np.testing.assert_allclose(Qa, Q_old, atol=1e-12)
    assert core.orth_error(Qa) < 1e-12


def test_recon_residual_zero_for_eigenbasis_positive_for_illegal_rotation():
    rng = np.random.default_rng(9)
    U = haar(rng, 4)
    for delta, expect_zero in ((0.0, True), (1e-2, False)):
        F = U @ np.diag([100.0, 10.0, 1.0 + delta, 1.0]) @ U.T
        Q = U.copy()
        th = np.deg2rad(30)
        Q[:, [2, 3]] = U[:, [2, 3]] @ np.array(
            [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
        )
        r = core.recon_residual(F, Q)
        assert (r < 1e-13) if expect_zero else (r > 1e-6)


# --------------------------------------------------------------------- clusters


def test_relative_gaps_and_floor():
    w = np.array([100.0, 10.0, 1.01, 1.0, 1e-12, 0.0])
    F = np.diag(w)
    eps = core.eps_lambda(F)
    assert eps == pytest.approx(max(1e-8, 1e-6 * w.sum() / 6))
    a = core.relative_gaps(w, eps)
    np.testing.assert_allclose(a[:3], [0.9, (10 - 1.01) / 10, 0.01 / 1.01])
    assert core.across_floor(w, eps).tolist() == [False, False, False, True, False]
    groups = core.gap_groups(w, eps)
    assert [g.tolist() for g in groups] == [[0], [1], [2, 3], [4, 5]]


def test_cluster_size_cap():
    w = np.ones(10) * 3.0
    groups = core.gap_groups(w, core.eps_lambda(np.diag(w)))
    assert [len(g) for g in groups] == [8, 2]


def test_tracker_hysteresis_and_ramp():
    tr = core.ClusterTracker(d=4)
    eps = 1e-8
    close = np.array([100.0, 10.0, 1.01, 1.0])  # a = 0.0099 < 0.03
    mid = np.array([100.0, 10.0, 1.04, 1.0])  # a = 0.038: between tau_in and tau_out
    far = np.array([100.0, 10.0, 1.2, 1.0])  # a = 0.17 > 0.06
    tr.update(close, eps, step=144)
    assert tr.sizes() == [1, 1, 1, 1]  # one refresh is not enough
    tr.update(mid, eps, step=160)
    assert tr.sizes() == [1, 1, 1, 1]  # the run below tau_in was broken
    tr.update(close, eps, step=176)
    tr.update(close, eps, step=192)
    assert tr.sizes() == [1, 1, 2]
    np.testing.assert_allclose(tr.ramp(192)[2:], [0.0, 0.0])
    np.testing.assert_allclose(tr.ramp(193)[2:], [0.25, 0.25])
    np.testing.assert_allclose(tr.ramp(196)[2:], [1.0, 1.0])
    tr.update(mid, eps, step=208)
    tr.update(far, eps, step=224)
    assert tr.sizes() == [1, 1, 2]  # one refresh above tau_out is not enough
    tr.update(far, eps, step=240)
    assert tr.sizes() == [1, 1, 1, 1]
    assert (tr.n_merges, tr.n_splits) == (1, 1)


def test_no_sharing_before_step_128():
    tr = core.ClusterTracker(d=3)
    w = np.array([1.0, 1.0, 0.5])
    tr.update(w, 1e-8, step=16)
    tr.update(w, 1e-8, step=32)
    assert tr.sizes() == [2, 1]
    assert tr.ramp(100)[0] == 0.0
    assert tr.ramp(128)[0] == 0.0
    assert tr.ramp(130)[0] == pytest.approx(0.5)
    assert tr.ramp(132)[0] == 1.0


def test_block_omega():
    Om = core.block_omega(0.5, np.array([1.0, 0.25]), np.array([0.5, 1.0, 0.0]))
    np.testing.assert_allclose(Om, 0.5 * np.array([[0.5, 1.0, 0.0], [0.25, 0.25, 0.0]]))
