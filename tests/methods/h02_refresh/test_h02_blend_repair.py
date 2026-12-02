"""Arm S blends d = (1 - a) P_old m + a P_new m (hand computation, a = j/4, j = 1..4, then normal);
QR repair converges to the eigh preconditioner on a fixed SPD factor, ``qr_basis`` holds lam."""

import h02_helpers as H
import pytest
import torch
from h02_helpers import DEVICES

from physopt.methods.h02_refresh.shampoo import (
    ScheduledShampoo,
    block_grid,
    eigh_descending,
    root_inverse_from_eigens,
)

# ---- S ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_s_blend_equals_the_hand_computation_for_j_1_to_5(device):
    shape, bs, lr, K, q = (6, 10), 8, 0.1, 8, 4
    grid = block_grid(shape, bs)  # (6 x 8), (6 x 2)
    p = H.make_params([shape], device=device)
    opt = ScheduledShampoo(p, **H.cfg(arm="S", K=K, q=q, lr=lr, weight_decay=0.0, block_size=bs))
    old = new = None
    for t in range(14):
        H.feed(p, t, [shape])
        before = p[0].detach().clone()
        opt.step()
        applied = (before - p[0].detach()) / lr  # the scaled direction d that was applied
        st = opt.state[p[0]]
        if t == K:  # the event step: a blend starts, the stored ones are the new ones
            old = [(a.clone(), b.clone()) for a, b in zip(st["PL_old"], st["PR_old"])]
            new = [(a.clone(), b.clone()) for a, b in zip(st["PL"], st["PR"])]
            assert st["blend_j"] == 1
        if t < K:
            continue
        j = t - K + 1
        for i, (r0, r1, c0, c1) in enumerate(grid):
            m = st["exp_avg"][r0:r1, c0:c1]
            d_new = (new[i][0] @ m) @ new[i][1]
            d_old = (old[i][0] @ m) @ old[i][1]
            alpha = min(1.0, j / q)
            want = d_new if alpha >= 1 else (1 - alpha) * d_old + alpha * d_new
            want = want * (m.shape[0] * m.shape[1]) ** 0.25  # spectral scale, p_root_inv = 4
            # ``applied`` is read back from p in FP32, (before - after) / lr, so it cannot resolve better than about
            # one ulp of |p| over lr (here 4e-6 to 6e-6; the GH200 gate of E-0017 missed atol 2e-6 at 2.4e-6).
            # A wrong blend (alpha one step off) differs by about 1, far above this.
            readback = torch.finfo(torch.float32).eps * float(before[r0:r1, c0:c1].abs().max()) / lr
            torch.testing.assert_close(applied[r0:r1, c0:c1], want, rtol=2e-5, atol=2e-6 + readback)
        if j < q:  # blending: old factors held, bytes counted
            assert st["blend_j"] == j and len(st["PL_old"]) == len(grid)
            assert opt.counters.old_p_bytes == sum(x.numel() * 4 for pair in old for x in pair) > 0
        else:  # j = 4 is alpha = 1 (the new one alone) and the old factors are dropped; j = 5 normal
            assert st["blend_j"] == 0 and st["PL_old"] == [] and st["PR_old"] == []
            assert opt.counters.old_p_bytes == 0
    assert opt.counters.old_p_bytes_peak > 0


def test_s_equals_f_until_the_first_event_after_step_zero_and_differs_during_the_blend():
    shapes = H.SHAPES
    pf, ps = H.make_params(shapes), H.make_params(shapes)
    f = ScheduledShampoo(pf, **H.cfg(arm="F", K=8))
    s = ScheduledShampoo(ps, **H.cfg(arm="S", K=8))
    for t in range(8):  # steps 0 .. 7: no old preconditioner exists at step 0, so no blend
        H.feed(pf, t, shapes)
        H.feed(ps, t, shapes)
        f.step()
        s.step()
        assert all(torch.equal(a, b) for a, b in zip(pf, ps)), t
    H.feed(pf, 8, shapes)
    H.feed(ps, 8, shapes)
    f.step()
    s.step()  # step 8: an event, a = 1/4
    assert not all(torch.equal(a, b) for a, b in zip(pf, ps))


def test_non_s_arms_never_hold_old_preconditioners():
    p = H.make_params(H.SHAPES)
    opt = ScheduledShampoo(p, **H.cfg(arm="F", K=3))
    H.run(opt, p, 10, H.SHAPES)
    assert opt.counters.old_p_bytes == 0 and opt.counters.old_p_bytes_peak == 0
    assert all(st["PL_old"] == [] and st["blend_j"] == 0 for st in opt.state.values())


def test_s_with_q_1_is_f():
    shapes = H.SHAPES
    pf, ps = H.make_params(shapes), H.make_params(shapes)
    f = ScheduledShampoo(pf, **H.cfg(arm="F", K=4))
    s = ScheduledShampoo(ps, **H.cfg(arm="S", K=4, q=1))
    for t in range(12):
        H.feed(pf, t, shapes)
        H.feed(ps, t, shapes)
        f.step()
        s.step()
    assert all(torch.equal(a, b) for a, b in zip(pf, ps))


# ---- QR repair ---------------------------------------------------------------------------------
def _spd_gradient(n=8, seed=0):
    """G = U diag(sigma) V^T with well separated sigma, so L = G G^T has distinct eigenvalues."""
    g = torch.Generator().manual_seed(seed)
    u, _ = torch.linalg.qr(torch.randn(n, n, generator=g))
    v, _ = torch.linalg.qr(torch.randn(n, n, generator=g))
    sigma = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05])[:n]
    return u @ torch.diag(sigma) @ v.T


def _rotate(q, angle, seed):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(*q.shape, generator=g)
    a = angle * (a - a.T) / 2  # skew-symmetric
    return q @ torch.linalg.matrix_exp(a)


def _p_eigh(L, p_root_inv=4, eps=1e-8):
    lam, vec, _ = eigh_descending(L)
    return root_inverse_from_eigens(lam, vec, p_root_inv, eps)


def _rel(a, b):
    return float((a - b).norm() / b.norm())


def test_qr_full_converges_to_the_eigh_preconditioner_on_a_fixed_spd_factor():
    n = 8
    G = _spd_gradient(n)
    p = [torch.nn.Parameter(torch.zeros(n, n))]
    # shampoo_beta = 0: L = G G^T and R = G^T G exactly, every step (a fixed SPD factor)
    opt = ScheduledShampoo(
        p, **H.cfg(arm="F", K=10_000, shampoo_beta=0.0, repair="qr_full", weight_decay=0.0)
    )
    p[0].grad = G.clone()
    opt.step()  # the event at step 0: exact eigh
    st = opt.state[p[0]]
    L = st["L"][0].clone()
    assert torch.allclose(L, G @ G.T, atol=1e-6)
    assert _rel(st["PL"][0], _p_eigh(L)) < 1e-6
    st["QL"][0] = _rotate(st["QL"][0], 0.3, 1)  # knock the basis away from the eigenbasis
    st["QR"][0] = _rotate(st["QR"][0], 0.3, 2)
    errs = []
    for _ in range(60):
        p[0].grad = G.clone()
        opt.step()
        errs.append(_rel(st["PL"][0], _p_eigh(L)))
        assert torch.allclose(st["QL"][0].T @ st["QL"][0], torch.eye(n), atol=1e-5)
    assert errs[-1] < 1e-4 and errs[-1] < 0.01 * errs[0]
    assert opt.counters.qr_matrices == 60 * 2 and opt.counters.event_steps == 1
    # lam follows the estimate diag(Q^T L Q), sorted descending
    lam = st["lamL"][0]
    assert (lam[:-1] >= lam[1:]).all()
    torch.testing.assert_close(lam, eigh_descending(L)[0], rtol=1e-3, atol=1e-6)


def test_qr_basis_holds_lam_while_qr_full_follows_it():
    n = 8
    G = _spd_gradient(n)
    out = {}
    for repair in ("qr_full", "qr_basis"):
        p = [torch.nn.Parameter(torch.zeros(n, n))]
        opt = ScheduledShampoo(
            p, **H.cfg(arm="F", K=10_000, shampoo_beta=0.0, repair=repair, weight_decay=0.0)
        )
        p[0].grad = G.clone()
        opt.step()
        st = opt.state[p[0]]
        lam0 = st["lamL"][0].clone()
        p0 = st["PL"][0].clone()
        for _ in range(60):
            p[0].grad = 2.0 * G  # same eigenbasis, eigenvalues x 4
            opt.step()
        L = st["L"][0].clone()
        out[repair] = (lam0, st["lamL"][0].clone(), p0, st["PL"][0].clone(), L)
    lam0, lam_full, p0, p_full, L = out["qr_full"]
    assert torch.allclose(L, 4 * (G @ G.T), atol=1e-5)
    # qr_full: eigenvalues moved to 4x, the preconditioner is the eigh one of the new factor
    torch.testing.assert_close(lam_full, 4 * lam0, rtol=2e-3, atol=1e-6)
    assert _rel(p_full, _p_eigh(L)) < 1e-4
    lam0b, lam_basis, p0b, p_basis, _ = out["qr_basis"]
    # qr_basis: lam is exactly the value of the last event, the basis converged; P is the old-lam one
    assert torch.equal(lam_basis, lam0b)
    assert _rel(p_basis, p0b) < 1e-3 and _rel(p_basis, _p_eigh(L)) > 0.1


def test_qr_basis_lam_is_bitwise_constant_between_events_and_refreshed_at_events():
    shapes = [(12, 12)]
    p = H.make_params(shapes)
    opt = ScheduledShampoo(p, **H.cfg(arm="F", K=5, repair="qr_basis"))
    lams, ps_ = [], []
    for t in range(12):
        H.feed(p, t, shapes)
        opt.step()
        st = opt.state[p[0]]
        lams.append((st["lamL"][0].clone(), st["lamR"][0].clone()))
        ps_.append(st["PL"][0].clone())
    for t in range(1, 12):
        same_lam = all(torch.equal(a, b) for a, b in zip(lams[t], lams[t - 1]))
        assert same_lam == (t % 5 != 0), t  # changes exactly at the events 5 and 10
        if t % 5 != 0:
            assert not torch.equal(ps_[t], ps_[t - 1])  # the basis moves, so P does


@pytest.mark.parametrize("device", DEVICES)
def test_repair_modes_run_and_differ_from_no_repair(device):
    shapes = [(16, 16), (24, 12)]
    results = {}
    for repair in ("none", "qr_full", "qr_basis"):
        p = H.make_params(shapes, device=device)
        opt = ScheduledShampoo(p, **H.cfg(arm="F", K=6, repair=repair, block_size=16))
        H.run(opt, p, 14, shapes)
        assert all(torch.isfinite(x).all() for x in p)
        results[repair] = [x.detach().clone() for x in p]
        assert opt.counters.repair_steps == (
            0 if repair == "none" else 14 - 3
        )  # events at 0, 6, 12
    assert not all(torch.equal(a, b) for a, b in zip(results["none"], results["qr_full"]))
    assert not all(torch.equal(a, b) for a, b in zip(results["qr_full"], results["qr_basis"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_batched_and_per_block_linear_algebra_agree_on_cuda():
    shapes = [(64, 64), (64, 64), (64, 96), (96, 64)]
    out = {}
    for batched in (True, False):
        p = H.make_params(shapes, device="cuda")
        opt = ScheduledShampoo(p, **H.cfg(arm="F", K=4, repair="qr_full", lr=0.001))
        opt.batched_linalg = batched
        H.run(opt, p, 9, shapes)
        out[batched] = [x.detach().clone() for x in p]
    for a, b in zip(out[True], out[False]):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
