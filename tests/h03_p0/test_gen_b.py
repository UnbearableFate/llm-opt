"""Semantic tests of generator B (docs/start/H03 § 4 P0 生成器 B, § 2.2)."""

from __future__ import annotations

import numpy as np
import pytest

from physopt.p0.h03 import core, gen_b
from physopt.p0.h03.gen_b import Cell


def C_(family="rep4x256", delta=0.0, sigma=1.0, rot=0.0, target="none"):
    return Cell(family, delta, sigma, rot, target)


# --------------------------------------------------------------------- design


def test_cells_and_predicted_set():
    cs = gen_b.cells()
    assert len(cs) == 84 and len(set(cs)) == 84
    pred = [c for c in cs if gen_b.predicted(c)]
    assert len(pred) == 6
    assert all(c.family == "rep4x256" and c.sigma == 1.0 and c.delta in (0.0, 0.01) for c in pred)
    assert {(c.rot, c.target) for c in pred} == {(0.0, "none"), (0.002, "curv"), (0.002, "noise")}


def test_lr_schedule():
    peak = 1e-2
    assert gen_b.lr_at(1, peak) == pytest.approx(peak / int(0.02 * gen_b.STEPS))
    assert gen_b.lr_at(int(0.02 * gen_b.STEPS), peak) == peak
    assert gen_b.lr_at(int(0.82 * gen_b.STEPS), peak) == peak
    assert gen_b.lr_at(gen_b.STEPS, peak) == pytest.approx(0.0, abs=1e-15)


# --------------------------------------------------------------------- problem


@pytest.mark.parametrize("family", list(gen_b.FAMILIES))
def test_gradient_is_the_loss_gradient_without_noise(family):
    p = gen_b.Problem(C_(family, sigma=0.0, rot=0.01, target="curv"), seed=3)
    W = np.random.default_rng(0).standard_normal((p.m, p.n))
    f = p.loss
    G_num = np.zeros_like(W)
    h = 1e-6
    for i in range(p.m):
        for j in range(min(p.n, 6)):
            E = np.zeros_like(W)
            E[i, j] = h
            G_num[i, j] = (f(W + E) - f(W - E)) / (2 * h)
    G = p.grad(W)  # evaluated before the rotation advances
    np.testing.assert_allclose(G[:, :6], G_num[:, :6], rtol=1e-5, atol=1e-6)


def test_noise_stream_is_common_across_arms_and_lrs():
    """The noise does not depend on the iterate: two copies of one (cell, seed) driven by different
    iterates see the same noise at every step."""
    c = C_("doc4x4", sigma=1.0, rot=0.002, target="noise")
    p1, p2 = gen_b.Problem(c, 5), gen_b.Problem(c, 5)
    rng = np.random.default_rng(0)

    def det(p, W):
        return p._HL() @ (W - p.Wstar) @ p.HR

    for _ in range(20):
        W1, W2 = rng.standard_normal((4, 4)), rng.standard_normal((4, 4))
        n1 = -det(p1, W1) + p1.grad(W1)
        n2 = -det(p2, W2) + p2.grad(W2)
        np.testing.assert_allclose(n1, n2, rtol=1e-12, atol=1e-12)


def _noise_cov(c: Cell, N=20000, seed=0):
    p = gen_b.Problem(c, seed)
    W = p.Wstar.copy()  # zero deterministic gradient
    xs = np.stack([p.grad(W) for _ in range(N)])
    return p, xs


def test_kronecker_noise_covariance_two_sided():
    p, xs = _noise_cov(C_("doc4x4", sigma=1.0), N=40000)
    vec = xs.reshape(len(xs), -1)
    emp = vec.T @ vec / len(xs)
    SL = p.Un @ np.diag(p.lam) @ p.Un.T
    SR = p.SR_half @ p.SR_half.T
    np.testing.assert_allclose(emp, np.kron(SL, SR), atol=0.03 * np.abs(np.kron(SL, SR)).max())


def test_het16_noise_keeps_the_factor_near_degenerate_but_not_the_coordinates():
    p, xs = _noise_cov(C_("rep4x256_het16", sigma=1.0), N=4000)
    # the left factor E[G G^T] / n is Un diag(lam) Un^T: the pair stays degenerate
    L = np.einsum("tij,tkj->ik", xs, xs) / (len(xs) * p.n)
    np.testing.assert_allclose(L, p.Un @ np.diag(p.lam) @ p.Un.T, atol=2e-3)
    # per coordinate in the noise eigenbasis, the pair alternates 16:1 / 1:16 across columns
    Y = np.einsum("ai,taj->tij", p.Un, xs)
    v = (Y**2).mean(axis=0)
    r_even = np.median(v[gen_b.PAIR, 0::2] / v[gen_b.PAIR + 1, 0::2])
    r_odd = np.median(v[gen_b.PAIR + 1, 1::2] / v[gen_b.PAIR, 1::2])
    assert r_even == pytest.approx(16, rel=0.15) and r_odd == pytest.approx(16, rel=0.15)


def test_rotation_target_moves_only_its_axes():
    for target, moving, fixed in (("curv", "Uc", "Un"), ("noise", "Un", "Uc")):
        p = gen_b.Problem(C_("doc4x4", rot=0.01, target=target), 0)
        a0, f0 = getattr(p, moving).copy(), getattr(p, fixed).copy()
        for _ in range(50):
            p.grad(p.Wstar)
        assert np.linalg.norm(getattr(p, moving) - a0) > 0.1
        np.testing.assert_array_equal(getattr(p, fixed), f0)
        assert core.orth_error(getattr(p, moving)) < 1e-10


# --------------------------------------------------------------------- optimizer


def _fixed_basis_grads(two_sided: bool, T=80, seed=0):
    """Gradients whose factors keep one eigenbasis (only signs may flip at a refresh), so every V
    handling must agree: two-sided G = U diag(s_t) V^T; one-sided G = U diag(s_t) O_t with O_t
    having orthonormal rows (G G^T = U diag(s_t^2) U^T)."""
    rng = np.random.default_rng(seed)
    U = gen_b.haar(rng, 4)
    n = 4 if two_sided else 16
    Vb = gen_b.haar(rng, n)
    scale = np.array([8.0, 4.0, 2.0, 1.0])
    out = []
    for _ in range(T):
        s = scale * (1 + 0.1 * rng.uniform(-1, 1, 4))  # ordering never changes
        if two_sided:
            out.append(U @ np.diag(s) @ Vb.T)
        else:
            O = np.linalg.qr(rng.standard_normal((n, 4)))[0].T
            out.append(U @ (s[:, None] * O))
    return out, n


@pytest.mark.parametrize("two_sided", [True, False])
def test_transport_matches_full_reference_when_the_basis_does_not_rotate(two_sided):
    grads, n = _fixed_basis_grads(two_sided)
    rng = np.random.default_rng(0)
    opts = {a: gen_b.Soap(a, 4, n, two_sided, rng) for a in ("transport", "full_ref", "align")}
    for G in grads:
        Us = {a: o.step(G) for a, o in opts.items()}
    Vt, Ve = opts["transport"].V_hat(), opts["full_ref"].V_hat()
    np.testing.assert_allclose(Vt, Ve, rtol=1e-9, atol=1e-12 * Vt.max())
    for a in ("full_ref", "align"):
        np.testing.assert_allclose(
            Us["transport"], Us[a], rtol=1e-6, atol=1e-9 * np.abs(Us[a]).max()
        )


def test_share_equals_align_when_no_cluster_forms():
    c = C_("doc4x4", delta=0.1, sigma=1.0)
    runs = {}
    for arm in ("align", "share", "share_w0.5", "share_random"):
        p = gen_b.Problem(c, 0)
        o = gen_b.Soap(arm, 4, 4, True, np.random.default_rng(1))
        W = np.zeros((4, 4))
        for t in range(1, 400):
            W = W - gen_b.lr_at(t, 1e-2) * o.step(p.grad(W))
        runs[arm] = (W, o)
    for arm in ("share", "share_w0.5", "share_random"):
        if max(runs[arm][1].trL.sizes()) == 1 and runs[arm][1].trL.n_merges == 0:
            np.testing.assert_allclose(runs[arm][0], runs["align"][0], rtol=0, atol=1e-12)


def test_share_is_basis_invariant_online_and_random_groups_keep_sizes():
    c = C_("rep4x256", delta=0.0, sigma=1.0)
    p = gen_b.Problem(c, 0)
    o = gen_b.Soap("share", 4, 256, False, np.random.default_rng(1))
    q = gen_b.Problem(c, 0)
    r = gen_b.Soap("share_random", 4, 256, False, np.random.default_rng(1))
    W = np.zeros((4, 256))
    Wr = np.zeros((4, 256))
    probes = []
    for t in range(1, 1200):
        W = W - gen_b.lr_at(t, 1e-2) * o.step(p.grad(W))
        Wr = Wr - gen_b.lr_at(t, 1e-2) * r.step(q.grad(Wr))
        if t > 400 and (t - 1) % 64 == 0 and o.trL.link[gen_b.PAIR]:
            s = o.probe_S(np.random.default_rng(t))
            if s is not None:
                probes.append(s)
        assert sorted(len(g) for g in r.groups_L) == sorted(r.trL.sizes())
    assert probes and max(probes) < 1e-10


def test_eo_like_refreshes_every_step_and_never_moves_V():
    c = C_("doc4x4", sigma=1.0)
    p = gen_b.Problem(c, 0)
    o = gen_b.Soap("eo_like", 4, 4, True, np.random.default_rng(0))
    W = np.zeros((4, 4))
    for t in range(1, 40):
        G = p.grad(W)
        V_before = o.V.copy()
        o.step(G)
        assert o.refreshed
        Y = o.QL.T @ G @ o.QR
        np.testing.assert_allclose(
            o.V, gen_b.BETA2 * V_before + (1 - gen_b.BETA2) * Y * Y, rtol=1e-12
        )


def test_run_one_is_deterministic_and_reports_divergence(monkeypatch):
    monkeypatch.setattr(gen_b, "STEPS", 300)
    job = (C_("doc4x4", sigma=0.1, rot=0.002, target="curv"), "share", 1e-2, 0, "tune")
    a, b = gen_b.run_one(job), gen_b.run_one(job)
    for k in ("E_final", "E_logmean", "S_probe_med", "jump_refresh_med"):
        assert a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k]))
    assert not a["diverged"]
    d = gen_b.run_one((C_("doc4x4", sigma=1.0), "transport", 1e5, 0, "tune"))
    assert d["diverged"] and np.isfinite(d["E_final"]) and d["E_final"] == pytest.approx(d["f0"])


# --------------------------------------------------------------------- statistics and decision


def test_paired_log_ratio():
    rng = np.random.default_rng(0)
    b = np.exp(np.random.default_rng(1).standard_normal(20))
    r = gen_b.paired_log_ratio(b, b, rng)
    assert r["gm_ratio"] == pytest.approx(1.0) and r["ci_lo"] == pytest.approx(1.0)
    r = gen_b.paired_log_ratio(0.5 * b, b, rng)
    assert r["gm_ratio"] == pytest.approx(0.5) and r["ci_hi"] == pytest.approx(0.5)
    assert gen_b.advantage(r)


def _synthetic_eval(factor_by_cell: dict, nan_cell: str | None = None):
    rows, lrs = [], {}
    rng = np.random.default_rng(0)
    for c in gen_b.cells():
        base = np.exp(rng.standard_normal(len(gen_b.EVAL_SEEDS)))
        for arm in gen_b.ARMS:
            lrs[(c.key, arm)] = 1e-2
            fac = factor_by_cell.get(c.key, 1.0) if arm == gen_b.PRIMARY else 1.0
            for i, s in enumerate(gen_b.EVAL_SEEDS):
                e = base[i] * fac * (1 + 0.001 * rng.standard_normal())
                if nan_cell == c.key and arm == "align" and i == 0:
                    e = float("nan")
                rows.append({
                    "cell": c.key, "arm": arm, "seed": s, "E_final": e, "E_logmean": 0.0,
                    "diverged": False, "jump_refresh_med": 1.0, "jump_other_med": 1.0,
                    "S_probe_med": float("nan"), "engaged_frac": 0.5,
                })  # fmt: skip
    return rows, lrs


def test_decision_rule():
    pred = [c.key for c in gen_b.cells() if gen_b.predicted(c)]
    rows, lrs = _synthetic_eval({k: 0.9 for k in pred[:4]})
    assert gen_b.analyse(rows, lrs)["decision"]["verdict_B"] == "online_advantage"
    rows, lrs = _synthetic_eval({k: 0.9 for k in pred[:1]})
    assert gen_b.analyse(rows, lrs)["decision"]["verdict_B"] == "no_online_advantage"
    rows, lrs = _synthetic_eval({k: 0.9 for k in pred[:3]})
    assert gen_b.analyse(rows, lrs)["decision"]["verdict_B"] == "mixed"
    # 0.97 is better but not by the pre-registered 5 %
    rows, lrs = _synthetic_eval({k: 0.97 for k in pred})
    assert gen_b.analyse(rows, lrs)["decision"]["verdict_B"] == "no_online_advantage"
    # an advantage outside the predicted cells does not count
    others = [c.key for c in gen_b.cells() if not gen_b.predicted(c)][:6]
    rows, lrs = _synthetic_eval({k: 0.5 for k in others})
    assert gen_b.analyse(rows, lrs)["decision"]["n_predicted_with_advantage"] == 0
    rows, lrs = _synthetic_eval({k: 0.9 for k in pred}, nan_cell=pred[0])
    assert gen_b.analyse(rows, lrs)["decision"]["verdict_B"] == "invalid"


def test_choose_lr_prefers_lowest_mean_log_loss_and_smaller_on_ties():
    rows = []
    for lr, e in ((1e-3, 2.0), (1e-2, 1.0), (1e-1, 1.0)):
        for s in gen_b.TUNE_SEEDS:
            rows.append({"cell": "x", "arm": "a", "lr": lr, "E_final": e})
    assert gen_b.choose_lr(rows)[("x", "a")] == 1e-2


def test_summary_renders_from_an_analysis():
    pred = [c.key for c in gen_b.cells() if gen_b.predicted(c)]
    rows, lrs = _synthetic_eval({k: 0.9 for k in pred})
    res = gen_b.analyse(rows, lrs)
    prov = {"commit": "x", "dirty": False, "wall_seconds": 1.0, "cpu_seconds": 2.0, "n_runs": 3}
    md = gen_b.render_md(res, prov)
    assert "verdict_B: online_advantage" in md and md.count("\n| rep4x256|") >= 39


def test_driver_end_to_end_on_one_cell(tmp_path, monkeypatch):
    monkeypatch.setattr(gen_b, "STEPS", 300)
    monkeypatch.setattr(gen_b, "LRS", (1e-2, 3e-2))
    monkeypatch.setattr(gen_b, "TUNE_SEEDS", (1000,))
    monkeypatch.setattr(gen_b, "EVAL_SEEDS", (0, 1))
    c = C_("rep4x256", sigma=1.0)
    gen_b.run(tmp_path, workers=2, cell_filter=[c])
    lines = (tmp_path / "runs.csv").read_text().splitlines()
    assert len(lines) == 1 + len(gen_b.ARMS) * (2 * 1 + 2)
    assert (tmp_path / "provenance.json").exists()
