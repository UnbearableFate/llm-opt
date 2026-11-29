"""Semantic tests for H05-P0 (src/physopt/p0/h05): dynamics, oracle, estimator, arms, decision rule."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from physopt.p0.h05 import core as C
from physopt.p0.h05 import run as R


def cell(d=2, kappa=10.0, beta=0.9, etalam=0.05, sigma=0.0, eps=None, spectrum="loguniform"):
    T, t0 = R.horizon(kappa)
    return C.Cell(d, kappa, beta, etalam, sigma, T, t0, actuator_eps=eps, spectrum=spectrum)


def base_and_hist(c, n=3):
    inst = C.make_instances(c, list(range(n)))
    b = C.simulate(c, inst, C.Intervention("none"), record_hist=True)
    return inst, b


# ---------------------------------------------------------------- dynamics and oracle
def test_base_step_is_J():
    c = cell(d=16, kappa=100, beta=0.9, etalam=0.2)
    inst = C.make_instances(c, [0, 1])
    rng = np.random.default_rng(0)
    th, m = inst.theta0, rng.standard_normal(inst.theta0.shape)
    th2, m2 = C.base_step(th, m, inst, c, np.zeros_like(th))
    for j in range(2):
        z = np.concatenate([th[j] - inst.theta_star[j], m[j]])
        z2 = C.full_J(c, inst.H[j]) @ z
        assert np.allclose(z2, np.concatenate([th2[j] - inst.theta_star[j], m2[j]]))


def test_exact_modes_are_left_eigvecs_and_biorthogonal():
    c = cell(d=16, kappa=100, beta=0.9, etalam=0.2)
    inst = C.make_instances(c, [3])
    J = C.full_J(c, inst.H[0])
    for mu, lv, rv, _ in C.exact_modes(c, inst, 0):
        assert np.allclose(lv @ J, mu * lv, atol=1e-10)
        assert np.isclose(lv @ rv, 1.0)
        assert np.isclose(np.linalg.norm(lv), 1.0)


def test_target_block_is_slowest_real_in_window():
    c = cell(d=16, kappa=100, beta=0.9, etalam=0.2)
    lam = C.spectrum(c)
    k = C.target_block(c, lam)
    mus = [
        w.real
        for i, l in enumerate(lam)
        for w in C.block_eigs(l, c.eta, c.beta)[0]
        if abs(w.imag) < 1e-12 and C.WIN_LO < w.real < C.WIN_HI
    ]
    assert max(C.block_eigs(lam[k], c.eta, c.beta)[0].real) == pytest.approx(max(mus))


def test_exact_open_cancels_the_mode_and_prediction_matches():
    c = cell()
    inst, b = base_and_hist(c)
    th, m = b["hist_theta"], b["hist_m"]
    plans = [C.plan_exact(c, inst, j, th[j, -1], m[j, -1], C.VARIANTS) for j in range(3)]
    assert all(p["open"].executed for p in plans)
    assert all(not p["doc"].executed for p in plans)  # 10 % cap: predicted drop far below 0.5
    dm = np.stack([p["open"].dm for p in plans], 1)
    s = C.simulate(c, inst, C.Intervention("pulse", dm=dm))
    for j, p in enumerate(plans):
        lv = p["open"].diag["lv"]
        realised = 1 - abs(lv @ s["snap"][j]) / abs(lv @ b["snap"][j])
        assert realised == pytest.approx(
            p["open"].diag["pred_drop"], abs=1e-6
        )  # deterministic, linear


def test_beta0_is_uncontrollable():
    c = cell(beta=0.0, etalam=0.2)
    inst, b = base_and_hist(c, n=2)
    for j in range(2):
        pe = C.plan_exact(c, inst, j, b["hist_theta"][j, -1], b["hist_m"][j, -1], C.VARIANTS)
        assert pe["open"].reason == "uncontrollable" and pe["open"].diag["ctrl"] < 1e-12


def test_near_orthogonal_actuator_rejected_by_both_groups():
    c = cell(beta=0.9, etalam=0.2, eps=0.02)
    inst, b = base_and_hist(c)
    for j in range(3):
        P = inst.P[j]
        assert np.allclose(P @ P, P)  # a projector
        pe = C.plan_exact(c, inst, j, b["hist_theta"][j, -1], b["hist_m"][j, -1], C.VARIANTS)
        ps = C.plan_estimated(c, inst, j, b["hist_theta"][j], b["hist_m"][j], C.VARIANTS)
        assert not pe["open"].executed and not ps["open"].executed
        assert pe["open"].diag["ctrl"] < 0.05


def test_clip_steps_caps_each_step():
    u = np.array([[3.0, 4.0], [0.3, 0.4]])
    out = C.clip_steps(u, lambda v: v, 1.0)
    assert np.allclose(np.linalg.norm(out, axis=1), [1.0, 0.5])


# ---------------------------------------------------------------- estimator
def test_estimator_recovers_slow_mode_in_closed_2d_case():
    c = cell()
    inst, b = base_and_hist(c)
    for j in range(3):
        ps = C.plan_estimated(c, inst, j, b["hist_theta"][j], b["hist_m"][j], C.VARIANTS)
        dg = ps["open"].diag
        mt = R.true_match(c, inst, j, dg["w"], dg["w_lag"])
        assert mt[0] > 0.99 and dg["mu"] == pytest.approx(mt[1], abs=1e-3)
        z0 = np.concatenate([b["hist_theta"][j, -1] - inst.theta_star[j], b["hist_m"][j, -1]])
        assert dg["a_hat"] == pytest.approx(dg["w"] @ z0, rel=0.02)
        assert dg["prep_evals"] == C.K_SHADOW + 2 * (dg["rm"] + C.N_VAL_PROBES)


def test_estimator_reads_no_oracle_fields():
    c = cell(d=16, kappa=100, beta=0.9, etalam=0.2)
    inst, b = base_and_hist(c, n=1)
    p1 = C.plan_estimated(c, inst, 0, b["hist_theta"][0], b["hist_m"][0], C.VARIANTS)
    bad = copy.deepcopy(inst)
    bad.lam = np.full_like(bad.lam, np.nan)
    bad.Q = np.full_like(bad.Q, np.nan)
    bad.theta0 = np.full_like(bad.theta0, np.nan)
    p2 = C.plan_estimated(c, bad, 0, b["hist_theta"][0], b["hist_m"][0], C.VARIANTS)
    for v in C.VARIANTS:
        assert p1[v].reason == p2[v].reason
        assert np.array_equal(p1[v].dm, p2[v].dm)


def test_probe_response_equals_projected_J_column():
    c = cell()
    inst, b = base_and_hist(c, n=1)
    th, mm = b["hist_theta"][0][C.ADJ_SHIFT :], b["hist_m"][0][C.ADJ_SHIFT :]
    co = C.make_coords(th, mm, th[-1])
    J = C.full_J(c, inst.H[0])
    d = c.d
    for k in range(co.rm):
        dm = co.Qm[:, k] * co.sm[k]
        dz = J @ np.concatenate([np.zeros(d), dm])
        resp = np.concatenate([dz[:d] @ co.Qt / co.st, dz[d:] @ co.Qm / co.sm])

        def y(s, dm=dm):
            step = C.base_step_one(
                th[-1], mm[-1] + s * dm, inst.H[0], inst.theta_star[0], c, np.zeros(d)
            )
            return co.x(*step)

        assert np.allclose((y(1e-3) - y(-1e-3)) / 2e-3, resp, atol=1e-7)


def test_ar_design_and_companion():
    X = np.arange(12.0).reshape(6, 2)
    S, Y = C.ar_design(X, 2)
    assert np.array_equal(S[0], [2, 3, 0, 1]) and np.array_equal(Y[0], X[2]) and len(S) == 4
    A = np.arange(8.0).reshape(2, 4)
    J, b = C.companion(A, np.ones(2), 2)
    assert np.array_equal(J[:2], A) and np.array_equal(J[2:], [[1, 0, 0, 0], [0, 1, 0, 0]])
    assert np.array_equal(b, [1, 1, 0, 0])


# ---------------------------------------------------------------- arms and runner
def test_arms_are_paired_until_t0():
    c = cell(d=16, kappa=100, beta=0.9, etalam=0.2, sigma=1e-2)
    res = R.run_cell(c)
    by = {}
    for r in res["rows"]:
        by.setdefault(r["arm"], []).append(r)
    assert set(by) == set(R.ARMS)
    inst = C.make_instances(c, R.seeds_for(c))
    b = C.simulate(c, inst, C.Intervention("none"))
    for kind in (
        C.Intervention("mzero"),
        C.Intervention("lr", lr_mult=2.0),
        C.Intervention("anderson", anderson_K=C.K_SHADOW),
    ):
        s = C.simulate(c, inst, kind, record_hist=kind.kind == "anderson")
        assert np.array_equal(s["L"][: c.t0 + 1], b["L"][: c.t0 + 1])


def test_rand_pulse_matches_norms_and_actuator():
    c = cell(beta=0.9, etalam=0.2, eps=0.02)
    inst = C.make_instances(c, [0, 1])
    dm = np.random.default_rng(1).standard_normal((C.H_PULSE, 2))
    pl = [C.Plan(True, "executed", dm, {}), C.Plan(False, "x", np.zeros_like(dm), {})]
    rdm = R.rand_pulse(pl, inst, "est_open")
    assert np.allclose(np.linalg.norm(rdm[:, 0], axis=1), np.linalg.norm(dm, axis=1))
    assert np.allclose(rdm[:, 1], 0)
    assert np.allclose(rdm[:, 0] @ inst.P[0].T, rdm[:, 0])  # in the actuator range


def test_anderson_reduces_residual_on_linear_map():
    c = cell(d=16, kappa=100, beta=0.9, etalam=0.2)
    inst = C.make_instances(c, [0, 1, 2])
    a = C.simulate(c, inst, C.Intervention("anderson"), record_hist=True)
    b = C.simulate(c, inst, C.Intervention("none"))
    assert (a["extra"] == 1).all()
    assert (a["L"][c.t0 + 100] < b["L"][c.t0 + 100]).all()


def test_run_cell_is_deterministic():
    c = cell(sigma=1e-3)
    r1, r2 = R.run_cell(c)["rows"], R.run_cell(c)["rows"]
    assert r1 == r2


# ---------------------------------------------------------------- decision rule
def _rows(
    arm,
    n=20,
    executed=20,
    prehit=0,
    base_hit=600,
    arm_hit=500,
    rand_hit=600,
    drop=0.9,
    prep=20,
    T=1000,
):
    rows = []
    for i in range(n):
        common = {
            "inst": i,
            "T": T,
            "prehit": i < prehit,
            "base_hit": base_hit,
            "logL_100": None,
            "logL_300": None,
            "logL_500": None,
        }
        rows.append(dict(common, arm="base", hit=base_hit, prep=0, executed=None))
        rows.append(
            dict(
                common,
                arm=arm,
                hit=arm_hit if i < executed else base_hit,
                prep=prep,
                executed=i < executed,
                drop_est_true=drop,
                drop_exact_target=drop,
            )
        )
        rows.append(dict(common, arm=f"rand_{arm}", hit=rand_hit, prep=0, executed=i < executed))
    return rows


def test_cell_eval_s_cell_and_failures():
    assert R.cell_eval(_rows("est_doc"), "est_doc")["S"]
    assert not R.cell_eval(_rows("est_doc", drop=0.3), "est_doc")["S"]  # mode not reduced
    assert not R.cell_eval(_rows("est_doc", arm_hit=590), "est_doc")[
        "S"
    ]  # gain eaten by preparation
    assert not R.cell_eval(_rows("est_doc", rand_hit=450), "est_doc")[
        "S"
    ]  # random pulse does as well
    assert not R.cell_eval(_rows("est_doc", executed=4), "est_doc")["S"]  # not repeatable
    # many instances already at the target before t0: 6 open instances, all acted
    e = R.cell_eval(_rows("est_doc", prehit=14), "est_doc")
    assert e["n_open"] == 6 and e["S"]


def _pc(main_S_kappas, neg_exec=0.0):
    pc = {}
    for k in (10, 100, 1000, 10000):
        pc[("main", f"loguniform_d2_k{k}_b0.9_e0.05_s0")] = {
            a: {"S": (k in main_S_kappas and a == R.PRIMARY), "n_exec": 0} for a in R.PULSE_ARMS
        }
    for s in ("n2", "n3"):
        pc[(s, f"loguniform_d2_k10_b0.9_e0.05_s0.1_{s}")] = {
            a: {"S": False, "n_exec": int(neg_exec * R.N_INST)} for a in R.PULSE_ARMS
        }
    return pc


def test_verdict_rule():
    assert R.verdict(_pc({10, 100}))["status"] == "supported"
    assert R.verdict(_pc({10}))["status"] == "inconclusive"
    assert R.verdict(_pc(set()))["status"] == "challenged"
    assert R.verdict(_pc({10, 100}, neg_exec=0.5))["status"] == "challenged"


def test_run_and_summarize_end_to_end(tmp_path, monkeypatch):
    tiny = {
        "main": dict(
            R.SETS["main"], d=(2,), kappa=(10,), beta=(0.9,), etalam=(0.05,), sigma=(0.0,)
        ),
        "iso": dict(R.SETS["iso"], d=(2,), beta=(0.9,), etalam=(0.05,), sigma=(0.0,)),
        "n2": dict(R.SETS["n2"], d=(2,), kappa=(10,), etalam=(0.05,), sigma=(0.3,)),
        "n3": dict(R.SETS["n3"], d=(2,), kappa=(10,), beta=(0.9,), etalam=(0.2,), sigma=(0.0,)),
    }
    monkeypatch.setattr(R, "SETS", tiny)
    for s in tiny:
        R.run_set(s, tmp_path, workers=1)
    with pytest.raises(FileExistsError):
        R._work(("main", R.cells("main")[0], tmp_path))
    summ = R.summarize(tmp_path)
    v = summ["verdict"]["by_arm"]
    assert v["est_open"]["kappas_with_S"] == [10.0] and v["est_doc"]["kappas_with_S"] == []
    assert v["est_open"]["negatives"]["n3"]["exec_share"] <= R.NEG_EXEC
    assert v["est_doc"]["negatives"]["n3"]["exec_share"] == 0.0
    assert summ["verdict"]["status"] == "challenged"
    for f in ("summary.json", "summary.md", "per_cell.csv.gz", "runs.csv.gz"):
        assert (tmp_path / f).exists()
