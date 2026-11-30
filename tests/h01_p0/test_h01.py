"""Semantic tests for H01-P0 (H-0002): task, routing, probe, the § 2 update order, controls and the decision rule."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from physopt.p0.h01 import run as RN
from physopt.p0.h01 import sim as M

# ----------------------------------------------------------------------------- task and routing


def test_rotation_is_orthogonal_and_acts_in_the_plane():
    tk = M.make_task(3)
    for ang in (0.0, 0.3, 2.0):
        R = M.rotation(tk, ang)
        np.testing.assert_allclose(R @ R.T, np.eye(M.D_IN), atol=1e-14)
        np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)
    w, V = np.linalg.eigh(tk.puv)
    u, _v = V[:, -1], V[:, -2]
    R = M.rotation(tk, 0.3)
    # vectors orthogonal to the plane are fixed
    q = np.random.default_rng(0).standard_normal(M.D_IN)
    q -= tk.puv @ q
    np.testing.assert_allclose(R @ q, q, atol=1e-13)
    # inside the plane: a rotation by 0.3
    cosang = (R @ u) @ u
    assert abs(cosang - math.cos(0.3)) < 1e-12
    assert np.allclose(np.sort(w)[-2:], 1.0) and np.allclose(np.sort(w)[:-2], 0.0, atol=1e-12)


@pytest.mark.parametrize("arrival", (*M.ARRIVALS, M.SKEW))
def test_routing_gives_equal_exposure_per_cycle(arrival):
    blk = max(M.Cell(0.0, 0.0, arrival).block, 1)
    tot = np.zeros(M.E, dtype=int)
    for t in range(4 * blk):
        n = M.routing(arrival, t)
        assert n.sum() == M.N
        rows = M.routed_rows(arrival, t)
        assert sorted(rows) == list(np.flatnonzero(n))
        assert sum(sl.stop - sl.start for sl in rows.values()) == M.N
        for e, sl in rows.items():
            assert sl.stop - sl.start == n[e]
        tot += n
    assert (tot == tot[0]).all() and tot[0] == M.N * blk
    # over the whole run every expert sees the same number of samples in every arrival
    full = sum(M.routing(arrival, t) for t in range(M.STEPS))
    assert (full == M.N * M.STEPS // M.E).all()


def test_skew_routing_varies_n_on_active_updates():
    ns = {tuple(M.routing(M.SKEW, t)) for t in range(256)}
    assert all(min(n) == M.SKEW_COLD and max(n) == M.SKEW_HOT for n in ns) and len(ns) == 4
    rows = M.routed_rows(M.SKEW, 70)  # hot expert 1
    assert rows[1] == slice(0, 40) and rows[0] == slice(40, 48) and rows[2] == slice(48, 56)
    assert M.Cell(0.01, 0.1, M.SKEW).kind == "skew" and M.Cell(0.01, 0.1, M.SKEW).block == 64
    assert M.Cell(0.01, 0.1, "burst16").kind == "burst" and M.Cell(0.01, 0.1, "uniform").block == 0


def test_data_stream_is_deterministic_and_chunked():
    a, b = M.DataStream(7), M.DataStream(7)
    for t in range(2 * M.CHUNK + 3):
        xa, ea = a.get(t)
        xb, eb = b.get(t)
        np.testing.assert_array_equal(xa, xb)
        np.testing.assert_array_equal(ea, eb)
    assert xa.shape == (M.N, M.D_IN) and ea.shape == (M.N, M.D_OUT)
    c = M.DataStream(8)
    assert not np.array_equal(c.get(0)[0], M.DataStream(7).get(0)[0])


def test_probe_drift_signal_zero_without_rotation_and_scales_with_angle():
    tk = M.make_task(1)
    assert (M.probe_series(tk, 0.0, 256) == 0).all()
    d1 = M.probe_series(tk, 0.002).mean()
    d2 = M.probe_series(tk, 0.01).mean()
    # D ~ (1 - cos(32 omega)) * 2 * E||P x||^2 / E||x||^2 = (1 - cos(32 omega)) / 4 for isotropic inputs
    for d, w in ((d1, 0.002), (d2, 0.01)):
        pred = (1 - math.cos(32 * w)) / 4
        assert 0.4 * pred < d < 2.5 * pred, (d, pred)
    assert 15 < d2 / d1 < 35  # quadratic in the angle
    assert (M.probe_series(tk, 0.01) <= 1.0).all()


def test_sample_clock_equals_fixed_at_mean_load():
    assert abs(math.exp(-M.NBAR / M.TAU) - M.BETA_REF) < 1e-15
    assert abs(-math.expm1(-M.NBAR / M.TAU) - (1 - M.BETA_REF)) < 1e-15


# ----------------------------------------------------------------------------- literal reference of § 2


def reference(cell: M.Cell, runs: list[M.Run], seed: int, steps: int, warm: int) -> dict:
    """One seed, one run at a time, one expert at a time, in the order of docs/start/H01 § 2."""
    tk = M.make_task(seed)
    st = M.DataStream(seed)
    Rn = len(runs)
    W = np.zeros((Rn, M.E, M.D_OUT, M.D_IN))
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    c = np.zeros((Rn, M.E))
    a = np.zeros((Rn, M.E), dtype=int)
    dconst = [
        M.probe_series(tk, rn.dconst_omega, steps).mean(0) if rn.dsrc == "const" else None
        for rn in runs
    ]
    z_old = M.probe_z(tk, M.rotation(tk, 0.0))
    cel = np.zeros(Rn)
    for t in range(steps):
        Rt = M.rotation(tk, cell.omega * t)
        n = M.routing(cell.arrival, t)
        rows = M.routed_rows(cell.arrival, t)
        x_all, e_all = st.get(t)
        Ws = np.stack([tk.T[e] @ Rt.T for e in range(M.E)])
        if t >= warm:
            for ri in range(Rn):
                for e in range(M.E):
                    cel[ri] += n[e] / M.N * ((W[ri, e] - Ws[e]) ** 2).sum() / M.D_OUT
        probe = t > 0 and t % M.PROBE_EVERY == 0
        D = np.zeros(M.E)
        if probe:
            z = M.probe_z(tk, Rt)
            for e in range(M.E):
                D[e] = min(1.0, ((z[e] - z_old[e]) ** 2).sum() / ((z_old[e] ** 2).sum() + 1e-12))
            z_old = z
        dirs = {}
        for ri, rn in enumerate(runs):
            g = np.zeros((M.E, M.D_OUT, M.D_IN))
            for e, sl in rows.items():
                x = x_all[sl]
                y = x @ tk.T[e].T + cell.sigma * e_all[sl]
                h = x @ Rt.T
                resid = h @ W[ri, e].T - y
                g[e] = resid.T @ h / (M.N if cell.gnorm == "global" else n[e])
            gn = math.sqrt((g**2).sum())
            if gn > M.CLIP:
                g = g * (M.CLIP / gn)
            for e in range(M.E):
                if rn.dsrc == "const":
                    d = dconst[ri][e] if probe else 0.0
                else:
                    d = D[e]
                if rn.clock == "fixed":
                    b, w = M.BETA_REF, 1 - M.BETA_REF
                else:
                    b, w = math.exp(-n[e] / M.TAU), -math.expm1(-n[e] / M.TAU)
                r = max(M.R_MIN, math.exp(-rn.lam * d))
                if n[e] == 0:
                    m[ri, e] *= b * r
                    c[ri, e] *= b * r
                    continue
                m[ri, e] = b * r * m[ri, e] + w * g[e]
                c[ri, e] = b * r * c[ri, e] + w
                if c[ri, e] < M.C_MIN:
                    m[ri, e] = 0
                    c[ri, e] = 0
                    continue
                a[ri, e] += 1
                v[ri, e] = M.BETA2 * v[ri, e] + (1 - M.BETA2) * g[e] ** 2
                mhat = m[ri, e] / c[ri, e]
                vhat = v[ri, e] / (1 - M.BETA2 ** a[ri, e])
                dirs[(ri, e)] = mhat / (np.sqrt(vhat) + M.EPS)
        for (ri, e), u in dirs.items():
            rn = runs[ri]
            phi = 1.0
            if rn.excite:
                util = n / M.N
                phi = max(1.0, util[e] / util.mean())
            if rn.mag_from >= 0:
                phi = np.linalg.norm(dirs[(rn.mag_from, e)]) / np.linalg.norm(u)
            W[ri, e] = (1 - rn.lr * M.WD) * W[ri, e] - rn.lr * phi * u
    Rend = M.rotation(tk, cell.omega * (steps - 1))
    fe = np.array(
        [
            [((W[ri, e] - tk.T[e] @ Rend.T) ** 2).sum() / M.D_OUT for e in range(M.E)]
            for ri in range(Rn)
        ]
    )
    return {"cel": cel / (steps - warm), "fe_expert": fe}


def _runs(lam=30.0, lr=0.05):
    return [
        M.Run("fixed", 0.0, lr, label="F"),
        M.Run("sample", 0.0, lr, label="S"),
        M.Run("fixed", lam, lr, label="D"),
        M.Run("sample", lam, lr, label="SD"),
        M.Run("fixed", 0.0, lr, excite=True, label="U"),
        M.Run("sample", 0.0, lr, mag_from=3, label="H"),
        M.Run("sample", lam, lr, mag_from=1, label="Hp"),
        M.Run("sample", lam, lr, dsrc="const", dconst_omega=0.01, label="C"),
        M.Run("sample", 300.0, 0.01, label="SD300"),
    ]


@pytest.mark.parametrize(
    "cell",
    [
        M.Cell(0.01, 0.1, "burst16", "global"),
        M.Cell(0.01, 0.1, "burst4", "cond"),
        M.Cell(0.002, 0.0, "uniform", "global"),
        M.Cell(0.0, 0.1, "burst64", "global"),
        M.Cell(0.01, 0.1, M.SKEW, "global"),
        M.Cell(0.01, 0.0, M.SKEW, "cond"),
    ],
    ids=lambda c: c.key,
)
def test_vectorized_simulator_matches_literal_reference(cell):
    runs = _runs()
    seeds = [11, 12]
    steps, warm = 140, 20
    res = M.simulate(cell, runs, seeds, steps=steps, warm=warm)
    for si, s in enumerate(seeds):
        ref = reference(cell, runs, s, steps, warm)
        np.testing.assert_allclose(res["cel"][si], ref["cel"], rtol=1e-9, atol=0)
        np.testing.assert_allclose(res["fe_expert"][si], ref["fe_expert"], rtol=1e-9, atol=1e-300)
    assert (res["fail_step"] < 0).all()


# ----------------------------------------------------------------------------- properties of the arms


def test_cond_equals_global_in_burst_arrival_and_differs_in_skew():
    runs = _runs()
    for arr in ("burst4", "burst64"):
        zg = M.simulate(M.Cell(0.01, 0.1, arr, "global"), runs, [1], steps=150, warm=10)
        zc = M.simulate(M.Cell(0.01, 0.1, arr, "cond"), runs, [1], steps=150, warm=10)
        for k in ("cel", "fe_expert", "upd_rms"):
            np.testing.assert_array_equal(zg[k], zc[k])
    zg = M.simulate(M.Cell(0.01, 0.1, M.SKEW, "global"), runs, [1], steps=150, warm=10)
    zc = M.simulate(M.Cell(0.01, 0.1, M.SKEW, "cond"), runs, [1], steps=150, warm=10)
    assert not np.allclose(zg["cel"], zc["cel"], rtol=1e-6)


def test_nonfinite_run_stops_with_its_last_finite_state_and_others_continue():
    good = [M.Run("sample", 30.0, 0.02, label="SD"), M.Run("sample", 0.0, 0.02, label="S")]
    bad = M.Run("sample", 0.0, float("inf"), label="boom")
    cell = M.Cell(0.01, 0.1, "burst16")
    ref = M.simulate(cell, good, [3, 4], steps=120, warm=10)
    z = M.simulate(cell, [good[0], bad, good[1]], [3, 4], steps=120, warm=10)
    assert (z["fail_step"][:, 1] == 0).all() and (z["fail_step"][:, [0, 2]] < 0).all()
    for k in ("cel", "fe_r", "fe_all", "mse_mc", "upd_rms"):
        assert np.isnan(z[k][:, 1]).all()
        np.testing.assert_array_equal(z[k][:, [0, 2]], ref[k])
    assert len(z["failures"]) == 2
    f = z["failures"][0]
    assert f["label"] == "boom" and f["step"] == 0 and "W" in f["nonfinite"]
    # stopped before its first update was committed: the saved state is the initial (finite) state
    assert (
        np.isfinite(f["W"]).all()
        and (f["W"] == 0).all()
        and (f["c"] == 0).all()
        and (f["a"] == 0).all()
    )


def test_zero_token_experts_never_move():
    cell = M.Cell(0.01, 0.1, "burst64", "global")
    res = M.simulate(cell, _runs(), [5], steps=64, warm=0)
    tk = M.make_task(5)
    Rend = M.rotation(tk, 0.01 * 63)
    for e in (1, 2, 3):  # only expert 0 is active in steps 0..63
        stale = ((tk.T[e] @ Rend.T) ** 2).sum() / M.D_OUT
        np.testing.assert_allclose(res["fe_expert"][0, :, e], stale, rtol=1e-13)
    assert (res["fe_expert"][0, :, 0] < res["fe_expert"][0, :, 1]).all()


def test_identities_without_drift_and_at_mean_load():
    runs = _runs()
    z = M.simulate(M.Cell(0.0, 0.1, "burst16"), runs, [1, 2], steps=200, warm=20)
    lab = [r.label for r in runs]
    for a, b in (("SD", "S"), ("D", "F"), ("Hp", "S")):
        for k in ("cel", "fe_expert", "upd_rms"):
            np.testing.assert_array_equal(z[k][:, lab.index(a)], z[k][:, lab.index(b)])
    assert (z["d_mean"] == 0).all()
    # H takes SD's magnitude = S's own magnitude without drift: equal up to rounding
    np.testing.assert_allclose(z["cel"][:, lab.index("H")], z["cel"][:, lab.index("S")], rtol=1e-10)
    # the forced discount is active without drift
    assert (z["r_mean"][:, lab.index("C")] < 1).all()
    u = M.simulate(M.Cell(0.01, 0.1, "uniform"), runs, [1], steps=200, warm=20)
    np.testing.assert_allclose(u["cel"][:, lab.index("S")], u["cel"][:, lab.index("F")], rtol=1e-10)
    np.testing.assert_allclose(
        u["cel"][:, lab.index("SD")], u["cel"][:, lab.index("D")], rtol=1e-10
    )
    np.testing.assert_array_equal(u["cel"][:, lab.index("U")], u["cel"][:, lab.index("F")])


def test_magnitude_matched_runs_take_the_partner_update_rms():
    runs = _runs()
    lab = [r.label for r in runs]
    z = M.simulate(M.Cell(0.01, 0.1, "burst16"), runs, [3], steps=300, warm=0)
    np.testing.assert_allclose(
        z["upd_rms"][:, lab.index("H")], z["upd_rms"][:, lab.index("SD")], rtol=1e-10
    )
    np.testing.assert_allclose(
        z["upd_rms"][:, lab.index("Hp")], z["upd_rms"][:, lab.index("S")], rtol=1e-10
    )
    np.testing.assert_allclose(
        z["upd_phase"][:, lab.index("H")], z["upd_phase"][:, lab.index("SD")], rtol=1e-10
    )
    assert not np.allclose(z["cel"][:, lab.index("H")], z["cel"][:, lab.index("SD")])


def test_excitation_scales_bursts_by_four_and_uniform_by_one():
    runs = [M.Run("fixed", 0.0, 0.01, label="F"), M.Run("fixed", 0.0, 0.01, excite=True, label="U")]
    z = M.simulate(
        M.Cell(0.0, 0.0, "burst4"), runs, [2], steps=1, warm=0
    )  # same state, same g at step 0
    np.testing.assert_allclose(z["upd_rms"][0, 1] / z["upd_rms"][0, 0], 4.0, rtol=1e-12)
    zu = M.simulate(M.Cell(0.0, 0.0, "uniform"), runs, [2], steps=1, warm=0)
    assert zu["upd_rms"][0, 1] == zu["upd_rms"][0, 0]


def test_population_excess_matches_independent_samples():
    runs = [M.Run("sample", 30.0, 0.02, label="SD")]
    for sigma in (0.0, 0.1):
        z = M.simulate(M.Cell(0.01, sigma, "uniform"), runs, [4], steps=150, warm=0)
        exp = z["fe_all"][0, 0] + sigma**2
        assert abs(z["mse_mc"][0, 0] / exp - 1) < 0.08, (z["mse_mc"][0, 0], exp)


def test_routed_final_excess_is_the_last_active_expert():
    runs = [M.Run("sample", 0.0, 0.02)]
    z = M.simulate(M.Cell(0.01, 0.0, "burst16"), runs, [4], steps=100, warm=0)
    last = M.routing("burst16", 99).argmax()
    assert z["fe_r"][0, 0] == z["fe_expert"][0, 0, last]
    zu = M.simulate(M.Cell(0.01, 0.0, "uniform"), runs, [4], steps=100, warm=0)
    np.testing.assert_allclose(zu["fe_r"], zu["fe_all"], rtol=1e-14)


# ----------------------------------------------------------------------------- runner and decision rule


def test_run_lists_and_lockstep_partners():
    cell = M.Cell(0.0, 0.1, "burst16")
    runs, meta = RN.eval_runs(cell, 100.0)
    arms = [m["arm"] for m in meta]
    assert set(arms) == set(RN.EVAL_ARMS) | set(RN.C_OMEGAS)
    for i, (rn, mt) in enumerate(zip(runs, meta)):
        assert rn.lr == RN.LRS[mt["lr_index"]]
        if mt["arm"] == "H":
            p = runs[rn.mag_from]
            assert (
                meta[rn.mag_from]["arm"] == "SD"
                and p.lr == rn.lr
                and rn.clock == "sample"
                and rn.lam == 0
            )
        if mt["arm"] == "Hp":
            assert (
                meta[rn.mag_from]["arm"] == "S"
                and runs[rn.mag_from].lr == rn.lr
                and rn.lam == 100.0
            )
    _runs2, meta2 = RN.eval_runs(M.Cell(0.01, 0.1, "burst16"), 100.0)
    assert not set(RN.C_OMEGAS) & {m["arm"] for m in meta2}
    d, _dm = RN.dev_runs(M.Cell(0.0, 0.0, "uniform"))
    assert len(d) == len(RN.LRS) * (3 + 4 * len(RN.LAMS))
    assert len(RN.dev_runs(M.Cell(0.01, 0.0, "uniform"))[0]) == len(RN.LRS) * (3 + 2 * len(RN.LAMS))
    assert len(RN.LRS) == 21 and abs(RN.LRS[-1] - 0.256) < 1e-12
    assert set(RN.DEV_SEEDS).isdisjoint(RN.EVAL_SEEDS) and not {900, 901, 902} & (
        set(RN.DEV_SEEDS) | set(RN.EVAL_SEEDS)
    )
    assert len(RN.p_cells()) == 12 and len(RN.zero_cells()) == 8
    assert len(RN.skew_cells("global")) == 4 and len(RN.skew_cells("cond")) == 4
    assert len(RN.all_cells()) == 32 and all(
        c.gnorm == "global" for c in RN.all_cells() if c.kind != "skew"
    )


def test_t_critical_value():
    from scipy import stats

    assert abs(RN.T_CRIT_19 - stats.t.ppf(0.975, 19)) < 1e-12


def test_cell_classes():
    assert RN.cell_class(0.9, 0.85, 0.97) == "advantage"
    assert RN.cell_class(0.96, 0.9, 0.99) == "imprecise"
    assert RN.cell_class(0.99, 0.96, 1.02) == "no_benefit"
    assert RN.cell_class(1.1, 1.05, 1.2) == "harm"
    assert RN.cell_class(float("nan"), 0.9, 1.0) == "nonfinite"


def _fake_eval(
    root, factors: dict, sub="x", cfactors=None, cond=None, fe=None, arm_noise=None, noise=0.02
):
    """Eval npz files where arm X's metric = S's x factor (per-seed lognormal noise).

    factors: arm -> factor in the P cells and the skew cells; cond: overrides in the cond skew cells; fe: overrides
    for fe_r in P; cfactors: C arms in the omega-0 cells; arm_noise: per-arm noise sd. Identities hold exactly.
    """
    out = root / sub
    (out / "eval").mkdir(parents=True)
    rng = np.random.default_rng(0)
    nS = len(RN.EVAL_SEEDS)
    sel = {
        "lam": 100.0,
        "lr_index": {},
        "lam_curve": {},
        "edge": [],
        "tuning_failures": [],
        "lrs": list(RN.LRS),
    }
    for c in RN.all_cells():
        runs, meta = RN.eval_runs(c, 100.0)
        arms = np.array([m["arm"] for m in meta])
        base = np.exp(rng.normal(0, 0.3, nS))[:, None] * np.ones((1, len(runs)))
        arrs = {}
        for k in ("cel", "fe_r", "fe_all", "mse_mc"):
            x = base.copy()
            for j, a in enumerate(arms):
                f = 1.0
                if c.omega > 0 and c.kind != "uniform":
                    f = factors.get(a, 1.0)
                    if c.kind == "skew" and c.gnorm == "cond" and cond and a in cond:
                        f = cond[a]
                    if c.kind == "burst" and k == "fe_r" and fe and a in fe:
                        f = fe[a]
                if c.omega == 0 and cfactors and a in cfactors:
                    f = cfactors[a]
                sd = (arm_noise or {}).get(a, noise)
                x[:, j] *= f * np.exp(rng.normal(0, sd, nS))
            if c.omega == 0:
                for a, b in (("SD", "S"), ("D", "F"), ("U", "F")):
                    x[:, arms == a] = x[:, arms == b]
            if c.kind == "uniform":
                for a, b in (("S", "F"), ("SD", "D"), ("U", "F")):
                    x[:, arms == a] = x[:, arms == b]
            arrs[k] = x
        for k in ("upd_rms", "r_mean", "clip_frac"):
            arrs[k] = np.ones((nS, len(runs)))
        np.savez(
            out / "eval" / f"{c.key}.npz",
            arm=arms,
            lam=np.array([m["lam"] for m in meta]),
            lr_index=np.array([m["lr_index"] for m in meta]),
            seeds=np.array(RN.EVAL_SEEDS),
            fail_step=-np.ones((nS, len(runs)), dtype=int),
            d_mean=np.zeros(nS) if c.omega == 0 else np.ones(nS),
            rec=np.ones((nS, len(runs), max(c.block, 1))),
            upd_phase=np.ones((nS, len(runs), max(c.block, 1))),
            **arrs,
        )
        sel["lr_index"][c.key] = {a: 3 for a in set(arms)}
    return RN.Table(out, sel)


def test_decision_supported_when_gain_is_direction(tmp_path):
    tab = _fake_eval(tmp_path, {"SD": 0.8, "H": 1.0, "Hp": 0.8, "U": 1.0, "F": 1.0, "D": 1.0})
    cr = RN.criteria(tab)
    assert cr["G0"]["pass"], cr["G0"]
    assert (
        cr["G1"]["state"] == "pass" and cr["G2"]["pass"] and cr["G3"]["pass"] and cr["G4"]["pass"]
    )
    assert cr["STEP"]["state"] == "no" and abs(cr["STEP"]["H_share"]["phi"]) < 0.2
    assert cr["status"] == "supported"


def test_decision_challenged_when_magnitude_explains(tmp_path):
    tab = _fake_eval(tmp_path, {"SD": 0.8, "H": 0.85, "U": 1.0})
    cr = RN.criteria(tab)
    assert cr["STEP"]["state"] == "yes" and cr["status"] == "challenged"
    assert any("STEP" in r for r in cr["reasons"])


def test_decision_step_boundary_overlap_is_inconclusive(tmp_path):
    tab = _fake_eval(
        tmp_path, {"SD": 0.8, "H": math.sqrt(0.8), "U": 1.0}
    )  # H reproduces exactly half
    cr = RN.criteria(tab)
    assert cr["STEP"]["state"] == "unclear" and cr["status"] == "inconclusive"
    assert abs(cr["STEP"]["H_share"]["phi"] - 0.5) < 0.1


def test_decision_challenged_without_gain_or_when_forced_discount_helps(tmp_path):
    cr = RN.criteria(_fake_eval(tmp_path, {"SD": 1.0}, sub="a"))
    assert cr["NOGAIN"]["flag"] and cr["status"] == "challenged"
    cr2 = RN.criteria(_fake_eval(tmp_path, {"SD": 0.8}, sub="b", cfactors={"C_lo": 0.9}))
    assert cr2["G1"]["state"] == "fail" and cr2["status"] == "challenged"


def test_decision_imprecise_null_is_not_a_pass(tmp_path):
    tab = _fake_eval(tmp_path, {"SD": 0.8, "H": 1.0, "U": 1.0}, cfactors={"C_lo": 0.97},
                     arm_noise={"C_lo": 0.6, "C_hi": 0.6})  # fmt: skip
    cr = RN.criteria(tab)
    assert cr["G1"]["state"] == "imprecise" and cr["status"] == "inconclusive"
    assert cr["G1"]["pooled"]["C_lo"]["lo"] < RN.BENEFIT


def test_decision_inconclusive_when_only_cel_improves(tmp_path):
    cr = RN.criteria(_fake_eval(tmp_path, {"SD": 0.8, "H": 1.0, "U": 1.0}, fe={"SD": 1.0}))
    assert cr["G2"]["cel_pass"] and not cr["G2"]["fe_pass"] and cr["status"] == "inconclusive"


def test_decision_g3_needs_final_mse_against_u(tmp_path):
    cr = RN.criteria(_fake_eval(tmp_path, {"SD": 0.8, "H": 1.0, "U": 1.0}, fe={"U": 0.7}))
    assert cr["G2"]["pass"] and not cr["G3"]["pass"] and cr["status"] == "inconclusive"


def test_decision_g4_fails_when_the_gain_depends_on_normalization(tmp_path):
    cr = RN.criteria(_fake_eval(tmp_path, {"SD": 0.8, "H": 1.0, "U": 1.0}, cond={"SD": 1.0}))
    assert not cr["G4"]["pass"] and cr["G4"]["delta"] > RN.EQUIV and cr["status"] == "inconclusive"


def test_decision_check_code_on_broken_identity(tmp_path):
    tab = _fake_eval(tmp_path, {"SD": 0.8})
    z = tab.z[RN.zero_cells()[0].key]
    z["cel"][:, z["arm"] == "SD"] *= 1.01
    assert RN.criteria(tab)["status"] == "check_code"


def test_selection_skips_failed_candidates_and_records_tuning_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(RN, "LRS", (0.01, 0.02, 0.04))
    monkeypatch.setattr(RN, "LAMS", (10.0, 100.0))
    (tmp_path / "dev").mkdir()
    rng = np.random.default_rng(1)
    for c in RN.all_cells():
        runs, meta = RN.dev_runs(c)
        arms = np.array([m["arm"] for m in meta])
        lams = np.array([m["lam"] for m in meta])
        lri = np.array([m["lr_index"] for m in meta])
        cel = np.exp(rng.normal(0, 0.01, (5, len(runs)))) * (1 + lri)[None]  # lr index 0 is best
        fail = -np.ones((5, len(runs)), dtype=int)
        # S at lr index 0 failed on one dev seed but has the lowest (finite) CEL: it must not be chosen
        fail[2, (arms == "S") & (lri == 0)] = 4000
        if c.key == RN.p_cells()[0].key:  # every F candidate invalid in one cell -> tuning failure
            cel[:, arms == "F"] = np.nan
        np.savez(
            tmp_path / "dev" / f"{c.key}.npz",
            arm=arms,
            lam=lams,
            lr_index=lri,
            cel=cel,
            fail_step=fail,
        )
    sel = RN.select(tmp_path)
    assert sel["lam"] in RN.LAMS
    for pick in sel["lr_index"].values():
        assert pick["S"] == 1 and pick["SD"] == 0
    assert sel["lr_index"][RN.p_cells()[0].key]["F"] == -1
    assert any("/F" in t["what"] for t in sel["tuning_failures"])


def test_pipeline_smoke(tmp_path, monkeypatch):
    """dev -> select -> eval -> summarize end to end on a short horizon with three lrs and two lambdas."""
    monkeypatch.setattr(M, "STEPS", 96)
    monkeypatch.setattr(M, "WARM", 32)
    monkeypatch.setattr(RN, "LRS", (0.01, 0.02, 0.04))
    monkeypatch.setattr(RN, "LAMS", (10.0, 100.0))
    monkeypatch.setattr(RN, "DEV_SEEDS", (1000, 1001))
    RN.main(["all", "--out", str(tmp_path), "--workers", "1"])
    sm = json.loads((tmp_path / "summary.json").read_text())
    assert sm["criteria"]["G0"]["pass"], sm["criteria"]["G0"]
    assert sm["criteria"]["status"] in ("supported", "challenged", "inconclusive")
    assert (tmp_path / "per_cell.csv").exists() and (tmp_path / "recovery.csv").exists()
    assert sm["dirty"]["eval"] in (True, False)
    with pytest.raises(FileExistsError):
        RN.main(["eval", "--out", str(tmp_path), "--workers", "1"])
