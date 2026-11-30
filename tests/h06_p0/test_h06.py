"""Semantic tests for H06-P0 (E-0010): system, path, control formula, matched baselines, decision rule."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physopt.p0.h06 import core as C
from physopt.p0.h06 import run as R

T = C.T_DEFAULT
DEV = 900  # simulations in these tests use dev instance IDs only; the evidence instances are 0-4


# ---------------------------------------------------------------- system and path
def test_path_symmetry_and_ramp():
    for w in (8, 32, 128):
        lam = C.path(T, w)
        assert lam.shape == (T + 1,)
        assert lam[0] == pytest.approx(0.2) and lam[T - 1] == pytest.approx(0.8)
        t = np.arange(1, T + 1)
        np.testing.assert_allclose(lam[t - 1] + lam[T - t], 1.0, atol=1e-12)  # lambda_t + lambda_{T+1-t} = 1
        assert np.all(np.diff(lam) >= 0)
        ramp = C.ramp_steps(lam)
        assert len(ramp) in (w, w + 1)
        assert np.allclose(np.diff(lam)[ramp - 1].sum(), 0.6)
        # the metric window starts at (or before) the first ramp step of every width
        assert C.window_start(T) <= ramp[0] + 1
    assert C.ramp_steps(C.path(T, 128))[0] + 1 == C.window_start(T)


@pytest.mark.parametrize("d", [2, 32, 128])
def test_system_spectrum_rotation(d):
    S = C.make_system(d, 100, math.pi / 4, DEV + 3)
    ea = np.linalg.eigvalsh(S["HA"])
    eb = np.linalg.eigvalsh(S["HB"])
    np.testing.assert_allclose(ea, np.geomspace(1, 100, d), rtol=1e-9)
    np.testing.assert_allclose(eb, ea, rtol=1e-9)
    assert np.linalg.norm(S["cA"]) == pytest.approx(1) and np.linalg.norm(S["cB"]) == pytest.approx(1)
    assert np.linalg.norm(S["HA"] - S["HB"]) > 1.0  # the rotation changes H
    S0 = C.make_system(d, 100, 0.0, DEV + 3)
    np.testing.assert_allclose(S0["HA"], S0["HB"], atol=1e-12)
    # same instance -> same Q and centres for every kappa and phi
    S1 = C.make_system(d, 10, 0.0, DEV + 3)
    np.testing.assert_allclose(S1["cA"], S["cA"])
    np.testing.assert_allclose(np.linalg.eigh(S1["HA"])[1][:, 0] ** 2, np.linalg.eigh(S0["HA"])[1][:, 0] ** 2,
                               atol=1e-9)


def test_theta_star_and_counterdiabatic_identity():
    S = C.make_system(32, 1000, math.pi / 4, DEV + 1)
    for lam in (0.2, 0.5, 0.8):
        th = C.theta_star(S, lam)
        gA = S["HA"] @ (th - S["cA"])
        gB = S["HB"] @ (th - S["cB"])
        assert np.linalg.norm((1 - lam) * gA + lam * gB) < 1e-9 * np.linalg.norm(gA)
        eps = 1e-6
        dth = (C.theta_star(S, lam + eps) - C.theta_star(S, lam - eps)) / (2 * eps)
        # H dtheta*/dlambda = -(g_B - g_A)   (doc § 1)
        np.testing.assert_allclose(C.hess(S, lam) @ dth, -(gB - gA), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- control semantics
def test_control_zero_when_lambda_constant():
    """Before the ramp every control arm follows base exactly (delta = 0 when dlambda = 0)."""
    S = C.make_system(32, 100, math.pi / 4, DEV)
    w = 32
    t_r0 = int(C.ramp_steps(C.path(T, w))[0])
    b = C.simulate(S, w, 0.01, {"kind": "base"}, traj=True)
    for name in ("exact", "diag", "lr8", "kry8", "rnd8", "lr8_cap"):
        o = C.simulate(S, w, 0.01, R.CONTROL_ARMS[name], traj=True)
        np.testing.assert_array_equal(o["traj"][:t_r0], b["traj"][:t_r0])
        assert not np.array_equal(o["traj"][t_r0 + 1], b["traj"][t_r0 + 1])


def test_exact_control_is_a_parameter_displacement_not_lr_scaled():
    """From theta*(lambda_t) without noise, one exact-controlled step lands on theta*(lambda_{t+1}) to O(dlambda^2),
    whatever eta is (the control is not multiplied by the learning rate)."""
    S = C.make_system(32, 100, math.pi / 4, DEV + 2)
    lam = 0.4
    th = C.theta_star(S, lam)
    h = S["HB"] @ (th - S["cB"]) - S["HA"] @ (th - S["cA"])
    errs = []
    for dl in (0.6 / 32, 0.3 / 32):
        delta = -dl * np.linalg.solve(C.hess(S, lam), h)
        target = C.theta_star(S, lam + dl)
        errs.append(np.linalg.norm(th + delta - target))
        assert errs[-1] < 0.05 * np.linalg.norm(target - th)
    assert 0.2 < errs[1] / errs[0] < 0.3  # second-order residual: halving dlambda quarters it
    # in the simulator: exact arm, sigma = 0 -> tracking error collapses relative to base
    b = C.simulate(S, 8, 0.0, {"kind": "base"})
    e = C.simulate(S, 8, 0.0, {"kind": "exact"})
    assert e["E"] < 0.01 * b["E"]
    assert e["align"] == pytest.approx(1.0, abs=0.05)


def test_full_rank_krylov_without_damping_equals_exact():
    """r = d, c_mu = 0, K = 1: the low-rank solve reduces to H^{-1} h at every step."""
    S = C.make_system(8, 10, math.pi / 4, DEV)
    arm = {"kind": "lowrank", "r": 8, "K": 1, "cmu": 0.0, "alpha": 1.0, "cap": None, "basis": "krylov"}
    lr = C.simulate(S, 32, 0.0, arm, traj=True)
    ex = C.simulate(S, 32, 0.0, {"kind": "exact"}, traj=True)
    np.testing.assert_allclose(lr["traj"], ex["traj"], rtol=1e-6, atol=1e-8)


def test_history_basis_rank_one_without_noise():
    """sigma = 0, phi = 0: h is constant, so the doc's history basis has one direction (r_eff = 1)."""
    S = C.make_system(32, 100, 0.0, DEV)
    o = C.simulate(S, 32, 0.0, R.CONTROL_ARMS["lr8"])
    assert o["r_eff_used_max"] == 1 and o["calls_used"] == o["n_refresh_used"]
    o = C.simulate(S, 32, 0.01, R.CONTROL_ARMS["lr8"])
    assert o["r_eff_used_max"] == 8  # noise directions pass the 1e-3 threshold


def test_damping_shrinks_control():
    S = C.make_system(32, 100, 0.0, DEV)
    a = C.simulate(S, 8, 0.01, R.CONTROL_ARMS["lr8"])
    b = C.simulate(S, 8, 0.01, R.CONTROL_ARMS["lr8_cmu1"])
    assert abs(b["align"]) < abs(a["align"])


def test_cap_binds():
    S = C.make_system(32, 100, math.pi / 4, DEV)
    o = C.simulate(S, 8, 0.01, R.CONTROL_ARMS["exact_cap"])
    assert o["cap_frac"] > 0.5
    assert o["max_ratio"] < 0.3 / (1 - C.EMA_COEF) + 1e-9  # cap x EMA <= cap x max base / (1 - 0.9)
    u = C.simulate(S, 8, 0.01, R.CONTROL_ARMS["exact"])
    assert o["E"] != u["E"]


# ---------------------------------------------------------------- matched baselines and pairing
def test_extra_plans_match_calls():
    cell = {"set": "t", "d": 32, "kappa": 100, "phi": "pi/4", "w": 32, "sigma": 0.01}
    rows, _ = R.run_instance({"cell": cell, "inst": DEV, "traj": False})
    by = {r["arm"]: r for r in rows}
    assert set(by) == set(R.ARMS)
    for name, (ctrl, placement, count, _tag) in R.EXTRA_ARMS.items():
        want = by[ctrl]["calls_used"] if count == "used" else by[ctrl]["calls_all"]
        assert by[name]["n_extra"] == want, name
        assert by[name]["n_ctrl"] == 0
    assert by["lr8"]["calls_used"] > 0 and by["lr8"]["calls_all"] > by["lr8"]["calls_used"]


def test_spread_and_sync_plans():
    lam = C.path(T, 8)
    ramp = C.ramp_steps(lam)
    for n in (0, 3, 9, 16, 100):
        p = C.spread(n, ramp, T)
        assert p.sum() == n
        assert set(np.nonzero(p)[0] + 1) <= set(ramp)
        if n >= len(ramp):
            assert p[ramp - 1].min() >= n // len(ramp)
    ctrl = {"used_refreshes": [(481, 8), (513, 8)], "calls_used": 16, "calls_all": 200}
    p = R.extra_plan("sync", "used", ctrl, 8)
    assert p[480] == 8 and p[512] == 8 and p.sum() == 16


def test_common_random_numbers():
    S = C.make_system(32, 100, math.pi / 4, DEV + 4)
    a = C.simulate(S, 32, 0.01, {"kind": "base"})
    b = C.simulate(S, 32, 0.01, {"kind": "base"})
    assert a["E"] == b["E"]
    XA1, _ = C.noise(32, DEV + 4, T)
    XA2, _ = C.noise(32, DEV + 4, T)
    np.testing.assert_array_equal(XA1, XA2)
    # extra updates use their own stream: an empty plan reproduces base exactly
    c = C.simulate(S, 32, 0.01, {"kind": "base"}, extra_plan=np.zeros(T, int), extra_tag=3)
    assert c["E"] == a["E"]


def test_grid_sizes():
    assert len(list(R.cells("main"))) == 54
    assert len(list(R.cells("d128"))) == 18
    assert len(list(R.cells("d2"))) == 36
    assert R.SETS["main"]["inst"] == (0, 1, 2, 3, 4)


# ---------------------------------------------------------------- decision rule
def fake_index(ratios: dict, base_E: float = 1.0) -> dict:
    """ratios: arm -> function(kappa, phi, w, sigma) -> list of 5 E ratios to base."""
    ix = {}
    for kappa in (10, 100, 1000):
        for phi in ("0", "pi/4"):
            for w in (8, 32, 128):
                for sigma in (0.0, 0.01, 0.1):
                    c = (kappa, phi, w, sigma)
                    ix[c] = {"base": {i: {"E": base_E} for i in range(5)}}
                    for arm in R.ARMS:
                        if arm == "base":
                            continue
                        f = ratios.get(arm, lambda *a: [1.0] * 5)
                        ix[c][arm] = {i: {"E": base_E * v} for i, v in enumerate(f(*c))}
    return ix


def by_w(v8, v32, v128):
    return lambda k, p, w, s: [{8: v8, 32: v32, 128: v128}[w]] * 5


def test_compare_threshold():
    ix = {"x": {i: {"E": v} for i, v in enumerate([0.85, 0.85, 0.9, 1.1, 1.2])}, "y": {i: {"E": 1.0} for i in range(5)}}
    cm = R.compare(ix, "x", "y")
    assert cm["med"] == pytest.approx(0.9) and cm["wins"] == 3 and not cm["better"]
    ix["x"][3]["E"] = 0.95
    assert R.compare(ix, "x", "y")["better"]
    assert R.ratio(math.inf, 1.0) == math.inf and R.ratio(math.inf, math.inf) == 1.0 and R.ratio(1.0, math.inf) == 0.0


def test_decide_supported():
    ix = fake_index({"lr8": by_w(0.5, 0.6, 0.8), "exact": by_w(0.1, 0.1, 0.1)})
    d = R.decide(ix)
    assert d["status"] == "supported", d["why"]
    assert d["G1"]["n"] == 12 and d["G2"]["n"] == 12 and len(d["G3"]["decreasing"]) == 6


def test_decide_g3_fails_when_benefit_does_not_fall_with_width():
    # constant base error over w and a constant ratio: the absolute benefit is flat -> G3 fails
    ix = fake_index({"lr8": by_w(0.5, 0.5, 0.5)})
    d = R.decide(ix)
    assert d["status"] == "inconclusive" and "G3" in d["why"]


def test_g3_uses_absolute_benefit():
    """A perfect controller (ratio ~0 at every w) passes G3 when the base error falls with w; the relative benefit
    would be flat."""
    ix = fake_index({"lr8": by_w(0.01, 0.01, 0.01)})
    for c in ix:
        scale = {8: 1.0, 32: 0.5, 128: 0.2}[c[2]]
        for arm in ix[c]:
            for i in ix[c][arm]:
                ix[c][arm][i]["E"] *= scale
    d = R.decide(ix)
    assert d["G3"]["meets"] and d["status"] == "supported"
    v = d["G3"]["B"]["k10|0"]
    assert v["A"][8] == pytest.approx(0.99) and v["A"][128] == pytest.approx(0.198)
    assert v["B"][8] == pytest.approx(v["B"][128])
    # a strictly decreasing but nearly flat absolute benefit (drop < 10 %) does not count
    ix2 = fake_index({"lr8": lambda k, p, w, s: [{8: 0.50, 32: 0.51, 128: 0.52}[w]] * 5})
    assert not R.decide(ix2)["G3"]["meets"]


def test_decide_challenged_only_exact():
    ix = fake_index({"lr8": by_w(0.95, 0.97, 1.0), "lr4": by_w(0.98, 1.0, 1.0), "exact": by_w(0.1, 0.2, 0.3)})
    d = R.decide(ix)
    assert d["status"] == "challenged" and d["why"].startswith("(a) only exact meets G1 among exact, diag, lr4 and lr8")


def test_decide_challenged_matched_calls():
    ix = fake_index({"lr8": by_w(0.5, 0.6, 0.8), "xsync8": by_w(0.9, 1.0, 1.0), "xramp8": by_w(0.48, 0.59, 0.8)})
    d = R.decide(ix)
    assert d["status"] == "challenged" and d["why"].startswith("(b)")
    for v in d["G2"]["per"].values():  # both placements are compared and reported
        assert set(v["vs"]) == {"xsync8", "xramp8"} and v["vs"]["xsync8"]["better"] and not v["vs"]["xramp8"]["better"]
    assert len(d["g1_cells_lost_to_matched"]) == 12


def test_review_f1_small_paired_advantage_is_not_a_challenge():
    """RV-0030#F1: lr8 wins every paired comparison against both placements but by < 10 %: G2 fails, yet no
    placement is at least as good, so the status is inconclusive, not challenged (b)."""
    ix = fake_index({"lr8": by_w(0.80, 0.80, 0.80), "xsync8": by_w(0.85, 0.85, 0.85),
                     "xramp8": by_w(0.86, 0.86, 0.86)}, base_E=100.0)
    d = R.decide(ix)
    assert d["G1"]["meets"] and not d["G2"]["meets"]
    assert d["g1_cells_lost_to_matched"] == [] and not d["challenged_b"]
    assert d["status"] == "inconclusive"


def test_review_f2_g2_needs_each_placement():
    """RV-0030#F2: lr8 beats xsync8 on every pair but loses to xramp8 on 4 of 5: the cell does not count for G2
    (a lower marginal median no longer selects one placement)."""
    lr8 = [1, 2, 3, 100, 200]
    xs = [2, 3, 4, 150, 250]
    xr = [0.8, 1.5, 5, 90, 180]
    cellix = {"lr8": {i: {"E": v} for i, v in enumerate(lr8)}, "xsync8": {i: {"E": v} for i, v in enumerate(xs)},
              "xramp8": {i: {"E": v} for i, v in enumerate(xr)}}
    c = (10, "0", 8, 0.01)
    res = R.count_better({c: cellix}, [c], "lr8", ("xsync8", "xramp8"))
    v = res["per"][R.cell_key(c)]
    assert v["vs"]["xsync8"]["better"] and not v["vs"]["xramp8"]["better"] and res["n"] == 0
    assert R.as_good(cellix, "xramp8", "lr8")["as_good"]


def test_review_f3_exclusivity_includes_diag():
    """RV-0030#F3: lr8 and lr4 fail, exact and diag both clear G1: not 'only the exact inverse works'."""
    ix = fake_index({"lr8": by_w(0.99, 0.99, 0.99), "lr4": by_w(0.99, 0.99, 0.99), "exact": by_w(0.1, 0.1, 0.1),
                     "diag": by_w(0.4, 0.4, 0.4)}, base_E=100.0)
    d = R.decide(ix)
    assert d["G1_diag"]["meets"] and not d["challenged_a"] and d["status"] == "inconclusive"


def test_markdown_cell_labels_have_no_bars():
    """RV-0030#F5: table rows must not split a cell key into several columns."""
    ix = fake_index({"lr8": by_w(0.5, 0.6, 0.8)})
    filler = {"diverged": False, "disabled_reasons": "", **{k: 0.0 for k in (
        "E_ramp", "E_post", "e_end", "align", "resid", "cap_frac", "max_ratio", "calls_used", "calls_all",
        "r_eff_used_min", "r_eff_used_max", "n_disabled", "n_extra")}}
    for c in ix:
        for arm in ix[c]:
            for i in ix[c][arm]:
                ix[c][arm][i] = {**filler, **ix[c][arm][i]}
    d = R.decide(ix)
    sec = R.secondary(ix, {})
    md = R.markdown(d, sec, R.per_cell_table(ix, "main"))
    for line in md.splitlines():
        if line.startswith("| k"):
            assert "|" not in line.split(" | ")[0][2:], line


def test_decide_partial_matched_is_inconclusive():
    # lr8 beats base in all 12 gate cells and the matched arm in 6 (kappa 10, and kappa 100 at phi 0): exactly half
    # lost is not "more than half" -> not challenged (b); G2 has 6 < 8 cells -> inconclusive
    def xr(k, p, w, s):
        keep = k == 10 or (k == 100 and p == "0")
        return [0.9 if keep else 0.45] * 5 if w != 128 else [0.8] * 5
    ix = fake_index({"lr8": by_w(0.5, 0.6, 0.8), "xramp8": xr})
    d = R.decide(ix)
    assert d["G2"]["n"] == 6 and d["status"] == "inconclusive" and "G2" in d["why"]
