"""Semantic tests for H06-P0b (E-0013, H-0035): fresh instances, arms identical to E-0010's, matched accounting
(incl. the Lanczos count), the slow-mode split and the pre-registered decision rule with kry8 as the primary."""

from __future__ import annotations

import math

import numpy as np
import pytest

from physopt.p0.h06 import core as C
from physopt.p0.h06 import run as R
from physopt.p0.h06 import run_kry as K

T = C.T_DEFAULT
DEV = 900  # simulations in these tests use dev instance IDs only; the evidence instances are 5-9


# ---------------------------------------------------------------- grid and arms
def test_grid_and_fresh_instances():
    assert len(list(K.cells("main"))) == 54
    assert len(list(K.cells("d128"))) == 18
    assert K.SETS["main"]["inst"] == K.SETS["d128"]["inst"] == (5, 6, 7, 8, 9)
    assert not set(K.INSTANCES) & set(R.INSTANCES)  # disjoint from E-0010's evidence instances 0-4
    assert all(i < DEV for i in K.INSTANCES)  # and from the dev instances 900+
    # the grid is E-0010's main grid and its d = 128 set
    for s in ("main", "d128"):
        for key in ("d", "kappa", "phi", "w", "sigma"):
            assert K.SETS[s][key] == R.SETS[s][key]


def test_arms_identical_to_e0010():
    """kry8, lr8, exact and base are E-0010's arm definitions; the matched arms keep E-0010's rng tags."""
    for a in ("base", "exact", "kry8", "lr8"):
        assert K.CONTROL_ARMS[a] == R.CONTROL_ARMS[a], a
    for a in ("xsync_kry8", "xramp_kry8", "xsync8", "xramp8"):
        assert K.EXTRA_ARMS[a] == R.EXTRA_ARMS[a], a
    assert K.PRIMARY == "kry8"
    assert K.CONTROL_ARMS["kry8"] == {"kind": "lowrank", "K": 32, "cmu": 0.1, "alpha": 1.0, "cap": None, "r": 8,
                                      "basis": "krylov"}
    tags = [v[3] for v in K.EXTRA_ARMS.values()]
    assert len(tags) == len(set(tags))  # every extra-update arm has its own noise stream


def test_run_instance_reproduces_e0010_arms():
    """On the same cell and instance the shared arms give exactly E-0010's results (the runner reuses core.simulate
    and E-0010's matched plans)."""
    cell = {"set": "t", "d": 32, "kappa": 100, "phi": "pi/4", "w": 8, "sigma": 0.01}
    new = {r["arm"]: r for r in K.run_instance({"cell": cell, "inst": DEV + 1})}
    old = {r["arm"]: r for r in R.run_instance({"cell": cell, "inst": DEV + 1, "traj": False})[0]}
    assert set(new) == set(K.ARMS)
    for a in ("base", "exact", "kry8", "lr8", "xsync_kry8", "xramp_kry8", "xsync8", "xramp8"):
        for f in ("E", "calls_used", "calls_all", "n_extra", "align"):
            assert new[a][f] == old[a][f], (a, f)


def test_matched_counts_and_lanczos():
    cell = {"set": "t", "d": 32, "kappa": 10, "phi": "0", "w": 32, "sigma": 0.01}
    by = {r["arm"]: r for r in K.run_instance({"cell": cell, "inst": DEV + 2})}
    k8 = by["kry8"]
    assert k8["r_eff_used_min"] == k8["r_eff_used_max"] == 8
    assert k8["calls_used"] == 15 * k8["n_refresh_used"] > 0  # 2r - 1 products per used refresh
    assert by["kry4"]["calls_used"] == 7 * by["kry4"]["n_refresh_used"]
    assert by["kry1"]["calls_used"] == by["kry1"]["n_refresh_used"]  # U = h/||h||: one product (C)
    for name, (ctrl, _pl, count, _tag) in K.EXTRA_ARMS.items():
        c = by[ctrl]
        want = {"used": c["calls_used"], "all": c["calls_all"], "lanczos": 8 * c["n_refresh_used"]}[count]
        assert by[name]["n_extra"] == want, name
        assert by[name]["n_ctrl"] == 0
    assert by["xall_kry8"]["n_extra"] > by["xramp_kry8"]["n_extra"]


def test_lanczos_calls():
    # Arnoldi to r_eff: 2 r_eff - 1 charged; stopped early by an invariant subspace: 2 r_eff; Lanczos needs r_eff
    for r_eff in range(1, 9):
        assert K.lanczos_calls(2 * r_eff - 1) == r_eff
        assert K.lanczos_calls(2 * r_eff) == r_eff
    ctrl = {"used_refreshes": [(481, 15), (513, 15)], "calls_used": 30, "calls_all": 480}
    p = K.extra_plan("sync", "lanczos", ctrl, 32)
    assert p[480] == 8 and p[512] == 8 and p.sum() == 16
    p = K.extra_plan("ramp", "lanczos", ctrl, 32)
    ramp = C.ramp_steps(C.path(T, 32))
    assert p.sum() == 16 and set(np.nonzero(p)[0] + 1) <= set(ramp)
    np.testing.assert_array_equal(K.extra_plan("ramp", "used", ctrl, 32), R.extra_plan("ramp", "used", ctrl, 32))


def test_kry1_moves_along_current_h():
    """r = 1: the basis is the current h, so each used control displacement is parallel to that refresh's h."""
    S = C.make_system(32, 100, 0.0, DEV)
    arm = K.CONTROL_ARMS["kry1"]
    U, used = C._basis("krylov", 1, [], np.arange(1.0, 33.0), S["HA"], None)
    assert used == 0 and U.shape == (32, 1)
    np.testing.assert_allclose(U[:, 0], np.arange(1.0, 33.0) / np.linalg.norm(np.arange(1.0, 33.0)))
    o = C.simulate(S, 32, 0.0, arm)
    assert o["r_eff_used_max"] == 1 and o["calls_used"] == o["n_refresh_used"]


# ---------------------------------------------------------------- slow-mode split
def test_slow_error_partitions_e():
    S = C.make_system(32, 100, math.pi / 4, DEV + 3)
    for arm in ("base", "kry8"):
        o = C.simulate(S, 8, 0.01, K.CONTROL_ARMS[arm], traj=True)
        plain = C.simulate(S, 8, 0.01, K.CONTROL_ARMS[arm])
        assert o["E"] == plain["E"]  # recording the trajectory changes nothing
        full = K.slow_error(S, 8, o["traj"], o["stars"], 32)
        assert full == pytest.approx(o["E"], rel=1e-10)
        assert K.slow_error(S, 8, o["traj"], o["stars"], 0) == 0.0
        s8 = K.slow_error(S, 8, o["traj"], o["stars"], 8)
        assert 0.0 < s8 < o["E"]


def test_slow_modes_dominate_base_lag():
    """Sanity of the split: GD lag sits in the slow modes (relaxation time kappa/lambda_i)."""
    cell = {"set": "t", "d": 32, "kappa": 100, "phi": "0", "w": 8, "sigma": 0.0}
    by = {r["arm"]: r for r in K.run_instance({"cell": cell, "inst": DEV})}
    assert by["base"]["E_slow"] > 0.5 * by["base"]["E"]
    assert by["exact"]["E_slow"] < 0.1 * by["base"]["E_slow"]
    assert math.isnan(by["kry4"]["E_slow"]) and math.isnan(by["xramp_kry8"]["E_slow"])


# ---------------------------------------------------------------- decision rule
def fake_index(ratios: dict, base_E: float = 1.0) -> dict:
    """ratios: arm -> function(kappa, phi, w, sigma) -> list of 5 E ratios to base."""
    ix = {}
    for kappa in (10, 100, 1000):
        for phi in ("0", "pi/4"):
            for w in (8, 32, 128):
                for sigma in (0.0, 0.01, 0.1):
                    c = (kappa, phi, w, sigma)
                    ix[c] = {"base": {i: {"E": base_E, "E_slow": 0.5 * base_E} for i in range(5)}}
                    for arm in K.ARMS:
                        if arm == "base":
                            continue
                        f = ratios.get(arm, lambda *a: [1.0] * 5)
                        ix[c][arm] = {i: {"E": base_E * v, "E_slow": 0.5 * base_E * v} for i, v in enumerate(f(*c))}
    return ix


def by_w(v8, v32, v128):
    return lambda k, p, w, s: [{8: v8, 32: v32, 128: v128}[w]] * 5


def test_decide_supported():
    ix = fake_index({"kry8": by_w(0.5, 0.6, 0.8), "exact": by_w(0.1, 0.1, 0.1)})
    d = K.decide(ix)
    assert d["status"] == "supported", d["why"]
    assert d["G1"]["n"] == 12 and d["G2"]["n"] == 12 and len(d["G3"]["decreasing"]) == 6


def test_decide_ignores_secondary_arms():
    """lr8, kry4, kry1 and the Lanczos/all-calls matched arms never change the status."""
    good = {"kry8": by_w(0.5, 0.6, 0.8), "exact": by_w(0.1, 0.1, 0.1)}
    bad = {**good, "lr8": by_w(2.0, 2.0, 2.0), "kry4": by_w(0.2, 0.2, 0.2), "xramp_kry8_lz": by_w(0.3, 0.3, 0.3),
           "xall_kry8": by_w(0.3, 0.3, 0.3), "xramp8": by_w(0.3, 0.3, 0.3)}
    assert K.decide(fake_index(good))["status"] == K.decide(fake_index(bad))["status"] == "supported"


def test_decide_challenged_a():
    ix = fake_index({"kry8": by_w(0.95, 0.97, 1.0), "exact": by_w(0.1, 0.2, 0.3)})
    d = K.decide(ix)
    assert d["status"] == "challenged" and d["why"].startswith("(a)") and d["challenged_a"]


def test_decide_challenged_b():
    ix = fake_index({"kry8": by_w(0.5, 0.6, 0.8), "xsync_kry8": by_w(0.9, 1.0, 1.0),
                     "xramp_kry8": by_w(0.48, 0.59, 0.8)})
    d = K.decide(ix)
    assert d["status"] == "challenged" and d["why"].startswith("(b)")
    for v in d["G2"]["per"].values():
        assert set(v["vs"]) == {"xsync_kry8", "xramp_kry8"}
    assert len(d["g1_cells_lost_to_matched"]) == 12


def test_decide_small_matched_margin_is_inconclusive():
    """kry8 beats both placements on every pair but by < 10 %: G2 fails, no placement is at least as good."""
    ix = fake_index({"kry8": by_w(0.80, 0.80, 0.80), "xsync_kry8": by_w(0.85, 0.85, 0.85),
                     "xramp_kry8": by_w(0.86, 0.86, 0.86)}, base_E=100.0)
    d = K.decide(ix)
    assert d["G1"]["meets"] and not d["G2"]["meets"] and not d["challenged_b"]
    assert d["status"] == "inconclusive" and "G2" in d["why"]


def test_decide_g2_at_one_kappa_is_inconclusive():
    """G2 needs >= 8 cells over >= 2 kappa: beating the placements at kappa 10 only (4 cells) fails G2; the
    placements are not at least as good elsewhere (kry8 wins by < 10 %), so not (b)."""
    def xr(k, p, w, s):
        return [0.45] * 5 if k == 10 and w != 128 else [0.55] * 5
    ix = fake_index({"kry8": by_w(0.5, 0.5, 0.8), "xramp_kry8": xr}, base_E=10.0)
    d = K.decide(ix)
    assert d["G1"]["meets"] and d["G2"]["n"] == 0 and d["status"] in ("challenged", "inconclusive")
    # kappa 10: xramp (0.45) is at least as good as kry8 (0.5) in 4 of 12 G1 cells -> not more than half
    assert len(d["g1_cells_lost_to_matched"]) == 4 and d["status"] == "inconclusive"


def test_decide_g3_flat_benefit_is_inconclusive():
    ix = fake_index({"kry8": by_w(0.5, 0.5, 0.5)})
    d = K.decide(ix)
    assert d["status"] == "inconclusive" and "G3" in d["why"]


def test_markdown_renders_without_bars_in_cell_labels():
    ix = fake_index({"kry8": by_w(0.5, 0.6, 0.8)})
    filler = {"diverged": False, "disabled_reasons": "", **{k: 0.0 for k in (
        "E_ramp", "E_post", "e_end", "align", "resid", "cap_frac", "max_ratio", "calls_used", "calls_all",
        "r_eff_used_min", "r_eff_used_max", "n_disabled", "n_extra")}}
    for c in ix:
        for arm in ix[c]:
            for i in ix[c][arm]:
                ix[c][arm][i] = {**filler, **ix[c][arm][i]}
    d = K.decide(ix)
    sec = K.secondary(ix, {})
    md = K.markdown(d, sec, K.per_cell_table(ix, "main"))
    assert "Status (primary kry8): supported" in md
    for line in md.splitlines():
        if line.startswith("| k"):
            assert "|" not in line.split(" | ")[0][2:], line
    # slow split of the fake data: share 0.5 for every arm
    row = sec["slow_split"]["sigma=0.01"]["k10|0|w8|s0.01"]
    assert row["kry8"]["slow_share"] == pytest.approx(0.5) and row["kry8"]["slow_vs_base"] == pytest.approx(0.5)


def test_slow_split_unavailable_with_divergence():
    """RV-0035#F1: a divergent arm or base run makes the cell's split unavailable instead of a median over the
    survivors."""
    ix = fake_index({"kry8": by_w(0.1, 0.1, 0.1)})
    c = (10, "0", 8, 0.01)
    for i in (0, 1, 2):
        ix[c]["kry8"][i] = {"E": math.inf, "E_slow": math.inf}
    row = K.slow_split(ix, 0.01)["k10|0|w8|s0.01"]
    assert row["kry8"]["n_finite"] == 2 and row["kry8"]["n"] == 5
    assert all(math.isnan(row["kry8"][k]) for k in ("slow_share", "slow_vs_base", "fast_vs_base"))
    assert K._slow_cell(row["kry8"]) == "unavailable (2/5 finite)"
    assert row["base"]["n_finite"] == 5 and row["base"]["slow_vs_base"] == pytest.approx(1.0)
    other = K.slow_split(ix, 0.01)["k10|0|w32|s0.01"]["kry8"]
    assert other["n_finite"] == 5 and other["slow_vs_base"] == pytest.approx(0.1)
