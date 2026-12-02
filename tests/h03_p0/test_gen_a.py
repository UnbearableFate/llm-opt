"""Semantic tests of generator A (docs/start/H03 § 4 P0)."""

from __future__ import annotations

import numpy as np
import pytest

from physopt.p0.h03 import core, gen_a


@pytest.mark.parametrize("size", gen_a.SIZES)
@pytest.mark.parametrize("delta", gen_a.DELTAS)
@pytest.mark.parametrize("ratio", gen_a.RATIOS)
@pytest.mark.parametrize("rho", gen_a.RHOS)
def test_state_is_consistent(size, delta, ratio, rho):
    rng = np.random.default_rng(0)
    st = gen_a.build_state(size, delta, ratio, rho, rng)
    m = n = size
    C4 = st["C"].reshape(m, n, m, n)
    # the factors are exactly the partial traces of the full second moment
    np.testing.assert_allclose(np.einsum("ijkj->ik", C4), st["L"], atol=1e-10)
    np.testing.assert_allclose(np.einsum("ijil->jl", C4), st["R"], atol=1e-10)
    assert np.linalg.eigvalsh(st["C"]).min() > -1e-10
    # stored V is the exact diagonal of C in the canonical basis
    np.testing.assert_allclose(
        core.exact_diag(st["C"], st["UL"], st["UR"]), st["V"], rtol=1e-10, atol=1e-12
    )
    # heterogeneity inside the cluster block at column j1 is exactly the ratio
    col = st["V"][st["cluster"], st["j1"]]
    assert col.max() / col.min() == pytest.approx(ratio, rel=1e-12)
    # the canonical eigenbasis diagonalises L
    assert core.recon_residual(st["L"], st["UL"]) < 1e-12


def test_cluster_rotation_angles():
    rng = np.random.default_rng(1)
    for k in (2, 4):
        P = np.eye(2) if k == 2 else gen_a.haar(rng, k)
        R = gen_a.cluster_rotation(k, np.deg2rad(30), P)
        assert core.orth_error(R) < 1e-12
        ang = np.degrees(np.arccos(np.clip(np.linalg.eigvals(R).real, -1, 1)))
        np.testing.assert_allclose(np.sort(ang), 30.0, atol=1e-9)


def test_clusters_form_only_below_tau():
    for size in gen_a.SIZES:
        for delta in gen_a.DELTAS:
            lam, g, _ = gen_a.spectra(size, delta)
            groups = core.gap_groups(lam, core.eps_lambda(np.diag(lam)))
            sizes = sorted(len(x) for x in groups)
            if delta in gen_a.CLUSTERED_DELTAS:
                assert sizes[-1] == len(g)
            else:
                assert sizes[-1] == 1


def test_seed_output_shapes_and_zero_angle():
    out = gen_a.run_seed(4, 0.0, 16, 0.5, seed=0)
    assert out["S"].shape == (len(gen_a.ARMS), len(gen_a.THETAS_DEG))
    np.testing.assert_array_equal(out["S"][:, 0], 0.0)  # theta = 0 is the reference
    assert out["scale_err"] < 1e-12


def test_criteria_on_a_small_run(tmp_path):
    crit = gen_a.run(tmp_path, n_seeds=3)
    assert set(crit) == {
        "A0_all_finite",
        "A1_sharing_invariant",
        "A2_sensitivity_without_sharing",
        "A3_control_no_cluster",
        "pass",
    }
    for f in (
        "raw.npz",
        "summary.csv",
        "extras.csv",
        "criteria.json",
        "provenance.json",
        "summary.md",
    ):
        assert (tmp_path / f).exists()
    assert crit["A1_sharing_invariant"]["pass"]
    assert crit["A3_control_no_cluster"]["pass"]


def _stats_from(n_seeds=2):
    stats = {}
    for cfg in gen_a.configs():
        rows = [gen_a.run_seed(*cfg, seed) for seed in range(n_seeds)]
        stats[cfg] = {
            "S": np.stack([r["S"] for r in rows]),
            "left_cluster_sizes": [r["left_cluster_sizes"] for r in rows],
        }
    return stats


def test_nonfinite_values_fail_every_gate_they_touch():
    stats = _stats_from()
    assert gen_a.criteria(stats)["pass"]
    # a NaN in a clustered config, in a ratio-16 config and in the control: the run must fail
    keys = [(4, 0.0, 16, 0.0), (8, 1e-2, 16, 0.5), (4, 0.1, 4, 0.0)]
    for k in keys:
        stats[k]["S"][0, 0, 1] = np.nan
    stats[(4, 0.0, 16, 0.0)]["S"][:, gen_a.ARMS.index("share_w1"), :] = np.nan
    crit = gen_a.criteria(stats)
    assert not crit["pass"]
    assert not crit["A0_all_finite"]["pass"]
    assert sorted(map(tuple, crit["A0_all_finite"]["nonfinite_configs"])) == sorted(keys)
    # every gate's statistic is still finite (computed from the finite configs)
    assert np.isfinite(crit["A1_sharing_invariant"]["max_S_full_sharing_clustered"])
    assert np.isfinite(
        crit["A2_sensitivity_without_sharing"]["min_median_S_transport_fullref_r16_45deg"]
    )
