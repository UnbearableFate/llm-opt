"""H03-P0 generator A: basis-change sensitivity in a fixed physical state (FP64, CPU).

docs/start/H03_degenerate_subspace_soap.md § 4 P0 "生成器 A" and § 5 (S_basis).

One physical state per (config, seed): Kronecker factors L, R with a near-degenerate left cluster,
the full second-moment history C (in original coordinates; its partial traces are exactly L and R),
and a first moment M ~ N(0, C). The stored diagonal state V_old is the exact diagonal of C in the
canonical eigenbasis (U_L, U_R). A refresh then returns a basis Q_theta that differs from U_L only by
a rotation of angle theta inside the near-degenerate subspace; each arm turns (state, Q_theta) into
an update, and S_basis(theta) = ||U(theta) - U(0)|| / (||U(0)|| + 1e-12) per arm.

    uv run --frozen python -m physopt.p0.h03.gen_a --out OUT
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from physopt.p0.h03 import core

SIZES = (4, 8)
DELTAS = (0.0, 1e-4, 1e-2, 1e-1)
RATIOS = (1, 4, 16)
RHOS = (0.0, 0.5)
THETAS_DEG = (0, 15, 45, 90)
N_SEEDS = 50
ARMS = (
    "plain",  # V kept as stored, no transport
    "transport",  # diagonal-approximation transport (B1)
    "full_ref",  # exact diagonal from the full C (exact transport reference)
    "align",  # Procrustes alignment to the old basis inside gap groups, then transport (B2)
    "share_w0.25",  # transport + cluster sharing, omega = 0.25
    "share_w0.5",  # transport + cluster sharing, omega = 0.5
    "share_w1",  # transport + cluster sharing, omega = 1 (full sharing)
    "align_share",  # alignment + transport + full sharing (B3)
    "plain_share",  # no transport + full sharing
    "full_ref_share",  # exact diagonal + full sharing
)
SHARE_ARMS_FULL = ("share_w1", "align_share", "plain_share", "full_ref_share")
CLUSTERED_DELTAS = (0.0, 1e-4, 1e-2)  # relative gap < tau_in = 0.03
CONTROL_DELTA = 1e-1  # relative gap ~0.09 > tau_out: no cluster
TOL_INVARIANT = 1e-10
MIN_SENSITIVITY = 0.05


def spectra(size: int, delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Left spectrum (descending) with a near-degenerate cluster at the bottom, its cluster indices,
    and a well-separated right spectrum (descending)."""
    if size == 4:
        lam = np.array([100.0, 10.0, 1.0 + delta, 1.0])
        mu = np.array([30.0, 10.0, 3.0, 1.0])
    elif size == 8:
        lam = np.array(
            [300.0, 100.0, 30.0, 10.0, 1.0 + 3 * delta, 1.0 + 2 * delta, 1.0 + delta, 1.0]
        )
        mu = 2.0 ** np.arange(7, -1, -1)
    else:
        raise ValueError(size)
    cluster = np.arange(size // 2, size)
    return lam, cluster, mu


def haar(rng: np.random.Generator, d: int) -> np.ndarray:
    Z = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(Z)
    return Q * np.sign(np.diag(R))


def build_state(
    size: int, delta: float, ratio: float, rho: float, rng: np.random.Generator
) -> dict:
    """The fixed physical state of one seed (see module docstring)."""
    lam, g, mu = spectra(size, delta)
    m = n = size
    k = len(g)
    UL, UR = haar(rng, m), haar(rng, n)
    V = np.outer(lam, mu) / mu.sum()  # rows sum to lam, columns to mu * sum(lam) / sum(mu)
    j1, j2, jc = n - 1, n - 2, 0  # smallest, second smallest and largest right eigenvalue
    c = np.geomspace(1.0, ratio, k) if k > 1 else np.ones(1)
    c = rng.permutation(c / c.mean())
    b = V[g, j1].copy()
    new_j1 = b.mean() * c
    V[g, j2] -= new_j1 - b  # keep row sums (left factor) and column sums (right factor)
    V[g, j1] = new_j1
    if not np.all(V > 0):
        raise ValueError("non-positive second moment in construction")
    # second moment in the canonical eigenbasis; correlation rho inside the cluster at column j1 and
    # the opposite covariance at column jc, so the left factor (partial trace) stays diagonal
    CU = np.diag(V.reshape(-1))
    for a in range(k):
        for bb in range(k):
            if a == bb:
                continue
            ia, ib = g[a], g[bb]
            cov = rho * np.sqrt(V[ia, j1] * V[ib, j1])
            CU[ia * n + j1, ib * n + j1] += cov
            CU[ia * n + jc, ib * n + jc] -= cov  # cancels in L's partial trace
    if np.linalg.eigvalsh(CU).min() < -1e-12:
        raise ValueError("C is not PSD")
    K = np.kron(UL, UR)
    C = K @ CU @ K.T
    C = 0.5 * (C + C.T)
    w, E = np.linalg.eigh(C)
    Csqrt = (E * np.sqrt(np.clip(w, 0.0, None))) @ E.T
    M = (Csqrt @ rng.standard_normal(m * n)).reshape(m, n)
    L = UL @ np.diag(lam) @ UL.T
    mu = V.sum(axis=0)  # right factor spectrum = column sums = mu * sum(lam) / sum(mu) (same shape)
    R = UR @ np.diag(mu) @ UR.T
    return {
        "lam": lam,
        "mu": mu,
        "cluster": g,
        "UL": UL,
        "UR": UR,
        "V": V,
        "C": C,
        "M": M,
        "L": L,
        "R": R,
        "j1": j1,
        "j2": j2,
        "ratio": ratio,
    }


def cluster_rotation(k: int, theta: float, P: np.ndarray) -> np.ndarray:
    """k x k rotation whose principal angles all equal theta: P blockdiag(G, G, ..) P^T with Givens
    blocks G(theta) in the orthonormal frame P (k = 2: P = I, a plain Givens rotation)."""
    if k % 2:
        raise ValueError(k)
    G = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return P @ np.kron(np.eye(k // 2), G) @ P.T


def arm_direction(
    arm: str, st: dict, QL: np.ndarray, groups_L, groups_R
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(direction, V_use, basis used) of one arm for the refreshed basis QL (right basis fixed)."""
    UL, UR, V, C, M = st["UL"], st["UR"], st["V"], st["C"], st["M"]
    m, n = V.shape
    AL = core.averaging_matrix(groups_L, m)
    AR = core.averaging_matrix(groups_R, n)
    if arm.startswith("share_w"):
        base, omega = "transport", float(arm[len("share_w") :])
    elif arm.endswith("_share"):
        base, omega = arm[: -len("_share")], 1.0
    else:
        base, omega = arm, 0.0
    Q = QL
    if base == "plain":
        Vb = V
    elif base == "transport":
        Vb = core.transport_diag(V, UL, Q, UR, UR)
    elif base == "full_ref":
        Vb = core.exact_diag(C, Q, UR)
    elif base == "align":
        Q = core.align_to(QL, UL, groups_L)
        Vb = core.transport_diag(V, UL, Q, UR, UR)
    else:
        raise ValueError(arm)
    V_use = core.shared_V(Vb, AL, AR, omega) if omega > 0 else Vb
    return core.soap_direction(M, Q, UR, V_use), V_use, Q


def run_seed(size: int, delta: float, ratio: float, rho: float, seed: int) -> dict:
    """All arms and angles for one physical state."""
    di, ri = DELTAS.index(delta), RATIOS.index(ratio)
    rng = np.random.default_rng([size, di, ri, int(rho * 10), seed])
    st = build_state(size, delta, ratio, rho, rng)
    g = st["cluster"]
    groups_L = core.gap_groups(st["lam"], core.eps_lambda(st["L"]))
    groups_R = core.gap_groups(st["mu"], core.eps_lambda(st["R"]))
    P = np.eye(len(g)) if len(g) == 2 else haar(rng, len(g))  # rotation frame, same for all angles
    S = np.zeros((len(ARMS), len(THETAS_DEG)))
    transport_err = np.zeros(len(THETAS_DEG))
    align_recon = np.zeros(len(THETAS_DEG))
    eps_phys = np.zeros(len(THETAS_DEG))
    scale_err = 0.0
    dirs0 = {}
    for ti, tdeg in enumerate(THETAS_DEG):
        th = np.deg2rad(tdeg)
        Rk = cluster_rotation(len(g), th, P)
        QL = st["UL"].copy()
        QL[:, g] = st["UL"][:, g] @ Rk
        Lp = (
            QL @ np.diag(st["lam"]) @ QL.T
        )  # factor whose eigenbasis is QL (equal to L when delta = 0)
        eps_phys[ti] = np.linalg.norm(Lp - st["L"]) / np.linalg.norm(st["L"])
        Vt = core.transport_diag(st["V"], st["UL"], QL, st["UR"], st["UR"])
        Ve = core.exact_diag(st["C"], QL, st["UR"])
        # diagonal-approximation error on the cluster rows (the only rows the rotation touches)
        transport_err[ti] = np.linalg.norm((Vt - Ve)[g]) / np.linalg.norm(Ve[g])
        for ai, arm in enumerate(ARMS):
            d, V_use, Qa = arm_direction(arm, st, QL, groups_L, groups_R)
            if tdeg == 0:
                dirs0[arm] = d
            S[ai, ti] = core.rel_diff(d, dirs0[arm])
            if arm == "align":
                align_recon[ti] = core.recon_residual(Lp, Qa)
            if arm == "share_w1":  # group mean keeps every block's total second moment
                for gl in groups_L:
                    for gr in groups_R:
                        tot = Vt[np.ix_(gl, gr)].sum()
                        scale_err = max(scale_err, abs(V_use[np.ix_(gl, gr)].sum() - tot) / tot)
    share_bias = core.rel_diff(dirs0["share_w1"], dirs0["transport"])
    return {
        "S": S,
        "transport_err": transport_err,
        "align_recon": align_recon,
        "eps_phys": eps_phys,
        "scale_err": scale_err,
        "share_bias": share_bias,
        "left_cluster_sizes": [len(x) for x in groups_L],
        "right_cluster_sizes": [len(x) for x in groups_R],
        "het_ratio": float(st["V"][g, st["j1"]].max() / st["V"][g, st["j1"]].min()),
    }


def configs() -> list[tuple[int, float, int, float]]:
    return [(s, d, r, p) for s in SIZES for d in DELTAS for r in RATIOS for p in RHOS]


def criteria(stats: dict) -> dict:
    """Pre-registered checks (plan research/work/T-0010/plan.md § E-2).

    A1: in every clustered config (delta in CLUSTERED_DELTAS) the full-sharing arms have
        max over seeds and angles S <= TOL_INVARIANT.
    A2: at ratio 16, theta 45 deg, every clustered delta, size and rho: median S of `transport` and
        of `full_ref` >= MIN_SENSITIVITY.
    A3: at delta = CONTROL_DELTA no left cluster forms and S(share_w1) equals S(transport)
        (max |diff| <= 1e-12).
    A0: every S value of every config is finite (H03 § 2.2 step 11: a non-finite value is a
        failure, never skipped); the offending configs are listed.
    pass = A0 and A1 and A2 and A3. Ratio 4 is descriptive only (summary.md), not a gate.
    """
    nonfinite = [list(k) for k, st in stats.items() if not np.all(np.isfinite(st["S"]))]
    a1_worst = 0.0
    a2_min = np.inf
    a3_ok = True
    a3_diff = 0.0
    for key, st in stats.items():
        _, delta, ratio, _ = key
        S = st["S"]  # seeds x arms x thetas
        if not np.all(np.isfinite(S)):
            continue  # counted by A0; finite reductions below stay meaningful
        if delta in CLUSTERED_DELTAS:
            for arm in SHARE_ARMS_FULL:
                a1_worst = max(a1_worst, float(S[:, ARMS.index(arm), :].max()))
            if ratio == 16:
                t45 = THETAS_DEG.index(45)
                for arm in ("transport", "full_ref"):
                    a2_min = min(a2_min, float(np.median(S[:, ARMS.index(arm), t45])))
        if delta == CONTROL_DELTA:
            diff = np.abs(S[:, ARMS.index("share_w1"), :] - S[:, ARMS.index("transport"), :]).max()
            a3_diff = max(a3_diff, float(diff))
            if max(max(x) for x in st["left_cluster_sizes"]) > 1:
                a3_ok = False
    A0 = not nonfinite
    A1 = a1_worst <= TOL_INVARIANT
    A2 = bool(np.isfinite(a2_min)) and a2_min >= MIN_SENSITIVITY
    A3 = a3_ok and a3_diff <= 1e-12
    return {
        "A0_all_finite": {"pass": bool(A0), "nonfinite_configs": nonfinite},
        "A1_sharing_invariant": {
            "pass": bool(A1),
            "max_S_full_sharing_clustered": a1_worst,
            "tol": TOL_INVARIANT,
        },
        "A2_sensitivity_without_sharing": {
            "pass": bool(A2),
            "min_median_S_transport_fullref_r16_45deg": a2_min,
            "threshold": MIN_SENSITIVITY,
        },
        "A3_control_no_cluster": {"pass": bool(A3), "max_abs_diff_share_vs_transport": a3_diff},
        "pass": bool(A0 and A1 and A2 and A3),
    }


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def run(out: Path, n_seeds: int = N_SEEDS) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stats: dict = {}
    for cfg in configs():
        rows = [run_seed(*cfg, seed) for seed in range(n_seeds)]
        stats[cfg] = {
            "S": np.stack([r["S"] for r in rows]),
            "transport_err": np.stack([r["transport_err"] for r in rows]),
            "align_recon": np.stack([r["align_recon"] for r in rows]),
            "eps_phys": np.stack([r["eps_phys"] for r in rows]),
            "scale_err": np.array([r["scale_err"] for r in rows]),
            "share_bias": np.array([r["share_bias"] for r in rows]),
            "left_cluster_sizes": [r["left_cluster_sizes"] for r in rows],
            "het_ratio": np.array([r["het_ratio"] for r in rows]),
        }
    wall = time.time() - t0
    crit = criteria(stats)
    keys = list(stats)
    np.savez_compressed(
        out / "raw.npz",
        configs=np.array(keys, dtype=float),
        S=np.stack([stats[k]["S"] for k in keys]),
        transport_err=np.stack([stats[k]["transport_err"] for k in keys]),
        align_recon=np.stack([stats[k]["align_recon"] for k in keys]),
        eps_phys=np.stack([stats[k]["eps_phys"] for k in keys]),
        scale_err=np.stack([stats[k]["scale_err"] for k in keys]),
        share_bias=np.stack([stats[k]["share_bias"] for k in keys]),
        arms=np.array(ARMS),
        thetas_deg=np.array(THETAS_DEG),
    )
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["size", "delta", "ratio", "rho", "theta_deg", "arm", "S_median", "S_p90", "S_max"]
        )
        for k in keys:
            S = stats[k]["S"]
            for ai, arm in enumerate(ARMS):
                for ti, tdeg in enumerate(THETAS_DEG):
                    x = S[:, ai, ti]
                    w.writerow(
                        [
                            *k,
                            tdeg,
                            arm,
                            f"{np.median(x):.6g}",
                            f"{np.quantile(x, 0.9):.6g}",
                            f"{x.max():.6g}",
                        ]
                    )
    with open(out / "extras.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "size",
                "delta",
                "ratio",
                "rho",
                "theta_deg",
                "transport_err_median",
                "align_recon_median",
                "eps_phys_median",
                "share_bias_median",
                "scale_err_max",
                "het_ratio_median",
                "left_clusters",
            ]
        )
        for k in keys:
            st = stats[k]
            for ti, tdeg in enumerate(THETAS_DEG):
                w.writerow(
                    [
                        *k,
                        tdeg,
                        f"{np.median(st['transport_err'][:, ti]):.6g}",
                        f"{np.median(st['align_recon'][:, ti]):.6g}",
                        f"{np.median(st['eps_phys'][:, ti]):.6g}",
                        f"{np.median(st['share_bias']):.6g}",
                        f"{st['scale_err'].max():.3g}",
                        f"{np.median(st['het_ratio']):.6g}",
                        "+".join(map(str, st["left_cluster_sizes"][0])),
                    ]
                )
    prov = {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "numpy": np.__version__,
        "wall_seconds": wall,
        "n_seeds": n_seeds,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    (out / "criteria.json").write_text(json.dumps(crit, indent=2))
    (out / "provenance.json").write_text(json.dumps(prov, indent=2))
    (out / "summary.md").write_text(render_md(stats, crit, prov))
    return crit


def render_md(stats: dict, crit: dict, prov: dict) -> str:
    head = (
        f"commit {prov['commit']} dirty={prov['dirty']} "
        f"wall {prov['wall_seconds']:.1f}s seeds {prov['n_seeds']}"
    )
    lines = [
        "# E-2 · H03-P0 generator A",
        "",
        head,
        "",
        "## Criteria",
        "",
        "```json",
        json.dumps(crit, indent=2),
        "```",
        "",
        "## Median S_basis at theta = 45 deg (rows: size, delta, ratio, rho)",
        "",
    ]
    t45 = THETAS_DEG.index(45)
    lines.append("| size | delta | ratio | rho | " + " | ".join(ARMS) + " |")
    lines.append("|" + "---|" * (4 + len(ARMS)))
    for k, st in stats.items():
        vals = [f"{np.median(st['S'][:, ai, t45]):.3g}" for ai in range(len(ARMS))]
        lines.append(f"| {k[0]} | {k[1]:g} | {k[2]} | {k[3]:g} | " + " | ".join(vals) + " |")
    lines += ["", "## Median S_basis at theta = 90 deg", ""]
    t90 = THETAS_DEG.index(90)
    lines.append("| size | delta | ratio | rho | " + " | ".join(ARMS) + " |")
    lines.append("|" + "---|" * (4 + len(ARMS)))
    for k, st in stats.items():
        vals = [f"{np.median(st['S'][:, ai, t90]):.3g}" for ai in range(len(ARMS))]
        lines.append(f"| {k[0]} | {k[1]:g} | {k[2]} | {k[3]:g} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    a = ap.parse_args()
    crit = run(a.out, a.seeds)
    print(json.dumps(crit, indent=2))


if __name__ == "__main__":
    main()
