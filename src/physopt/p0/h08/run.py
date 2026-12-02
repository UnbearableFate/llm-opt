"""H08-P0 runner and pre-registered analysis (E-0011; research/work/T-0027/plan.md on sr/T-0027).

    python -m physopt.p0.h08.run --out OUT --workers 8 [--smoke]

Parts: U (scalar intermittent Kalman unit), A (intermittent sketch), B screen (history-only compression), B anchors
(full momentum / no history), B eta check, B fine-rho; then, from the fitted indicator and the screen brackets,
B extension (20 seeds x 20,000 steps, doubled label window) and the allocation arm. Writes result.json,
summary.md, b_windows.csv.gz, a_runs.csv.gz, provenance.json under OUT. --smoke runs a tiny grid (pipeline check).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from physopt.p0.h08 import alloc as AL
from physopt.p0.h08 import analysis as A
from physopt.p0.h08 import core as C

ETA, BETA = 0.2, 0.9
# ---------------------------------------------------------------- U
U_A = (0.98, 1.02)
U_P = (0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.5, 1.0)
U_T, U_SEEDS = 5000, tuple(range(100, 110))
U_BURN = 1000
# ---------------------------------------------------------------- A
A_SIGMA = 0.01
A_T, A_CHECK = 10000, (1250, 2500, 5000, 10000)
A_SEEDS = tuple(range(100, 120))
A_RATIOS = (1 / 16, 1 / 4, 1.0)
A_PC = {
    1 / 16: 0.38,
    1 / 4: 0.113,
    1.0: 0.067,
}  # pilot centres (research/work/T-0027/trials/pilot_A2)
A_P = {rr: tuple(float(pc * 2 ** (k / 8)) for k in range(-4, 5)) for rr, pc in A_PC.items()}
A_FIT = [(d, om) for d in (64, 128, 256) for om in (0.0, 1e-3)]
A_HO_OMEGA = [(64, 3e-3)]
A_HO_D = [(512, 0.0)]
A_HO_D_FULLONLY = [(1024, 0.0)]  # r/d = 1 only
A_HO_SEEDS = tuple(
    range(300, 320)
)  # held-out cells use instances disjoint from calibration (RV-0031 F4)
A_HO_SEEDS_1024 = tuple(range(300, 310))
A_N_REF = 5  # reference (p = 1, r = d) and negative control (p = 0): the first 5 seeds of the cell's seeds
# ---------------------------------------------------------------- B
B_SIGMAS = (0.0, 0.01)
B_RHOS = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4)
B_KS = (8, 32, 128)
B_T = 5000
B_SEEDS = {64: tuple(range(100, 110)), 128: tuple(range(100, 110)), 256: tuple(range(100, 105))}
B_HO_SEEDS = {  # held-out instances disjoint from calibration (RV-0031 F4); 8 at d 512 for the bootstrap (F6)
    64: tuple(range(300, 310)),
    128: tuple(range(300, 310)),
    512: tuple(range(300, 308)),
    1024: tuple(range(300, 302)),
}
B_T_D = {512: 2560, 1024: 2560}
B_T_COMMON = 2560  # layer-A rows in setting B use decision points t0 + 128 <= 2560 at every d
B_FIT_D, B_FIT_OMEGA = (64, 128, 256), (0.0, 1e-3)
B_HO_OMEGA_D, B_HO_OMEGA = (64, 128), (1e-4, 3e-3)
B_HO_D512 = dict(omega=(0.0, 1e-3), K=(32,), rhos=B_RHOS)
B_HO_D1024 = dict(omega=(1e-3,), K=(32,), rhos=(1 / 16, 1 / 4, 1 / 2, 3 / 4))
ETA_CHECK = (0.05, 0.5)
ETA_D, ETA_SEEDS = 64, tuple(range(100, 105))
FINE_RHOS = tuple(0.25 * 2 ** (k / 4) for k in (1, 2, 3, 5, 6))
FINE_D, FINE_OMEGA, FINE_K = (64, 128, 256, 512), 1e-3, 32
FINE_HO_D = 512
MIN_HO_CLUSTERS = A.MIN_CLUSTERS
EXT_D, EXT_SEEDS, EXT_T, EXT_L = 64, tuple(range(200, 220)), 20000, 256
ALLOC_SIGMAS, ALLOC_SEEDS, ALLOC_T = (0.0, 0.01), tuple(range(100, 110)), 5000
# ---------------------------------------------------------------- gates (pre-registered)
G1_AUC, G1_AUC_DROP, G1_MAE = 0.80, 0.05, 0.15
G1_FAIL_AUC, G1_FAIL_MAE = 0.70, 0.25
G1_DEGENERATE = (0.05, 0.95)
# G2: share of bracketed curves consistent (pass) / inconsistent (> 1 - G2_FAIL: fail)
G2_PASS, G2_FAIL = 0.80, 0.50
# at least 3 of the 9 stationary d-64 curves bracketed before G2 can pass or fail (RV-0031 F10)
G2_MIN_CURVES = 3
# gated B tags run before the indicator fit (RV-0031 F7)
GATED_PHASE1 = ("fit", "ho_omega", "ho_d", "fine")
U_CONS = (0.8, 1.25)


def rank_of(rho, d):
    return int(max(1, min(d, round(rho * d))))


# ================================================================= jobs
def job_u(a, p, seeds, T):
    out = C.run_kalman(a, p, T, seeds)
    e2, pv = out["err2"], out["P"]
    burn = min(U_BURN, T // 4)
    tail = pv[:, burn:].ravel()
    res = {
        "a": a,
        "p": p,
        "T": T,
        "mean_err2": float(np.mean(e2[:, burn:])),
        "mean_P": float(np.mean(tail)),
        "P_T": [float(v) for v in pv[:, -1]],
        "logP_T": [float(np.log(v)) for v in pv[:, -1]],
        "P_half": float(np.mean(pv[:, T // 2 :])),
        "frac_P_gt_100": float(np.mean(tail > 100.0)),
    }
    top = np.sort(tail)[-max(10, len(tail) // 100) :]
    res["hill_alpha"] = (
        float(1.0 / np.mean(np.log(top / top[0]))) if top[0] > 0 and np.ptp(top) > 0 else None
    )
    res["alpha_theory"] = (
        float(np.log(1 / (1 - p)) / (2 * np.log(a))) if (a > 1 and 0 < p < 1) else None
    )
    return ("U", res)


def job_a(d, rr, om, p, seeds, T, tag):
    prob = C.make_problem(d, seeds, om, A_SIGMA)
    r = rank_of(rr, d)
    out = C.run_a(prob, r, p, ETA, BETA, T)
    last = [None if not np.isfinite(v) else float(v) for v in out["loss_last"]]
    dlast = [None if not np.isfinite(v) else float(v) for v in out["dist_last"]]
    return (
        "A",
        {
            "tag": tag,
            "d": d,
            "rr": rr,
            "omega": om,
            "p": p,
            "r": r,
            "seeds": list(seeds),
            "tau": out["tau"].tolist(),
            "n_obs": out["n_obs"].tolist(),
            "loss_last": last,
            "dist_last": dlast,
        },
    )


def traces_finite(tr) -> bool:
    """Every recorded trace finite on its defined range (hcos and dsk start at step 1) (RV-0031 F7)."""
    full = ("loss", "dist", "cos", "relerr", "res", "rank")
    ok = all(np.all(np.isfinite(tr[k])) for k in full)
    return bool(ok and all(np.all(np.isfinite(tr[k][:, 1:])) for k in ("hcos", "dsk")))


def job_b(d, om, sigma, rho, K, eta, seeds, T, tag, Ls=(A.WINDOW, 256)):
    prob = C.make_problem(d, seeds, om, sigma)
    r = d if rho >= 1 else (0 if rho <= 0 else rank_of(rho, d))
    tr = C.run_b(prob, r, K, eta, BETA, T)
    res = {
        "tag": tag,
        "d": d,
        "omega": om,
        "sigma": sigma,
        "rho": (r / d),
        "rho_nominal": rho,
        "r": r,
        "K": K,
        "eta": eta,
        "T": T,
        "seeds": list(seeds),
        "loss_last": tr["loss"][:, -1000:].mean(1).tolist(),
        "dist_last": tr["dist"][:, -1000:].mean(1).tolist(),
        "mean_cos": np.nanmean(tr["cos"][:, A.BURN :], 1).tolist(),
        "mean_hcos": np.nanmean(tr["hcos"][:, A.BURN :], 1).tolist(),
        "mean_res": np.nanmean(tr["res"][:, A.BURN :], 1).tolist(),
        "finite": traces_finite(tr),
    }
    if 0 < r < d:
        res["windows"] = {
            L: {k: v.tolist() for k, v in A.window_table(tr, r / d, K, L).items()} for L in Ls
        }
    return ("B", res)


def job_alloc(policy, sigma, seeds, T, models):
    return (
        "ALLOC",
        {
            "policy": policy,
            "sigma": sigma,
            **AL.run_alloc(policy, sigma, seeds, T, ETA, BETA, models),
        },
    )


def _call(args):
    fn, kw = args
    t0 = time.time()
    kind, res = globals()[fn](**kw)
    res["seconds"] = time.time() - t0
    return kind, res


# ================================================================= grids
def grid(smoke: bool):
    """Phase-1 job list [(fn, kwargs, cost)]; cost is a rough relative estimate for scheduling."""
    jobs = []
    if smoke:
        jobs += [
            ("job_u", dict(a=a, p=p, seeds=U_SEEDS[:2], T=600))
            for a in U_A
            for p in (0.0, 0.04, 1.0)
        ]
        for rr in (1 / 4, 1.0):
            for p in (A_P[rr][0], A_P[rr][-1]):
                jobs.append(
                    ("job_a", dict(d=16, rr=rr, om=0.0, p=p, seeds=A_SEEDS[:3], T=400, tag="fit"))
                )
                jobs.append(
                    ("job_a", dict(d=32, rr=rr, om=0.0, p=p, seeds=A_SEEDS[:3], T=400, tag="ho_d"))
                )
        jobs.append(
            ("job_a", dict(d=16, rr=1.0, om=0.0, p=1.0, seeds=A_SEEDS[:3], T=400, tag="ref"))
        )
        jobs.append(
            ("job_a", dict(d=32, rr=1.0, om=0.0, p=1.0, seeds=A_SEEDS[:3], T=400, tag="ref"))
        )
        for d, tag, oms in (
            (16, "fit", (0.0, 1e-3)),
            (16, "ho_omega", (3e-3,)),
            (32, "ho_d", (1e-3,)),
        ):
            for om in oms:
                for sg in B_SIGMAS:
                    for rho in (1 / 8, 1 / 2, 3 / 4):
                        jobs.append(
                            (
                                "job_b",
                                dict(
                                    d=d,
                                    om=om,
                                    sigma=sg,
                                    rho=rho,
                                    K=32,
                                    eta=ETA,
                                    seeds=(100, 101),
                                    T=1200,
                                    tag=tag,
                                ),
                            )
                        )
                    for rho in (0.0, 1.0):
                        jobs.append(
                            (
                                "job_b",
                                dict(
                                    d=d,
                                    om=om,
                                    sigma=sg,
                                    rho=rho,
                                    K=32,
                                    eta=ETA,
                                    seeds=(100, 101),
                                    T=1200,
                                    tag="anchor",
                                ),
                            )
                        )
        return [(f, k, 1.0) for f, k in jobs]
    for a in U_A:
        for p in U_P:
            jobs.append(("job_u", dict(a=a, p=p, seeds=U_SEEDS, T=U_T), 1.0))
    a_cells = (
        [(d, om, "fit", A_RATIOS) for d, om in A_FIT]
        + [(d, om, "ho_omega", A_RATIOS) for d, om in A_HO_OMEGA]
        + [(d, om, "ho_d", A_RATIOS) for d, om in A_HO_D]
        + [(d, om, "ho_d", (1.0,)) for d, om in A_HO_D_FULLONLY]
    )
    for d, om, tag, ratios in a_cells:
        seeds = A_SEEDS if tag == "fit" else (A_HO_SEEDS_1024 if d == 1024 else A_HO_SEEDS)
        ref_seeds = seeds[:A_N_REF]
        for rr in ratios:
            for p in A_P[rr]:
                jobs.append(
                    (
                        "job_a",
                        dict(d=d, rr=rr, om=om, p=p, seeds=seeds, T=A_T, tag=tag),
                        len(seeds) * A_T * p * d * d * (rr * d + 8) * 1e-9,
                    )
                )
        jobs.append(
            (
                "job_a",
                dict(d=d, rr=1.0, om=om, p=1.0, seeds=ref_seeds, T=A_T, tag="ref"),
                len(ref_seeds) * A_T * d * d * 2e-8,
            )
        )
        jobs.append(
            ("job_a", dict(d=d, rr=1.0, om=om, p=0.0, seeds=ref_seeds, T=A_T, tag="neg"), 0.1)
        )
    b_cells = []
    for d in B_FIT_D:
        b_cells += [(d, om, "fit", B_KS) for om in B_FIT_OMEGA]
    for d in B_HO_OMEGA_D:
        b_cells += [(d, om, "ho_omega", B_KS) for om in B_HO_OMEGA]
    b_cells += [(512, om, "ho_d", B_HO_D512["K"]) for om in B_HO_D512["omega"]]
    b_cells += [(1024, om, "ho_d", B_HO_D1024["K"]) for om in B_HO_D1024["omega"]]
    for d, om, tag, ks in b_cells:
        seeds = B_SEEDS[d] if tag == "fit" else B_HO_SEEDS[d]
        T = B_T_D.get(d, B_T)
        rhos = B_HO_D1024["rhos"] if d == 1024 else B_RHOS
        for sg in B_SIGMAS:
            for rho in rhos:
                for K in ks:
                    jobs.append(
                        (
                            "job_b",
                            dict(
                                d=d,
                                om=om,
                                sigma=sg,
                                rho=rho,
                                K=K,
                                eta=ETA,
                                seeds=seeds,
                                T=T,
                                tag=tag,
                            ),
                            len(seeds) * T * d * d * (rho * d + 8) * 1e-9,
                        )
                    )
            for rho in (0.0, 1.0):
                jobs.append(
                    (
                        "job_b",
                        dict(
                            d=d,
                            om=om,
                            sigma=sg,
                            rho=rho,
                            K=32,
                            eta=ETA,
                            seeds=seeds,
                            T=T,
                            tag="anchor",
                        ),
                        len(seeds) * T * d * d * 1e-8,
                    )
                )
    for eta in ETA_CHECK:
        for om in B_FIT_OMEGA:
            for sg in B_SIGMAS:
                for rho in B_RHOS:
                    for K in B_KS:
                        jobs.append(
                            (
                                "job_b",
                                dict(
                                    d=ETA_D,
                                    om=om,
                                    sigma=sg,
                                    rho=rho,
                                    K=K,
                                    eta=eta,
                                    seeds=ETA_SEEDS,
                                    T=B_T,
                                    tag="eta",
                                ),
                                1.0,
                            )
                        )
                for rho in (0.0, 1.0):
                    jobs.append(
                        (
                            "job_b",
                            dict(
                                d=ETA_D,
                                om=om,
                                sigma=sg,
                                rho=rho,
                                K=32,
                                eta=eta,
                                seeds=ETA_SEEDS,
                                T=B_T,
                                tag="eta_anchor",
                            ),
                            0.5,
                        )
                    )
    for d in FINE_D:
        for sg in B_SIGMAS:
            for rho in FINE_RHOS:
                jobs.append(
                    (
                        "job_b",
                        dict(
                            d=d,
                            om=FINE_OMEGA,
                            sigma=sg,
                            rho=rho,
                            K=FINE_K,
                            eta=ETA,
                            seeds=B_HO_SEEDS[d] if d == FINE_HO_D else B_SEEDS[d],
                            T=B_T_D.get(d, B_T),
                            tag="fine",
                        ),
                        8 * B_T * d * d * (rho * d + 8) * 1e-9,
                    )
                )
    return jobs


# ================================================================= analysis helpers
def b_rows(results, tags, L=A.WINDOW, label="fail"):
    """Stack window tables of the B results with the given tags into arrays (+ cell ids, d, omega, sigma)."""
    cols = {
        k: [] for k in ("X", "y", "cell", "seed", "d", "omega", "sigma", "K", "rho", "t0", "cos_w")
    }
    for res in results:
        if res["tag"] not in tags or "windows" not in res:
            continue
        w = res["windows"][L]
        n = len(w["fail"])
        X = np.column_stack([np.asarray(w[f], float) for f in A.FEATURES])
        cols["X"].append(X)
        cols["y"].append(np.asarray(w[label], float))
        cid = f"d{res['d']}_om{res['omega']:g}_s{res['sigma']:g}_r{res['r']}_K{res['K']}_eta{res['eta']:g}"
        cols["cell"].append(np.array([cid] * n))
        cols["seed"].append(np.asarray(res["seeds"])[np.asarray(w["seed_idx"], int)])
        for k in ("d", "omega", "sigma", "K", "rho"):
            cols[k].append(np.full(n, res[k], float))
        cols["t0"].append(np.asarray(w["t0"], float))
        cols["cos_w"].append(np.asarray(w["cos_w"], float))
    if not cols["X"]:
        return None
    out = {k: np.concatenate(v) for k, v in cols.items()}
    ok = np.all(np.isfinite(out["X"]), axis=1) & np.isfinite(out["cos_w"])
    if not ok.all():  # only possible when a trace was non-finite (verdict check_code, RV-0031 F7)
        out = {k: v[ok] for k, v in out.items()}
    return out


def curve_fracs(results, tags, L=A.WINDOW, d_only=None):
    """Failure fraction per (d, omega, sigma, K) curve and rho: {(d, om, sg, K): {rho: frac}}."""
    out = {}
    for res in results:
        if res["tag"] not in tags or "windows" not in res or (d_only and res["d"] != d_only):
            continue
        key = (res["d"], res["omega"], res["sigma"], res["K"])
        out.setdefault(key, {})[res["rho"]] = float(np.mean(res["windows"][L]["fail"]))
    return out


def u_analysis(us):
    tab = {(r["a"], r["p"]): r for r in us}
    checks = {}
    cons = {}
    for (a, p), r in tab.items():
        if p > 0 and (a < 1 or p >= 0.16):
            cons[f"a{a}_p{p}"] = r["mean_err2"] / r["mean_P"]
    checks["U1_consistency"] = bool(all(U_CONS[0] <= v <= U_CONS[1] for v in cons.values()))
    ric = {}
    for a in U_A:
        if (a, 1.0) in tab:
            ric[f"a{a}"] = abs(tab[(a, 1.0)]["P_half"] / C.riccati_fixed_point(a, 1.0, 1.0) - 1)
    checks["U2_riccati"] = bool(all(v < 1e-6 for v in ric.values()))
    u3 = {}
    for a in U_A:  # p = 0: P_t follows P_t = a^2 P_{t-1} + q exactly (P_0 = 1, q = 1)
        if (a, 0.0) in tab:
            T = tab[(a, 0.0)]["T"]
            c = 1.0 / (a * a - 1.0)
            exact = a ** (2 * T) * (1.0 + c) - c
            u3[f"a{a}_p0"] = abs(float(np.mean(tab[(a, 0.0)]["P_T"])) / exact - 1)
    checks["U3_open_loop"] = bool(u3 and all(v < 1e-8 for v in u3.values()))
    passed = all(checks.values())
    return {
        "pass": passed,
        "checks": checks,
        "consistency": cons,
        "riccati_relerr": ric,
        "open_loop": u3,
        "table": [{k: v for k, v in r.items() if k not in ("P_T", "logP_T")} for r in us],
        "p_c_theory_a1.02": 1 - 1 / 1.02**2,
    }


def a_rows(a_results, tags, rr):
    rows = {k: [] for k in ("x", "T", "d", "k", "n", "cluster", "omega", "fit")}
    for res in a_results:
        if res["tag"] not in tags or abs(res["rr"] - rr) > 1e-12:
            continue
        for s, tau in zip(res["seeds"], res["tau"]):
            for T in A_CHECK_EFF:
                rows["x"].append(np.log2(res["p"]))
                rows["T"].append(T)
                rows["d"].append(res["d"])
                rows["k"].append(1.0 if 0 <= tau < T else 0.0)
                rows["n"].append(1.0)
                rows["cluster"].append(res["d"] * 10000 + s)  # instances are keyed by (seed, d)
                rows["omega"].append(res["omega"])
                rows["fit"].append(1.0 if res["tag"] == "fit" else 0.0)
    return {k: np.asarray(v, float) for k, v in rows.items()}


A_CHECK_EFF = A_CHECK


def a_analysis(a_results):
    out = {"boundaries": {}, "fss": {}, "indicator": {}, "reference": {}, "negative": {}}
    refs = {(r["d"], r["omega"]): r for r in a_results if r["tag"] == "ref"}
    out["reference_diverged"] = any(t >= 0 for r in refs.values() for t in r["tau"])
    for r in a_results:
        if r["tag"] == "neg":
            ref = refs.get((r["d"], r["omega"]))
            ratio = None
            if ref:
                ratio = (
                    float(
                        np.exp(
                            np.mean(
                                [
                                    np.log(a / b)
                                    for a, b in zip(r["loss_last"], ref["loss_last"])
                                    if a is not None and b is not None
                                ]
                            )
                        )
                    )
                    if ref["loss_last"][0]
                    else None
                )
            out["negative"][f"d{r['d']}_om{r['omega']:g}"] = {
                "diverged": int(np.sum(np.array(r["tau"]) >= 0)),
                "loss_ratio_vs_ref": ratio,
            }
    # divergence fraction by T per cell, and p_50 by interpolation in log2 p
    for r in a_results:
        if r["tag"] in ("ref", "neg"):
            continue
        tau = np.asarray(r["tau"])
        key = f"{r['tag']}|d{r['d']}|rr{r['rr']:.4f}|om{r['omega']:g}"
        out["boundaries"].setdefault(key, {})[f"{r['p']:.5f}"] = {
            str(T): float(np.mean((tau >= 0) & (tau < T))) for T in A_CHECK_EFF
        }
        ref = refs.get((r["d"], r["omega"]))
        if ref:
            lr = [
                np.log(a / b)
                for a, b in zip(r["loss_last"], ref["loss_last"])
                if a is not None and b is not None
            ]
            out["boundaries"][key][f"{r['p']:.5f}"]["loss_ratio_survivors"] = (
                float(np.exp(np.mean(lr))) if lr else None
            )
            dr = [
                np.log(a / b)
                for a, b in zip(r["dist_last"], ref["dist_last"])
                if a is not None and b is not None
            ]
            out["boundaries"][key][f"{r['p']:.5f}"]["dist_ratio_survivors"] = (
                float(np.exp(np.mean(dr))) if dr else None
            )
    p50 = {}
    for key, cells in out["boundaries"].items():
        ps = sorted(cells, key=float)
        for T in A_CHECK_EFF:
            f = [cells[p][str(T)] for p in ps]
            x = [np.log2(float(p)) for p in ps]
            c = None
            for i in range(
                len(ps) - 1, 0, -1
            ):  # highest crossing of 0.5 from above (fraction falls with p)
                if f[i - 1] >= 0.5 > f[i]:
                    c = x[i - 1] + (f[i - 1] - 0.5) / (f[i - 1] - f[i]) * (x[i] - x[i - 1])
                    break
            p50[f"{key}|T{T}"] = None if c is None else float(2**c)
    out["p50"] = p50
    # layer-A FSS per r/d family: fit d <= 256 (omega 0, 1e-3), held out d 512 / 1024 (omega 0)
    for rr in A_RATIOS:
        rows = a_rows(a_results, ("fit", "ho_d"), rr)
        if len(rows["x"]) == 0:
            continue
        fit = rows["fit"] > 0
        if fit.all() or (~fit).all():
            continue
        out["fss"][f"rr{rr:.4f}"] = A.fss_test(rows, fit, use_T=True)
    # boundary indicator for A (reported): logistic on (log2 p, log2 r/d) for divergence by A_T
    X, y, grp, cell = [], [], [], []
    for r in a_results:
        if r["tag"] in ("ref", "neg"):
            continue
        for s, tau in zip(r["seeds"], r["tau"]):
            X.append([np.log2(r["p"]), np.log2(r["rr"])])
            y.append(1.0 if tau >= 0 else 0.0)
            grp.append((r["tag"], r["d"], r["omega"]))
            cell.append(f"{r['tag']}|{r['d']}|{r['rr']}|{r['omega']}|{r['p']}")
    X, y, cell = np.asarray(X), np.asarray(y), np.asarray(cell)
    tag = np.array([g[0] for g in grp])
    if (tag == "fit").any():
        m = A.fit_logistic(X[tag == "fit"], y[tag == "fit"], 1e-2)
        for g in ("ho_omega", "ho_d"):
            sel = tag == g
            if sel.any():
                out["indicator"][g] = A.evaluate(
                    m, X[sel], y[sel], cell[sel], float(np.mean(y[tag == "fit"]))
                )
    return out


def g1_combine(statuses, n_expected: int) -> str:
    """fail if any named holdout fails; pass only if all expected holdouts pass; else unresolved."""
    if "fail" in statuses:
        return "fail"
    if len(statuses) == n_expected and all(s == "pass" for s in statuses):
        return "pass"
    return "unresolved"


def g1_group(model, rows, sel, auc_cv, base):
    ev = A.evaluate(model, rows["X"][sel], rows["y"][sel], rows["cell"][sel], base)
    degenerate = not (G1_DEGENERATE[0] <= ev["fail_rate"] <= G1_DEGENERATE[1])
    ok = ev["auc"] >= G1_AUC and ev["auc"] >= auc_cv - G1_AUC_DROP and ev["cell_mae"] <= G1_MAE
    bad = ev["auc"] < G1_FAIL_AUC or ev["cell_mae"] > G1_FAIL_MAE
    ev["status"] = (
        "unresolved" if degenerate else ("pass" if ok else ("fail" if bad else "unresolved"))
    )
    ev["degenerate"] = degenerate
    return ev


# ================================================================= main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    global A_CHECK_EFF
    if args.smoke:
        A_CHECK_EFF = (100, 200, 400)
    jobs = grid(args.smoke)
    jobs.sort(key=lambda j: -j[2])
    results = {"U": [], "A": [], "B": [], "ALLOC": []}
    for i, (kind, res) in enumerate(run_jobs([(f, k) for f, k, _ in jobs], args.workers)):
        results[kind].append(res)
        if (i + 1) % 50 == 0:
            print(f"[phase1] {i + 1}/{len(jobs)} jobs, {time.time() - t_start:.0f}s", flush=True)
    result = after_phase1(results, args.smoke, args.workers, t_start)
    result["wall_seconds"] = time.time() - t_start
    result["cpu_seconds_jobs"] = float(sum(r["seconds"] for k in results for r in results[k]))
    write_outputs(out_dir, results, result)
    print(
        json.dumps(
            {
                "verdict": result["verdict"],
                "G1": result["G1"]["status"],
                "G2": result["G2"]["status"],
                "layerA": result["layer_A"],
            },
            indent=1,
        )
    )


def run_jobs(jobs, workers: int):
    """Yield (kind, result) per job; workers <= 1 runs in-process (debugging, runner regression tests)."""
    if workers <= 1:
        yield from map(_call, jobs)
        return
    with Pool(workers) as pool:
        yield from pool.imap_unordered(_call, jobs, chunksize=1)


def nonfinite_cells(B, tags) -> list[str]:
    """Cells of gated B runs with a non-finite recorded trace (RV-0031 F7)."""
    return sorted(
        f"{r['tag']}:d{r['d']}_om{r['omega']:g}_s{r['sigma']:g}_r{r['r']}_K{r['K']}_eta{r['eta']:g}"
        for r in B
        if r["tag"] in tags and not r["finite"]
    )


def check_code_result(results, bad, smoke):
    """Invalid gated phase-1 input: stop before the indicator fit and phase 2, report the failing cells and the
    check_code verdict (RV-0031 F7)."""
    out = {"experiment": "E-0011", "hypothesis": "H-0030", "smoke": smoke, "short_circuit": True}
    out["U"] = u_analysis(results["U"])
    out["nonfinite_cells"] = list(bad)
    for k in ("G1", "G2"):
        out[k] = {"status": "not_evaluated"}
    out["layer_A"] = "not_evaluated"
    out["check_code_reasons"] = {
        "U_fail": not out["U"]["pass"],
        "nonfinite_B": bool(bad),
        "no_calibration_windows": not bad,
    }
    out["verdict"] = "check_code"
    return out


def ext_rhos(screen_rhos, lo, hi):
    """Extension rho points: the screen bracket plus one screen-grid neighbour on each side where it exists, so
    that a moved crossing can still be located (RV-0031 F10)."""
    rs = sorted(screen_rhos)
    i = rs.index(lo)
    assert rs[i + 1] == hi
    return rs[max(i - 1, 0) : i + 3]


def after_phase1(results, smoke: bool, workers: int, t_start: float):
    B = results["B"]
    # ---- gated phase-1 inputs must be finite before anything is fitted (RV-0031 F7)
    bad = nonfinite_cells(B, GATED_PHASE1)
    cal = b_rows(B, ("fit",))
    if bad or cal is None or len(cal["y"]) == 0:
        return check_code_result(results, bad, smoke)
    # ---- indicator fit on the calibration cells
    model, cv = A.fit_with_cv(cal["X"], cal["y"], cal["seed"])
    base = float(np.mean(cal["y"]))
    m_res, cv_res = A.fit_with_cv(cal["X"][:, :1], cal["y"], cal["seed"])
    m_e4, cv_e4 = A.fit_with_cv(cal["X"][:, 1:2], cal["y"], cal["seed"])
    models = {"indicator": model, "residual": m_res}
    # ---- brackets for the extension (screen fit cells at EXT_D, stationary curves)
    d_ext = 16 if smoke else EXT_D
    fr = curve_fracs(B, ("fit",), d_only=d_ext)
    brackets = {}
    for key, fr_rho in fr.items():
        d, om, sg, K = key
        if om == 0 and sg == 0:
            continue  # non-stationary (converging) curve: excluded from G2
        br = A.top_bracket(list(fr_rho), list(fr_rho.values()))
        if br is not None:
            brackets[key] = br
    jobs2 = []
    ext_seeds, ext_T = (EXT_SEEDS[:2], 1500) if smoke else (EXT_SEEDS, EXT_T)
    for (d, om, sg, K), (lo, hi) in brackets.items():
        for rho in ext_rhos(fr[(d, om, sg, K)], lo, hi):
            jobs2.append(
                (
                    "job_b",
                    dict(
                        d=d,
                        om=om,
                        sigma=sg,
                        rho=rho,
                        K=K,
                        eta=ETA,
                        seeds=ext_seeds,
                        T=ext_T,
                        tag="ext",
                        Ls=(EXT_L, A.WINDOW),
                    ),
                )
            )
    al_seeds, al_T = (ALLOC_SEEDS[:2], 900) if smoke else (ALLOC_SEEDS, ALLOC_T)
    for sg in ALLOC_SIGMAS:
        for pol in AL.POLICIES:
            jobs2.append(
                ("job_alloc", dict(policy=pol, sigma=sg, seeds=al_seeds, T=al_T, models=models))
            )
    for kind, res in run_jobs(jobs2, workers):
        results[kind].append(res)
    print(f"[phase2] done, {time.time() - t_start:.0f}s", flush=True)
    return analyse(results, model, cv, base, (m_res, cv_res), (m_e4, cv_e4), brackets, smoke)


def analyse(results, model, cv, base, res_fit, e4_fit, brackets, smoke):
    B, Aa = results["B"], results["A"]
    out = {"experiment": "E-0011", "hypothesis": "H-0030", "smoke": smoke}
    out["U"] = u_analysis(results["U"])
    out["indicator"] = {
        "features": list(A.FEATURES),
        "b": model["b"].tolist(),
        "mu": model["mu"].tolist(),
        "sd": model["sd"].tolist(),
        "cv": cv,
        "base_rate": base,
    }
    # ---- G1 held-out prediction, per named holdout (RV-0031 F3): every holdout must pass
    ho = b_rows(B, ("ho_omega", "ho_d"))
    g1 = {}
    groups = {}
    if ho is not None:
        d_ho = 32 if smoke else 512
        for om in sorted(set(ho["omega"][ho["d"] < d_ho].tolist())):
            groups[f"H_omega{om:g}"] = (ho["d"] < d_ho) & (ho["omega"] == om)
        for dv in sorted(set(ho["d"][ho["d"] >= d_ho].tolist())):
            groups[f"H_d{int(dv)}"] = ho["d"] == dv
        for g, sel in groups.items():
            g1[g] = g1_group(model, ho, sel, cv["auc_cv"], base)
        sub = {}
        for sg in B_SIGMAS:
            s_ = ho["sigma"] == sg
            sub[f"sigma{sg:g}"] = A.evaluate(model, ho["X"][s_], ho["y"][s_], ho["cell"][s_], base)
        g1["subgroups"] = sub
        g1["baselines"] = {
            "residual_only": {
                g: A.evaluate(res_fit[0], ho["X"][sel][:, :1], ho["y"][sel], ho["cell"][sel], base)
                for g, sel in groups.items()
            },
            "e4_only": {
                g: A.evaluate(e4_fit[0], ho["X"][sel][:, 1:2], ho["y"][sel], ho["cell"][sel], base)
                for g, sel in groups.items()
            },
            "cv": {"residual_only": res_fit[1], "e4_only": e4_fit[1]},
        }
    n_expected = 2 if smoke else 4  # H_omega1e-4, H_omega3e-3, H_d512, H_d1024 (smoke: 2)
    g1_status = g1_combine([g1[g]["status"] for g in groups], n_expected)
    out["G1"] = {"status": g1_status, "groups": list(groups), **g1}
    # relative-error label variant (reported)
    cal_rel = b_rows(B, ("fit",), label="fail_rel")
    ho_rel = b_rows(B, ("ho_omega", "ho_d"), label="fail_rel")
    if cal_rel is not None and ho_rel is not None and 0 < cal_rel["y"].mean() < 1:
        m_rel, cv_rel = A.fit_with_cv(cal_rel["X"], cal_rel["y"], cal_rel["seed"])
        out["relerr_label"] = {
            "cv": cv_rel,
            "heldout": A.evaluate(
                m_rel, ho_rel["X"], ho_rel["y"], ho_rel["cell"], float(cal_rel["y"].mean())
            ),
        }
    # eta check (reported): frozen indicator on eta 0.05 / 0.5 windows
    eta_rows = b_rows(B, ("eta",))
    if eta_rows is not None:
        out["eta_check"] = {}
        etas = np.array([float(c.split("_eta")[1]) for c in eta_rows["cell"]])
        for e in ETA_CHECK:
            s = etas == e
            if s.any():
                out["eta_check"][f"eta{e:g}"] = A.evaluate(
                    model, eta_rows["X"][s], eta_rows["y"][s], eta_rows["cell"][s], base
                )
    # ---- G2: window doubling on common decision times inside the extension runs (RV-0031 F5)
    ext = {}
    for res in B:
        if res["tag"] != "ext":
            continue
        key = (res["d"], res["omega"], res["sigma"], res["K"])
        w128, w256 = res["windows"][A.WINDOW], res["windows"][EXT_L]
        t_common = set(np.asarray(w256["t0"]).tolist())
        m128 = np.array([t in t_common for t in w128["t0"]])
        ext.setdefault(key, {})[res["rho"]] = {
            "frac_L128_common": float(np.mean(np.asarray(w128["fail"])[m128])),
            "frac_L256": float(np.mean(w256["fail"])),
            "frac_L128_all": float(np.mean(w128["fail"])),
        }
    g2_curves, statuses, reproduced = {}, [], []
    for key, (lo, hi) in brackets.items():
        e = ext.get(key, {})
        name = f"d{key[0]}_om{key[1]:g}_s{key[2]:g}_K{key[3]}"
        if not e:
            g2_curves[name] = {"bracket": [lo, hi], "ext": None, "status": "uninformative"}
            statuses.append("uninformative")
            reproduced.append(False)
            continue
        rs = sorted(e)
        b128 = A.top_bracket(rs, [e[r]["frac_L128_common"] for r in rs])
        b256 = A.top_bracket(rs, [e[r]["frac_L256"] for r in rs])
        st = g2_curve_status(b128, b256)
        rep = screen_bracket_reproduced(e, lo, hi)
        statuses.append(st)
        reproduced.append(rep)
        g2_curves[name] = {
            "bracket": [lo, hi],
            "ext": e,
            "bracket_L128_common": b128,
            "bracket_L256": b256,
            "status": st,
            "screen_bracket_reproduced_L128": rep,
        }
    g2_status = g2_of(statuses, 1 if smoke else G2_MIN_CURVES)
    out["G2"] = {
        "status": g2_status,
        "n_curves": len(statuses),
        "n_consistent": statuses.count("consistent"),
        "n_inconsistent": statuses.count("inconsistent"),
        "n_uninformative": statuses.count("uninformative"),
        "reproducibility_screen_to_ext": float(np.mean(reproduced)) if reproduced else None,
        "curves": g2_curves,
    }
    # window doubling inside the screen (reported): crossing at L 128 vs 256
    wd = {}
    f128, f256 = (
        curve_fracs(B, ("fit", "ho_omega", "ho_d")),
        curve_fracs(B, ("fit", "ho_omega", "ho_d"), L=256),
    )
    for key in f128:
        c1 = A.crossing(list(f128[key]), list(f128[key].values()))
        c2 = A.crossing(list(f256[key]), list(f256[key].values())) if key in f256 else None
        wd[f"d{key[0]}_om{key[1]:g}_s{key[2]:g}_K{key[3]}"] = {
            "log2rho50_L128": c1,
            "log2rho50_L256": c2,
        }
    out["window_doubling_screen"] = wd
    # ---- screen tables (reported)
    cells = []
    full = {
        (r["d"], r["omega"], r["sigma"], r["eta"]): r
        for r in B
        if r["tag"] in ("anchor", "eta_anchor") and r["r"] == r["d"]
    }
    for r in B:
        if r["tag"] in ("ext",):
            continue
        f = full.get((r["d"], r["omega"], r["sigma"], r["eta"]))
        paired = f and f["seeds"][: len(r["seeds"])] == r["seeds"]
        lr = (
            float(
                np.exp(
                    np.mean(
                        np.log(
                            np.asarray(r["loss_last"])
                            / np.asarray(f["loss_last"][: len(r["seeds"])])
                        )
                    )
                )
            )
            if paired
            else None
        )
        dr = (
            float(
                np.exp(
                    np.mean(
                        np.log(
                            np.asarray(r["dist_last"])
                            / np.asarray(f["dist_last"][: len(r["seeds"])])
                        )
                    )
                )
            )
            if paired
            else None
        )
        cells.append(
            {
                "tag": r["tag"],
                "d": r["d"],
                "omega": r["omega"],
                "sigma": r["sigma"],
                "rho": r["rho"],
                "r": r["r"],
                "K": r["K"],
                "eta": r["eta"],
                "loss_ratio_vs_full": lr,
                "dist_ratio_vs_full": dr,
                "dist_last": float(np.mean(r["dist_last"])),
                "fail_frac": float(np.mean(r["windows"][A.WINDOW]["fail"]))
                if "windows" in r
                else None,
                "mean_cos": float(np.mean(r["mean_cos"])),
                "mean_hcos": float(np.mean(r["mean_hcos"])),
                "mean_res": float(np.mean(r["mean_res"])),
            }
        )
    out["B_cells"] = cells
    # tuned-eta loss comparison at d = ETA_D (best of eta 0.05 / 0.2 / 0.5 per method)
    out["tuned_eta"] = tuned_eta(B, 16 if smoke else ETA_D)
    # ---- layer A
    out["A"] = a_analysis(Aa)
    fb = {}
    fine_d_ho = 32 if smoke else FINE_HO_D
    t_common_max = 1200 if smoke else B_T_COMMON  # same decision times at every d
    for sg in B_SIGMAS:
        rows = {k: [] for k in ("x", "T", "d", "k", "n", "cluster")}
        for r in B:
            if (
                "windows" not in r
                or r["omega"] != (1e-3 if not smoke else 1e-3)
                or r["sigma"] != sg
            ):
                continue
            if (
                r["K"] != (32 if not smoke else 32)
                or r["tag"] not in ("fine", "fit", "ho_d")
                or r["eta"] != ETA
            ):
                continue
            w = r["windows"][A.WINDOW]
            sidx = np.asarray(w["seed_idx"], int)
            tmask = np.asarray(w["t0"]) + A.WINDOW <= t_common_max
            for i, s in enumerate(r["seeds"]):
                m = (sidx == i) & tmask
                rows["x"].append(np.log2(r["rho"]))
                rows["T"].append(A.T0)
                rows["d"].append(r["d"])
                rows["k"].append(float(np.sum(np.asarray(w["fail"])[m])))
                rows["n"].append(float(np.sum(m)))
                rows["cluster"].append(r["d"] * 10000 + s)
        rows = {k: np.asarray(v, float) for k, v in rows.items()}
        if len(rows["x"]):
            fit = rows["d"] < fine_d_ho
            if fit.any() and (~fit).any():
                fb[f"sigma{sg:g}"] = A.fss_test(rows, fit, use_T=False)
    out["fss_B"] = fb
    fa = out["A"]["fss"]
    nA = sum(1 for v in fa.values() if v["sharp"])
    layer_a = {  # sharp = FSS wins, resolved, >= 8 held-out clusters, narrowing (RV-0031 F2, F6)
        "setting_A": bool(len(fa) == 3 and nA >= 2),
        "setting_A_sharp_families": nA,
        "setting_A_families": len(fa),
        "setting_B": bool(len(fb) == 2 and all(v["sharp"] for v in fb.values())),
        "setting_B_sharp_families": sum(1 for v in fb.values() if v["sharp"]),
    }
    out["layer_A"] = layer_a
    # ---- allocation (reported)
    out["alloc"] = alloc_summary(results["ALLOC"])
    # ---- verdict
    finite_ok = all(
        r["finite"] for r in B if r["tag"] in ("fit", "ho_omega", "ho_d", "ext", "fine")
    )
    check = (not out["U"]["pass"]) or (not finite_ok) or out["A"]["reference_diverged"]
    out["check_code_reasons"] = {
        "U_fail": not out["U"]["pass"],
        "nonfinite_B": not finite_ok,
        "A_reference_diverged": out["A"]["reference_diverged"],
    }
    out["verdict"] = verdict_of(check, g1_status, g2_status)
    return out


def screen_bracket_reproduced(e, lo, hi) -> bool:
    """Reported: the extension's top bracket over all sampled rho (window 128, all decision points) is the screen
    interval (lo, hi) (RV-0034 F1)."""
    rs = sorted(e)
    lo_k, hi_k = min(rs, key=lambda r: abs(r - lo)), min(rs, key=lambda r: abs(r - hi))
    return A.top_bracket(rs, [e[r]["frac_L128_all"] for r in rs]) == (lo_k, hi_k)


def g2_curve_status(b128, b256) -> str:
    """Per extension curve, from the top brackets of its sampled rho points at windows 128 and 256 (common
    decision times): consistent if the crossing lies in the same rho interval at both windows; inconsistent if
    it is located at one window only (it left the sampled range) or in different intervals; uninformative if
    located at neither (RV-0031 F10)."""
    if b128 is None and b256 is None:
        return "uninformative"
    return "consistent" if b128 == b256 else "inconsistent"


def g2_of(statuses, min_curves: int = G2_MIN_CURVES) -> str:
    """Over all screen-bracketed curves (an uninformative or missing extension counts toward neither side):
    pass if >= 80 % are consistent; fail if > 50 % are inconsistent; unresolved otherwise or with fewer than
    min_curves bracketed curves (RV-0031 F10)."""
    n = len(statuses)
    if n == 0 or n < min_curves:
        return "unresolved"
    if statuses.count("consistent") / n >= G2_PASS:
        return "pass"
    if statuses.count("inconsistent") / n > 1 - G2_FAIL:
        return "fail"
    return "unresolved"


def verdict_of(check: bool, g1: str, g2: str) -> str:
    """check_code > challenged (G1 or G2 fail) > supported (G1 and G2 pass) > inconclusive."""
    if check:
        return "check_code"
    if g1 == "fail" or g2 == "fail":
        return "challenged"
    if g1 == "pass" and g2 == "pass":
        return "supported"
    return "inconclusive"


def tuned_eta(B, d):
    tab = {}
    for r in B:
        if r["d"] != d or r["tag"] not in ("fit", "anchor", "eta", "eta_anchor"):
            continue
        key = (r["omega"], r["sigma"], r["r"], r["K"] if 0 < r["r"] < r["d"] else 0)
        tab.setdefault(key, {})[r["eta"]] = float(
            np.exp(np.mean(np.log(r["loss_last"][: len(ETA_SEEDS)])))
        )
    out = {}
    for (om, sg, rr, K), by_eta in tab.items():
        fkey = (om, sg, d, 0)
        if fkey not in tab:
            continue
        fbest = min(tab[fkey].values())
        out[f"om{om:g}_s{sg:g}_r{rr}_K{K}"] = {
            "best_eta": min(by_eta, key=by_eta.get),
            "best_loss_ratio_vs_full_best": min(by_eta.values()) / fbest,
            "loss_ratio_eta0.2": by_eta.get(ETA, float("nan")) / tab[fkey].get(ETA, float("nan")),
        }
    return out


def alloc_summary(rows):
    out = {}
    by = {(r["sigma"], r["policy"]): r for r in rows}
    for sg in ALLOC_SIGMAS:
        for pol in AL.POLICIES:
            r = by.get((sg, pol))
            if r is None:
                continue
            out[f"s{sg:g}_{pol}"] = {
                k: float(np.mean(r[k]))
                for k in ("fail", "cos", "loss_ratio", "n_changes", "n_rejected", "n_requests")
            }
        ind = by.get((sg, "indicator"))
        if ind is None:
            continue
        for other in ("uniform", "random", "residual"):
            o = by.get((sg, other))
            if o is None:
                continue
            dlt = np.asarray(ind["fail"]) - np.asarray(o["fail"])
            n = len(dlt)
            se = float(np.std(dlt, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
            out[f"s{sg:g}_indicator_minus_{other}_fail"] = {
                "mean": float(dlt.mean()),
                "se": se,
                "n": n,
            }
    return out


def write_outputs(out_dir: Path, results, result):
    with open(out_dir / "result.json", "w") as f:
        json.dump(
            result,
            f,
            indent=1,
            default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
            allow_nan=True,
        )
    with gzip.open(out_dir / "b_windows.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "tag",
                "d",
                "omega",
                "sigma",
                "r",
                "rho",
                "K",
                "eta",
                "seed",
                "t0",
                *A.FEATURES,
                "cos_w",
                "rel_w",
                "fail",
                "fail_rel",
                "L",
            ]
        )
        for r in results["B"]:
            for L, tab in r.get("windows", {}).items():
                if L != A.WINDOW and r["tag"] != "ext":
                    continue  # the doubled window is written only where it is gated (extension)
                for i in range(len(tab["fail"])):
                    w.writerow(
                        [
                            r["tag"],
                            r["d"],
                            r["omega"],
                            r["sigma"],
                            r["r"],
                            f"{r['rho']:.6f}",
                            r["K"],
                            r["eta"],
                            r["seeds"][tab["seed_idx"][i]],
                            tab["t0"][i],
                            *[f"{tab[k][i]:.6g}" for k in A.FEATURES],
                            f"{tab['cos_w'][i]:.6g}",
                            f"{tab['rel_w'][i]:.6g}",
                            tab["fail"][i],
                            tab["fail_rel"][i],
                            L,
                        ]
                    )
    with gzip.open(out_dir / "a_runs.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "d", "rr", "r", "omega", "p", "seed", "tau", "n_obs", "loss_last"])
        for r in results["A"]:
            for s, t, no, ll in zip(r["seeds"], r["tau"], r["n_obs"], r["loss_last"]):
                w.writerow(
                    [
                        r["tag"],
                        r["d"],
                        f"{r['rr']:.6f}",
                        r["r"],
                        r["omega"],
                        f"{r['p']:.6g}",
                        s,
                        t,
                        no,
                        "" if ll is None else f"{ll:.6g}",
                    ]
                )
    with open(out_dir / "summary.md", "w") as f:
        f.write(summary_md(result))
    prov = {
        "argv": sys.argv,
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "omp": os.environ.get("OMP_NUM_THREADS"),
    }
    try:
        prov["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        prov["dirty"] = bool(
            subprocess.check_output(["git", "status", "--porcelain", "src"], text=True).strip()
        )
    except Exception:  # noqa: BLE001
        pass
    with open(out_dir / "provenance.json", "w") as f:
        json.dump(prov, f, indent=1)


def summary_md(r):
    L = [
        "# E-0011 (H08-P0) summary\n",
        f"verdict: **{r['verdict']}**  (check_code reasons: {r['check_code_reasons']})\n",
    ]
    L.append(f"- U Kalman unit: pass={r['U']['pass']} {r['U']['checks']}")
    if r.get("short_circuit"):
        L.append("- stopped before the indicator fit: invalid gated phase-1 input (RV-0031 F7)")
        L += [f"  - non-finite: {c}" for c in r["nonfinite_cells"]]
        return "\n".join(L) + "\n"
    cv = r["indicator"]["cv"]
    L.append(
        f"- indicator: lam={cv['lam']}, CV AUC={cv['auc_cv']:.3f}, base rate={r['indicator']['base_rate']:.3f}"
    )
    for g in r["G1"].get("groups", []):
        if g in r["G1"]:
            e = r["G1"][g]
            L.append(
                f"- G1 {g}: {e['status']} AUC={e['auc']:.3f} PR-AUC={e['pr_auc']:.3f} cell MAE={e['cell_mae']:.3f}"
                f" fail rate={e['fail_rate']:.3f} n={e['n']}"
            )
    L.append(
        f"- G1: **{r['G1']['status']}**; G2: **{r['G2']['status']}** (of {r['G2']['n_curves']} bracketed"
        f" curves: consistent {r['G2']['n_consistent']}, inconsistent {r['G2']['n_inconsistent']},"
        f" uninformative {r['G2']['n_uninformative']}; screen bracket reproduced"
        f" {r['G2']['reproducibility_screen_to_ext']})"
    )
    L.append(f"- layer A: {r['layer_A']}")
    for k, v in r["A"]["fss"].items():
        L.append(
            f"  - A {k}: dev {v['dev_heldout']} best smooth {v['best_smooth']} CI {v['diff_ci']}"
            f" wins={v['fss_wins']} beta_d={v['beta_d']:.3f} beta_T={v['beta_T']} widths={v['width_per_d']}"
            f" clusters={v['n_heldout_clusters']} sharp={v['sharp']}"
        )
    for k, v in r["fss_B"].items():
        L.append(
            f"  - B {k}: dev {v['dev_heldout']} best smooth {v['best_smooth']} CI {v['diff_ci']}"
            f" wins={v['fss_wins']} beta_d={v['beta_d']:.3f} beta_T={v['beta_T']} widths={v['width_per_d']}"
            f" clusters={v['n_heldout_clusters']} sharp={v['sharp']}"
        )
    L.append("\n## allocation (reported)\n")
    for k, v in r["alloc"].items():
        L.append(f"- {k}: {v}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
