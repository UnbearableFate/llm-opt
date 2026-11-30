"""H01-P0 runner and pre-registered analysis (H-0002; plan research/work/T-0025/plan.md § 3-5).

    python -m physopt.p0.h01.run all --out OUT --workers 4      (dev tuning -> eval -> summarize)
    python -m physopt.p0.h01.run dev|eval|summarize --out OUT [--workers N]

Stages write OUT/dev/<cell>.npz + OUT/selection.json, OUT/eval/<cell>.npz, then OUT/summary.{json,md},
OUT/per_cell.csv, OUT/recovery.csv. A stage refuses to run if its output already exists.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from physopt.p0.h01 import sim as M

# ---------------------------------------------------------------- pre-registered constants (protected)
LRS = tuple(2.5e-4 * 2.0 ** (k / 2) for k in range(21))  # 2.5e-4 .. 0.256
LAMS = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
DEV_SEEDS = tuple(range(1000, 1005))
EVAL_SEEDS = tuple(range(20))
C_OMEGAS = {"C_lo": 0.002, "C_hi": 0.01}
BENEFIT = 0.95  # a 5 % reduction counts as a practical benefit
STEP_SHARE = 0.5
UNIFORM_TOL = 1e-6
T_CRIT_19 = 2.093024054408263  # Student t, two-sided 95 %, df 19
BOOT = 10_000
BOOT_SEED = 2026
METRICS = ("cel", "fe_r", "fe_all", "mse_mc", "upd_rms", "r_mean", "clip_frac")
CURVES = ("rec", "upd_phase")
DEV_ARMS_FREE = ("F", "S", "U")  # no lambda
DEV_ARMS_LAM = ("D", "SD")
EVAL_ARMS = ("F", "S", "U", "D", "SD", "H", "Hp")


def all_cells() -> list[M.Cell]:
    return [M.Cell(w, s, a, g) for g, w, s, a in product(M.GNORMS, M.OMEGAS, M.SIGMAS, M.ARRIVALS)]


def p_cells(gnorm: str) -> list[M.Cell]:
    """The gated family P: burst arrival, omega > 0."""
    return [c for c in all_cells() if c.gnorm == gnorm and c.omega > 0 and c.block > 0]


def zero_cells(gnorm: str) -> list[M.Cell]:
    return [c for c in all_cells() if c.gnorm == gnorm and c.omega == 0]


def uniform_drift_cells(gnorm: str) -> list[M.Cell]:
    return [c for c in all_cells() if c.gnorm == gnorm and c.omega > 0 and c.block == 0]


def cell_from_key(key: str) -> M.Cell:
    for c in all_cells():
        if c.key == key:
            return c
    raise KeyError(key)


# ---------------------------------------------------------------- run lists
def _base(arm: str, lr: float, lam: float) -> M.Run:
    if arm == "F":
        return M.Run("fixed", 0.0, lr, label="F")
    if arm == "S":
        return M.Run("sample", 0.0, lr, label="S")
    if arm == "U":
        return M.Run("fixed", 0.0, lr, excite=True, label="U")
    if arm == "D":
        return M.Run("fixed", lam, lr, label="D")
    if arm == "SD":
        return M.Run("sample", lam, lr, label="SD")
    if arm in C_OMEGAS:
        return M.Run("sample", lam, lr, dsrc="const", dconst_omega=C_OMEGAS[arm], label=arm)
    raise KeyError(arm)


def dev_runs(cell: M.Cell) -> tuple[list[M.Run], list[dict]]:
    """Every (arm, lambda, lr) tuned on the dev seeds; C arms only in omega = 0 cells."""
    runs, meta = [], []
    lam_arms = DEV_ARMS_LAM + (tuple(C_OMEGAS) if cell.omega == 0 else ())
    for arm in DEV_ARMS_FREE:
        for j, lr in enumerate(LRS):
            runs.append(_base(arm, lr, 0.0))
            meta.append({"arm": arm, "lam": 0.0, "lr_index": j})
    for arm in lam_arms:
        for lam in LAMS:
            for j, lr in enumerate(LRS):
                runs.append(_base(arm, lr, lam))
                meta.append({"arm": arm, "lam": lam, "lr_index": j})
    return runs, meta


def eval_runs(cell: M.Cell, lam: float) -> tuple[list[M.Run], list[dict]]:
    """All arms at lambda*, every lr; H / Hp run in lockstep with SD / S at the same lr index."""
    arms = EVAL_ARMS + (tuple(C_OMEGAS) if cell.omega == 0 else ())
    nl = len(LRS)
    idx = {a: i for i, a in enumerate(arms)}
    runs, meta = [], []
    for arm in arms:
        for j, lr in enumerate(LRS):
            if arm == "H":  # S direction, SD per-step magnitude
                rn = M.Run("sample", 0.0, lr, mag_from=idx["SD"] * nl + j, label="H")
            elif arm == "Hp":  # SD direction, S per-step magnitude
                rn = M.Run("sample", lam, lr, mag_from=idx["S"] * nl + j, label="Hp")
            else:
                rn = _base(arm, lr, lam)
            runs.append(rn)
            meta.append(
                {"arm": arm, "lam": lam if arm not in ("F", "S", "U", "H") else 0.0, "lr_index": j}
            )
    return runs, meta


# ---------------------------------------------------------------- jobs
def _job(args: tuple) -> tuple[str, float]:
    stage, key, lam, out = args
    cell = cell_from_key(key)
    path = Path(out) / stage / f"{key}.npz"
    if path.exists():
        raise FileExistsError(path)
    t0 = time.time()
    if stage == "dev":
        runs, meta = dev_runs(cell)
        seeds = list(DEV_SEEDS)
    else:
        runs, meta = eval_runs(cell, lam)
        seeds = list(EVAL_SEEDS)
    res = M.simulate(cell, runs, seeds, steps=M.STEPS, warm=M.WARM)
    arrays = {k: res[k] for k in (*METRICS, *CURVES, "fail_step", "d_mean")}
    np.savez_compressed(
        path,
        arm=np.array([m["arm"] for m in meta]),
        lam=np.array([m["lam"] for m in meta]),
        lr_index=np.array([m["lr_index"] for m in meta]),
        seeds=np.array(seeds),
        **arrays,
    )
    return key, time.time() - t0


def _run_stage(stage: str, out: Path, workers: int, lam_by_gnorm: dict | None = None) -> dict:
    d = out / stage
    if d.exists() and any(d.iterdir()):
        raise FileExistsError(f"{d} already holds results")
    d.mkdir(parents=True, exist_ok=True)
    jobs = [(stage, c.key, (lam_by_gnorm or {}).get(c.gnorm, 0.0), str(out)) for c in all_cells()]
    jobs.sort(
        key=lambda j: 0 if "uniform" in j[1] else 1
    )  # uniform cells are slowest: start them first
    t0 = time.time()
    times = {}

    def _done(key: str, dt: float) -> None:
        times[key] = dt
        print(f"[{stage}] {key} {dt:.1f}s ({len(times)}/{len(jobs)})", flush=True)

    if workers == 1:
        for j in jobs:
            _done(*_job(j))
    else:
        with Pool(workers) as pool:
            for key, dt in pool.imap_unordered(_job, jobs):
                _done(key, dt)
    meta = {"stage": stage, "wall_seconds": time.time() - t0, "cell_seconds": times,
            "workers": workers, "provenance": provenance(out)}  # fmt: skip
    (out / f"{stage}_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def load(out: Path, stage: str, key: str) -> dict:
    with np.load(out / stage / f"{key}.npz") as z:
        return {k: z[k] for k in z.files}


def _meanlog(x: np.ndarray) -> np.ndarray:
    """Mean log over seeds (axis 0); a non-finite or non-positive value makes the entry +inf (never selected)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(x)
    bad = ~np.isfinite(lg)
    out = lg.mean(axis=0)
    out[bad.any(axis=0)] = np.inf
    return out


def select(out: Path) -> dict:
    """lambda* per gnorm (SD's dev log CEL over P at per-cell best lr) and lr* per (cell, arm)."""
    sel = {"lam": {}, "lam_curve": {}, "lr_index": {}, "edge": []}
    dev = {c.key: load(out, "dev", c.key) for c in all_cells()}
    for gnorm in M.GNORMS:
        curve = {}
        for lam in LAMS:
            vals = []
            for c in p_cells(gnorm):
                z = dev[c.key]
                ml = _meanlog(z["cel"])
                mask = (z["arm"] == "SD") & (z["lam"] == lam)
                vals.append(float(ml[mask].min()))
            curve[lam] = float(np.mean(vals))
        lam_star = min(LAMS, key=lambda lm: (curve[lm], lm))
        sel["lam"][gnorm] = lam_star
        sel["lam_curve"][gnorm] = {f"{k:g}": v for k, v in curve.items()}
    for c in all_cells():
        z = dev[c.key]
        ml = _meanlog(z["cel"])
        lam_star = sel["lam"][c.gnorm]
        pick = {}
        arms = DEV_ARMS_FREE + DEV_ARMS_LAM + (tuple(C_OMEGAS) if c.omega == 0 else ())
        for arm in arms:
            mask = z["arm"] == arm
            if arm not in DEV_ARMS_FREE:
                mask &= z["lam"] == lam_star
            ii = np.flatnonzero(mask)
            best = ii[np.argmin(ml[ii])]
            pick[arm] = int(z["lr_index"][best])
        pick["H"] = pick["SD"]
        pick["Hp"] = pick["S"]
        sel["lr_index"][c.key] = pick
        for arm, j in pick.items():
            if j in (0, len(LRS) - 1):
                sel["edge"].append({"cell": c.key, "arm": arm, "lr": LRS[j]})
    sel["lrs"] = list(LRS)
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    return sel


# ---------------------------------------------------------------- statistics
def arm_values(z: dict, sel_idx: dict, arm: str, metric: str) -> np.ndarray:
    """Per-seed values of one arm at its selected lr: (n_seeds,)."""
    ii = np.flatnonzero((z["arm"] == arm) & (z["lr_index"] == sel_idx[arm]))
    assert len(ii) == 1, (arm, len(ii))
    return z[metric][:, ii[0]]


def tci(ell: np.ndarray) -> tuple[float, float, float]:
    """ratio = exp(mean), 95 % Student-t interval on the mean paired log ratio."""
    n = len(ell)
    assert n == len(EVAL_SEEDS)
    mu = float(ell.mean())
    se = float(ell.std(ddof=1) / math.sqrt(n))
    return math.exp(mu), math.exp(mu - T_CRIT_19 * se), math.exp(mu + T_CRIT_19 * se)


def logratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(a) - np.log(b)


def cell_class(rho: float, lo: float, hi: float) -> str:
    if not all(map(math.isfinite, (rho, lo, hi))):
        return "nonfinite"
    if lo > 1.0:
        return "harm"
    if lo > BENEFIT:
        return "no_benefit"
    if rho <= BENEFIT and hi < 1.0:
        return "advantage"
    return "imprecise"


class Table:
    """Selected-lr per-seed values for every (cell, arm, metric) of the eval stage."""

    def __init__(self, out: Path, sel: dict):
        self.sel = sel
        self.z = {c.key: load(out, "eval", c.key) for c in all_cells()}

    def v(self, key: str, arm: str, metric: str = "cel") -> np.ndarray:
        return arm_values(self.z[key], self.sel["lr_index"][key], arm, metric)

    def ell(self, cells: list[M.Cell], a: str, b: str, metric: str = "cel") -> np.ndarray:
        """Per-seed mean over cells of log(metric_a / metric_b)."""
        return np.mean(
            [logratio(self.v(c.key, a, metric), self.v(c.key, b, metric)) for c in cells], axis=0
        )

    def compare(self, cells: list[M.Cell], a: str, b: str, metric: str = "cel") -> dict:
        rho, lo, hi = tci(self.ell(cells, a, b, metric))
        return {"ratio": rho, "lo": lo, "hi": hi, "class": cell_class(rho, lo, hi)}

    def per_cell(self, cells: list[M.Cell], a: str, b: str, metric: str = "cel") -> dict:
        return {c.key: self.compare([c], a, b, metric) for c in cells}


def share(tab: Table, cells: list[M.Cell], arm: str) -> dict:
    """phi = mean ell(arm vs S) / mean ell(SD vs S) (CEL), with a percentile bootstrap over seeds."""
    num = tab.ell(cells, arm, "S")
    den = tab.ell(cells, "SD", "S")
    phi = float(num.mean() / den.mean()) if den.mean() != 0 else float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(num), size=(BOOT, len(num)))
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = num[idx].mean(1) / den[idx].mean(1)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if np.isfinite(bs).any() else (float("nan"),) * 2
    return {"phi": phi, "lo": float(lo), "hi": float(hi)}


# ---------------------------------------------------------------- G0 identities
def identities(tab: Table) -> dict:
    fails = []
    for c in all_cells():
        z = tab.z[c.key]
        for metric in ("cel", "fe_r", "fe_all"):
            if c.omega == 0:
                if not (z["d_mean"] == 0).all():
                    fails.append(f"{c.key}: D != 0")
                for a, b in (("SD", "S"), ("D", "F")):
                    xa = z[metric][:, z["arm"] == a]
                    xb = z[metric][:, z["arm"] == b]
                    if not np.array_equal(xa, xb):
                        fails.append(f"{c.key}: {a} != {b} ({metric})")
            if c.block == 0:
                for a, b in (("S", "F"), ("SD", "D")):
                    xa = z[metric][:, z["arm"] == a]
                    xb = z[metric][:, z["arm"] == b]
                    rel = np.abs(xa / xb - 1.0).max()
                    if not rel < UNIFORM_TOL:
                        fails.append(f"{c.key}: {a}/{b} rel {rel:.2e} ({metric})")
                if not np.array_equal(z[metric][:, z["arm"] == "U"], z[metric][:, z["arm"] == "F"]):
                    fails.append(f"{c.key}: U != F ({metric})")
    nonfinite = []
    gated = {"global": ["F", "S", "U", "SD", "H"], "cond": ["S", "SD"]}
    for c in all_cells():
        arms = list(gated[c.gnorm]) + (
            list(C_OMEGAS) if c.omega == 0 and c.gnorm == "global" else []
        )
        for arm in arms:
            for metric in ("cel", "fe_r"):
                x = tab.v(c.key, arm, metric)
                if not np.isfinite(x).all() or (x <= 0).any():
                    nonfinite.append(f"{c.key}/{arm}/{metric}")
            ii = np.flatnonzero(
                (tab.z[c.key]["arm"] == arm)
                & (tab.z[c.key]["lr_index"] == tab.sel["lr_index"][c.key][arm])
            )
            if (tab.z[c.key]["fail_step"][:, ii[0]] >= 0).any():
                nonfinite.append(f"{c.key}/{arm}/fail_step")
    return {"pass": not fails and not nonfinite, "fails": fails[:50], "n_fails": len(fails),
            "nonfinite": nonfinite[:50], "n_nonfinite": len(nonfinite)}  # fmt: skip


# ---------------------------------------------------------------- criteria and verdict
def criteria(tab: Table) -> dict:
    P, Pc = p_cells("global"), p_cells("cond")
    Z = zero_cells("global")
    g0 = identities(tab)

    c_pool = {arm: tab.compare(Z, arm, "S") for arm in C_OMEGAS}
    c_cells = {arm: tab.per_cell(Z, arm, "S") for arm in C_OMEGAS}
    c_adv = [
        f"{arm}:{k}"
        for arm in C_OMEGAS
        for k, v in c_cells[arm].items()
        if v["class"] == "advantage"
    ]
    g1 = all(c_pool[a]["hi"] >= 1.0 for a in C_OMEGAS) and not c_adv

    sd_s_cel = tab.compare(P, "SD", "S", "cel")
    sd_s_fe = tab.compare(P, "SD", "S", "fe_r")
    g2_cel = sd_s_cel["ratio"] <= BENEFIT and sd_s_cel["hi"] < 1.0
    g2_fe = sd_s_fe["hi"] < 1.0
    g2 = g2_cel and g2_fe

    sd_u = tab.compare(P, "SD", "U", "cel")
    g3 = sd_u["hi"] < 1.0
    dominated = sd_u["lo"] > 1.0

    cond = tab.compare(Pc, "SD", "S", "cel")
    g4 = cond["ratio"] <= BENEFIT and cond["hi"] < 1.0

    h_share = share(tab, P, "H")
    hp_share = share(tab, P, "Hp")
    step = bool(g2_cel and h_share["phi"] >= STEP_SHARE)
    nogain = sd_s_cel["lo"] > BENEFIT

    if not g0["pass"]:
        status, reasons = "check_code", ["G0"]
    else:
        reasons = []
        if step:
            reasons.append("STEP: effective step size explains the main gain")
        if not g1:
            reasons.append("not G1: the drift discount helps without drift")
        if nogain:
            reasons.append("NOGAIN: a >= 5 % pooled CEL gain over S is excluded")
        if dominated:
            reasons.append("DOMINATED: the utilization-amplitude control U beats SD")
        if reasons:
            status = "challenged"
        elif g1 and g2 and g3 and g4:
            status = "supported"
        else:
            status = "inconclusive"
            reasons = [
                n
                for n, ok in (("G2 CEL", g2_cel), ("G2 FE_r", g2_fe), ("G3", g3), ("G4", g4))
                if not ok
            ]
    return {
        "G0": g0,
        "G1": {"pass": g1, "pooled": c_pool, "advantage_cells": c_adv, "cells": c_cells},
        "G2": {"pass": g2, "cel_pass": g2_cel, "fe_pass": g2_fe, "cel": sd_s_cel, "fe_r": sd_s_fe,
               "cells_cel": tab.per_cell(P, "SD", "S", "cel"), "cells_fe_r": tab.per_cell(P, "SD", "S", "fe_r")},
        "G3": {"pass": g3, "cel": sd_u, "cells": tab.per_cell(P, "SD", "U", "cel")},
        "G4": {"pass": g4, "cel": cond, "cells": tab.per_cell(Pc, "SD", "S", "cel")},
        "STEP": {"flag": step, "H_share": h_share, "rule": f"G2 CEL and phi(H) >= {STEP_SHARE}"},
        "NOGAIN": {"flag": nogain},
        "DOMINATED": {"flag": dominated},
        "status": status,
        "reasons": reasons,
        "Hp_share": hp_share,
    }  # fmt: skip


def secondary(tab: Table, out: Path, sel: dict) -> dict:
    P = p_cells("global")
    Ud = uniform_drift_cells("global")
    s = {}
    s["S1_uniform_drift"] = {
        "pooled": tab.compare(Ud, "SD", "S"),
        "cells": tab.per_cell(Ud, "SD", "S"),
    }
    s["S1_by_arrival"] = {
        arr: tab.compare([c for c in P if c.arrival == arr], "SD", "S")
        for arr in ("burst4", "burst16", "burst64")
    }
    s["S1_by_omega"] = {
        f"{w:g}": tab.compare([c for c in P if c.omega == w], "SD", "S") for w in (0.002, 0.01)
    }
    # S4: SD vs S at a shared lr (each lr index), pooled over P
    shared = {}
    for j, lr in enumerate(LRS):
        ell = np.mean([
            logratio(tab.z[c.key]["cel"][:, (tab.z[c.key]["arm"] == "SD") & (tab.z[c.key]["lr_index"] == j)][:, 0],
                     tab.z[c.key]["cel"][:, (tab.z[c.key]["arm"] == "S") & (tab.z[c.key]["lr_index"] == j)][:, 0])
            for c in P
        ], axis=0)  # fmt: skip
        rho, lo, hi = tci(ell) if np.isfinite(ell).all() else (float("nan"),) * 3
        shared[f"{lr:.4g}"] = {"ratio": rho, "lo": lo, "hi": hi}
    s["S4_shared_lr"] = shared
    s["S5_dev_lambda_curve"] = sel["lam_curve"]
    adv = [c for c in P if tab.compare([c], "SD", "S")["class"] == "advantage"]
    s["S2_shares_on_advantage_cells"] = {
        "cells": [c.key for c in adv],
        "H": share(tab, adv, "H") if adv else None,
        "Hp": share(tab, adv, "Hp") if adv else None,
    }
    s["S6"] = {
        f"{a}_vs_{b}_{m}": tab.compare(P, a, b, m)
        for a, b in (("D", "F"), ("F", "S"), ("SD", "F"), ("H", "S"), ("Hp", "S"), ("SD", "H"))
        for m in ("cel", "fe_r")
    }
    s["S7"] = {m: tab.compare(P, "SD", "S", m) for m in ("fe_all", "mse_mc")}
    s["S8_cond_cells_vs_S"] = {
        arm: tab.per_cell(p_cells("cond"), arm, "S") for arm in ("SD", "F", "D")
    }
    s["diag_P"] = {
        c.key: {arm: {m: float(np.exp(np.log(tab.v(c.key, arm, m)).mean())) if m in ("cel", "fe_r") else
                      float(tab.v(c.key, arm, m).mean()) for m in ("cel", "fe_r", "upd_rms", "r_mean")}
                for arm in EVAL_ARMS}
        for c in P
    }  # fmt: skip
    s["edge"] = sel["edge"]
    return s


def write_tables(out: Path, tab: Table) -> None:
    rows = []
    for c in all_cells():
        arms = EVAL_ARMS + (tuple(C_OMEGAS) if c.omega == 0 else ())
        for arm in arms:
            row = {"cell": c.key, "omega": c.omega, "sigma": c.sigma, "arrival": c.arrival, "gnorm": c.gnorm,
                   "arm": arm, "lr": LRS[tab.sel["lr_index"][c.key][arm]]}  # fmt: skip
            for m in ("cel", "fe_r", "fe_all", "mse_mc"):
                x = tab.v(c.key, arm, m)
                row[f"gm_{m}"] = float(np.exp(np.log(x).mean())) if (x > 0).all() else float("nan")
            for m in ("upd_rms", "r_mean", "clip_frac"):
                row[f"mean_{m}"] = float(tab.v(c.key, arm, m).mean())
            if arm != "S":
                for m in ("cel", "fe_r"):
                    r = tab.compare([c], arm, "S", m)
                    row[f"{m}_vs_S"], row[f"{m}_vs_S_lo"], row[f"{m}_vs_S_hi"] = (
                        r["ratio"],
                        r["lo"],
                        r["hi"],
                    )
            rows.append(row)
    keys = sorted(
        {k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99
    )
    with open(out / "per_cell.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(out / "recovery.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "arm", "curve", "phase", "mean", "sd"])
        for c in all_cells():
            if c.block == 0 or c.gnorm != "global":
                continue
            z = tab.z[c.key]
            for arm in ("F", "S", "U", "D", "SD", "H", "Hp"):
                ii = np.flatnonzero(
                    (z["arm"] == arm) & (z["lr_index"] == tab.sel["lr_index"][c.key][arm])
                )[0]
                for curve in CURVES:
                    x = z[curve][:, ii, :]
                    for p in range(x.shape[1]):
                        w.writerow(
                            [
                                c.key,
                                arm,
                                curve,
                                p,
                                f"{x[:, p].mean():.6g}",
                                f"{x[:, p].std(ddof=1):.6g}",
                            ]
                        )


def render_md(sm: dict) -> str:
    cr = sm["criteria"]
    f = lambda r: f"{r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
    L = [
        "# H01-P0 (H-0002) summary",
        "",
        f"status: **{cr['status']}**; reasons: {cr['reasons']}",
        f"lambda*: {sm['selection']['lam']}; commits: {sm['commits']}; dirty: {sm['dirty']}",
        "",
        "ratios are SD / comparator (geometric mean over 20 eval seeds; < 1 = SD better), 95 % t-interval",
        "",
        f"- G0 identities: {cr['G0']['pass']} (fails {cr['G0']['n_fails']}, nonfinite {cr['G0']['n_nonfinite']})",
        (
            f"- G1 drift 0, forced discount vs S (CEL): C_lo {f(cr['G1']['pooled']['C_lo'])}, "
            f"C_hi {f(cr['G1']['pooled']['C_hi'])}; advantage cells {cr['G1']['advantage_cells']} -> {cr['G1']['pass']}"
        ),
        f"- G2 SD vs S over P: CEL {f(cr['G2']['cel'])}, FE_r {f(cr['G2']['fe_r'])} -> {cr['G2']['pass']}",
        f"- G3 SD vs U over P (CEL): {f(cr['G3']['cel'])} -> {cr['G3']['pass']}",
        f"- G4 cond variant SD vs S (CEL): {f(cr['G4']['cel'])} -> {cr['G4']['pass']}",
        (
            f"- STEP: H share phi {cr['STEP']['H_share']['phi']:.3f} [{cr['STEP']['H_share']['lo']:.3f}, "
            f"{cr['STEP']['H_share']['hi']:.3f}] -> {cr['STEP']['flag']}; Hp share {cr['Hp_share']['phi']:.3f}"
        ),
        f"- NOGAIN {cr['NOGAIN']['flag']}, DOMINATED {cr['DOMINATED']['flag']}",
        "",
        "## P cells, SD vs S",
        "",
        "| cell | CEL | class | FE_r | class |",
        "|---|---|---|---|---|",
    ]
    for k, r in cr["G2"]["cells_cel"].items():
        q = cr["G2"]["cells_fe_r"][k]
        L.append(f"| {k} | {f(r)} | {r['class']} | {f(q)} | {q['class']} |")
    L += ["", "## Secondary", ""]
    sec = sm["secondary"]
    L.append(f"- S1 uniform drift SD vs S (CEL): {f(sec['S1_uniform_drift']['pooled'])}")
    for k, r in sec["S1_by_arrival"].items():
        L.append(f"- S1 {k}: {f(r)}")
    for k, r in sec["S1_by_omega"].items():
        L.append(f"- S1 omega {k}: {f(r)}")
    for k, r in sec["S6"].items():
        L.append(f"- S6 {k}: {f(r)}")
    for k, r in sec["S7"].items():
        L.append(f"- S7 SD vs S {k}: {f(r)}")
    L.append(f"- S5 dev lambda curve: {sec['S5_dev_lambda_curve']}")
    L.append(f"- S2 shares on SD-advantage cells: {sec['S2_shares_on_advantage_cells']}")
    L.append(f"- edge selections: {len(sec['edge'])} {sec['edge'][:10]}")
    return "\n".join(L) + "\n"


def summarize(out: Path) -> dict:
    if (out / "summary.json").exists():
        raise FileExistsError(out / "summary.json")
    sel = json.loads((out / "selection.json").read_text())
    tab = Table(out, sel)
    metas = {s: json.loads((out / f"{s}_meta.json").read_text()) for s in ("dev", "eval")}
    sm = {
        "hypothesis": "H-0002",
        "plan": "research/work/T-0025/plan.md",
        "commits": {s: m["provenance"]["commit"] for s, m in metas.items()},
        "dirty": {s: m["provenance"]["dirty"] for s, m in metas.items()},
        "wall_seconds": {s: m["wall_seconds"] for s, m in metas.items()},
        "selection": {"lam": sel["lam"], "lr_index": sel["lr_index"], "lrs": sel["lrs"]},
        "criteria": criteria(tab),
        "secondary": secondary(tab, out, sel),
        "provenance": provenance(out),
    }
    (out / "summary.json").write_text(json.dumps(sm, indent=1, default=float))
    (out / "summary.md").write_text(render_md(sm))
    write_tables(out, tab)
    return sm


# ---------------------------------------------------------------- provenance and CLI
def provenance(out: Path) -> dict:
    def git(*a: str) -> str:
        try:
            return subprocess.run(
                ["git", *a], capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""

    status = [ln for ln in git("status", "--porcelain").splitlines() if ln]
    try:
        rel = str(out.resolve().relative_to(Path(git("rev-parse", "--show-toplevel")).resolve()))
        status = [ln for ln in status if not ln[3:].startswith(rel)]
    except ValueError:
        pass
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status), "dirty_files": status[:20],
            "numpy": np.__version__, "python": sys.version.split()[0], "host": platform.node(),
            "argv": sys.argv}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="physopt.p0.h01.run")
    ap.add_argument("stage", choices=("all", "dev", "eval", "summarize"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage in ("all", "dev"):
        _run_stage("dev", a.out, a.workers)
        sel = select(a.out)
        print(f"lambda*: {sel['lam']}; edge selections: {len(sel['edge'])}", flush=True)
    if a.stage in ("all", "eval"):
        sel = json.loads((a.out / "selection.json").read_text())
        _run_stage("eval", a.out, a.workers, sel["lam"])
    if a.stage in ("all", "summarize"):
        sm = summarize(a.out)
        print(json.dumps({k: sm["criteria"][k] for k in ("status", "reasons")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
