"""H01-P0 runner and pre-registered analysis (H-0002; plan research/work/T-0025/plan.md § 3-5).

    python -m physopt.p0.h01.run all --out OUT --workers 4      (dev tuning -> eval -> summarize)
    python -m physopt.p0.h01.run dev|eval|summarize --out OUT [--workers N]

Stages write OUT/dev/<cell>.npz + OUT/selection.json, OUT/eval/<cell>.npz, then OUT/summary.{json,md},
OUT/per_cell.csv, OUT/recovery.csv. A run that hits a non-finite value is stopped by the simulator and its last
finite state goes to OUT/<stage>/<cell>_failures.npz. A stage refuses to run if its output already exists.

Cells: the 24 main cells (omega x sigma x {uniform, burst4, burst16, burst64}, global 1/N gradients) and the
8 skew cells (omega in {0.002, 0.01} x sigma x {global, cond}; hot expert 40 samples, the others 8 each), the only
routing in which the conditional 1/n_e and the global 1/N normalizations differ on active updates.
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
SKEW_OMEGAS = (0.002, 0.01)
C_OMEGAS = {"C_lo": 0.002, "C_hi": 0.01}
BENEFIT = 0.95  # a 5 % reduction counts as a practical benefit
EQUIV = -math.log(BENEFIT)  # G4 equivalence margin on a pooled log ratio (about 0.051)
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
GATED_MAIN = ("F", "S", "U", "SD", "H")  # arms read by a gate in the main cells (plus C at omega 0)
GATED_SKEW = ("S", "SD")


def all_cells() -> list[M.Cell]:
    main = [M.Cell(w, s, a, "global") for w, s, a in product(M.OMEGAS, M.SIGMAS, M.ARRIVALS)]
    skew = [M.Cell(w, s, M.SKEW, g) for g, w, s in product(M.GNORMS, SKEW_OMEGAS, M.SIGMAS)]
    return main + skew


def p_cells() -> list[M.Cell]:
    """The gated family P: burst arrival, omega > 0 (global normalization)."""
    return [c for c in all_cells() if c.kind == "burst" and c.omega > 0]


def zero_cells() -> list[M.Cell]:
    return [c for c in all_cells() if c.omega == 0]


def uniform_drift_cells() -> list[M.Cell]:
    return [c for c in all_cells() if c.kind == "uniform" and c.omega > 0]


def skew_cells(gnorm: str) -> list[M.Cell]:
    return [c for c in all_cells() if c.kind == "skew" and c.gnorm == gnorm]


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
def _save_failures(path: Path, failures: list[dict]) -> None:
    np.savez_compressed(
        path,
        seed=np.array([f["seed"] for f in failures]),
        run=np.array([f["run"] for f in failures]),
        label=np.array([f["label"] for f in failures]),
        step=np.array([f["step"] for f in failures]),
        nonfinite=np.array([",".join(f["nonfinite"]) for f in failures]),
        **{k: np.stack([f[k] for f in failures]) for k in ("W", "m", "v", "c", "a")},
    )


def _job(args: tuple) -> tuple[str, float, int]:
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
    if res["failures"]:
        _save_failures(Path(out) / stage / f"{key}_failures.npz", res["failures"])
    return key, time.time() - t0, len(res["failures"])


def _run_stage(stage: str, out: Path, workers: int, lam: float = 0.0) -> dict:
    d = out / stage
    if d.exists() and any(d.iterdir()):
        raise FileExistsError(f"{d} already holds results")
    d.mkdir(parents=True, exist_ok=True)
    jobs = [(stage, c.key, lam, str(out)) for c in all_cells()]
    jobs.sort(key=lambda j: 0 if ("uniform" in j[1] or "skew" in j[1]) else 1)  # slowest first
    t0 = time.time()
    times, nfail = {}, {}

    def _done(key: str, dt: float, nf: int) -> None:
        times[key] = dt
        nfail[key] = nf
        print(f"[{stage}] {key} {dt:.1f}s failures {nf} ({len(times)}/{len(jobs)})", flush=True)

    if workers == 1:
        for j in jobs:
            _done(*_job(j))
    else:
        with Pool(workers) as pool:
            for res in pool.imap_unordered(_job, jobs):
                _done(*res)
    meta = {"stage": stage, "wall_seconds": time.time() - t0, "cell_seconds": times,
            "failed_runs": nfail, "workers": workers, "provenance": provenance(out)}  # fmt: skip
    (out / f"{stage}_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def load(out: Path, stage: str, key: str) -> dict:
    with np.load(out / stage / f"{key}.npz") as z:
        return {k: z[k] for k in z.files}


def dev_objective(z: dict) -> np.ndarray:
    """Mean log CEL over dev seeds per candidate; +inf (never selected) if any dev seed failed or is not finite."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(z["cel"])
    bad = (~np.isfinite(lg)).any(axis=0) | (z["fail_step"] >= 0).any(axis=0)
    out = np.where(bad, 0.0, lg).mean(axis=0)
    out[bad] = np.inf
    return out


def select(out: Path) -> dict:
    """One lambda* (SD's dev log CEL over P at per-cell best lr) and lr* per (cell, arm), valid candidates only."""
    sel = {"lam": None, "lam_curve": {}, "lr_index": {}, "edge": [], "tuning_failures": []}
    dev = {c.key: load(out, "dev", c.key) for c in all_cells()}
    obj = {k: dev_objective(z) for k, z in dev.items()}
    for lam in LAMS:
        vals = []
        for c in p_cells():
            z = dev[c.key]
            mask = (z["arm"] == "SD") & (z["lam"] == lam)
            vals.append(float(obj[c.key][mask].min()))
        sel["lam_curve"][f"{lam:g}"] = float(np.mean(vals))
    finite = [lm for lm in LAMS if math.isfinite(sel["lam_curve"][f"{lm:g}"])]
    if not finite:
        sel["tuning_failures"].append(
            {"what": "lambda*", "why": "no lambda with a valid SD candidate in every P cell"}
        )
    else:
        sel["lam"] = min(finite, key=lambda lm: (sel["lam_curve"][f"{lm:g}"], lm))
    for c in all_cells():
        z = dev[c.key]
        pick = {}
        arms = DEV_ARMS_FREE + DEV_ARMS_LAM + (tuple(C_OMEGAS) if c.omega == 0 else ())
        for arm in arms:
            mask = z["arm"] == arm
            if arm not in DEV_ARMS_FREE:
                mask &= z["lam"] == (sel["lam"] if sel["lam"] is not None else -1.0)
            ii = np.flatnonzero(mask)
            if len(ii) == 0 or not np.isfinite(obj[c.key][ii]).any():
                pick[arm] = -1
                sel["tuning_failures"].append(
                    {"what": f"{c.key}/{arm}", "why": "no valid lr candidate"}
                )
                continue
            best = ii[np.argmin(obj[c.key][ii])]
            pick[arm] = int(z["lr_index"][best])
        pick["H"] = pick["SD"]
        pick["Hp"] = pick["S"]
        sel["lr_index"][c.key] = pick
        for arm, j in pick.items():
            if j in (0, len(LRS) - 1):
                sel["edge"].append({"cell": c.key, "arm": arm, "lr": LRS[j]})
    sel["lrs"] = list(LRS)
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    if sel["lam"] is None:
        raise RuntimeError(f"tuning failure: {sel['tuning_failures'][:3]}")
    return sel


# ---------------------------------------------------------------- statistics
def arm_values(z: dict, sel_idx: dict, arm: str, metric: str) -> np.ndarray:
    """Per-seed values of one arm at its selected lr: (n_seeds,); NaN if tuning failed for it."""
    if sel_idx[arm] < 0:
        return np.full(len(z["seeds"]), np.nan)
    ii = np.flatnonzero((z["arm"] == arm) & (z["lr_index"] == sel_idx[arm]))
    assert len(ii) == 1, (arm, len(ii))
    return z[metric][:, ii[0]]


def tci_raw(x: np.ndarray) -> tuple[float, float, float]:
    """Mean and 95 % Student-t interval (df 19) of a per-seed quantity."""
    n = len(x)
    assert n == len(EVAL_SEEDS)
    mu = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(n))
    return mu, mu - T_CRIT_19 * se, mu + T_CRIT_19 * se


def tci(ell: np.ndarray) -> tuple[float, float, float]:
    """ratio = exp(mean), 95 % Student-t interval on the mean paired log ratio."""
    mu, lo, hi = tci_raw(ell)
    return math.exp(mu), math.exp(lo), math.exp(hi)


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
        ell = self.ell(cells, a, b, metric)
        if not np.isfinite(ell).all():
            return {
                "ratio": float("nan"),
                "lo": float("nan"),
                "hi": float("nan"),
                "class": "nonfinite",
            }
        rho, lo, hi = tci(ell)
        return {"ratio": rho, "lo": lo, "hi": hi, "class": cell_class(rho, lo, hi)}

    def per_cell(self, cells: list[M.Cell], a: str, b: str, metric: str = "cel") -> dict:
        return {c.key: self.compare([c], a, b, metric) for c in cells}


def share(tab: Table, cells: list[M.Cell], arm: str) -> dict:
    """Share of SD's CEL log gain over S reproduced by `arm`, two ways.

    q: per seed log(CEL_S / CEL_arm) - 0.5 log(CEL_S / CEL_SD); its mean and t-interval decide the 0.5 boundary
    (mean q > 0 <=> phi > 0.5 when SD gains). phi = mean gain(arm) / mean gain(SD), percentile bootstrap (reported).
    """
    g_arm = tab.ell(cells, "S", arm)
    g_sd = tab.ell(cells, "S", "SD")
    q = g_arm - STEP_SHARE * g_sd
    if not (np.isfinite(q).all() and np.isfinite(g_sd).all()):
        nan = float("nan")
        return {"q": nan, "q_lo": nan, "q_hi": nan, "phi": nan, "phi_lo": nan, "phi_hi": nan}
    qm, qlo, qhi = tci_raw(q)
    phi = float(g_arm.mean() / g_sd.mean()) if g_sd.mean() != 0 else float("nan")
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(q), size=(BOOT, len(q)))
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = g_arm[idx].mean(1) / g_sd[idx].mean(1)
    plo, phi_hi = (
        np.nanpercentile(bs, [2.5, 97.5]) if np.isfinite(bs).any() else (float("nan"),) * 2
    )
    return {
        "q": qm,
        "q_lo": qlo,
        "q_hi": qhi,
        "phi": phi,
        "phi_lo": float(plo),
        "phi_hi": float(phi_hi),
    }


# ---------------------------------------------------------------- G0 identities
def identities(tab: Table) -> dict:
    fails = []
    for c in all_cells():
        z = tab.z[c.key]
        if c.omega == 0 and not (z["d_mean"] == 0).all():
            fails.append(f"{c.key}: D != 0")
        for metric in ("cel", "fe_r", "fe_all"):
            if c.omega == 0:
                for a, b in (("SD", "S"), ("D", "F")):
                    if not np.array_equal(z[metric][:, z["arm"] == a], z[metric][:, z["arm"] == b]):
                        fails.append(f"{c.key}: {a} != {b} ({metric})")
            if c.kind == "uniform":
                for a, b in (("S", "F"), ("SD", "D")):
                    xa = z[metric][:, z["arm"] == a]
                    xb = z[metric][:, z["arm"] == b]
                    rel = np.abs(xa / xb - 1.0).max()
                    if not rel < UNIFORM_TOL:
                        fails.append(f"{c.key}: {a}/{b} rel {rel:.2e} ({metric})")
                if not np.array_equal(z[metric][:, z["arm"] == "U"], z[metric][:, z["arm"] == "F"]):
                    fails.append(f"{c.key}: U != F ({metric})")
    nonfinite = [f"tuning: {t['what']}" for t in tab.sel.get("tuning_failures", [])]
    for c in all_cells():
        arms = list(GATED_SKEW if c.kind == "skew" else GATED_MAIN)
        arms += list(C_OMEGAS) if c.omega == 0 else []
        for arm in arms:
            for metric in ("cel", "fe_r"):
                x = tab.v(c.key, arm, metric)
                if not np.isfinite(x).all() or (x <= 0).any():
                    nonfinite.append(f"{c.key}/{arm}/{metric}")
            j = tab.sel["lr_index"][c.key][arm]
            ii = np.flatnonzero((tab.z[c.key]["arm"] == arm) & (tab.z[c.key]["lr_index"] == j))
            if len(ii) and (tab.z[c.key]["fail_step"][:, ii[0]] >= 0).any():
                nonfinite.append(f"{c.key}/{arm}/fail_step")
    return {"pass": not fails and not nonfinite, "fails": fails[:50], "n_fails": len(fails),
            "nonfinite": nonfinite[:50], "n_nonfinite": len(nonfinite)}  # fmt: skip


# ---------------------------------------------------------------- criteria and verdict
def criteria(tab: Table) -> dict:
    P, Z = p_cells(), zero_cells()
    Kg, Kc = skew_cells("global"), skew_cells("cond")
    g0 = identities(tab)

    # G1: forced discount without drift; a >= 5 % benefit must be excluded to pass
    c_pool = {arm: tab.compare(Z, arm, "S") for arm in C_OMEGAS}
    c_cells = {arm: tab.per_cell(Z, arm, "S") for arm in C_OMEGAS}
    c_adv = [
        f"{a}:{k}" for a in C_OMEGAS for k, v in c_cells[a].items() if v["class"] == "advantage"
    ]
    g1_fail = any(c_pool[a]["ratio"] <= BENEFIT and c_pool[a]["hi"] < 1.0 for a in C_OMEGAS)
    g1_pass = all(c_pool[a]["lo"] > BENEFIT for a in C_OMEGAS) and not c_adv
    g1_state = "fail" if g1_fail else ("pass" if g1_pass else "imprecise")

    # G2: SD vs S over P on CEL and FE_r
    sd_s_cel = tab.compare(P, "SD", "S", "cel")
    sd_s_fe = tab.compare(P, "SD", "S", "fe_r")
    g2_cel = sd_s_cel["ratio"] <= BENEFIT and sd_s_cel["hi"] < 1.0
    g2_fe = sd_s_fe["hi"] < 1.0
    g2 = g2_cel and g2_fe

    # G3: SD vs U over P on CEL and FE_r; DOMINATED when U is significantly better on CEL
    sd_u = tab.compare(P, "SD", "U", "cel")
    sd_u_fe = tab.compare(P, "SD", "U", "fe_r")
    g3 = sd_u["hi"] < 1.0 and sd_u_fe["hi"] < 1.0
    dominated = sd_u["lo"] > 1.0

    # G4: in the skew cells, SD's CEL log gain over S does not depend on the gradient normalization
    delta = tab.ell(Kc, "SD", "S") - tab.ell(Kg, "SD", "S")
    if np.isfinite(delta).all():
        dm, dlo, dhi = tci_raw(delta)
    else:
        dm = dlo = dhi = float("nan")
    g4 = bool(dlo >= -EQUIV and dhi <= EQUIV)
    g4_info = {"pass": g4, "delta": dm, "lo": dlo, "hi": dhi, "margin": EQUIV,
               "skew_global": tab.compare(Kg, "SD", "S"), "skew_cond": tab.compare(Kc, "SD", "S")}  # fmt: skip

    # STEP: does H (S direction, SD per-step magnitude) reproduce more or less than half of SD's gain?
    h_share = share(tab, P, "H")
    hp_share = share(tab, P, "Hp")
    step_yes = bool(g2_cel and h_share["q_lo"] > 0)
    step_no = bool(g2_cel and h_share["q_hi"] < 0)
    step_state = "n/a" if not g2_cel else ("yes" if step_yes else ("no" if step_no else "unclear"))
    nogain = sd_s_cel["lo"] > BENEFIT

    if not g0["pass"]:
        status, reasons = "check_code", ["G0"]
    else:
        reasons = []
        if step_yes:
            reasons.append("STEP: effective step size explains more than half of the gain")
        if g1_fail:
            reasons.append("G1 fail: a forced drift discount helps without drift")
        if nogain:
            reasons.append("NOGAIN: a >= 5 % pooled CEL gain over S is excluded")
        if dominated:
            reasons.append("DOMINATED: the utilization-amplitude control U beats SD on CEL")
        if reasons:
            status = "challenged"
        elif g1_pass and g2 and g3 and g4 and step_no:
            status = "supported"
        else:
            status = "inconclusive"
            reasons = [n for n, ok in (("G1 " + g1_state, g1_pass), ("G2 CEL", g2_cel), ("G2 FE_r", g2_fe),
                                       ("G3", g3), ("G4", g4), ("STEP " + step_state, step_no)) if not ok]  # fmt: skip
    return {
        "G0": g0,
        "G1": {"state": g1_state, "pass": g1_pass, "pooled": c_pool, "advantage_cells": c_adv, "cells": c_cells},
        "G2": {"pass": g2, "cel_pass": g2_cel, "fe_pass": g2_fe, "cel": sd_s_cel, "fe_r": sd_s_fe,
               "cells_cel": tab.per_cell(P, "SD", "S", "cel"), "cells_fe_r": tab.per_cell(P, "SD", "S", "fe_r")},
        "G3": {"pass": g3, "cel": sd_u, "fe_r": sd_u_fe, "cells": tab.per_cell(P, "SD", "U", "cel")},
        "G4": g4_info,
        "STEP": {"state": step_state, "H_share": h_share,
                 "rule": "q = log(S/H) - 0.5 log(S/SD) per seed (CEL, pooled over P); yes: lo > 0; no: hi < 0"},
        "NOGAIN": {"flag": nogain},
        "DOMINATED": {"flag": dominated},
        "status": status,
        "reasons": reasons,
        "Hp_share": hp_share,
    }  # fmt: skip


def secondary(tab: Table, sel: dict) -> dict:
    P = p_cells()
    Ud = uniform_drift_cells()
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
    adv = [c for c in P if tab.compare([c], "SD", "S")["class"] == "advantage"]
    s["S2_shares_on_advantage_cells"] = {
        "cells": [c.key for c in adv],
        "H": share(tab, adv, "H") if adv else None,
        "Hp": share(tab, adv, "Hp") if adv else None,
    }
    shared = {}  # S4: SD vs S at a shared lr (each lr index), pooled over P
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
    s["S6"] = {
        f"{a}_vs_{b}_{m}": tab.compare(P, a, b, m)
        for a, b in (("D", "F"), ("F", "S"), ("SD", "F"), ("H", "S"), ("Hp", "S"), ("SD", "H"))
        for m in ("cel", "fe_r")
    }
    s["S7"] = {m: tab.compare(P, "SD", "S", m) for m in ("fe_all", "mse_mc")}
    s["S8_skew"] = {
        g: {arm: tab.per_cell(skew_cells(g), arm, "S") for arm in ("SD", "F", "D", "U")}
        for g in M.GNORMS
    }
    s["diag_P"] = {
        c.key: {arm: {m: float(np.exp(np.log(tab.v(c.key, arm, m)).mean())) if m in ("cel", "fe_r") else
                      float(tab.v(c.key, arm, m).mean()) for m in ("cel", "fe_r", "upd_rms", "r_mean")}
                for arm in EVAL_ARMS}
        for c in P
    }  # fmt: skip
    s["edge"] = sel["edge"]
    s["tuning_failures"] = sel.get("tuning_failures", [])
    return s


def write_tables(out: Path, tab: Table) -> None:
    rows = []
    for c in all_cells():
        arms = EVAL_ARMS + (tuple(C_OMEGAS) if c.omega == 0 else ())
        for arm in arms:
            j = tab.sel["lr_index"][c.key][arm]
            row = {"cell": c.key, "omega": c.omega, "sigma": c.sigma, "arrival": c.arrival, "gnorm": c.gnorm,
                   "arm": arm, "lr": LRS[j] if j >= 0 else float("nan")}  # fmt: skip
            for m in ("cel", "fe_r", "fe_all", "mse_mc"):
                x = tab.v(c.key, arm, m)
                row[f"gm_{m}"] = float(np.exp(np.log(x).mean())) if (x > 0).all() else float("nan")
            for m in ("upd_rms", "r_mean", "clip_frac"):
                row[f"mean_{m}"] = float(tab.v(c.key, arm, m).mean())
            for m in ("cel", "fe_r"):
                r = (
                    tab.compare([c], arm, "S", m)
                    if arm != "S"
                    else {"ratio": 1.0, "lo": 1.0, "hi": 1.0}
                )
                row[f"{m}_vs_S"], row[f"{m}_vs_S_lo"], row[f"{m}_vs_S_hi"] = (
                    r["ratio"],
                    r["lo"],
                    r["hi"],
                )
            rows.append(row)
    with open(out / "per_cell.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "recovery.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "arm", "curve", "phase", "mean", "sd"])
        for c in all_cells():
            if c.block == 0:
                continue
            z = tab.z[c.key]
            for arm in EVAL_ARMS:
                j = tab.sel["lr_index"][c.key][arm]
                if j < 0:
                    continue
                ii = np.flatnonzero((z["arm"] == arm) & (z["lr_index"] == j))[0]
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
    hs = cr["STEP"]["H_share"]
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
            f"C_hi {f(cr['G1']['pooled']['C_hi'])}; advantage cells {cr['G1']['advantage_cells']} -> {cr['G1']['state']}"
        ),
        f"- G2 SD vs S over P: CEL {f(cr['G2']['cel'])}, FE_r {f(cr['G2']['fe_r'])} -> {cr['G2']['pass']}",
        f"- G3 SD vs U over P: CEL {f(cr['G3']['cel'])}, FE_r {f(cr['G3']['fe_r'])} -> {cr['G3']['pass']}",
        (
            f"- G4 skew, cond minus global SD/S log gain: {cr['G4']['delta']:.4f} [{cr['G4']['lo']:.4f}, "
            f"{cr['G4']['hi']:.4f}] (margin {cr['G4']['margin']:.4f}) -> {cr['G4']['pass']}; "
            f"global {f(cr['G4']['skew_global'])}, cond {f(cr['G4']['skew_cond'])}"
        ),
        (
            f"- STEP: q {hs['q']:.4f} [{hs['q_lo']:.4f}, {hs['q_hi']:.4f}], phi {hs['phi']:.3f} "
            f"[{hs['phi_lo']:.3f}, {hs['phi_hi']:.3f}] -> {cr['STEP']['state']}; Hp phi {cr['Hp_share']['phi']:.3f}"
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
    L.append(f"- S2 shares on SD-advantage cells: {sec['S2_shares_on_advantage_cells']}")
    for k, r in sec["S6"].items():
        L.append(f"- S6 {k}: {f(r)}")
    for k, r in sec["S7"].items():
        L.append(f"- S7 SD vs S {k}: {f(r)}")
    L.append(f"- S5 dev lambda curve: {sec['S5_dev_lambda_curve']}")
    L.append(f"- edge selections: {len(sec['edge'])} {sec['edge'][:10]}")
    L.append(f"- tuning failures: {sec['tuning_failures'][:10]}")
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
        "failed_runs": {s: sum(m["failed_runs"].values()) for s, m in metas.items()},
        "selection": {"lam": sel["lam"], "lr_index": sel["lr_index"], "lrs": sel["lrs"]},
        "criteria": criteria(tab),
        "secondary": secondary(tab, sel),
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
        print(f"lambda*: {sel['lam']}; edge selections: {len(sel['edge'])}; "
              f"tuning failures: {len(sel['tuning_failures'])}", flush=True)  # fmt: skip
    if a.stage in ("all", "eval"):
        sel = json.loads((a.out / "selection.json").read_text())
        if sel["lam"] is None:
            raise RuntimeError("no lambda*: tuning failed")
        _run_stage("eval", a.out, a.workers, sel["lam"])
    if a.stage in ("all", "summarize"):
        sm = summarize(a.out)
        print(json.dumps({k: sm["criteria"][k] for k in ("status", "reasons")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
