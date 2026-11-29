"""H07-P0b runner and pre-registered analysis (E-0008; research/work/T-0021/plan.md § 2-4).

    python -m physopt.p0.h07.run_b --out OUT --workers 8

The test set, kicks, launches and metrics are E-0006's (run.make_data, run.evaluate) at fresh seeds 100-119; only
the training data (excite.py) change. Arms: main (27 cells; U and Kx fits, linext, analytic closures, E-0006's U
fit), sysrep (system seeds 2027, 2028), data (Kx 16/32 trajectories), crit (one-step CV), hidden (Ky, Kxy),
procnoise (P 8-512 trajectories), ema (structured kernel), sweep (hidden size 32/64/128, mem_h).
Writes runs.csv.gz, result.json, summary.md, provenance.json.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import os
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from physopt.p0.h07 import excite as X
from physopt.p0.h07 import predictors as P
from physopt.p0.h07 import run as R
from physopt.p0.h07 import system as S

SEEDS = tuple(range(100, 120))
KAPPAS, GS, SIGMAS = R.KAPPAS, R.GS, R.SIGMAS
SEP = R.SEP
PRED = R.PRED
FIT_MODELS = ("nomem", "rf", "mem1", "mem2", "mem4", "mem8")
SMALL = ("nomem", "rf", "mem4")
ANALYTIC = ("mori0", "mori4", "plain4", "plainfull")
PARENT_MODELS = ("nomem", "mem4")  # E-0006's exact U fit (predictors.select_and_fit), replication
SYSREP_SEEDS = (2027, 2028)
SWEEP_NY = (32, 64, 128)
SWEEP_H_MODELS = ("nomem", "mem1", "mem2", "mem4", "mem8", "rf")
NOISE_CONTROL = (
    10.0,
    0.1,
    0.01,
)  # hidden effect g^2 = 0.01: no material memory; a gain here = noise averaging
ARMS = ("main", "sysrep", "data", "crit", "hidden", "procnoise", "ema", "sweep")

# pre-registered decision constants (plan § 3)
TESTED = ("Kx", 8, "free5", "mem4")
DMD = ("Kx", 8, "free5", "nomem")
CONTROL = ("U", 8, "free5", "mem4")
CONTROL_DMD = ("U", 8, "free5", "nomem")
D_THR, R_THR, GAIN = R.D_THR, R.R_THR, R.GAIN
G2_EVALS = R.G2_EVALS  # x_first, x_delayed, y_delayed
ALPHA = 0.05
# Student-t quantiles for df = 19 (20 paired seeds): two-sided 95 % and the Bonferroni level for 3 comparators
T_QUANTILES = {(19, 0.975): 2.0930240544083087, (19, 1 - ALPHA / 6): 2.625105913222787}


# ----------------------------------------------------------------------------- jobs


@dataclass(frozen=True)
class Fit:
    route: str  # U | Kx | Ky | Kxy | P
    n: int
    criterion: str  # free5 | one
    models: tuple[str, ...]


@dataclass(frozen=True)
class Job:
    arm: str
    kappa: float
    g: float
    sigma: float
    ny: int
    system_seed: int
    seed: int
    fits: tuple[Fit, ...]
    extras: bool  # linext, analytic closures, E-0006's U fit

    @property
    def cell(self) -> str:
        return cell_key(self.arm, self.kappa, self.g, self.sigma, self.ny, self.system_seed)


def cell_key(arm, kappa, g, sigma, ny=S.NY, system_seed=S.SYSTEM_SEED) -> str:
    key = f"k{kappa:g}_g{g:g}_s{sigma:g}"
    if arm == "sweep":
        key += f"_ny{ny}"
    if arm == "sysrep":
        key += f"_sys{system_seed}"
    return key


def arm_fits(arm: str) -> tuple[Fit, ...]:
    if arm == "main":
        return (Fit("U", 8, "free5", FIT_MODELS), Fit("Kx", 8, "free5", FIT_MODELS))
    if arm == "sysrep":
        return (Fit("U", 8, "free5", SMALL), Fit("Kx", 8, "free5", SMALL))
    if arm == "data":
        return (Fit("Kx", 16, "free5", SMALL), Fit("Kx", 32, "free5", SMALL))
    if arm == "crit":
        return (Fit("U", 8, "one", SMALL), Fit("Kx", 8, "one", SMALL))
    if arm == "hidden":
        return tuple(Fit(r, n, "one", SMALL) for r in ("Ky", "Kxy") for n in (8, 32))
    if arm == "procnoise":
        return tuple(Fit("P", n, "one", SMALL) for n in (8, 32, 128, 512))
    if arm == "ema":
        return (Fit("U", 8, "free5", ("nomem", "ema")), Fit("Kx", 8, "free5", ("nomem", "ema")))
    if arm == "sweep":
        return (Fit("Kx", 8, "free5", SWEEP_H_MODELS),)
    raise ValueError(arm)


def jobs(arms=ARMS, seeds=SEEDS) -> list[Job]:
    out: list[Job] = []
    sep_cells = [(k, g, s) for k, g, s in SEP]
    for arm in arms:
        fits = arm_fits(arm)
        if arm == "main":
            for k, g, s, seed in itertools.product(KAPPAS, GS, SIGMAS, seeds):
                out.append(Job(arm, k, g, s, S.NY, S.SYSTEM_SEED, seed, fits, True))
        elif arm == "sysrep":
            for ss, (k, g, s), seed in itertools.product(SYSREP_SEEDS, sep_cells, seeds):
                out.append(Job(arm, k, g, s, S.NY, ss, seed, fits, True))
        elif arm == "sweep":
            for ny, s, seed in itertools.product(SWEEP_NY, (0.0, 0.01), seeds):
                out.append(Job(arm, 10.0, 1.0, s, ny, S.SYSTEM_SEED, seed, fits, True))
        else:
            for (k, g, s), seed in itertools.product(sep_cells, seeds):
                out.append(Job(arm, k, g, s, S.NY, S.SYSTEM_SEED, seed, fits, False))
    return out


# ----------------------------------------------------------------------------- one job

FIELDS = [
    "arm", "cell", "kappa", "g", "sigma", "ny", "system_seed", "seed", "route", "n_traj", "criterion", "model",
    "eval", "eps", "e1", "e5", "e10", "d1", "d5", "d10", "v1", "v5", "v10", "lam_rel", "cv_best", "n_fit",
    "n_launch", "n_nonfinite", "wall_s",
]  # fmt: skip
REPLAY_ROUTES = (
    "U",
    "Uparent",
    "none",
)  # run.evaluate's replay is on E-0006's (= U's) training trajectories


def test_data(job: Job, s: S.System) -> dict:
    rj = R.Job(
        "main", job.kappa, job.g, job.sigma, job.ny, "sqrtC", job.system_seed, 8, 0.0, job.seed, ()
    )
    return R.make_data(rj, s)


def train_data(fit: Fit, s: S.System, seed: int, sigma: float) -> X.Train:
    if fit.route == "P":
        return X.proc_train(s, seed, sigma, fit.n)
    return X.kick_train(s, fit.route, seed, sigma, fit.n)


def _rows(job, route, n, crit, name, model, lam, cvb, n_fit, d) -> list[dict]:
    out = []
    for r in R.evaluate(model, d):
        if r["eval"] == "replay" and route not in REPLAY_ROUTES:
            continue
        out.append(dict(
            arm=job.arm, cell=job.cell, kappa=job.kappa, g=job.g, sigma=job.sigma, ny=job.ny,
            system_seed=job.system_seed, seed=job.seed, route=route, n_traj=n, criterion=crit, model=name,
            lam_rel="" if lam is None else lam, cv_best="" if cvb is None else cvb, n_fit=n_fit, **r,
        ))  # fmt: skip
    return out


def run_job(job: Job) -> list[dict]:
    t0 = time.time()
    s = S.make_system(job.kappa, job.g, job.ny, "sqrtC", job.system_seed)
    d = test_data(job, s)
    rows: list[dict] = []
    for fit in job.fits:
        tr = train_data(fit, s, job.seed, job.sigma)
        for name in fit.models:
            m, sc = X.select_and_fit(name, tr, fit.criterion)
            n_fit = len(X.windows(tr.O, tr.valid, X.need_of(name))[1])
            rows += _rows(
                job, fit.route, fit.n, fit.criterion, name, m, m.lam_rel, min(sc.values()), n_fit, d
            )
    if job.extras:
        rows += _rows(job, "none", 0, "", "linext", P.LinExt(), None, None, 0, d)
        if job.arm in ("main", "sysrep"):
            for name in ANALYTIC:
                m, _, _ = R.build_model(name, s, d["O_tr"])
                rows += _rows(job, "none", 0, "", name, m, None, None, 0, d)
        if job.arm == "main":
            for name in PARENT_MODELS:
                m, lam, sc = R.build_model(name, s, d["O_tr"])
                rows += _rows(job, "Uparent", 8, "parent", name, m, lam, min(sc.values()), 192, d)
    wall = time.time() - t0
    for r in rows:
        r["wall_s"] = wall / len(rows)
    return rows


# ----------------------------------------------------------------------------- analysis


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _eps(x):
    return "" if x in ("", None) else float(x)


class Index:
    def __init__(self, rows: list[dict], seeds=SEEDS):
        self.seeds = tuple(seeds)
        self.d: dict[tuple, dict[int, dict]] = {}
        for r in rows:
            n = int(float(r["n_traj"])) if r["n_traj"] not in ("", None) else 0
            key = (
                r["arm"],
                r["cell"],
                r["route"],
                n,
                r["criterion"],
                r["model"],
                r["eval"],
                _eps(r["eps"]),
            )
            self.d.setdefault(key, {})[int(r["seed"])] = r

    def series(self, arm, cell, fit: tuple, ev, eps="", field="e5") -> np.ndarray:
        route, n, crit, model = fit
        got = self.d.get((arm, cell, route, n, crit, model, ev, eps), {})
        return np.array([_f(got[s][field]) if s in got else np.nan for s in self.seeds])


def gm(v: np.ndarray) -> float:
    if v.size == 0 or not np.all(np.isfinite(v)):
        return float("nan")
    return float(np.exp(np.mean(np.log(np.maximum(v, 1e-300)))))


def t_quantile(df: int, level: float) -> float:
    for (d, lv), q in T_QUANTILES.items():
        if d == df and abs(lv - level) < 1e-12:
            return q
    for (d, lv), q in R.T_QUANTILES.items():
        if d == df and abs(lv - level) < 1e-12:
            return q
    try:  # smoke runs with other seed counts only; the pre-registered df 19 values are tabulated above
        from scipy.stats import t as student_t

        return float(student_t.ppf(level, df))
    except ImportError as e:
        raise KeyError(f"no t quantile for df {df}, level {level}") from e


def _t_interval(lr: np.ndarray, level: float) -> tuple[float, float, float]:
    m = float(lr.mean())
    half = t_quantile(lr.size - 1, level) * float(lr.std(ddof=1)) / np.sqrt(lr.size)
    return m, m - half, m + half


NAN_RATIO = {"gm_ratio": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}


def ratio(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired gm ratio a / b over seeds, Student-t 95 % interval on the mean paired log-ratio."""
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return dict(NAN_RATIO)
    lr = np.log(np.maximum(a, 1e-300)) - np.log(np.maximum(b, 1e-300))
    m, lo, hi = _t_interval(lr, 1 - ALPHA / 2)
    return {"gm_ratio": float(np.exp(m)), "ci_lo": float(np.exp(lo)), "ci_hi": float(np.exp(hi))}


def set_ratio(a: np.ndarray, comps: dict[str, np.ndarray]) -> dict:
    """As run.set_ratio: max over comparators, Bonferroni-simultaneous bound (reported only here)."""
    if not np.all(np.isfinite(a)) or any(not np.all(np.isfinite(b)) for b in comps.values()):
        return {**NAN_RATIO, "binding": None}
    names = list(comps)
    L = np.stack(
        [np.log(np.maximum(a, 1e-300)) - np.log(np.maximum(comps[m], 1e-300)) for m in names]
    )
    iv = np.array([_t_interval(L[i], 1 - ALPHA / (2 * len(names))) for i in range(len(names))])
    i = int(np.argmax(iv[:, 0]))
    return {"gm_ratio": float(np.exp(iv[:, 0].max())), "ci_lo": float(np.exp(iv[:, 1].max())),
            "ci_hi": float(np.exp(iv[:, 2].max())), "binding": names[i]}  # fmt: skip


def _gain(r: dict) -> dict:
    return {**r, "passed": bool(r["gm_ratio"] <= GAIN and r["ci_hi"] < 1.0),
            "excluded": bool(r["ci_lo"] > GAIN)}  # fmt: skip


def route_gates(
    ix: Index, arm: str, tested: tuple, dmd: tuple, system_seed: int = S.SYSTEM_SEED
) -> dict:
    """G1, G2 (per SEP cell) and G3 (PRED) for one fitted route; G3 against DMD fitted on the same data."""
    ck = lambda k, g, s: cell_key(arm, k, g, s, system_seed=system_seed)
    g1, g2 = {}, {}
    for k, g, s in SEP:
        c = ck(k, g, s)
        g1[c] = gm(ix.series(arm, c, tested, "test"))
        g2[c] = {ev: gm(ix.series(arm, c, tested, ev, 1.0)) for ev in G2_EVALS}
    g1_ok = {c: bool(v <= D_THR) for c, v in g1.items()}
    g2_ok = {c: bool(all(v <= R_THR for v in d.values())) for c, d in g2.items()}
    g3 = {}
    for k, g, s in PRED:
        c = ck(k, g, s)
        g3[c] = _gain(
            ratio(ix.series(arm, c, tested, "x_first", 1.0), ix.series(arm, c, dmd, "x_first", 1.0))
        )
    return {
        "G1": all(g1_ok.values()), "G1_detail": {c: {"test_D5": g1[c], "ok": g1_ok[c]} for c in g1},
        "G2": all(g2_ok.values()), "G2_detail": {c: {**g2[c], "ok": g2_ok[c]} for c in g2},
        "G3": all(v["passed"] for v in g3.values()), "G3_excluded": all(v["excluded"] for v in g3.values()),
        "G3_detail": g3,
        "n_fail_G1": sum(not v for v in g1_ok.values()),
        "n_fail_G2": sum(not v for v in g2_ok.values()),
        "n_G1_ok_G2_fail": sum(1 for c in g1 if g1_ok[c] and not g2_ok[c]),
    }  # fmt: skip


def numerical_failures(ix: Index, arm="main") -> list[str]:
    nf = []
    for (k, g, s), fit in itertools.product(SEP, (TESTED, DMD, CONTROL, CONTROL_DMD)):
        c = cell_key(arm, k, g, s)
        for ev, eps in (("test", ""), *((e, 1.0) for e in G2_EVALS)):
            if not np.all(np.isfinite(ix.series(arm, c, fit, ev, eps))):
                nf.append(f"{c}/{'/'.join(map(str, fit))}/{ev}")
    return nf


RULE = (
    "check_code if any gated series (SEP cells; Kx and U, mem4 and nomem; test, x_first, x_delayed, y_delayed) is "
    "non-finite; supported = G1 and G2 and G3 (Kx mem4; G3 vs Kx nomem) and C (affirmative U failure: U mem4 "
    "fails G2 in >= 4 SEP cells or its gain over U nomem is excluded, lower bound > 0.8 in both PRED cells); "
    "challenged = response_fail (Kx: >= 4 SEP cells pass G1, fail G2) or accuracy_loss (Kx fails G1 in >= 4) or "
    "G3_excluded or no_contrast (U mem4 passes G2 in all 8 and G3), each named; else inconclusive (incl. "
    "contrast_unresolved: U neither fails affirmatively nor passes). Hidden kicks are gated after h = 4 post-kick "
    "observations (y_delayed) only; y_first is reported (research/work/T-0021/plan.md § 3, revised after RV-0021)"
)


def decide(ix: Index) -> dict:
    kx = route_gates(ix, "main", TESTED, DMD)
    u = route_gates(ix, "main", CONTROL, CONTROL_DMD)
    nf = numerical_failures(ix)
    # RV-0021 F1: the contrast needs affirmative evidence that the unperturbed fit fails, not an unresolved gain
    contrast = bool(u["n_fail_G2"] >= 4 or u["G3_excluded"])
    no_contrast = bool(u["G2"] and u["G3"])
    contrast_unresolved = not contrast and not no_contrast
    flags = {
        "response_fail": kx["n_G1_ok_G2_fail"] >= 4,
        "accuracy_loss": kx["n_fail_G1"] >= 4,
        "G3_excluded": kx["G3_excluded"],
        "no_contrast": no_contrast,
    }
    reasons = [k for k, v in flags.items() if v]
    if nf:
        verdict = "check_code"
    elif kx["G1"] and kx["G2"] and kx["G3"] and contrast:
        verdict = "supported"
    elif reasons:
        verdict = "challenged"
    else:
        verdict = "inconclusive"
    return {
        "verdict": verdict, "challenge_reasons": reasons if verdict == "challenged" else [], "rule": RULE,
        "G1": kx["G1"], "G2": kx["G2"], "G3": kx["G3"], "C": contrast,
        "contrast_unresolved": contrast_unresolved, **flags,
        "numerical_failures": nf, "Kx": kx, "U": u,
    }  # fmt: skip


def _fits_in(ix: Index, arm: str, cell: str) -> list[tuple]:
    seen = sorted(
        {k[2:6] for k in ix.d if k[:2] == (arm, cell)}, key=lambda f: (f[0], f[1], f[2], f[3])
    )
    return seen


EVAL_TAGS = (("test", ""), ("x_first", 1.0), ("x_delayed", 1.0), ("y_first", 1.0), ("y_delayed", 1.0),
             ("x_first", 0.1), ("y_delayed", 0.1))  # fmt: skip


def _tag(ev, eps) -> str:
    return f"{ev}{'' if eps == '' else f'@{eps:g}'}"


def cell_tables(ix: Index, arm: str, cells: list[str]) -> dict:
    out = {}
    for c in cells:
        fits = _fits_in(ix, arm, c)
        cell = {}
        for ev, eps in (("replay", ""), *EVAL_TAGS):
            vals = {"/".join(map(str, f)): gm(ix.series(arm, c, f, ev, eps)) for f in fits}
            vals = {k: v for k, v in vals.items() if np.isfinite(v)}
            if vals:
                cell[_tag(ev, eps)] = vals
        out[c] = cell
    return out


def mem_vs_dmd(ix: Index, arm: str, cells: list[str], fits: list[tuple]) -> dict:
    """Per cell and fitted route: memory model (mem4 or ema) / nomem on the same data, Student-t 95 %."""
    out = {}
    for c in cells:
        for f in fits:
            mem, dmd = f, (*f[:3], "nomem")
            out[f"{c}|{'/'.join(map(str, f[:3]))}|{f[3]}"] = {
                _tag(ev, eps): ratio(
                    ix.series(arm, c, mem, ev, eps), ix.series(arm, c, dmd, ev, eps)
                )
                for ev, eps in (
                    ("x_first", 1.0),
                    ("y_delayed", 1.0),
                    ("x_delayed", 1.0),
                    ("test", ""),
                )
            }
    return out


def analyse(rows: list[dict], arms, seeds=SEEDS) -> dict:
    ix = Index(rows, seeds)
    res: dict = {"arms": list(arms), "seeds": list(seeds)}
    sep = [cell_key("main", k, g, s) for k, g, s in SEP]
    if "main" in arms:
        res["decision"] = decide(ix)
        allc = [cell_key("main", k, g, s) for k, g, s in itertools.product(KAPPAS, GS, SIGMAS)]
        res["main"] = cell_tables(ix, "main", allc)
        nc = cell_key("main", *NOISE_CONTROL)
        res["noise_control"] = {
            "cell": nc,
            "Kx_mem4_vs_Kx_nomem_x_first": ratio(ix.series("main", nc, TESTED, "x_first", 1.0),
                                                 ix.series("main", nc, DMD, "x_first", 1.0)),
        }  # fmt: skip
        ref = {}
        for c in [cell_key("main", k, g, s) for k, g, s in SEP]:
            a = ix.series("main", c, TESTED, "x_first", 1.0)
            ref[c] = {
                "vs_Kx_markov_set": set_ratio(a, {"nomem": ix.series("main", c, DMD, "x_first", 1.0),
                                                  "linext": ix.series("main", c, ("none", 0, "", "linext"),
                                                                      "x_first", 1.0),
                                                  "rf": ix.series("main", c, ("Kx", 8, "free5", "rf"),
                                                                  "x_first", 1.0)}),
                "vs_U_nomem": ratio(a, ix.series("main", c, CONTROL_DMD, "x_first", 1.0)),
                "vs_Uparent_nomem": ratio(a, ix.series("main", c, ("Uparent", 8, "parent", "nomem"),
                                                       "x_first", 1.0)),
            }  # fmt: skip
        res["x_first_reference_ratios"] = ref
        res["main_mem_vs_dmd"] = mem_vs_dmd(ix, "main", sep, [TESTED, CONTROL])
    if "sysrep" in arms:
        res["S6_sysrep"] = {}
        for ss in SYSREP_SEEDS:
            res["S6_sysrep"][str(ss)] = {
                "Kx": route_gates(ix, "sysrep", TESTED, DMD, ss),
                "U": route_gates(ix, "sysrep", CONTROL, CONTROL_DMD, ss),
            }
        sc = [cell_key("sysrep", k, g, s, system_seed=ss) for ss in SYSREP_SEEDS for k, g, s in SEP]
        res["S6_sysrep_cells"] = cell_tables(ix, "sysrep", sc)
    for arm, key in (("data", "S1_data"), ("crit", "S2_crit"), ("hidden", "S3_hidden"),
                     ("procnoise", "S4_procnoise"), ("ema", "S5_ema")):  # fmt: skip
        if arm in arms:
            cells = [cell_key(arm, k, g, s) for k, g, s in SEP]
            fits = [
                (f.route, f.n, f.criterion, m)
                for f in arm_fits(arm)
                for m in f.models
                if m in ("mem4", "ema")
            ]
            res[key] = {
                "cells": cell_tables(ix, arm, cells),
                "mem4_vs_dmd": mem_vs_dmd(ix, arm, cells, fits),
            }
    if "sweep" in arms:
        sw = {}
        for ny, s in itertools.product(SWEEP_NY, (0.0, 0.01)):
            c = cell_key("sweep", 10.0, 1.0, s, ny)
            dmd = ("Kx", 8, "free5", "nomem")
            sw[c] = {
                m: {"x_first": gm(ix.series("sweep", c, ("Kx", 8, "free5", m), "x_first", 1.0)),
                    "y_delayed": gm(ix.series("sweep", c, ("Kx", 8, "free5", m), "y_delayed", 1.0)),
                    "test": gm(ix.series("sweep", c, ("Kx", 8, "free5", m), "test")),
                    "x_first_vs_nomem": ratio(ix.series("sweep", c, ("Kx", 8, "free5", m), "x_first", 1.0),
                                              ix.series("sweep", c, dmd, "x_first", 1.0))}
                for m in SWEEP_H_MODELS
            }  # fmt: skip
        res["S7_sweep"] = sw
    return res


# ----------------------------------------------------------------------------- output


def _g(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3g}"


def _r(r: dict) -> str:
    return R._r(r)


def render_md(res: dict, prov: dict) -> str:
    L = [
        "# E-0008 · H07-P0b identifiable memory closure",
        "",
        (
            f"commit {prov['commit']} dirty={prov['dirty']} wall {prov['wall_seconds']:.0f}s "
            f"cpu {prov['cpu_seconds']:.0f}s jobs {prov['n_jobs']} seeds {res['seeds'][0]}-{res['seeds'][-1]}"
        ),
        "",
        (
            "Fits are route/n_traj/criterion/model: U = unperturbed training trajectories, Kx = x-kicked "
            "(t 20, 30), Ky / Kxy = hidden / alternating kicks, P = process noise; free5 = 5-step free-roll CV, "
            "one = one-step CV; Uparent/8/parent = E-0006's exact fit. Values: gm over seeds of D5 (test, replay) "
            "or R5 (kicks). Ratios: paired gm ratio, Student-t 95 %."
        ),
        "",
    ]
    dec = res.get("decision")
    if dec:
        L += [
            (
                f"**verdict: {dec['verdict']}** {dec['challenge_reasons'] or ''} — G1 {dec['G1']}, "
                f"G2 {dec['G2']}, G3 {dec['G3']} (excluded {dec['G3_excluded']}), C {dec['C']}, "
                f"response_fail {dec['response_fail']}, accuracy_loss {dec['accuracy_loss']}, "
                f"no_contrast {dec['no_contrast']}, contrast_unresolved {dec['contrast_unresolved']}"
            ),
            "",
            f"Rule: {dec['rule']}",
            "",
            f"Numerical failures in gated series: {len(dec['numerical_failures'])}",
            "",
        ]
        for name in ("Kx", "U"):
            g = dec[name]
            L += [
                f"## Gates, {name} mem4 (SEP cells)",
                "",
                "| cell | test D5 | x_first R5 | x_delayed R5 | y_delayed R5 | G1 | G2 |",
                "|---|---|---|---|---|---|---|",
            ]
            for c, v in g["G1_detail"].items():
                g2 = g["G2_detail"][c]
                L.append(f"| {c} | {_g(v['test_D5'])} | {_g(g2['x_first'])} | {_g(g2['x_delayed'])} | "
                         f"{_g(g2['y_delayed'])} | {v['ok']} | {g2['ok']} |")  # fmt: skip
            L += ["", f"G3 ({name} mem4 / {name} nomem, x_first R5, eps 1):", ""]
            for c, v in g["G3_detail"].items():
                L.append(f"- {c}: {_r(v)} passed={v['passed']} excluded={v['excluded']}")
            L.append("")
    if "noise_control" in res:
        nc = res["noise_control"]
        L += [f"Noise-only control {nc['cell']}: Kx mem4 / Kx nomem x_first {_r(nc['Kx_mem4_vs_Kx_nomem_x_first'])}",
              "", "## x_first reference ratios for Kx mem4 (SEP)", ""]  # fmt: skip
        for c, v in res["x_first_reference_ratios"].items():
            s = v["vs_Kx_markov_set"]
            L.append(f"- {c}: vs Kx Markov set {_r(s)} ({s['binding']}); vs U nomem {_r(v['vs_U_nomem'])}; "
                     f"vs Uparent nomem {_r(v['vs_Uparent_nomem'])}")  # fmt: skip
        L += ["", "## mem4 / nomem on the same data (main)", ""]
        L += _ratio_md(res["main_mem_vs_dmd"])
    if "main" in res:
        L += ["", "## Main grid (all 27 cells)", ""]
        L += _cells_md(res["main"])
    for key, title in (("S1_data", "S1 data scaling (Kx 16, 32 trajectories)"),
                       ("S2_crit", "S2 one-step CV"), ("S3_hidden", "S3 hidden-state excitation (Ky, Kxy)"),
                       ("S4_procnoise", "S4 process noise (nu 0.05, 8-512 trajectories)"),
                       ("S5_ema", "S5 structured EMA kernel")):  # fmt: skip
        if key in res:
            L += ["", f"## {title}", ""]
            L += _ratio_md(res[key]["mem4_vs_dmd"])
            L += _cells_md(res[key]["cells"])
    if "S6_sysrep" in res:
        L += ["", "## S6 system replicate", ""]
        for ss, v in res["S6_sysrep"].items():
            for name in ("Kx", "U"):
                g = v[name]
                L.append(f"- system {ss} {name}: G1 {g['G1']} G2 {g['G2']} (fail {g['n_fail_G2']}/8) G3 {g['G3']} "
                         f"(excluded {g['G3_excluded']}); " + "; ".join(f"{c} {_r(x)}" for c, x in g["G3_detail"].items()))  # fmt: skip
    if "S7_sweep" in res:
        L += ["", "## S7 hidden size (kappa 10, g 1, Kx 8 trajectories)", "",
              "| cell | model | x_first R5 | vs nomem | y_delayed R5 | test D5 |", "|---|---|---|---|---|---|"]  # fmt: skip
        for c, per in res["S7_sweep"].items():
            for m, v in per.items():
                L.append(f"| {c} | {m} | {_g(v['x_first'])} | {_r(v['x_first_vs_nomem'])} | {_g(v['y_delayed'])} | "
                         f"{_g(v['test'])} |")  # fmt: skip
    return "\n".join(L) + "\n"


def _ratio_md(d: dict) -> list[str]:
    L = [
        "| cell / fit / model | x_first@1 | y_delayed@1 | x_delayed@1 | test |",
        "|---|---|---|---|---|",
    ]
    for k, v in d.items():
        L.append(
            f"| {k} | "
            + " | ".join(_r(v[t]) for t in ("x_first@1", "y_delayed@1", "x_delayed@1", "test"))
            + " |"
        )
    return L + [""]


def _cells_md(cells: dict) -> list[str]:
    L = []
    tags = ("test", "replay", "x_first@1", "x_delayed@1", "y_first@1", "y_delayed@1", "x_first@0.1")
    for tag in tags:
        cols = sorted({f for cell in cells.values() for f in cell.get(tag, {})})
        if not cols:
            continue
        L += [f"### {tag}", "", "| cell | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for c, cell in cells.items():
            t = cell.get(tag, {})
            L.append(f"| {c} | " + " | ".join(_g(t.get(f)) for f in cols) + " |")
        L.append("")
    return L


def run(out: Path, workers: int, arms=ARMS, seeds=SEEDS) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for f in ("runs.csv.gz", "result.json"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists; use a fresh OUT")
    t0 = time.time()
    js = jobs(arms, seeds)
    with Pool(workers) as pool:
        parts = pool.map(run_job, js, chunksize=2)
    rows = [r for p in parts for r in p]
    wall = time.time() - t0
    with gzip.open(out / "runs.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    res = analyse(rows, arms, seeds)
    prov = {
        "commit": R._git("rev-parse", "HEAD"),
        "dirty": bool(R._git("status", "--porcelain", "--untracked-files=no")),
        "numpy": np.__version__,
        "wall_seconds": wall,
        "cpu_seconds": float(sum(r["wall_s"] for r in rows)),
        "workers": workers,
        "n_jobs": len(js),
        "n_rows": len(rows),
        "arms": list(arms),
        "seeds": list(seeds),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "constants": {
            "DT": S.DT,
            "SPREAD": S.SPREAD,
            "SYSTEM_SEED": S.SYSTEM_SEED,
            "FIT": [P.FIT_LO, P.FIT_HI],
            "LAMS": X.LAMS,
            "KICK_TIMES": X.KICK_TIMES,
            "EPS_TRAIN": X.EPS_TRAIN,
            "CV_LAUNCHES": X.CV_LAUNCHES,
            "CV_GROUPS": X.CV_GROUPS,
            "NU": X.NU,
            "EMA_RHOS": X.EMA_RHOS,
            "EMA_LAGS": X.EMA_LAGS,
            "T_KICK_TEST": R.T_KICK,
        },
    }
    (out / "provenance.json").write_text(R.dump_json(prov))
    (out / "result.json").write_text(R.dump_json(res))
    (out / "summary.md").write_text(render_md(res, prov))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", default="", help="comma list overriding 100-119 (smoke tests only)")
    a = ap.parse_args()
    arms = tuple(x for x in a.arms.split(",") if x)
    seeds = tuple(int(x) for x in a.seeds.split(",") if x) or SEEDS
    res = run(a.out, a.workers, arms, seeds)
    dec = res.get("decision", {"partial": list(arms)})
    print(R.dump_json({k: v for k, v in dec.items() if k not in ("Kx", "U")})[:4000])


if __name__ == "__main__":
    main()
