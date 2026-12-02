"""H07-P0 runner and pre-registered analysis (E-0006; research/work/T-0017/plan.md).

    python -m physopt.p0.h07.run --out OUT --workers 8

Arms (all FP64 CPU): main (27 cells), literal (||B||_2 = 1), sysrep (system seeds 2027, 2028), sweep (hidden size
32/64/128 x h), procnoise (Langevin forcing). Writes runs.csv.gz, result.json, summary.md, provenance.json.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from physopt.p0.h07 import predictors as P
from physopt.p0.h07 import system as S
from physopt.p0.h07.system import NX

SEEDS = tuple(range(10))
KAPPAS = (1.0, 10.0, 100.0)
GS = (0.1, 0.5, 1.0)
SIGMAS = (0.0, 0.01, 0.1)
N_TRAIN, N_TRAIN_BIG, N_TEST = 8, 32, 8
STEPS = 48
TEST_LAUNCHES = (16, 24)
HORIZON = 10
KS = (1, 5, 10)
T_KICK = 16
EPSS = (1.0, 0.1)
LAUNCHES = {"first": {"x": 16, "y": 17}, "delayed": {"x": 20, "y": 20}}
NU = 0.05
MAIN_MODELS = (
    "nomem", "linext", "rf", "mem1", "mem2", "mem4", "mem8",
    "mori0", "mori4", "morifull", "plain4", "plainfull",
)  # fmt: skip
SWEEP_H = (0, 1, 2, 3, 4, 6, 8, 12, 16)
SWEEP_NY = (32, 64, 128)
SWEEP_KAPPAS = (1.0, 10.0)
PROC_KAPPAS = (1.0, 10.0, 100.0)
SYSREP_SEEDS = (2027, 2028)
SWEEP_SYSTEM_SEEDS = (2026, 2027, 2028)
SWEEP_MODELS = ("linext", "rf", *(f"mem{h}" for h in SWEEP_H))
ARMS = ("main", "literal", "sysrep", "sweep", "procnoise")

# pre-registered decision constants (plan § 5)
SEP = [(k, g, s) for k in (10.0, 100.0) for g in (0.5, 1.0) for s in (0.0, 0.01)]
PRED = [(10.0, 1.0, 0.0), (10.0, 1.0, 0.01)]
MARKOV = ("nomem", "linext", "rf")
MARKOV_SWEEP = ("mem0", "linext", "rf")  # mem0 is the same fit as nomem
TESTED = "mem4"
D_THR = 0.1
R_THR = 0.2
GAIN = 0.8
G2_EVALS = ("x_first", "x_delayed", "y_delayed")
ALPHA = 0.05  # family-wise over the comparators of one ratio (Bonferroni)
# Student-t quantiles for df = 9 (10 paired seeds): two-sided 95 % and the Bonferroni level for 3 comparators
T_QUANTILES = {(9, 0.975): 2.262157162798205, (9, 1 - ALPHA / 6): 2.93332408837399}


@dataclass(frozen=True)
class Job:
    arm: str
    kappa: float
    g: float
    sigma: float
    ny: int
    norm: str
    system_seed: int
    n_train: int
    nu: float
    seed: int
    models: tuple[str, ...]

    @property
    def cell(self) -> str:
        return cell_key(
            self.arm, self.kappa, self.g, self.sigma, self.ny, self.n_train, self.system_seed
        )


def cell_key(arm, kappa, g, sigma, ny=S.NY, n_train=N_TRAIN, system_seed=S.SYSTEM_SEED) -> str:
    key = f"k{kappa:g}_g{g:g}_s{sigma:g}"
    if arm == "sweep":
        key += f"_ny{ny}_n{n_train * (P.FIT_HI - P.FIT_LO)}_sys{system_seed}"
    if arm == "sysrep":
        key += f"_sys{system_seed}"
    return key


def jobs(arms=ARMS) -> list[Job]:
    out: list[Job] = []
    base = {
        "ny": S.NY,
        "norm": "sqrtC",
        "system_seed": S.SYSTEM_SEED,
        "n_train": N_TRAIN,
        "nu": 0.0,
    }
    for arm in arms:
        if arm in ("main", "literal", "sysrep"):
            sys_seeds = SYSREP_SEEDS if arm == "sysrep" else (S.SYSTEM_SEED,)
            norm = "spectral" if arm == "literal" else "sqrtC"
            for ss, k, g, s, seed in itertools.product(sys_seeds, KAPPAS, GS, SIGMAS, SEEDS):
                out.append(Job(arm, k, g, s, **{**base, "norm": norm, "system_seed": ss}, seed=seed,
                               models=MAIN_MODELS))  # fmt: skip
        elif arm == "sweep":
            for ss, ny, k, s, nt, seed in itertools.product(
                SWEEP_SYSTEM_SEEDS,
                SWEEP_NY,
                SWEEP_KAPPAS,
                (0.0, 0.01),
                (N_TRAIN, N_TRAIN_BIG),
                SEEDS,
            ):
                out.append(Job(arm, k, 1.0, s, **{**base, "ny": ny, "n_train": nt, "system_seed": ss},
                               seed=seed, models=SWEEP_MODELS))  # fmt: skip
        elif arm == "procnoise":
            for k, s, seed in itertools.product(PROC_KAPPAS, (0.0, 0.01), SEEDS):
                out.append(Job(arm, k, 1.0, s, **{**base, "nu": NU}, seed=seed, models=MAIN_MODELS))
        else:
            raise ValueError(arm)
    return out


# ----------------------------------------------------------------------------- data


def _rng(seed: int, stream: int, ny: int, *extra: int) -> np.random.Generator:
    """Draws depend on (seed, stream, ny) only: common random numbers across kappa, g, sigma, norm, system."""
    return np.random.default_rng([seed, stream, ny, *extra])


def make_data(job: Job, s: S.System) -> dict:
    n = s.n
    z0_tr = _rng(job.seed, 1, job.ny).standard_normal((N_TRAIN_BIG, n))[: job.n_train]
    z0_te = _rng(job.seed, 2, job.ny).standard_normal((N_TEST, n))
    xi_tr = xi_te = None
    if job.nu > 0:
        L = S.process_noise_chol(s, job.nu)
        xi_tr = (_rng(job.seed, 7, job.ny).standard_normal((N_TRAIN_BIG, STEPS, n)) @ L.T)[
            : job.n_train
        ]
        xi_te = _rng(job.seed, 8, job.ny).standard_normal((N_TEST, STEPS, n)) @ L.T
    Z_tr = S.simulate(s, z0_tr, STEPS, xi_tr)
    Z_te = S.simulate(s, z0_te, STEPS, xi_te)
    X_tr, X_te = Z_tr[..., :NX], Z_te[..., :NX]
    e_tr = _rng(job.seed, 3, job.ny).standard_normal((N_TRAIN_BIG, STEPS + 1, NX))[: job.n_train]
    e_te = _rng(job.seed, 4, job.ny).standard_normal((N_TEST, STEPS + 1, NX))
    O_tr = S.observe(X_tr, job.sigma, e_tr)
    O_te = S.observe(X_te, job.sigma, e_te)
    kicks = {}
    for ki, kind in enumerate(("x", "y")):
        dirs = _rng(job.seed, 5, job.ny, ki).standard_normal(
            (N_TEST, NX if kind == "x" else job.ny)
        )
        for ei, eps in enumerate(EPSS):
            d = np.stack(
                [S.kick_vector(s, kind, X_te[j, T_KICK], eps, dirs[j]) for j in range(N_TEST)]
            )
            tail = S.simulate(
                s, Z_te[:, T_KICK] + d, STEPS - T_KICK, None if xi_te is None else xi_te[:, T_KICK:]
            )
            Zp = np.concatenate([Z_te[:, :T_KICK], tail], axis=1)
            Xp = Zp[..., :NX]
            e_p = _rng(job.seed, 6, job.ny, ki, ei).standard_normal(
                (N_TEST, STEPS + 1 - T_KICK, NX)
            )
            Op = np.concatenate(
                [O_te[:, :T_KICK], S.observe(Xp[:, T_KICK:], job.sigma, e_p)], axis=1
            )
            kicks[(kind, eps)] = (Xp, Op)
    return {"X_tr": X_tr, "O_tr": O_tr, "X_te": X_te, "O_te": O_te, "kicks": kicks}


def build_model(name: str, s: S.System, O_tr: np.ndarray):
    """Returns (model, lam_rel or None, cv scores or None)."""
    if name == "linext":
        return P.LinExt(), None, None
    for prefix, make in (("mori", S.mori_closure), ("plain", S.plain_closure)):
        if name.startswith(prefix):
            tail = name[len(prefix) :]
            return P.Analytic(make(s, None if tail == "full" else int(tail))), None, None
    m, scores = P.select_and_fit(P.ridge_spec(name), O_tr)
    return m, m.lam_rel, scores


# ----------------------------------------------------------------------------- evaluation


def _summ(vals: list[np.ndarray]) -> tuple[float, int, int]:
    v = np.concatenate(vals)
    nf = int(np.sum(~np.isfinite(v)))
    return (float(np.median(v)) if nf == 0 else float("nan")), v.size, nf


def evaluate(model, d: dict) -> list[dict]:
    X_tr, O_tr, X_te, O_te = d["X_tr"], d["O_tr"], d["X_te"], d["O_te"]
    u_fit = np.linalg.norm(np.diff(O_tr[:, P.FIT_LO : P.FIT_HI + 1], axis=1), axis=-1)
    unorm = float(np.median(u_fit)) + 1e-12
    out = []
    with np.errstate(all="ignore"):
        for ev, X, O in (("replay", X_tr, O_tr), ("test", X_te, O_te)):
            e = {k: [] for k in KS}
            v = {k: [] for k in KS}
            for t in TEST_LAUNCHES:
                R = P.free_roll(model, O, t, HORIZON)
                for k in KS:
                    e[k].append(P.rel_err(R[:, k], X[:, t + k], X[:, t]))
                    du = (R[:, k] - R[:, k - 1]) - (X[:, t + k] - X[:, t + k - 1])
                    v[k].append(np.linalg.norm(du, axis=-1) / unorm)
            row = {"eval": ev, "eps": ""}
            nfs = 0
            for k in KS:
                row[f"e{k}"], n_l, nf = _summ(e[k])
                row[f"v{k}"], _, _ = _summ(v[k])
                nfs = max(nfs, nf)
            row.update(n_launch=n_l, n_nonfinite=nfs)
            out.append(row)
        base_rolls = {}
        for (kind, eps), (Xp, Op) in d["kicks"].items():
            r = Xp - X_te
            for lname, lt in LAUNCHES.items():
                t = lt[kind]
                if t not in base_rolls:
                    base_rolls[t] = P.free_roll(model, O_te, t, HORIZON)
                Rp = P.free_roll(model, Op, t, HORIZON)
                rhat = Rp - base_rolls[t]
                row = {"eval": f"{kind}_{lname}", "eps": eps}
                nfs = 0
                for k in KS:
                    row[f"e{k}"], n_l, nf = _summ([P.rel_err(rhat[:, k], r[:, t + k], r[:, t])])
                    row[f"d{k}"], _, nf2 = _summ([P.rel_err(Rp[:, k], Xp[:, t + k], Xp[:, t])])
                    nfs = max(nfs, nf, nf2)
                row.update(n_launch=n_l, n_nonfinite=nfs)
                out.append(row)
    return out


FIELDS = [
    "arm", "cell", "kappa", "g", "sigma", "ny", "norm", "system_seed", "n_fit", "nu", "seed", "model",
    "eval", "eps", "e1", "e5", "e10", "d1", "d5", "d10", "v1", "v5", "v10", "lam_rel", "cv_best",
    "n_launch", "n_nonfinite", "wall_s",
]  # fmt: skip


def run_job(job: Job) -> list[dict]:
    t0 = time.time()
    s = S.make_system(job.kappa, job.g, job.ny, job.norm, job.system_seed)
    d = make_data(job, s)
    rows = []
    for name in job.models:
        model, lam, scores = build_model(name, s, d["O_tr"])
        for r in evaluate(model, d):
            rows.append(
                dict(
                    arm=job.arm, cell=job.cell, kappa=job.kappa, g=job.g, sigma=job.sigma, ny=job.ny,
                    norm=job.norm, system_seed=job.system_seed,
                    n_fit=job.n_train * (P.FIT_HI - P.FIT_LO), nu=job.nu, seed=job.seed, model=name,
                    lam_rel="" if lam is None else lam,
                    cv_best="" if scores is None else min(scores.values()), **r,
                )
            )  # fmt: skip
    wall = time.time() - t0
    for r in rows:
        r["wall_s"] = wall / len(rows)
    return rows


# ----------------------------------------------------------------------------- analysis


class Index:
    def __init__(self, rows: list[dict]):
        self.d: dict[tuple, dict[int, dict]] = {}
        for r in rows:
            eps = "" if r["eps"] in ("", None) else float(r["eps"])
            key = (r["arm"], r["cell"], r["model"], r["eval"], eps)
            self.d.setdefault(key, {})[int(r["seed"])] = r

    def series(self, arm, cell, model, ev, eps="", field="e5") -> np.ndarray:
        got = self.d.get((arm, cell, model, ev, eps), {})
        return np.array([_f(got[s][field]) if s in got else np.nan for s in SEEDS])


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def gm(v: np.ndarray) -> float:
    if v.size == 0 or not np.all(np.isfinite(v)):
        return float("nan")
    return float(np.exp(np.mean(np.log(np.maximum(v, 1e-300)))))


def t_quantile(df: int, level: float) -> float:
    for (d, lv), q in T_QUANTILES.items():
        if d == df and abs(lv - level) < 1e-12:
            return q
    raise KeyError(f"no t quantile for df {df}, level {level}")


def _t_interval(lr: np.ndarray, level: float) -> tuple[float, float, float]:
    """Mean of paired log-ratios with a two-sided Student-t interval (level = upper-tail quantile)."""
    m = float(lr.mean())
    half = t_quantile(lr.size - 1, level) * float(lr.std(ddof=1)) / np.sqrt(lr.size)
    return m, m - half, m + half


def ratio(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired geometric-mean ratio a / b over seeds with a Student-t 95 % interval on the mean log-ratio."""
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return {"gm_ratio": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    lr = np.log(np.maximum(a, 1e-300)) - np.log(np.maximum(b, 1e-300))
    m, lo, hi = _t_interval(lr, 1 - ALPHA / 2)
    return {"gm_ratio": float(np.exp(m)), "ci_lo": float(np.exp(lo)), "ci_hi": float(np.exp(hi))}


def set_ratio(a: np.ndarray, comps: dict[str, np.ndarray]) -> dict:
    """Tested series `a` against a set of comparators without selecting one on the same seeds.

    The ratio against the best comparator (the lowest error) is the largest of the ratios a / b_m. Each mean
    paired log-ratio gets a Student-t interval at level 1 - ALPHA / M (Bonferroni); then
    [max_m lo_m, max_m hi_m] covers max_m ratio_m with probability >= 1 - ALPHA."""
    nan = {
        "gm_ratio": float("nan"),
        "ci_lo": float("nan"),
        "ci_hi": float("nan"),
        "binding": None,
        "per": {},
    }
    if not np.all(np.isfinite(a)) or any(not np.all(np.isfinite(b)) for b in comps.values()):
        return nan
    names = list(comps)
    L = np.stack(
        [np.log(np.maximum(a, 1e-300)) - np.log(np.maximum(comps[m], 1e-300)) for m in names]
    )
    iv = np.array([_t_interval(L[i], 1 - ALPHA / (2 * len(names))) for i in range(len(names))])
    point, lo, hi = iv[:, 0], iv[:, 1], iv[:, 2]
    per = {m: {"gm_ratio": float(np.exp(point[i])), "ci_lo": float(np.exp(lo[i])),
               "ci_hi": float(np.exp(hi[i]))} for i, m in enumerate(names)}  # fmt: skip
    return {
        "gm_ratio": float(np.exp(point.max())),
        "ci_lo": float(np.exp(lo.max())),
        "ci_hi": float(np.exp(hi.max())),
        "binding": names[int(np.argmax(point))],
        "per": per,
    }


def markov_ratio(
    ix: Index, arm: str, cell: str, ev: str, eps, tested=TESTED, markov=MARKOV
) -> dict:
    return set_ratio(
        ix.series(arm, cell, tested, ev, eps), {m: ix.series(arm, cell, m, ev, eps) for m in markov}
    )


def best_markov(ix: Index, arm: str, cell: str, ev: str, eps) -> str:
    vals = {m: gm(ix.series(arm, cell, m, ev, eps)) for m in MARKOV}
    finite = {m: v for m, v in vals.items() if np.isfinite(v)}
    return min(finite, key=finite.get) if finite else MARKOV[0]


def gates(ix: Index, arm: str, system_seed: int = S.SYSTEM_SEED) -> dict:
    """G1-G3, replay_gap and response_fail on one grid arm (main, literal or sysrep at one system seed)."""
    ck = lambda k, g, s: cell_key(arm, k, g, s, system_seed=system_seed)
    nf = []
    g1, g2, rep = {}, {}, {}
    for k, g, s in SEP:
        c = ck(k, g, s)
        for m in (TESTED, *MARKOV):
            for ev, eps in (
                ("test", ""),
                ("replay", ""),
                *((e, 1.0) for e in G2_EVALS),
                ("x_first", 1.0),
            ):
                if not np.all(np.isfinite(ix.series(arm, c, m, ev, eps))):
                    nf.append(f"{c}/{m}/{ev}")
        g1[c] = gm(ix.series(arm, c, TESTED, "test"))
        rep[c] = gm(ix.series(arm, c, TESTED, "replay"))
        g2[c] = {ev: gm(ix.series(arm, c, TESTED, ev, 1.0)) for ev in G2_EVALS}
    g1_ok = {c: bool(v <= D_THR) for c, v in g1.items()}
    g2_ok = {c: bool(all(v <= R_THR for v in d.values())) for c, d in g2.items()}
    g3 = {}
    for k, g, s in PRED:
        c = ck(k, g, s)
        r = markov_ratio(ix, arm, c, "x_first", 1.0)
        r.update(passed=bool(r["gm_ratio"] <= GAIN and r["ci_hi"] < 1.0),
                 excluded=bool(r["ci_lo"] > GAIN))  # fmt: skip
        g3[c] = r
    n_fail = sum(1 for c in g1 if not (g1_ok[c] and g2_ok[c]))
    # replay -> held-out gap: accurate on the training trajectories, not on new initial states
    n_gap = sum(1 for c in g1 if not g1_ok[c])
    replay_gap = bool(all(v <= D_THR for v in rep.values()) and n_gap >= 4)
    # perturbation failure: accurate on held-out unperturbed trajectories, not on the kick responses
    n_resp = sum(1 for c in g1 if g1_ok[c] and not g2_ok[c])
    response_fail = bool(n_resp >= 4)
    return {
        "G1": all(g1_ok.values()), "G1_detail": {c: {"mem4_test_D5": g1[c], "ok": g1_ok[c]} for c in g1},
        "G2": all(g2_ok.values()), "G2_detail": {c: {**g2[c], "ok": g2_ok[c]} for c in g2},
        "G3": all(v["passed"] for v in g3.values()),
        "G3_excluded": all(v["excluded"] for v in g3.values()), "G3_detail": g3,
        "replay_gap": replay_gap, "response_fail": response_fail, "replay_D5": rep,
        "sep_cells_failing_G1": n_gap, "sep_cells_passing_G1_failing_G2": n_resp,
        "sep_cells_failing_G1_or_G2": n_fail, "numerical_failures": nf,
    }  # fmt: skip


def hmin_table(
    ix: Index, kappa: float, sigma: float, n_train: int, system_seed: int = S.SYSTEM_SEED
) -> dict:
    """Descriptive: the history needed for absolute accuracy (not gated; at kappa 10 mem0 already meets it)."""
    out = {}
    for metric, ev, eps, thr in (
        ("test_D5", "test", "", D_THR), ("x_first_R5", "x_first", 1.0, R_THR),
        ("y_delayed_R5", "y_delayed", 1.0, R_THR),
    ):  # fmt: skip
        per_ny = {}
        for ny in SWEEP_NY:
            c = cell_key("sweep", kappa, 1.0, sigma, ny, n_train, system_seed)
            vals = {h: gm(ix.series("sweep", c, f"mem{h}", ev, eps)) for h in SWEEP_H}
            hm = next((h for h in SWEEP_H if vals[h] <= thr), None)
            per_ny[ny] = {"h_min": hm, "values": vals}
        out[metric] = per_ny
    return out


def gain_hmin(ix: Index, kappa: float, sigma: float, n_train: int, system_seed: int) -> dict:
    """G4: per hidden size, the smallest h >= 1 whose mem_h keeps the PRED gain on x_first R5 (eps 1) against the
    Markov set {mem0, linext, rf}: set ratio <= GAIN with simultaneous upper bound < 1. None = no h <= 16 does."""
    out = {}
    for ny in SWEEP_NY:
        c = cell_key("sweep", kappa, 1.0, sigma, ny, n_train, system_seed)
        rs = {
            h: markov_ratio(ix, "sweep", c, "x_first", 1.0, f"mem{h}", MARKOV_SWEEP)
            for h in SWEEP_H[1:]
        }
        ok = {h: bool(r["gm_ratio"] <= GAIN and r["ci_hi"] < 1.0) for h, r in rs.items()}
        hm = next((h for h in SWEEP_H[1:] if ok[h]), None)
        out[ny] = {"h_min": hm, "ratios": {h: {k: r[k] for k in ("gm_ratio", "ci_lo", "ci_hi", "binding")}
                                           for h, r in rs.items()}}  # fmt: skip
    return out


def balloon_one(per_ny: dict) -> str:
    """'balloon' | 'flat' | 'not_evaluable' (no gain at the smallest hidden size)."""
    a, b = per_ny[SWEEP_NY[0]]["h_min"], per_ny[SWEEP_NY[-1]]["h_min"]
    if a is None:
        return "not_evaluable"
    if b is None or (b >= a + 2 and b >= 2 * a):
        return "balloon"
    return "flat"


def g4(ix: Index) -> dict:
    """Per sigma over the 3 system draws: balloon if >= 2 balloon, flat if >= 2 flat, else inconclusive (mixed or
    not evaluable). G4 holds when every sigma is flat; balloon = any sigma balloon."""
    out, hits, nf = {}, [], []
    for s in (0.0, 0.01):
        per_sys = {}
        for ss in SWEEP_SYSTEM_SEEDS:
            tab = gain_hmin(ix, 10.0, s, N_TRAIN, ss)
            per_sys[ss] = {"h_min": {ny: v["h_min"] for ny, v in tab.items()}, "status": balloon_one(tab),
                           "ratios": {ny: v["ratios"] for ny, v in tab.items()}}  # fmt: skip
            for ny in SWEEP_NY:
                c = cell_key("sweep", 10.0, 1.0, s, ny, N_TRAIN, ss)
                for m in (*(f"mem{h}" for h in SWEEP_H), *MARKOV_SWEEP):
                    if not np.all(np.isfinite(ix.series("sweep", c, m, "x_first", 1.0))):
                        nf.append(f"{c}/{m}/x_first")
        n_b = sum(v["status"] == "balloon" for v in per_sys.values())
        n_f = sum(v["status"] == "flat" for v in per_sys.values())
        status = "balloon" if n_b >= 2 else "flat" if n_f >= 2 else "inconclusive"
        out[f"s{s:g}"] = {
            "systems": per_sys, "n_balloon": n_b, "n_flat": n_f, "status": status, "balloon": n_b >= 2,
        }  # fmt: skip
        if n_b >= 2:
            hits.append(f"sigma {s:g}: {n_b}/3 systems " + ", ".join(
                f"{ss}: {v['h_min']}" for ss, v in per_sys.items()))  # fmt: skip
    return {
        "G4": all(v["status"] == "flat" for v in out.values()),
        "balloon": bool(hits),
        "hits": hits,
        "by_sigma": out,
        "numerical_failures": sorted(set(nf)),
    }


def decide(ix: Index) -> dict:
    gm_ = gates(ix, "main")
    g4_ = g4(ix)
    balloon = g4_["balloon"]
    nf = gm_["numerical_failures"] + g4_["numerical_failures"]
    reasons = [k for k in ("replay_gap", "response_fail", "G3_excluded") if gm_[k]]
    reasons += ["balloon"] if balloon else []
    if nf:
        verdict = "check_code"
    elif gm_["G1"] and gm_["G2"] and gm_["G3"] and g4_["G4"]:
        verdict = "supported"
    elif reasons:
        verdict = "challenged"
    else:
        verdict = "inconclusive"
    return {
        "verdict": verdict,
        "challenge_reasons": reasons if verdict == "challenged" else [],
        "rule": (
            "check_code if any gated series has a numerical failure; supported = G1 and G2 and G3 and G4 "
            "(flat in >= 2 of 3 systems for each sigma); challenged = replay_gap or response_fail or balloon "
            "or G3_excluded (each reported); else inconclusive (research/work/T-0017/plan.md § 5)"
        ),
        **{k: gm_[k] for k in ("G1", "G2", "G3", "G3_excluded", "replay_gap", "response_fail")},
        "G4": g4_["G4"], "balloon": balloon, "balloon_hits": g4_["hits"], "numerical_failures": nf,
        "main_gates": gm_, "G4_detail": g4_,
        "sweep_abs_kappa10_n192": {f"s{s:g}_sys{ss}": hmin_table(ix, 10.0, s, N_TRAIN, ss)
                                   for s in (0.0, 0.01) for ss in SWEEP_SYSTEM_SEEDS},
    }  # fmt: skip


def cell_tables(ix: Index, arm: str, system_seed: int = S.SYSTEM_SEED, kappas=KAPPAS, gs=GS,
                sigmas=SIGMAS) -> dict:  # fmt: skip
    evals = [("test", ""), ("replay", ""), ("x_first", 1.0), ("x_delayed", 1.0), ("y_first", 1.0),
             ("y_delayed", 1.0), ("x_first", 0.1), ("y_delayed", 0.1)]  # fmt: skip
    out = {}
    for k, g, s in itertools.product(kappas, gs, sigmas):
        c = cell_key(arm, k, g, s, system_seed=system_seed)
        cell = {}
        for ev, eps in evals:
            tag = f"{ev}{'' if eps == '' else f'@{eps:g}'}"
            models = sorted({key[2] for key in ix.d if key[:2] == (arm, c)}, key=MAIN_MODELS.index)
            vals = {m: gm(ix.series(arm, c, m, ev, eps)) for m in models}
            cell[tag] = {
                "gm": vals,
                "best_markov": best_markov(ix, arm, c, ev, eps),
                "mem4_vs_markov_set": markov_ratio(ix, arm, c, ev, eps),
            }
        out[c] = cell
    return out


def analyse(rows: list[dict], arms) -> dict:
    ix = Index(rows)
    res: dict = {"arms": list(arms)}
    if set(ARMS) <= set(arms):
        res["decision"] = decide(ix)
    if "main" in arms:
        res["main"] = cell_tables(ix, "main")
    if "literal" in arms:
        res["S2_literal"] = {
            "gates": _strip(gates(ix, "literal")),
            "cells": cell_tables(ix, "literal"),
        }
    if "sysrep" in arms:
        res["S3_sysrep"] = {str(ss): {"gates": _strip(gates(ix, "sysrep", ss)),
                                      "cells": cell_tables(ix, "sysrep", ss)} for ss in SYSREP_SEEDS}  # fmt: skip
    if "sweep" in arms:
        keys = itertools.product(
            SWEEP_KAPPAS, (0.0, 0.01), (N_TRAIN, N_TRAIN_BIG), SWEEP_SYSTEM_SEEDS
        )
        res["S1_sweep"] = {
            f"k{k:g}_s{s:g}_n{nt * (P.FIT_HI - P.FIT_LO)}_sys{ss}": {
                "abs": hmin_table(ix, k, s, nt, ss),
                "gain_h_min": {ny: v["h_min"] for ny, v in gain_hmin(ix, k, s, nt, ss).items()},
            }
            for k, s, nt, ss in keys
        }
    if "procnoise" in arms:
        res["S4_procnoise"] = cell_tables(
            ix, "procnoise", kappas=PROC_KAPPAS, gs=(1.0,), sigmas=(0.0, 0.01)
        )
    return res


def _strip(g: dict) -> dict:
    return {k: g[k] for k in ("G1", "G2", "G3", "G3_excluded", "replay_gap", "response_fail", "G3_detail",
                              "sep_cells_failing_G1_or_G2", "numerical_failures")}  # fmt: skip


# ----------------------------------------------------------------------------- output


def strict_json(x):
    if isinstance(x, dict):
        return {str(k): strict_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict_json(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def dump_json(x) -> str:
    return json.dumps(strict_json(x), indent=2, allow_nan=False)


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _r(r: dict) -> str:
    if r is None or r.get("gm_ratio") is None or not np.isfinite(r["gm_ratio"]):
        return "n/a"
    return f"{r['gm_ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"


def _g(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3g}"


def _flags(g: dict) -> str:
    return (
        f"G1 {g['G1']}, G2 {g['G2']}, G3 {g['G3']} (excluded {g['G3_excluded']}), "
        f"replay_gap {g['replay_gap']}, response_fail {g['response_fail']}"
    )


def render_md(res: dict, prov: dict) -> str:
    L = [
        "# E-0006 · H07-P0 solvable memory dynamics",
        "",
        (
            f"commit {prov['commit']} dirty={prov['dirty']} wall {prov['wall_seconds']:.0f}s "
            f"cpu {prov['cpu_seconds']:.0f}s jobs {prov['n_jobs']}"
        ),
        "",
        (
            "Ratios are mem vs the Markov set (nomem, linext, rf): the largest of the three paired gm ratios "
            "(= vs the lowest-error comparator, 'binding'), with Bonferroni-simultaneous Student-t 95 % bounds."
        ),
        "",
    ]
    dec = res.get("decision")
    if dec:
        mg = dec["main_gates"]
        L += [
            (
                f"**verdict: {dec['verdict']}** {dec['challenge_reasons'] or ''} — {_flags(dec)}, "
                f"G4 {dec['G4']}, balloon {dec['balloon']}"
            ),
            "",
            f"Rule: {dec['rule']}",
            "",
            f"Numerical failures in gated series: {len(dec['numerical_failures'])}",
            "",
            "## Gates on SEP cells (mem4)",
            "",
            "| cell | test D5 | replay D5 | x_first R5 | x_delayed R5 | y_delayed R5 | G1 | G2 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for c, v in mg["G1_detail"].items():
            g2 = mg["G2_detail"][c]
            L.append(
                f"| {c} | {_g(v['mem4_test_D5'])} | {_g(mg['replay_D5'][c])} | {_g(g2['x_first'])} | "
                f"{_g(g2['x_delayed'])} | {_g(g2['y_delayed'])} | {v['ok']} | {g2['ok']} |"
            )
        L += ["", "G3 (x_first R5, eps 1; mem4 vs Markov set):", ""]
        for c, v in mg["G3_detail"].items():
            per = ", ".join(f"{m} {_r(r)}" for m, r in v["per"].items())
            L.append(
                f"- {c}: {_r(v)} binding {v['binding']} passed={v['passed']} excluded={v['excluded']} "
                f"(each: {per})"
            )
        L += ["", "## G4: history keeping the PRED gain (kappa 10, g 1, 192 transitions)", ""]
        for key, v in dec["G4_detail"]["by_sigma"].items():
            L.append(
                f"- {key}: {v['status']} (flat {v['n_flat']}/3, balloon {v['n_balloon']}/3); "
                + "; ".join(f"sys{ss} {x['h_min']} {x['status']}" for ss, x in v["systems"].items())
            )
        L += ["", f"Balloon hits: {dec['balloon_hits'] or 'none'}", ""]
    if "main" in res:
        L += [
            "",
            "## Main grid: geometric mean over 10 seeds (D5 for test/replay, R5 for kicks)",
            "",
        ]
        L += _cell_md(res["main"])
    if "S1_sweep" in res:
        L += [
            "",
            "## S1 hidden-size sweep: h_min for absolute accuracy (D5 0.1 / R5 0.2) and for the gain",
            "",
        ]
        for key, v in res["S1_sweep"].items():
            ab = "; ".join(
                f"{m} " + ", ".join(f"ny{ny}:{x['h_min']}" for ny, x in per.items())
                for m, per in v["abs"].items()
            )
            L.append(f"- {key}: abs {ab}; gain(x_first) {v['gain_h_min']}")
    if res.get("S2_literal"):
        sec = res["S2_literal"]
        L += ["", "## S2 literal ||B||=1", "", _flags(sec["gates"]), ""]
        L += _cell_md(sec["cells"])
    if res.get("S3_sysrep"):
        L += ["", "## S3 system replicate", ""]
        for ss, sec in res["S3_sysrep"].items():
            g = sec["gates"]
            L.append(
                f"- system {ss}: {_flags(g)}; G3 "
                + "; ".join(f"{c} {_r(v)}" for c, v in g["G3_detail"].items())
            )
    if res.get("S4_procnoise"):
        L += ["", "## S4 process noise (nu 0.05)", ""]
        L += _cell_md(res["S4_procnoise"])
    return "\n".join(L) + "\n"


def _cell_md(cells: dict) -> list[str]:
    show = (
        "nomem",
        "linext",
        "rf",
        "mem1",
        "mem4",
        "mem8",
        "mori0",
        "mori4",
        "plain4",
        "plainfull",
    )
    L = []
    for tag in ("test", "replay", "x_first@1", "x_delayed@1", "y_delayed@1", "y_first@1"):
        L += [
            f"### {tag}",
            "",
            "| cell | " + " | ".join(show) + " | mem4 vs Markov set (binding) |",
            "|---|" + "---|" * (len(show) + 1),
        ]
        for c, cell in cells.items():
            t = cell.get(tag)
            if not t:
                continue
            vals = " | ".join(_g(t["gm"].get(m)) for m in show)
            r = t["mem4_vs_markov_set"]
            L.append(f"| {c} | {vals} | {_r(r)} ({r['binding']}) |")
        L.append("")
    return L


def run(out: Path, workers: int, arms=ARMS) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for f in ("runs.csv.gz", "result.json"):
        if (out / f).exists():
            raise SystemExit(f"{out / f} exists; use a fresh OUT")
    t0 = time.time()
    js = jobs(arms)
    with Pool(workers) as pool:
        parts = pool.map(run_job, js, chunksize=4)
    rows = [r for p in parts for r in p]
    wall = time.time() - t0
    with gzip.open(out / "runs.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    res = analyse(rows, arms)
    prov = {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "numpy": np.__version__,
        "wall_seconds": wall,
        "cpu_seconds": float(sum(r["wall_s"] for r in rows)),
        "workers": workers,
        "n_jobs": len(js),
        "n_rows": len(rows),
        "arms": list(arms),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "constants": {
            "DT": S.DT,
            "SPREAD": S.SPREAD,
            "SYSTEM_SEED": S.SYSTEM_SEED,
            "FIT": [P.FIT_LO, P.FIT_HI],
            "LAMS": P.LAMS,
            "STEPS": STEPS,
            "T_KICK": T_KICK,
            "NU": NU,
        },
    }
    (out / "provenance.json").write_text(dump_json(prov))
    (out / "result.json").write_text(dump_json(res))
    (out / "summary.md").write_text(render_md(res, prov))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    arms = tuple(x for x in a.arms.split(",") if x)
    res = run(a.out, a.workers, arms)
    print(dump_json(res.get("decision", {"partial": list(arms)}))[:4000])


if __name__ == "__main__":
    main()


__all__ = ["Job", "analyse", "asdict", "decide", "gates", "jobs", "main", "run_job"]
