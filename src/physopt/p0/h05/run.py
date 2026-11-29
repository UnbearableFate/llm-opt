"""H05-P0 (H-0018) runner: grid, paired arms, ground-truth measurement, pre-registered decision rule.

docs/start/H05_mpemba_state_control.md § 3; design and rule: src/physopt/configs/h05_p0/DESIGN.md; manifest
src/physopt/configs/h05_p0/arms.yaml; brief src/physopt/configs/h05_p0/BRIEF.md.

    uv run --frozen python -m physopt.p0.h05.run run --set main|iso|n2|n3 --out OUT [--workers 3]
    uv run --frozen python -m physopt.p0.h05.run summarize --out OUT

Arms per instance (all paired: same Q, theta*, theta0 and main noise stream):
    base; mzero (m = 0 at t0); lr1.5 / lr2 (eta x c for 3 steps at t0); anderson (one safeguarded depth-5
    extrapolation at t0; sigma > 0 on the K-averaged map); {exact, est} x {doc, doc_cur, open} pulses; rand_<pulse arm>
    (same per-step raw norms, random direction in the actuator range, only where that pulse executed).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import os
import platform
import subprocess
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from physopt.p0.h05 import core as C

# ---------------------------------------------------------------- grid (protected)
N_INST = 20
TARGET = 1e-3  # L_t / L_0 (doc § 3)
EVAL_K = (100, 300, 500)  # steps after t0 (doc § 3)
SETS = {
    # doc § 3 grid: momentum with a fixed (identity) preconditioner
    "main": {
        "spectrum": "loguniform",
        "d": (2, 16, 64, 128),
        "kappa": (10, 100, 1000, 10000),
        "beta": (0.0, 0.9, 0.99),
        "etalam": (0.05, 0.2, 0.5),
        "sigma": (0.0, 1e-3, 1e-2),
        "eps": (None,),
    },
    # negative 1: isotropic (kappa = 1); reported, no pass criterion in the doc
    "iso": {
        "spectrum": "iso",
        "d": (2, 16, 64, 128),
        "kappa": (1,),
        "beta": (0.0, 0.9, 0.99),
        "etalam": (0.05, 0.2, 0.5),
        "sigma": (0.0, 1e-3, 1e-2),
        "eps": (None,),
    },
    # negative 2: noise re-excites the slow mode (stationary slow-mode spread >= its t0 amplitude)
    "n2": {
        "spectrum": "loguniform",
        "d": (2, 16),
        "kappa": (10, 100),
        "beta": (0.9,),
        "etalam": (0.05, 0.2, 0.5),
        "sigma": (0.1, 0.3, 1.0),
        "eps": (None,),
    },
    # negative 3: actuator nearly orthogonal to the target direction (overlap 0.02)
    "n3": {
        "spectrum": "loguniform",
        "d": (2, 16),
        "kappa": (10, 100),
        "beta": (0.9, 0.99),
        "etalam": (0.05, 0.2, 0.5),
        "sigma": (0.0, 1e-3),
        "eps": (0.02,),
    },
}
PULSE_ARMS = [f"{g}_{v}" for g in ("exact", "est") for v in C.VARIANTS]
ARMS = (
    ["base", "mzero", "lr1.5", "lr2", "anderson"] + PULSE_ARMS + [f"rand_{a}" for a in PULSE_ARMS]
)
PRIMARY = "est_doc"


def horizon(kappa: float) -> tuple[int, int]:
    """Regular instances: 1,000 steps, pulse at 300; hard (kappa >= 1e3, fixed before the run): 5,000 at 1,000."""
    return (1000, 300) if kappa <= 100 else (5000, 1000)


def cells(set_name: str) -> list[C.Cell]:
    g = SETS[set_name]
    out = []
    for d, k, b, e, s, eps in itertools.product(
        g["d"], g["kappa"], g["beta"], g["etalam"], g["sigma"], g["eps"]
    ):
        T, t0 = horizon(k)
        out.append(C.Cell(d, float(k), b, e, s, T, t0, actuator_eps=eps, spectrum=g["spectrum"]))
    return out


def seeds_for(cell: C.Cell) -> list[int]:
    base = zlib.crc32(cell.key().encode()) % 1_000_000
    return [base * 100 + i for i in range(N_INST)]


# ---------------------------------------------------------------- one cell
def first_hit(L: np.ndarray, t0: int) -> tuple[np.ndarray, np.ndarray]:
    ratio = L / L[0]
    pre = (ratio[: t0 + 1] <= TARGET).any(0)
    hit = np.full(L.shape[1], -1)
    for i in range(L.shape[1]):
        idx = np.nonzero(ratio[t0:, i] <= TARGET)[0]
        if idx.size:
            hit[i] = int(idx[0] + t0)
    return hit, pre


def rand_pulse(plans, inst, arm: str) -> np.ndarray:
    """Same per-step raw norms as the executed pulse, random unit direction in the actuator range."""
    n, d = inst.theta0.shape
    dm = np.zeros((C.H_PULSE, n, d))
    for j, pl in enumerate(plans):
        if not pl.executed:
            continue
        rng = np.random.default_rng([int(inst.aux_seed[j]), 99, zlib.crc32(arm.encode())])
        P = np.eye(d) if inst.P is None else inst.P[j]
        for k in range(C.H_PULSE):
            v = P @ rng.standard_normal(d)
            dm[k, j] = v / np.linalg.norm(v) * np.linalg.norm(pl.dm[k])
    return dm


def true_match(cell, inst, j, w, w_lag):
    """Ground truth: the real true mode whose unit left vector is closest to the lifted estimated functional."""
    if w is None:
        return None
    weff = w.copy()
    if w_lag is not None:  # z_{t-1} = J^{-1} z_t on the deterministic map
        weff = weff + np.linalg.pinv(C.full_J(cell, inst.H[j])).T @ w_lag
    best = None
    for mu, lv, rv, blk in C.exact_modes(cell, inst, j):
        if abs(mu.imag) > 1e-12:
            continue
        cs = abs(weff @ lv.real) / (np.linalg.norm(weff) * np.linalg.norm(lv.real))
        if best is None or cs > best[0]:
            best = (float(cs), float(mu.real), lv.real, int(blk))
    return best


def resolved(em) -> bool:
    """An estimated mode counts as the target only if it is resolved: its lifted functional is matched to a real
    true mode with |cos| >= 0.9 whose eigenvalue lies in the window (0.90, 0.995)."""
    return em is not None and em[0] >= C.MATCH_COS and C.WIN_LO < em[1] < C.WIN_HI


DIAG_ARRAYS = (
    "lv",
    "w",
    "w_lag",
    "eigs",
    "pulse_norms",
)  # not persisted (pulse_norms -> pulse_norm)


def flat_diag(dg: dict) -> dict:
    """All scalar diagnostics of a plan, nested dicts flattened as key_sub; anything else is an error."""
    out = {}
    for k, v in dg.items():
        if k in DIAG_ARRAYS:
            continue
        items = v.items() if isinstance(v, dict) else [(None, v)]
        for kk, vv in items:
            name = k if kk is None else f"{k}_{kk}"
            if isinstance(vv, (np.floating, np.integer, np.bool_)):
                vv = vv.item()
            if not (vv is None or isinstance(vv, (bool, int, float, str))):
                raise TypeError(f"diagnostic {name} is not a scalar: {type(vv)}")
            out[name] = vv
    return out


def mode_drop(lv, snap_arm, snap_base):
    if lv is None:
        return None
    b = abs(lv @ snap_base)
    return float(1 - abs(lv @ snap_arm) / b) if b > 0 else None


def run_cell(cell: C.Cell) -> dict:
    t_start = time.time()
    seeds = seeds_for(cell)
    inst = C.make_instances(cell, seeds)
    n = len(seeds)
    sims = {"base": C.simulate(cell, inst, C.Intervention("none"), record_hist=True)}
    hth, hm = sims["base"]["hist_theta"], sims["base"]["hist_m"]
    plans = {f"exact_{v}": [] for v in C.VARIANTS} | {f"est_{v}": [] for v in C.VARIANTS}
    m_wu = sims["base"]["m_wu_rms"]
    for j in range(n):
        pe = C.plan_exact(cell, inst, j, hth[j, -1], hm[j, -1], C.VARIANTS, float(m_wu[j]))
        ps = C.plan_estimated(cell, inst, j, hth[j], hm[j], C.VARIANTS, float(m_wu[j]))
        for v in C.VARIANTS:
            plans[f"exact_{v}"].append(pe[v])
            plans[f"est_{v}"].append(ps[v])
    sims["mzero"] = C.simulate(cell, inst, C.Intervention("mzero"))
    sims["lr1.5"] = C.simulate(cell, inst, C.Intervention("lr", lr_mult=1.5))
    sims["lr2"] = C.simulate(cell, inst, C.Intervention("lr", lr_mult=2.0))
    sims["anderson"] = C.simulate(
        cell,
        inst,
        C.Intervention("anderson", anderson_K=1 if cell.sigma == 0 else C.K_SHADOW),
        record_hist=True,
    )
    for arm in PULSE_ARMS:
        pl = plans[arm]
        if any(p.executed for p in pl):
            dm = np.stack([p.dm for p in pl], 1)
            sims[arm] = C.simulate(cell, inst, C.Intervention("pulse", dm=dm))
            sims[f"rand_{arm}"] = C.simulate(
                cell, inst, C.Intervention("pulse", dm=rand_pulse(pl, inst, arm))
            )
        else:  # nothing injected: identical to base
            sims[arm] = sims[f"rand_{arm}"] = sims["base"]

    Lb = sims["base"]["L"]
    hit_b, pre_b = first_hit(Lb, cell.t0)
    snap_b = sims["base"]["snap"]
    floor = float(np.median(Lb[int(0.9 * cell.T) :] / Lb[0])) if cell.sigma > 0 else None
    # ground-truth targets per instance (the identification is shared by the est variants)
    ex_lv = [p.diag.get("lv") for p in plans["exact_doc"]]
    gt = [
        {
            "gt_mu": p.diag.get("mu"),
            "gt_ctrl": p.diag.get("ctrl"),
            "gt_a": p.diag.get("a"),
            "gt_sd": p.diag.get("stat_sd"),
        }
        for p in plans["exact_doc"]
    ]
    est_match = []
    for j in range(n):
        dg = plans["est_doc"][j].diag
        est_match.append(true_match(cell, inst, j, dg.get("w"), dg.get("w_lag")))

    rows = []
    for arm in ARMS:
        s = sims[arm]
        L = s["L"]
        hit, _ = first_hit(L, cell.t0)
        for j in range(n):
            g = arm.replace("rand_", "")
            pl = plans[g][j] if g in plans else None
            prep = 0
            if arm.startswith("est_"):
                prep = int(pl.diag.get("prep_evals", 0))
            elif arm == "anderson":
                prep = int(s["extra"][j])
            em = est_match[j]
            row = dict(
                cell=cell.key(),
                set=None,
                d=cell.d,
                kappa=cell.kappa,
                beta=cell.beta,
                etalam=cell.etalam,
                sigma=cell.sigma,
                eps=cell.actuator_eps,
                T=cell.T,
                t0=cell.t0,
                inst=j,
                seed=seeds[j],
                arm=arm,
                executed=bool(pl.executed)
                if pl is not None
                else None,  # rand_*: where its pulse executed
                hit=int(hit[j]),
                base_hit=int(hit_b[j]),
                prehit=bool(pre_b[j]),
                prep=prep,
                **{
                    f"logL_{K}": float(np.log10(L[cell.t0 + K, j] / Lb[cell.t0 + K, j]))
                    if cell.t0 + K <= cell.T
                    else None
                    for K in EVAL_K
                },
                drop_exact_target=mode_drop(ex_lv[j], s["snap"][j], snap_b[j]),
                drop_est_true=mode_drop(None if em is None else em[2], s["snap"][j], snap_b[j]),
                base_floor=floor,
                **gt[j],
            )
            if pl is not None and not arm.startswith("rand_"):
                dg = pl.diag
                flat = flat_diag(dg)
                clash = set(flat) & set(row)
                if clash:
                    raise KeyError(f"diagnostic names clash with row fields: {sorted(clash)}")
                row.update(reason=pl.reason, **flat)
                row["pulse_norm"] = float(np.sqrt(np.sum(np.square(dg.get("pulse_norms", [0.0])))))
                if arm.startswith("est_"):
                    row["resolved"] = resolved(em)
                if arm.startswith("est_") and em is not None:
                    row.update(match_cos=em[0], mu_true=em[1])
                    w, wl = dg.get("w"), dg.get("w_lag")
                    z0 = np.concatenate([hth[j, -1] - inst.theta_star[j], hm[j, -1]])
                    a_true = float(w @ z0)
                    if wl is not None:
                        z1 = np.concatenate([hth[j, -2] - inst.theta_star[j], hm[j, -2]])
                        a_true += float(wl @ z1)
                    row["a_true"] = a_true
            rows.append(row)
    return {"cell": cell.key(), "rows": rows, "seconds": time.time() - t_start}


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _work(args):
    set_name, cell, out = args
    path = out / "cells" / set_name / f"{cell.key()}.json"
    if path.exists():
        raise FileExistsError(path)
    res = run_cell(cell)
    for r in res["rows"]:
        r["set"] = set_name
    path.write_text(json.dumps(res, default=_json_default))
    return cell.key(), res["seconds"]


def run_set(set_name: str, out: Path, workers: int) -> None:
    (out / "cells" / set_name).mkdir(parents=True, exist_ok=True)
    todo = [(set_name, c, out) for c in cells(set_name)]
    t = time.time()
    with Pool(workers) as pool:
        for i, (k, sec) in enumerate(pool.imap_unordered(_work, todo), 1):
            if i % 20 == 0 or i == len(todo):
                print(
                    f"[{set_name}] {i}/{len(todo)} cells, last {k} {sec:.1f}s, elapsed {time.time() - t:.0f}s",
                    flush=True,
                )
    (out / f"provenance_{set_name}.json").write_text(json.dumps(provenance(), indent=1))


# ---------------------------------------------------------------- decision rule (pre-registered; protected)
# O = instances not already at the target at t0 (open); E = O where the arm acted. The policy is evaluated on
# all of O: an instance where it declined runs the base iteration (gross 0) and still pays its preparation.
MIN_EVAL = 5  # |E| >= 5 ...
EXEC_SHARE = 0.5  # ... and |E| >= 0.5 |O| (repeatable reduction)
DROP_REQ = (
    0.5  # median over E of the true drop of the targeted mode (an unresolved est mode counts 0)
)
POS_FRAC = 0.75  # share of E with a positive net time saving
LOG_GAIN = -0.1  # descriptive fixed-horizon check (S_fixed): reported, never counted in the verdict
NEG_EXEC = 0.10  # max execution share among the qualified instances of N2 and of N3
NEG_MIN = 20  # qualified instances needed in each negative set
NEG_CTRL = 0.05  # N3 qualifies when the exact controllability of the target is below the doc's lowest check


def cens(h: int, T: int) -> int:
    """First hit time, a miss censored at T + 1."""
    return h if h >= 0 else T + 1


def gross_steps(r: dict) -> int:
    """Steps to the target saved against the paired base run (0 if both miss)."""
    return cens(r["base_hit"], r["T"]) - cens(r["hit"], r["T"])


def net_steps(r: dict) -> int:
    return gross_steps(r) - r["prep"]


def fixed_logL(r: dict) -> float | None:
    for K in (500, 300, 100):
        if r.get(f"logL_{K}") is not None:
            return r[f"logL_{K}"]
    return None


def target_drop(r: dict, arm: str) -> float:
    """True drop of the targeted mode; an est mode that is not resolved (or not measurable) counts as 0."""
    if arm.startswith("est_"):
        v = r.get("drop_est_true") if r.get("resolved") else None
    else:
        v = r.get("drop_exact_target")
    return 0.0 if v is None else float(v)


def neg_qualified(r: dict) -> bool:
    """Instance is a genuine negative (ground truth): N3 - the exact target exists and its controllability through
    the actuator is < 0.05; N2 - the exact target exists and its t0 amplitude is within the stationary noise SD."""
    if r.get("gt_mu") is None:
        return False
    if r["set"] == "n3":
        return r["gt_ctrl"] < NEG_CTRL
    if r["set"] == "n2":
        return abs(r["gt_a"]) <= r["gt_sd"]
    return False


def cell_eval(rows: list[dict], arm: str) -> dict:
    """S-cell test for one controller arm in one cell (rows of that cell only)."""
    by = {(r["arm"], r["inst"]): r for r in rows}
    insts = sorted({r["inst"] for r in rows})
    acted = {i: bool(by[(arm, i)]["executed"]) for i in insts}
    O = [i for i in insts if not by[(arm, i)]["prehit"]]
    E = [i for i in O if acted[i]]
    Q = [i for i in insts if neg_qualified(by[(arm, i)])]
    rand = f"rand_{arm}"
    out = {
        "n_exec": sum(acted.values()),
        "n_open": len(O),
        "n_eval": len(E),
        "n_resolved": sum(1 for i in E if by[(arm, i)].get("resolved", True)),
        "n_qual": len(Q),
        "n_qual_exec": sum(1 for i in Q if acted[i]),
        "drop_med": float(np.median([target_drop(by[(arm, i)], arm) for i in E])) if E else None,
        "S": False,
        "S_fixed": False,
    }
    if not O:
        return out

    def gross(a, i):  # an arm that did not act in i ran the base iteration
        return gross_steps(by[(a, i)]) if acted[i] else 0

    g = np.array([gross(arm, i) for i in O], float)
    net = g - np.array([by[(arm, i)]["prep"] for i in O], float)
    gr = np.array([gross(rand, i) for i in O], float)
    net_e = np.array([net[O.index(i)] for i in E], float)
    out.update(
        net_mean=float(net.mean()),
        net_med=float(np.median(net)),
        pos=float((net_e > 0).mean()) if E else None,
        gross_mean=float(g.mean()),
        vs_rand=float((g - gr).mean()),
    )
    repeat = len(E) >= MIN_EVAL and len(E) >= EXEC_SHARE * len(O)
    drop_ok = out["drop_med"] is not None and out["drop_med"] >= DROP_REQ
    time_ok = (
        out["net_mean"] > 0
        and out["net_med"] > 0
        and out["pos"] is not None
        and out["pos"] >= POS_FRAC
        and out["vs_rand"] > 0
    )
    out["S"] = bool(repeat and drop_ok and time_ok)
    # descriptive only: fixed-horizon loss ratio over E against base and the matched random pulse
    lr = [(fixed_logL(by[(arm, i)]), fixed_logL(by[(rand, i)])) for i in E]
    lr = [(x, y) for x, y in lr if x is not None and y is not None]
    if lr:
        a = np.array([x for x, _ in lr])
        b = np.array([y for _, y in lr])
        out.update(fixed_med=float(np.median(a)), fixed_vs_rand=float(np.median(a - b)))
        out["S_fixed"] = bool(
            repeat
            and drop_ok
            and out["fixed_med"] <= LOG_GAIN
            and (a < 0).mean() >= POS_FRAC
            and out["fixed_vs_rand"] < 0
        )
    return out


def kappa_of(cell_key: str) -> float:
    return float(cell_key.split("_k")[1].split("_")[0])


def verdict(per_cell: dict) -> dict:
    """per_cell[(set, cell)][arm] = cell_eval; returns the rule outcome for each controller arm and the verdict.
    Only time-to-target S-cells count; S_fixed is descriptive."""
    res = {}
    for arm in PULSE_ARMS:
        main = [(k, v[arm]) for (s, k), v in per_cell.items() if s == "main"]
        ks = sorted({kappa_of(k) for k, e in main if e["S"]})
        neg = {}
        for s in ("n2", "n3"):
            ce = [v[arm] for (ss, _), v in per_cell.items() if ss == s]
            nq = sum(c["n_qual"] for c in ce)
            nqe = sum(c["n_qual_exec"] for c in ce)
            n_all = sum(c["n_exec"] for c in ce)
            neg[s] = {
                "n_qual": nq,
                "n_qual_exec": nqe,
                "exec_share": nqe / nq if nq else None,
                "refusal_rate": 1 - nqe / nq if nq else None,
                "exec_share_all": n_all / (N_INST * len(ce)) if ce else None,
                "S_cells": sum(c["S"] for c in ce),
            }
        neg_ok = all(
            v["n_qual"] >= NEG_MIN and v["exec_share"] <= NEG_EXEC and v["S_cells"] == 0
            for v in neg.values()
        )
        status = (
            "supported"
            if (len(ks) >= 2 and neg_ok)
            else ("inconclusive" if (len(ks) == 1 and neg_ok) else "challenged")
        )
        res[arm] = {
            "kappas_with_S": ks,
            "n_S_cells": sum(e["S"] for _, e in main),
            "n_S_fixed_cells": sum(e["S_fixed"] for _, e in main),
            "kappas_with_S_fixed": sorted({kappa_of(k) for k, e in main if e["S_fixed"]}),
            "negatives": neg,
            "negatives_ok": neg_ok,
            "status": status,
        }
    return {"primary": PRIMARY, "status": res[PRIMARY]["status"], "by_arm": res}


def load_rows(out: Path) -> list[dict]:
    rows = []
    for p in sorted((out / "cells").glob("*/*.json")):
        rows.extend(json.loads(p.read_text())["rows"])
    return rows


def summarize(out: Path) -> dict:
    rows = load_rows(out)
    by_cell: dict = {}
    for r in rows:
        by_cell.setdefault((r["set"], r["cell"]), []).append(r)
    expected = {s: len(cells(s)) for s in SETS}
    have = {s: sum(1 for (ss, _) in by_cell if ss == s) for s in SETS}
    if have != expected:
        raise SystemExit(f"incomplete: {have} vs {expected}")
    per_cell = {key: {arm: cell_eval(rs, arm) for arm in PULSE_ARMS} for key, rs in by_cell.items()}
    ver = verdict(per_cell)
    # reasons, execution and context arms
    reasons: dict = {}
    for r in rows:
        if r["arm"] in PULSE_ARMS:
            reasons.setdefault(r["set"], {}).setdefault(r["arm"], {})
            reasons[r["set"]][r["arm"]][r["reason"]] = (
                reasons[r["set"]][r["arm"]].get(r["reason"], 0) + 1
            )
    context = {}
    for arm in ("mzero", "lr1.5", "lr2", "anderson"):
        ce = {key: cell_eval_baseline(rs, arm) for key, rs in by_cell.items() if key[0] == "main"}
        context[arm] = {
            "cells_with_gain": sum(v["gain"] for v in ce.values()),
            "kappas": sorted({kappa_of(k) for (s, k), v in ce.items() if v["gain"]}),
        }
    summary = {
        "verdict": ver,
        "reasons": reasons,
        "context": context,
        "provenance": {s: json.loads((out / f"provenance_{s}.json").read_text()) for s in SETS},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    with gzip.open(out / "per_cell.csv.gz", "wt", newline="") as f:
        cols = [
            "set",
            "cell",
            "arm",
            "n_exec",
            "n_open",
            "n_eval",
            "n_resolved",
            "n_qual",
            "n_qual_exec",
            "drop_med",
            "net_mean",
            "net_med",
            "pos",
            "gross_mean",
            "vs_rand",
            "S",
            "fixed_med",
            "fixed_vs_rand",
            "S_fixed",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for (s, k), v in sorted(per_cell.items()):
            for arm, e in v.items():
                w.writerow({"set": s, "cell": k, "arm": arm, **{c: e.get(c) for c in cols[3:]}})
    with gzip.open(out / "runs.csv.gz", "wt", newline="") as f:
        cols = sorted({c for r in rows for c in r})
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (out / "summary.md").write_text(render_md(summary, per_cell))
    return summary


def cell_eval_baseline(rows: list[dict], arm: str) -> dict:
    """Context arms (always act): the same net time metric over the open instances (all of them act)."""
    by = {(r["arm"], r["inst"]): r for r in rows}
    O = [i for i in sorted({r["inst"] for r in rows}) if not by[(arm, i)]["prehit"]]
    if not O:
        return {"gain": False, "net_mean": None, "net_med": None}
    v = np.array([net_steps(by[(arm, i)]) for i in O], float)
    return {
        "gain": bool(v.mean() > 0 and np.median(v) > 0 and (v > 0).mean() >= POS_FRAC),
        "net_mean": float(v.mean()),
        "net_med": float(np.median(v)),
    }


def render_md(summary: dict, per_cell: dict) -> str:
    v = summary["verdict"]

    def f(x):
        return "-" if x is None else f"{x:.3f}"

    lines = [
        "# H05-P0 summary\n",
        f"Primary arm {v['primary']}: **{v['status']}** (pre-registered rule, DESIGN.md § 6).\n",
        (
            "| arm | status | kappas with S-cells | S-cells (main) | N2 qualified / exec share / refusal | "
            "N3 qualified / exec share / refusal | negatives ok | S_fixed cells (descriptive) |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm, r in v["by_arm"].items():
        n2, n3 = r["negatives"]["n2"], r["negatives"]["n3"]
        lines.append(
            f"| {arm} | {r['status']} | {r['kappas_with_S']} | {r['n_S_cells']} | "
            f"{n2['n_qual']} / {f(n2['exec_share'])} / {f(n2['refusal_rate'])} | "
            f"{n3['n_qual']} / {f(n3['exec_share'])} / {f(n3['refusal_rate'])} | {r['negatives_ok']} | "
            f"{r['n_S_fixed_cells']} at kappa {r['kappas_with_S_fixed']} |"
        )
    lines.append(
        "\nContext arms (main grid, cells with a net time gain by the same metric): "
        + ", ".join(
            f"{a}: {c['cells_with_gain']} cells at kappa {c['kappas']}"
            for a, c in summary["context"].items()
        )
    )
    lines.append("\nRejection reasons (instances) per set and arm:\n")
    for s, d in summary["reasons"].items():
        for arm, rs in d.items():
            lines.append(
                f"- {s} {arm}: "
                + ", ".join(f"{k} {n}" for k, n in sorted(rs.items(), key=lambda x: -x[1]))
            )
    lines.append("\nS-cells (main):\n")
    for (s, k), e in sorted(per_cell.items()):
        for arm, x in e.items():
            if x["S"]:
                lines.append(
                    f"- {k} {arm}: open {x['n_open']}, acted {x['n_eval']}, resolved {x['n_resolved']}, "
                    f"drop {x['drop_med']:.2f}, net mean {x['net_mean']:.3g} med {x['net_med']:.3g}, "
                    f"pos {x['pos']:.2f}, vs rand {x['vs_rand']:.3g}"
                )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- provenance and CLI
def provenance() -> dict:
    def git(*a: str) -> str:
        try:
            return subprocess.check_output(["git", *a], text=True).strip()
        except (subprocess.CalledProcessError, OSError):
            return "unknown"

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "host": platform.node(),
        "threads": os.environ.get("OMP_NUM_THREADS"),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="h05_p0")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", choices=list(SETS), required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=3)
    s = sub.add_parser("summarize")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run_set(a.set, a.out, a.workers)
    else:
        summ = summarize(a.out)
        print(json.dumps(summ["verdict"], indent=1, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
