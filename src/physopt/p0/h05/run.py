"""H05-P0 (H-0018) runner: grid, paired arms, ground-truth measurement, pre-registered decision rule.

docs/start/H05_mpemba_state_control.md § 3; design and rule: src/physopt/configs/h05_p0/DESIGN.md; manifest
src/physopt/configs/h05_p0/arms.yaml; brief src/physopt/configs/h05_p0/BRIEF.md.

    uv run --frozen python -m physopt.p0.h05.run run --set main|iso|n2|n3 --out OUT [--workers 3]
    uv run --frozen python -m physopt.p0.h05.run summarize --out OUT

Arms per instance (all paired: same Q, theta*, theta0 and main noise stream):
    base; mzero (m = 0 at t0); lr1.5 / lr2 (eta x c for 3 steps at t0); anderson (one safeguarded depth-5
    extrapolation at t0; sigma > 0 on the K-averaged map); {exact, est} x {doc, open} pulses; rand_<pulse arm>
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
    for j in range(n):
        pe = C.plan_exact(cell, inst, j, hth[j, -1], hm[j, -1], C.VARIANTS)
        ps = C.plan_estimated(cell, inst, j, hth[j], hm[j], C.VARIANTS)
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
    # ground-truth targets per instance
    ex_lv = [p.diag.get("lv") for p in plans["exact_doc"]]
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
            )
            if pl is not None and not arm.startswith("rand_"):
                dg = pl.diag
                row.update(
                    reason=pl.reason,
                    **{
                        k: dg.get(k)
                        for k in (
                            "mu",
                            "ctrl",
                            "pred_drop",
                            "transient",
                            "order",
                            "cond",
                            "err1",
                            "pers1",
                            "err10",
                            "pers10",
                            "probe_err",
                            "probe_pers",
                            "resid_ac",
                            "resid_rel",
                            "rel_gap",
                            "boot_cos_min",
                            "boot_mu_min",
                            "boot_mu_max",
                            "a_hat",
                            "a_relse",
                            "a",
                            "lam",
                            "m_norm",
                        )
                    },
                )
                row["pulse_norm"] = float(np.sqrt(np.sum(np.square(dg.get("pulse_norms", [0.0])))))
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
MIN_EVAL = 5  # instances where the controller acted and the target was not already met at t0
EXEC_SHARE = (
    0.5  # ... and it acted in at least this share of the instances not already at the target
)
DROP_REQ = 0.5  # median true drop of the targeted mode
POS_FRAC = 0.75  # share of evaluated instances with a positive net effect
MIN_TIME = 5  # instances with a computable time-to-target difference to use the time metric
LOG_GAIN = -0.1  # fixed-horizon alternative: median log10 loss ratio at t0 + 500 (or T)
NEG_EXEC = 0.10  # max execution share in N2 / N3


def net_steps(r: dict) -> float | None:
    """Steps saved to the error target net of preparation. Base or arm missing the target: bounded by T."""
    hb, ha, T = r["base_hit"], r["hit"], r["T"]
    if hb >= 0 and ha >= 0:
        return hb - ha - r["prep"]
    if hb < 0 and ha >= 0:
        return (T - ha) - r["prep"]
    if hb >= 0 and ha < 0:
        return -(T - hb) - r["prep"]
    return None


def fixed_logL(r: dict) -> float | None:
    for K in (500, 300, 100):
        if r.get(f"logL_{K}") is not None:
            return r[f"logL_{K}"]
    return None


def cell_eval(rows: list[dict], arm: str) -> dict:
    """S-cell test for one controller arm in one cell (rows of that cell only)."""
    by = {(r["arm"], r["inst"]): r for r in rows}
    insts = sorted({r["inst"] for r in rows})
    ex = [i for i in insts if by[(arm, i)]["executed"]]
    ev = [i for i in ex if not by[(arm, i)]["prehit"]]
    dkey = "drop_est_true" if arm.startswith("est_") else "drop_exact_target"
    drops = [by[(arm, i)][dkey] for i in ev if by[(arm, i)][dkey] is not None]
    n_open = sum(1 for i in insts if not by[(arm, i)]["prehit"])
    out = {
        "n_exec": len(ex),
        "n_eval": len(ev),
        "n_open": n_open,
        "drop_med": float(np.median(drops)) if drops else None,
    }
    nets = [(i, net_steps(by[(arm, i)])) for i in ev]
    nets = [(i, v) for i, v in nets if v is not None]
    rand = f"rand_{arm}"
    if len(nets) >= MIN_TIME:
        vals = np.array([v for _, v in nets], float)
        gross = np.array(
            [
                by[("base", i)]["hit"] - by[(arm, i)]["hit"]
                if by[(arm, i)]["hit"] >= 0 and by[("base", i)]["hit"] >= 0
                else v + by[(arm, i)]["prep"]
                for i, v in nets
            ],
            float,
        )
        rgross = []
        for i, _ in nets:
            rr = dict(by[(rand, i)])
            rr["prep"] = 0
            rgross.append(net_steps(rr) if net_steps(rr) is not None else 0.0)
        out.update(
            metric="time",
            med=float(np.median(vals)),
            pos=float((vals > 0).mean()),
            vs_rand=float(np.median(gross - np.array(rgross))),
            gross_med=float(np.median(gross)),
        )
        gain_ok = out["med"] > 0 and out["pos"] >= POS_FRAC and out["vs_rand"] > 0
    else:
        lr = [(i, fixed_logL(by[(arm, i)]), fixed_logL(by[(rand, i)])) for i in ev]
        lr = [(i, a, b) for i, a, b in lr if a is not None]
        if lr:
            a = np.array([x[1] for x in lr])
            b = np.array([x[2] for x in lr])
            out.update(
                metric="fixed",
                med=float(np.median(a)),
                pos=float((a < 0).mean()),
                vs_rand=float(np.median(a - b)),
            )
            gain_ok = out["med"] <= LOG_GAIN and out["pos"] >= POS_FRAC and out["vs_rand"] < 0
        else:
            out.update(metric=None)
            gain_ok = False
    repeat = len(ev) >= MIN_EVAL and len(ev) >= EXEC_SHARE * n_open
    out["S"] = bool(
        repeat and out["drop_med"] is not None and out["drop_med"] >= DROP_REQ and gain_ok
    )
    return out


def verdict(per_cell: dict) -> dict:
    """per_cell[(set, cell)][arm] = cell_eval; returns the rule outcome for each controller arm and the verdict."""
    res = {}
    for arm in PULSE_ARMS:
        ks = sorted(
            {
                float(k.split("_k")[1].split("_")[0])
                for (s, k), v in per_cell.items()
                if s == "main" and v[arm]["S"]
            }
        )
        neg = {}
        for s in ("n2", "n3"):
            ce = [v[arm] for (ss, _), v in per_cell.items() if ss == s]
            n_ex = sum(c["n_exec"] for c in ce)
            neg[s] = {
                "exec_share": n_ex / (N_INST * len(ce)) if ce else None,
                "S_cells": sum(c["S"] for c in ce),
            }
        neg_ok = all(
            v["exec_share"] is not None and v["exec_share"] <= NEG_EXEC and v["S_cells"] == 0
            for v in neg.values()
        )
        status = (
            "supported"
            if (len(ks) >= 2 and neg_ok)
            else ("inconclusive" if (len(ks) == 1 and neg_ok) else "challenged")
        )
        res[arm] = {
            "kappas_with_S": ks,
            "n_S_cells": sum(v[arm]["S"] for (s, _), v in per_cell.items() if s == "main"),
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
            "kappas": sorted(
                {float(k.split("_k")[1].split("_")[0]) for (s, k), v in ce.items() if v["gain"]}
            ),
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
            "n_eval",
            "n_open",
            "drop_med",
            "metric",
            "med",
            "pos",
            "vs_rand",
            "gross_med",
            "S",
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
    """Context arms (always act): median net steps (or fixed-horizon) over non-pre-hit instances."""
    by = {(r["arm"], r["inst"]): r for r in rows}
    insts = [i for i in sorted({r["inst"] for r in rows}) if not by[(arm, i)]["prehit"]]
    nets = [net_steps(by[(arm, i)]) for i in insts]
    nets = [v for v in nets if v is not None]
    if len(nets) >= MIN_TIME:
        v = np.array(nets, float)
        return {
            "gain": bool(np.median(v) > 0 and (v > 0).mean() >= POS_FRAC),
            "med": float(np.median(v)),
        }
    lr = [fixed_logL(by[(arm, i)]) for i in insts]
    lr = np.array([x for x in lr if x is not None], float)
    if lr.size == 0:
        return {"gain": False, "med": None}
    return {
        "gain": bool(np.median(lr) <= LOG_GAIN and (lr < 0).mean() >= POS_FRAC),
        "med": float(np.median(lr)),
    }


def render_md(summary: dict, per_cell: dict) -> str:
    v = summary["verdict"]
    lines = [
        "# H05-P0 summary\n",
        f"Primary arm {v['primary']}: **{v['status']}** (pre-registered rule, plan.md).\n",
        "| arm | status | kappas with S-cells | S-cells (main) | N2 exec share | N3 exec share | negatives ok |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, r in v["by_arm"].items():
        lines.append(
            f"| {arm} | {r['status']} | {r['kappas_with_S']} | {r['n_S_cells']} | "
            f"{r['negatives']['n2']['exec_share']:.3f} | {r['negatives']['n3']['exec_share']:.3f} | {r['negatives_ok']} |"
        )
    lines.append(
        "\nContext arms (main grid, cells with a net gain by the same metric): "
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
                    f"- {k} {arm}: n_eval {x['n_eval']}, drop {x['drop_med']:.2f}, {x['metric']} med {x['med']:.3g}, "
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
