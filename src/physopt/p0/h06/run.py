"""H06-P0 (H-0022) runner: grid, paired arms, call-matched baselines, pre-registered decision rule.

docs/start/H06_counterdiabatic_training.md § 4 P0; design and rule: src/physopt/configs/h06_p0/DESIGN.md;
manifest src/physopt/configs/h06_p0/arms.yaml; brief src/physopt/configs/h06_p0/BRIEF.md.

    uv run --frozen python -m physopt.p0.h06.run run --set main|d128|d2 --out OUT [--workers 3]
    uv run --frozen python -m physopt.p0.h06.run summarize --out OUT

All arms of one instance share the system (Q, spectrum slots, centres) and the per-step gradient-noise draws;
the instance index i gives the same system and noise in every cell (kappa, phi, w, sigma).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from physopt.p0.h06 import core as C

# ---------------------------------------------------------------- grid (protected)
T = C.T_DEFAULT
INSTANCES = (0, 1, 2, 3, 4)  # doc § 4: 5 seeds
PHIS = {"0": 0.0, "pi/4": math.pi / 4}
SETS = {
    "main": {"d": 32, "kappa": (10, 100, 1000), "phi": ("0", "pi/4"), "w": (8, 32, 128),
             "sigma": (0.0, 0.01, 0.1), "inst": INSTANCES, "traj": False},
    "d128": {"d": 128, "kappa": (10, 100, 1000), "phi": ("0", "pi/4"), "w": (8, 32, 128),
             "sigma": (0.01,), "inst": INSTANCES, "traj": False},
    "d2": {"d": 2, "kappa": (10, 100, 1000), "phi": ("0", "pi/4"), "w": (8, 32, 128),
           "sigma": (0.0, 0.01), "inst": (0,), "traj": True},
}

# ---------------------------------------------------------------- arms (protected)
LR = {"kind": "lowrank", "K": 32, "cmu": 0.1, "alpha": 1.0, "cap": None, "basis": "hist"}
CONTROL_ARMS = {
    "base": {"kind": "base"},
    "exact": {"kind": "exact", "alpha": 1.0},
    "diag": {"kind": "diag", "alpha": 1.0},
    "lr4": {**LR, "r": 4},
    "lr8": {**LR, "r": 8},
    # secondary (never set the status)
    "lr8_cmu1": {**LR, "r": 8, "cmu": 1.0},
    "lr8_cap": {**LR, "r": 8, "cap": 0.3},
    "exact_cap": {"kind": "exact", "alpha": 1.0, "cap": 0.3},
    "kry8": {**LR, "r": 8, "basis": "krylov"},
    "rnd8": {**LR, "r": 8, "basis": "rand"},
}
# extra-update arms: name -> (matched control arm, placement, calls counted, rng tag)
EXTRA_ARMS = {
    "xsync4": ("lr4", "sync", "used", 1),
    "xramp4": ("lr4", "ramp", "used", 2),
    "xsync8": ("lr8", "sync", "used", 3),
    "xramp8": ("lr8", "ramp", "used", 4),
    "xsync_kry8": ("kry8", "sync", "used", 5),
    "xramp_kry8": ("kry8", "ramp", "used", 6),
    "xall8": ("lr8", "ramp", "all", 7),
}
ARMS = list(CONTROL_ARMS) + list(EXTRA_ARMS)
TRAJ_ARMS = ("base", "exact", "lr8", "xramp8", "kry8")

FIELDS = ["set", "d", "kappa", "phi", "w", "sigma", "inst", "arm", "diverged", "E", "E_ramp", "E_post", "e_end",
          "align", "resid", "n_ctrl", "cap_frac", "max_ratio", "n_refresh", "n_refresh_used", "calls_used",
          "calls_all", "r_eff_used_min", "r_eff_used_max", "n_disabled", "disabled_reasons", "n_extra",
          "exact_products"]

# ---------------------------------------------------------------- rule constants (protected)
BETTER_RATIO = 0.9  # median over the 5 instances of E_X / E_Y
BETTER_WINS = 4  # instances with E_X < E_Y
GATE_SIGMA = 0.01  # "medium noise" = the middle level of {0, 0.01, 0.1}
GATE_W = (8, 32)
GATE_MIN_CELLS = 8  # of 12
GATE_MIN_KAPPAS = 2
AS_GOOD_RATIO = 1.0  # challenged (b): a matched arm's paired median E_x / E_lr8 <= 1 ...
AS_GOOD_WINS = 3  # ... and E_x < E_lr8 in >= 3 of 5 (affirmative paired evidence that no advantage remains)
MATCHED = {"lr8": ("xsync8", "xramp8"), "lr4": ("xsync4", "xramp4"), "kry8": ("xsync_kry8", "xramp_kry8")}
G3_MIN_DROP = 0.1  # A_8 - A_128 >= 0.1 A_8 (absolute benefit falls by >= 10 % from the fastest to the slowest switch)


def cells(set_name: str):
    s = SETS[set_name]
    for kappa, phi, w, sigma in itertools.product(s["kappa"], s["phi"], s["w"], s["sigma"]):
        yield {"set": set_name, "d": s["d"], "kappa": kappa, "phi": phi, "w": w, "sigma": sigma}


def extra_plan(placement: str, count: str, ctrl: dict, w: int) -> np.ndarray:
    lams = C.path(T, w)
    if placement == "sync":
        plan = np.zeros(T, dtype=int)
        for t, calls in ctrl["used_refreshes"]:
            plan[t - 1] += calls
        return plan
    n = ctrl["calls_used"] if count == "used" else ctrl["calls_all"]
    return C.spread(n, C.ramp_steps(lams), T)


def run_instance(job: dict) -> tuple[list[dict], dict | None]:
    cell, inst, traj = job["cell"], job["inst"], job["traj"]
    S = C.make_system(cell["d"], cell["kappa"], PHIS[cell["phi"]], inst)
    rows, res, trajs = [], {}, {}
    for name, cfg in CONTROL_ARMS.items():
        res[name] = C.simulate(S, cell["w"], cell["sigma"], cfg, T=T, traj=traj and name in TRAJ_ARMS)
    for name, (ctrl, placement, count, tag) in EXTRA_ARMS.items():
        plan = extra_plan(placement, count, res[ctrl], cell["w"])
        res[name] = C.simulate(S, cell["w"], cell["sigma"], {"kind": "base"}, T=T, extra_plan=plan, extra_tag=tag,
                               traj=traj and name in TRAJ_ARMS)
    for name in ARMS:
        o = res[name]
        row = {**cell, "inst": inst, "arm": name}
        row.update({k: o[k] for k in FIELDS if k in o})
        rows.append(row)
        if traj and name in TRAJ_ARMS:
            trajs[name] = o["traj"]
            trajs["stars"] = o["stars"]
    return rows, (trajs if traj else None)


def git_info() -> dict:
    def g(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"commit": g("rev-parse", "HEAD"), "dirty": bool(g("status", "--porcelain"))}


def cmd_run(args) -> None:
    out = Path(args.out) / args.set
    if (out / "runs.csv.gz").exists():
        sys.exit(f"refusing to overwrite {out / 'runs.csv.gz'}")
    out.mkdir(parents=True, exist_ok=True)
    s = SETS[args.set]
    jobs = [{"cell": c, "inst": i, "traj": s["traj"]} for c in cells(args.set) for i in s["inst"]]
    t0 = time.time()
    rows: list[dict] = []
    with Pool(args.workers) as pool:
        for k, (rs, tj) in enumerate(pool.imap(run_instance, jobs, chunksize=1)):
            rows.extend(rs)
            if tj is not None:
                c = jobs[k]["cell"]
                tag = f"k{c['kappa']}_p{c['phi'].replace('/', '')}_w{c['w']}_s{c['sigma']}_i{jobs[k]['inst']}"
                np.savez_compressed(out / f"traj_{tag}.npz", **tj)
    with gzip.open(out / "runs.csv.gz", "wt", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    prov = {"set": args.set, "jobs": len(jobs), "rows": len(rows), "seconds": round(time.time() - t0, 1),
            "workers": args.workers, "python": sys.version.split()[0], "numpy": np.__version__,
            "platform": platform.platform(), "host": platform.node(), **git_info(),
            "omp": os.environ.get("OMP_NUM_THREADS")}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(json.dumps(prov))


# ---------------------------------------------------------------- analysis
def load(out: Path, set_name: str) -> list[dict]:
    p = out / set_name / "runs.csv.gz"
    if not p.exists():
        return []
    with gzip.open(p, "rt") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("d", "kappa", "w", "inst", "n_ctrl", "n_refresh", "n_refresh_used", "calls_used", "calls_all",
                  "r_eff_used_min", "r_eff_used_max", "n_disabled", "n_extra", "exact_products"):
            r[k] = int(r[k])
        for k in ("sigma", "E", "E_ramp", "E_post", "e_end", "align", "resid", "cap_frac", "max_ratio"):
            r[k] = float(r[k])
        r["diverged"] = r["diverged"] == "True"
    return rows


def index(rows: list[dict]) -> dict:
    """(kappa, phi, w, sigma) -> arm -> {inst: row}."""
    ix: dict = {}
    for r in rows:
        ix.setdefault((r["kappa"], r["phi"], r["w"], r["sigma"]), {}).setdefault(r["arm"], {})[r["inst"]] = r
    return ix


def ratio(ex: float, ey: float) -> float:
    if math.isinf(ex) and math.isinf(ey):
        return 1.0
    if math.isinf(ex):
        return math.inf
    if math.isinf(ey):
        return 0.0
    if ey == 0.0:
        return 1.0 if ex == 0.0 else math.inf
    return ex / ey


def compare(cellix: dict, x: str, y: str, key: str = "E") -> dict:
    insts = sorted(set(cellix[x]) & set(cellix[y]))
    rho = [ratio(cellix[x][i][key], cellix[y][i][key]) for i in insts]
    med = float(np.median(rho)) if rho else math.nan
    wins = int(sum(1 for v in rho if v < 1.0))
    return {"med": med, "wins": wins, "n": len(rho), "better": bool(rho) and med <= BETTER_RATIO and wins >= BETTER_WINS}


def as_good(cellix: dict, y: str, x: str) -> dict:
    """Affirmative paired evidence that y is at least as good as x: median E_y/E_x <= 1 and E_y < E_x in >= 3 of 5."""
    insts = sorted(set(cellix[x]) & set(cellix[y]))
    rho = [ratio(cellix[y][i]["E"], cellix[x][i]["E"]) for i in insts]
    med = float(np.median(rho)) if rho else math.nan
    wins = int(sum(1 for v in rho if v < 1.0))
    return {"med": med, "wins": wins, "n": len(rho),
            "as_good": bool(rho) and med <= AS_GOOD_RATIO and wins >= AS_GOOD_WINS}


def gate_cells(ix: dict, sigma: float = GATE_SIGMA) -> list[tuple]:
    return sorted(c for c in ix if c[3] == sigma and c[2] in GATE_W)


def count_better(ix: dict, cl: list[tuple], x: str, ys: str | tuple) -> dict:
    """Cells where x is better than every arm in ys (each paired comparison must pass)."""
    ys = (ys,) if isinstance(ys, str) else tuple(ys)
    hits = []
    per = {}
    for c in cl:
        cms = {y: compare(ix[c], x, y) for y in ys}
        ok = all(cm["better"] for cm in cms.values())
        per[cell_key(c)] = {"better": ok, "vs": cms}
        if ok:
            hits.append(c)
    kap = sorted({c[0] for c in hits})
    return {"n": len(hits), "of": len(cl), "kappas": kap, "cells": [cell_key(c) for c in hits], "per": per,
            "meets": len(hits) >= GATE_MIN_CELLS and len(kap) >= GATE_MIN_KAPPAS}


def cell_key(c: tuple) -> str:
    return f"k{c[0]}|{c[1]}|w{c[2]}|s{c[3]}"


def benefit_by_w(ix: dict, x: str, sigma: float, ws=(8, 32, 128)) -> dict:
    """Per (kappa, phi): A_w = median_i (E_base,i(w) - E_x,i(w)) / E_base,i(w = 8) (absolute benefit in units of the
    same instance's fastest-switch base error; decides G3) and B_w = 1 - median_i E_x,i(w) / E_base,i(w)
    (relative benefit; reported)."""
    out = {}
    for kappa in sorted({c[0] for c in ix}):
        for phi in sorted({c[1] for c in ix}):
            q = (kappa, phi, 8, sigma)
            if q not in ix:
                continue
            a, b = {}, {}
            for w in ws:
                c = (kappa, phi, w, sigma)
                if c in ix:
                    insts = sorted(set(ix[c]["base"]) & set(ix[c][x]) & set(ix[q]["base"]))
                    a[w] = float(np.median([(ix[c]["base"][i]["E"] - ix[c][x][i]["E"]) / ix[q]["base"][i]["E"]
                                            for i in insts]))
                    b[w] = 1.0 - compare(ix[c], x, "base")["med"]
            dec = len(a) == 3 and a[8] > a[32] > a[128] and a[8] - a[128] >= G3_MIN_DROP * a[8]
            out[f"k{kappa}|{phi}"] = {"A": a, "B": b, "qualifies": compare(ix[q], x, "base")["better"],
                                      "decreasing": bool(dec)}
    return out


def decide(ix: dict) -> dict:
    gc = gate_cells(ix)
    g1 = count_better(ix, gc, "lr8", "base")
    g1_lr4 = count_better(ix, gc, "lr4", "base")
    g1_exact = count_better(ix, gc, "exact", "base")
    g1_diag = count_better(ix, gc, "diag", "base")
    g2 = count_better(ix, gc, "lr8", MATCHED["lr8"])
    bw = benefit_by_w(ix, "lr8", GATE_SIGMA)
    qual = [k for k, v in bw.items() if v["qualifies"]]
    dec = [k for k in qual if bw[k]["decreasing"]]
    g3 = {"qualifying_pairs": qual, "decreasing": dec,
          "meets": len(qual) >= 2 and len(dec) >= math.ceil(2 * len(qual) / 3), "B": bw}
    # challenged (b): among gate cells where lr8 beats base, a matched placement is at least as good as lr8 in > half
    g1c = [c for c in gc if cell_key(c) in g1["cells"]]
    as_good_per = {cell_key(c): {y: as_good(ix[c], y, "lr8") for y in MATCHED["lr8"]} for c in g1c}
    lost = [k for k, v in as_good_per.items() if any(m["as_good"] for m in v.values())]
    chal_a = g1_exact["meets"] and not (g1["meets"] or g1_lr4["meets"] or g1_diag["meets"])
    chal_b = g1["meets"] and len(lost) > len(g1c) / 2
    if g1["meets"] and g2["meets"] and g3["meets"]:
        status, why = "supported", "G1, G2 and G3 hold"
    elif chal_a:
        status, why = "challenged", ("(a) only exact meets G1 among exact, diag, lr4 and lr8 (lr8, lr4 and diag "
                                     "fail G1; kry8 and the other secondary arms are not part of this test)")
    elif chal_b:
        status, why = "challenged", (f"(b) the advantage disappears after matching calls: in {len(lost)} of the "
                                     f"{len(g1c)} gate cells where lr8 beats base, a call-matched extra-update "
                                     f"placement is at least as good as lr8 (paired median E_x/E_lr8 <= 1, "
                                     f"E_x < E_lr8 in >= 3 of 5)")
    else:
        failed = [n for n, g in (("G1", g1), ("G2", g2), ("G3", g3)) if not g["meets"]]
        status, why = "inconclusive", "failed: " + ", ".join(failed)
    return {"status": status, "why": why, "G1": g1, "G2": g2, "G3": g3, "G1_lr4": g1_lr4, "G1_exact": g1_exact,
            "G1_diag": g1_diag, "challenged_a": chal_a, "challenged_b": chal_b, "matched_as_good": as_good_per,
            "g1_cells_lost_to_matched": lost}


def secondary(ix: dict, ix128: dict) -> dict:
    sec: dict = {}
    for sig in sorted({c[3] for c in ix}):
        cl = gate_cells(ix, sig)
        sec[f"sigma={sig}"] = {
            a: count_better(ix, cl, a, "base") for a in
            ("exact", "diag", "lr4", "lr8", "lr8_cmu1", "lr8_cap", "exact_cap", "kry8", "rnd8")}
        for a in ("lr8", "lr4", "kry8"):
            sec[f"sigma={sig}"][f"{a}_vs_matched"] = count_better(ix, cl, a, MATCHED[a])
            for y in MATCHED[a]:
                sec[f"sigma={sig}"][f"{a}_vs_{y}"] = count_better(ix, cl, a, y)
        sec[f"sigma={sig}"]["lr8_vs_xall8"] = count_better(ix, cl, "lr8", "xall8")
    sec["benefit_by_w"] = {a: {f"sigma={s}": benefit_by_w(ix, a, s) for s in sorted({c[3] for c in ix})}
                           for a in ("exact", "lr8", "lr4", "kry8")}
    # fast + control vs the 4x slower base switch, same window (sigma = 0.01)
    slow = {}
    for c in sorted(ix):
        if c[3] != GATE_SIGMA or c[2] not in GATE_W:
            continue
        cs = (c[0], c[1], 4 * c[2], c[3])
        if cs not in ix:
            continue
        for a in ("base", "exact", "lr8", "kry8"):
            rho = [ratio(ix[c][a][i]["E"], ix[cs]["base"][i]["E"]) for i in sorted(ix[c][a])]
            slow.setdefault(cell_key(c), {})[a] = float(np.median(rho))
    sec["fast_vs_slower_base"] = slow
    if ix128:
        cl = gate_cells(ix128)
        sec["d128"] = {
            "lr8": count_better(ix128, cl, "lr8", "base"), "lr4": count_better(ix128, cl, "lr4", "base"),
            "exact": count_better(ix128, cl, "exact", "base"), "kry8": count_better(ix128, cl, "kry8", "base"),
            "lr8_vs_matched": count_better(ix128, cl, "lr8", MATCHED["lr8"]),
            "benefit_by_w_lr8": benefit_by_w(ix128, "lr8", GATE_SIGMA)}
    return sec


def per_cell_table(ix: dict, set_name: str) -> list[dict]:
    rows = []
    for c in sorted(ix):
        for a in ARMS:
            if a not in ix[c]:
                continue
            rs = list(ix[c][a].values())
            row = {"set": set_name, "kappa": c[0], "phi": c[1], "w": c[2], "sigma": c[3], "arm": a,
                   "E_med": float(np.median([r["E"] for r in rs])),
                   "n_diverged": sum(r["diverged"] for r in rs)}
            if a != "base":
                cm = compare(ix[c], a, "base")
                row.update({"vs_base_med": cm["med"], "vs_base_wins": cm["wins"], "vs_base_better": cm["better"]})
            for k in ("E_ramp", "E_post", "e_end", "align", "resid", "cap_frac", "max_ratio", "calls_used",
                      "calls_all", "r_eff_used_min", "r_eff_used_max", "n_disabled", "n_extra"):
                row[k] = float(np.median([r[k] for r in rs]))
            row["disabled_reasons"] = ";".join(sorted({r["disabled_reasons"] for r in rs if r["disabled_reasons"]}))
            rows.append(row)
    return rows


SEC_COLS = ("exact", "diag", "lr4", "lr8", "lr8_cmu1", "lr8_cap", "exact_cap", "kry8", "rnd8", "lr8_vs_matched",
            "lr8_vs_xsync8", "lr8_vs_xramp8", "lr4_vs_matched", "kry8_vs_matched", "lr8_vs_xall8")


def disp(key: str) -> str:
    """Cell key for display in Markdown tables (no literal vertical bars)."""
    return key.replace("|", ", ")


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def markdown(dec: dict, sec: dict, pc: list[dict]) -> str:
    L = ["# H06-P0 (E-0010) summary", "", f"**Status (primary lr8): {dec['status']}** — {dec['why']}", ""]
    for g in ("G1", "G2", "G1_lr4", "G1_exact", "G1_diag"):
        d = dec[g]
        L.append(f"- {g}: {d['n']}/{d['of']} gate cells, kappas {d['kappas']}, meets={d['meets']}")
    L.append(f"- G3: qualifying pairs {dec['G3']['qualifying_pairs']}, decreasing {dec['G3']['decreasing']}, "
             f"meets={dec['G3']['meets']}")
    L.append(f"- challenged (a) = {dec['challenged_a']}, challenged (b) = {dec['challenged_b']}; G1 cells where a "
             f"matched placement is at least as good as lr8: {[disp(k) for k in dec['g1_cells_lost_to_matched']]}")
    L += ["", "## Gate cells (sigma = 0.01, w in {8, 32}): median E ratio [wins of 5]", "",
          "| cell | lr8/base | lr4/base | exact/base | diag/base | lr8/xsync8 | lr8/xramp8 | kry8/base | rnd8/base |",
          "|---|---|---|---|---|---|---|---|---|"]
    ix = {(r["kappa"], r["phi"], r["w"], r["sigma"], r["arm"]): r for r in pc if r["set"] == "main"}
    for ck, v in dec["G2"]["per"].items():
        k, phi, w, s = ck.split("|")
        key = (int(k[1:]), phi, int(w[1:]), float(s[1:]))

        def cb(a, key=key):
            r = ix.get((*key, a))
            return f"{r['vs_base_med']:.3f} [{r['vs_base_wins']}]" if r else "-"
        mx = " | ".join(f"{v['vs'][y]['med']:.3f} [{v['vs'][y]['wins']}]" for y in MATCHED["lr8"])
        L.append(f"| {disp(ck)} | {cb('lr8')} | {cb('lr4')} | {cb('exact')} | {cb('diag')} | {mx} | {cb('kry8')} | "
                 f"{cb('rnd8')} |")
    L += ["", "## G3: lr8 benefit by width (sigma = 0.01); A = absolute (decides), B = relative (reported)", "",
          "| (kappa, phi) | A w=8 | A w=32 | A w=128 | B w=8 | B w=32 | B w=128 | qualifies | decreasing |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in dec["G3"]["B"].items():
        a, b = v["A"], v["B"]
        L.append(f"| {disp(k)} | {fmt(a.get(8))} | {fmt(a.get(32))} | {fmt(a.get(128))} | {fmt(b.get(8))} | "
                 f"{fmt(b.get(32))} | {fmt(b.get(128))} | {v['qualifies']} | {v['decreasing']} |")
    L += ["", "## Absolute benefit A_w by width, other arms (sigma = 0.01)", ""]
    for arm in ("exact", "lr4", "kry8"):
        bw = sec["benefit_by_w"][arm][f"sigma={GATE_SIGMA}"]
        L.append(f"- {arm}: " + "; ".join(f"{disp(k)}: " + "/".join(fmt(v['A'].get(w)) for w in (8, 32, 128)) +
                                          (" dec" if v["decreasing"] else "") for k, v in bw.items()))
    L += ["", "## Secondary (never set the status): better-than counts in the {8, 32}-width cells per sigma", "",
          "| sigma | " + " | ".join(SEC_COLS) + " |", "|---|" + "---|" * len(SEC_COLS)]
    for sk in [k for k in sec if k.startswith("sigma=")]:
        s = sec[sk]
        L.append(f"| {sk[6:]} | " + " | ".join(f"{s[a]['n']}/{s[a]['of']} {s[a]['kappas']}" for a in SEC_COLS) + " |")
    L += ["", "## Fast switch + control vs the 4x slower base switch (median E ratio, sigma = 0.01)", "",
          "| cell | base | exact | lr8 | kry8 |", "|---|---|---|---|---|"]
    for ck, v in sec["fast_vs_slower_base"].items():
        L.append(f"| {disp(ck)} | {fmt(v['base'])} | {fmt(v['exact'])} | {fmt(v['lr8'])} | {fmt(v['kry8'])} |")
    if "d128" in sec:
        d = sec["d128"]
        L += ["", "## d = 128 (sigma = 0.01; reported only)", ""]
        for a in ("lr8", "lr4", "exact", "kry8", "lr8_vs_matched"):
            L.append(f"- {a}: {d[a]['n']}/{d[a]['of']} gate cells, kappas {d[a]['kappas']}")
        L.append("- lr8 absolute benefit A by width: " + "; ".join(
            f"{disp(k)}: " + "/".join(fmt(v['A'].get(w)) for w in (8, 32, 128))
            for k, v in d["benefit_by_w_lr8"].items()))
    L += ["", "## Low-rank diagnostics (main, median over instances): effective rank and calls of used refreshes", "",
          "| cell | arm | r_eff min-max | calls_used | calls_all | align | resid | max_ratio | cap_frac | disabled |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in pc:
        if r["set"] == "main" and r["arm"] in ("lr4", "lr8", "kry8", "lr8_cap", "exact", "exact_cap") and \
                r["sigma"] == GATE_SIGMA and r["w"] in GATE_W:
            L.append(f"| k{r['kappa']}, {r['phi']}, w{r['w']} | {r['arm']} | {fmt(r['r_eff_used_min'])}-"
                     f"{fmt(r['r_eff_used_max'])} | {fmt(r['calls_used'])} | {fmt(r['calls_all'])} | {fmt(r['align'])} | "
                     f"{fmt(r['resid'])} | {fmt(r['max_ratio'])} | {fmt(r['cap_frac'])} | {r['disabled_reasons']} |")
    L.append("")
    return "\n".join(L)


def cmd_summarize(args) -> None:
    out = Path(args.out)
    main = load(out, "main")
    if not main:
        sys.exit("no main/runs.csv.gz")
    ix = index(main)
    ix128 = index(load(out, "d128"))
    ix2 = index(load(out, "d2"))
    dec = decide(ix)
    sec = secondary(ix, ix128)
    pc = per_cell_table(ix, "main") + per_cell_table(ix128, "d128") + per_cell_table(ix2, "d2")
    with gzip.open(out / "per_cell.csv.gz", "wt", newline="") as f:
        keys = sorted({k for r in pc for k in r})
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in pc:
            wr.writerow(r)
    prov = {s: json.loads((out / s / "provenance.json").read_text()) for s in SETS
            if (out / s / "provenance.json").exists()}
    summary = {"experiment": "E-0010", "hypothesis": "H-0022", "decision": dec, "secondary": sec,
               "provenance": prov, "summarize_git": git_info()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out / "summary.md").write_text(markdown(dec, sec, pc))
    print(f"STATUS {dec['status']}: {dec['why']}")
    print(f"G1 {dec['G1']['n']}/{dec['G1']['of']} {dec['G1']['kappas']} | G2 {dec['G2']['n']}/{dec['G2']['of']} "
          f"{dec['G2']['kappas']} | G3 {dec['G3']['decreasing']} of {dec['G3']['qualifying_pairs']} | exact "
          f"{dec['G1_exact']['n']}/{dec['G1_exact']['of']} | lr4 {dec['G1_lr4']['n']}/{dec['G1_lr4']['of']} | diag "
          f"{dec['G1_diag']['n']}/{dec['G1_diag']['of']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", required=True, choices=list(SETS))
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=3)
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
