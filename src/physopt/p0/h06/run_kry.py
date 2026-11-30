"""H06-P0b (H-0035, E-0013) runner: the Krylov-basis low-rank control on fresh instances 5-9.

docs/start/H06_counterdiabatic_training.md § 4 P0; design and pre-registered rule: src/physopt/configs/h06_p0b/DESIGN.md;
manifest src/physopt/configs/h06_p0b/arms.yaml; brief src/physopt/configs/h06_p0b/BRIEF.md.

    uv run --frozen python -m physopt.p0.h06.run_kry run --set main|d128 --out OUT [--workers 3]
    uv run --frozen python -m physopt.p0.h06.run_kry summarize --out OUT

The system, path, base, noise, metric, call accounting, simulator (core.simulate) and the paired tests ("better",
"at least as good", gate cells, the absolute benefit A_w) are E-0010's, imported unchanged from core.py and run.py.
What is new here: the instances (5-9), the primary arm (kry8), the secondary arms and the slow-mode split.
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
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from physopt.p0.h06 import core as C
from physopt.p0.h06 import run as R

# ---------------------------------------------------------------- grid (protected)
T = C.T_DEFAULT
INSTANCES = (5, 6, 7, 8, 9)  # fresh: E-0010 used 0-4 (evidence) and 900+ (dev)
SETS = {
    "main": {"d": 32, "kappa": (10, 100, 1000), "phi": ("0", "pi/4"), "w": (8, 32, 128),
             "sigma": (0.0, 0.01, 0.1), "inst": INSTANCES},
    "d128": {"d": 128, "kappa": (10, 100, 1000), "phi": ("0", "pi/4"), "w": (8, 32, 128),
             "sigma": (0.01,), "inst": INSTANCES},
}

# ---------------------------------------------------------------- arms (protected)
LR = {"kind": "lowrank", "K": 32, "cmu": 0.1, "alpha": 1.0, "cap": None}
PRIMARY = "kry8"
CONTROL_ARMS = {
    "base": {"kind": "base"},
    "exact": {"kind": "exact", "alpha": 1.0},  # oracle reference for branch (a)
    "kry8": {**LR, "r": 8, "basis": "krylov"},  # PRIMARY (identical to E-0010's secondary kry8)
    # secondary (never set the status)
    "kry4": {**LR, "r": 4, "basis": "krylov"},
    "kry1": {**LR, "r": 1, "basis": "krylov"},  # U = h/||h||: the current h with no curvature directions
    "lr8": {**LR, "r": 8, "basis": "hist"},  # H-0022's primary (doc § 2 history basis), replicated
}
# extra-update arms: name -> (matched control arm, placement, calls counted, rng tag); tags 3-6 as in E-0010
EXTRA_ARMS = {
    "xsync_kry8": ("kry8", "sync", "used", 5),
    "xramp_kry8": ("kry8", "ramp", "used", 6),
    # secondary
    "xsync_kry8_lz": ("kry8", "sync", "lanczos", 11),
    "xramp_kry8_lz": ("kry8", "ramp", "lanczos", 12),
    "xall_kry8": ("kry8", "ramp", "all", 10),
    "xsync_kry4": ("kry4", "sync", "used", 8),
    "xramp_kry4": ("kry4", "ramp", "used", 9),
    "xsync8": ("lr8", "sync", "used", 3),
    "xramp8": ("lr8", "ramp", "used", 4),
}
ARMS = list(CONTROL_ARMS) + list(EXTRA_ARMS)
SLOW_ARMS = ("base", "exact", "kry8", "lr8")  # arms with the slow-mode split (trajectory recorded)
MATCHED = {"kry8": ("xsync_kry8", "xramp_kry8"), "kry8_lz": ("xsync_kry8_lz", "xramp_kry8_lz"),
           "kry4": ("xsync_kry4", "xramp_kry4"), "lr8": ("xsync8", "xramp8")}

FIELDS = R.FIELDS + ["E_slow"]


def cells(set_name: str):
    s = SETS[set_name]
    for kappa, phi, w, sigma in itertools.product(s["kappa"], s["phi"], s["w"], s["sigma"]):
        yield {"set": set_name, "d": s["d"], "kappa": kappa, "phi": phi, "w": w, "sigma": sigma}


def lanczos_calls(calls: int) -> int:
    """Products a Lanczos implementation needs for one refresh of the Krylov basis: r_eff (C = U^T H U comes from the
    recurrence). core charges 2 r_eff - 1 (Arnoldi stopped at r_eff) or 2 r_eff (stopped early by an invariant
    subspace); both give ceil(calls / 2) = r_eff."""
    return (int(calls) + 1) // 2


def extra_plan(placement: str, count: str, ctrl: dict, w: int) -> np.ndarray:
    """count: used (E-0010), all (E-0010) or lanczos (the used refreshes, r_eff products each)."""
    if count != "lanczos":
        return R.extra_plan(placement, count, ctrl, w)
    if placement == "sync":
        plan = np.zeros(T, dtype=int)
        for t, calls in ctrl["used_refreshes"]:
            plan[t - 1] += lanczos_calls(calls)
        return plan
    n = sum(lanczos_calls(calls) for _t, calls in ctrl["used_refreshes"])
    return C.spread(n, C.ramp_steps(C.path(T, w)), T)


def slow_error(S: dict, w: int, traj: np.ndarray, stars: np.ndarray, k: int) -> float:
    """sum_{t = window..T} ||V_k(lambda_t)^T (theta_t - theta*(lambda_t))||^2, V_k = the k eigenvectors of H_lambda_t
    with the smallest eigenvalues (the same window and iterates as E)."""
    lams = C.path(T, w)
    uniq, inv = np.unique(lams, return_inverse=True)
    V = [np.linalg.eigh(C.hess(S, l))[1][:, :k] for l in uniq]
    w0 = C.window_start(T)
    tot = 0.0
    for i in range(w0 - 1, T):
        tot += float(np.sum((V[inv[i]].T @ (traj[i] - stars[i])) ** 2))
    return tot


def run_instance(job: dict) -> list[dict]:
    cell, inst = job["cell"], job["inst"]
    S = C.make_system(cell["d"], cell["kappa"], R.PHIS[cell["phi"]], inst)
    k_slow = cell["d"] // 4
    res, rows = {}, []
    for name, cfg in CONTROL_ARMS.items():
        res[name] = C.simulate(S, cell["w"], cell["sigma"], cfg, T=T, traj=name in SLOW_ARMS)
    for name, (ctrl, placement, count, tag) in EXTRA_ARMS.items():
        plan = extra_plan(placement, count, res[ctrl], cell["w"])
        res[name] = C.simulate(S, cell["w"], cell["sigma"], {"kind": "base"}, T=T, extra_plan=plan, extra_tag=tag)
    for name in ARMS:
        o = res[name]
        row = {**cell, "inst": inst, "arm": name}
        row.update({k: o[k] for k in R.FIELDS if k in o})
        if name in SLOW_ARMS:
            row["E_slow"] = (float("inf") if o["diverged"]
                             else slow_error(S, cell["w"], o["traj"], o["stars"], k_slow))
        else:
            row["E_slow"] = float("nan")
        rows.append(row)
    return rows


def cmd_run(args) -> None:
    out = Path(args.out) / args.set
    if (out / "runs.csv.gz").exists():
        sys.exit(f"refusing to overwrite {out / 'runs.csv.gz'}")
    out.mkdir(parents=True, exist_ok=True)
    s = SETS[args.set]
    jobs = [{"cell": c, "inst": i} for c in cells(args.set) for i in s["inst"]]
    t0 = time.time()
    rows: list[dict] = []
    with Pool(args.workers) as pool:
        for rs in pool.imap(run_instance, jobs, chunksize=1):
            rows.extend(rs)
    with gzip.open(out / "runs.csv.gz", "wt", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    prov = {"set": args.set, "instances": list(s["inst"]), "jobs": len(jobs), "rows": len(rows),
            "seconds": round(time.time() - t0, 1), "workers": args.workers, "python": sys.version.split()[0],
            "numpy": np.__version__, "platform": platform.platform(), "host": platform.node(), **R.git_info(),
            "omp": os.environ.get("OMP_NUM_THREADS")}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(json.dumps(prov))


# ---------------------------------------------------------------- analysis
def load(out: Path, set_name: str) -> list[dict]:
    rows = R.load(out, set_name)
    for r in rows:
        r["E_slow"] = float(r["E_slow"])
    return rows


def decide(ix: dict) -> dict:
    """Pre-registered rule (DESIGN.md § 4): E-0010's rule with kry8 as the primary arm."""
    gc = R.gate_cells(ix)
    g1 = R.count_better(ix, gc, PRIMARY, "base")
    g1_exact = R.count_better(ix, gc, "exact", "base")
    g2 = R.count_better(ix, gc, PRIMARY, MATCHED[PRIMARY])
    bw = R.benefit_by_w(ix, PRIMARY, R.GATE_SIGMA)
    qual = [k for k, v in bw.items() if v["qualifies"]]
    dec = [k for k in qual if bw[k]["decreasing"]]
    g3 = {"qualifying_pairs": qual, "decreasing": dec,
          "meets": len(qual) >= 2 and len(dec) >= math.ceil(2 * len(qual) / 3), "B": bw}
    g1c = [c for c in gc if R.cell_key(c) in g1["cells"]]
    as_good_per = {R.cell_key(c): {y: R.as_good(ix[c], y, PRIMARY) for y in MATCHED[PRIMARY]} for c in g1c}
    lost = [k for k, v in as_good_per.items() if any(m["as_good"] for m in v.values())]
    chal_a = g1_exact["meets"] and not g1["meets"]
    chal_b = g1["meets"] and len(lost) > len(g1c) / 2
    if g1["meets"] and g2["meets"] and g3["meets"]:
        status, why = "supported", "G1, G2 and G3 hold for kry8"
    elif chal_a:
        status, why = "challenged", "(a) exact meets the G1 count and kry8 does not (the Krylov basis does not reduce the lag)"
    elif chal_b:
        status, why = "challenged", (f"(b) the advantage disappears after matching calls: in {len(lost)} of the "
                                     f"{len(g1c)} gate cells where kry8 beats base, xsync_kry8 or xramp_kry8 is at "
                                     f"least as good as kry8 (paired median E_x/E_kry8 <= 1, E_x < E_kry8 in >= 3 of 5)")
    else:
        failed = [n for n, g in (("G1", g1), ("G2", g2), ("G3", g3)) if not g["meets"]]
        status, why = "inconclusive", "failed: " + ", ".join(failed)
    return {"status": status, "why": why, "G1": g1, "G2": g2, "G3": g3, "G1_exact": g1_exact,
            "challenged_a": chal_a, "challenged_b": chal_b, "matched_as_good": as_good_per,
            "g1_cells_lost_to_matched": lost}


SEC_BASE = ("exact", "kry8", "kry4", "kry1", "lr8")
SEC_PAIRS = (("kry8", "matched", MATCHED["kry8"]), ("kry8", "xsync_kry8", "xsync_kry8"),
             ("kry8", "xramp_kry8", "xramp_kry8"), ("kry8", "matched_lz", MATCHED["kry8_lz"]),
             ("kry8", "xall_kry8", "xall_kry8"), ("kry4", "matched", MATCHED["kry4"]),
             ("lr8", "matched", MATCHED["lr8"]), ("kry8", "lr8", "lr8"), ("kry8", "kry4", "kry4"),
             ("kry8", "kry1", "kry1"))


def pair_name(x: str, tag: str) -> str:
    return f"{x}_vs_{tag}"


def slow_split(ix: dict, sigma: float) -> dict:
    """Per gate cell at sigma: median over instances of E_slow/E (the share of the error in the d/4 slowest modes) and
    of E_slow,arm/E_slow,base and E_fast,arm/E_fast,base (E_fast = E - E_slow). The medians are taken over all
    paired instances only: if any arm or base run of the cell diverged (E not finite), the split is unavailable
    (NaN) and n_finite says how many of the n pairs were finite (RV-0035#F1)."""
    out = {}
    for c in R.gate_cells(ix, sigma):
        cx = ix[c]
        row = {}
        for a in SLOW_ARMS:
            insts = sorted(set(cx[a]) & set(cx["base"]))
            share, rs, rf = [], [], []
            for i in insts:
                e, es = cx[a][i]["E"], cx[a][i]["E_slow"]
                b, bs = cx["base"][i]["E"], cx["base"][i]["E_slow"]
                if not (math.isfinite(e) and math.isfinite(b)):
                    continue
                share.append(es / e if e > 0 else math.nan)
                rs.append(es / bs if bs > 0 else math.nan)
                rf.append((e - es) / (b - bs) if b - bs > 0 else math.nan)
            full = bool(insts) and len(share) == len(insts)
            row[a] = {"slow_share": float(np.median(share)) if full else math.nan,
                      "slow_vs_base": float(np.median(rs)) if full else math.nan,
                      "fast_vs_base": float(np.median(rf)) if full else math.nan,
                      "n_finite": len(share), "n": len(insts)}
        out[R.cell_key(c)] = row
    return out


def secondary(ix: dict, ix128: dict) -> dict:
    sec: dict = {}
    for sig in sorted({c[3] for c in ix}):
        cl = R.gate_cells(ix, sig)
        s = {a: R.count_better(ix, cl, a, "base") for a in SEC_BASE}
        for x, tag, ys in SEC_PAIRS:
            s[pair_name(x, tag)] = R.count_better(ix, cl, x, ys)
        sec[f"sigma={sig}"] = s
    sec["benefit_by_w"] = {a: {f"sigma={s}": R.benefit_by_w(ix, a, s) for s in sorted({c[3] for c in ix})}
                           for a in SEC_BASE}
    # H-0022's primary on fresh instances: lr8's G1/G2/G3-type counts (reported; D-0025 is not revisited)
    bw = sec["benefit_by_w"]["lr8"][f"sigma={R.GATE_SIGMA}"]
    sec["lr8_replication"] = {"G1": sec[f"sigma={R.GATE_SIGMA}"]["lr8"],
                              "G2": sec[f"sigma={R.GATE_SIGMA}"][pair_name("lr8", "matched")],
                              "G3_qualifying": [k for k, v in bw.items() if v["qualifies"]],
                              "G3_decreasing": [k for k, v in bw.items() if v["qualifies"] and v["decreasing"]]}
    sec["slow_split"] = {f"sigma={s}": slow_split(ix, s) for s in sorted({c[3] for c in ix})}
    slow = {}
    for c in sorted(ix):
        if c[3] != R.GATE_SIGMA or c[2] not in R.GATE_W:
            continue
        cs = (c[0], c[1], 4 * c[2], c[3])
        if cs not in ix:
            continue
        for a in ("base", "exact", "kry8", "kry4", "lr8"):
            rho = [R.ratio(ix[c][a][i]["E"], ix[cs]["base"][i]["E"]) for i in sorted(ix[c][a])]
            slow.setdefault(R.cell_key(c), {})[a] = float(np.median(rho))
    sec["fast_vs_slower_base"] = slow
    if ix128:
        cl = R.gate_cells(ix128)
        d = {a: R.count_better(ix128, cl, a, "base") for a in SEC_BASE}
        for x, tag, ys in SEC_PAIRS[:5] + (SEC_PAIRS[6],):
            d[pair_name(x, tag)] = R.count_better(ix128, cl, x, ys)
        d["benefit_by_w_kry8"] = R.benefit_by_w(ix128, "kry8", R.GATE_SIGMA)
        d["slow_split"] = slow_split(ix128, R.GATE_SIGMA)
        sec["d128"] = d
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
                cm = R.compare(ix[c], a, "base")
                row.update({"vs_base_med": cm["med"], "vs_base_wins": cm["wins"], "vs_base_better": cm["better"]})
            for k in ("E_ramp", "E_post", "e_end", "E_slow", "align", "resid", "max_ratio", "calls_used",
                      "calls_all", "r_eff_used_min", "r_eff_used_max", "n_disabled", "n_extra"):
                row[k] = float(np.median([r[k] for r in rs]))
            row["disabled_reasons"] = ";".join(sorted({r["disabled_reasons"] for r in rs if r["disabled_reasons"]}))
            rows.append(row)
    return rows


def markdown(dec: dict, sec: dict, pc: list[dict], instances=INSTANCES) -> str:
    disp, fmt = R.disp, R.fmt
    L = [f"# H06-P0b (E-0013, H-0035) summary: instances {', '.join(str(i) for i in instances)}", "",
         f"**Status (primary kry8): {dec['status']}** — {dec['why']}", ""]
    for g in ("G1", "G2", "G1_exact"):
        d = dec[g]
        L.append(f"- {g}: {d['n']}/{d['of']} gate cells, kappas {d['kappas']}, meets={d['meets']}")
    L.append(f"- G3: qualifying pairs {dec['G3']['qualifying_pairs']}, decreasing {dec['G3']['decreasing']}, "
             f"meets={dec['G3']['meets']}")
    L.append(f"- challenged (a) = {dec['challenged_a']}, challenged (b) = {dec['challenged_b']}; G1 cells where a "
             f"matched placement is at least as good as kry8: {[disp(k) for k in dec['g1_cells_lost_to_matched']]}")
    L += ["", "## Gate cells (sigma = 0.01, w in {8, 32}): median E ratio [wins of 5]", "",
          ("| cell | kry8/base | kry8/xsync_kry8 | kry8/xramp_kry8 | exact/base | kry4/base | kry1/base | lr8/base | "
           "kry8/lr8 |"), "|---|---|---|---|---|---|---|---|---|"]
    gate = R.gate_cells(_ix_from_pc(pc))
    for c in gate:
        cx = _cellix_pc(pc, c)

        def cb(a, cx=cx):
            r = cx.get(a)
            return f"{r['vs_base_med']:.3f} [{r['vs_base_wins']}]" if r else "-"
        v = dec["G2"]["per"][R.cell_key(c)]["vs"]
        mx = " | ".join(f"{v[y]['med']:.3f} [{v[y]['wins']}]" for y in MATCHED[PRIMARY])
        kl = sec[f"sigma={R.GATE_SIGMA}"][pair_name("kry8", "lr8")]["per"][R.cell_key(c)]["vs"]["lr8"]
        L.append(f"| {disp(R.cell_key(c))} | {cb('kry8')} | {mx} | {cb('exact')} | {cb('kry4')} | {cb('kry1')} | "
                 f"{cb('lr8')} | {kl['med']:.3f} [{kl['wins']}] |")
    L += ["", "## G3: kry8 benefit by width (sigma = 0.01); A = absolute (decides), B = relative (reported)", "",
          "| (kappa, phi) | A w=8 | A w=32 | A w=128 | B w=8 | B w=32 | B w=128 | qualifies | decreasing |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in dec["G3"]["B"].items():
        a, b = v["A"], v["B"]
        L.append(f"| {disp(k)} | {fmt(a.get(8))} | {fmt(a.get(32))} | {fmt(a.get(128))} | {fmt(b.get(8))} | "
                 f"{fmt(b.get(32))} | {fmt(b.get(128))} | {v['qualifies']} | {v['decreasing']} |")
    L += ["", "## Secondary (never set the status)", "", "### Better-than counts in the {8, 32}-width cells per sigma",
          ""]
    cols = list(SEC_BASE) + [pair_name(x, t) for x, t, _ in SEC_PAIRS]
    L += ["| sigma | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for sk in [k for k in sec if k.startswith("sigma=")]:
        s = sec[sk]
        L.append(f"| {sk[6:]} | " + " | ".join(f"{s[a]['n']}/{s[a]['of']} {s[a]['kappas']}" for a in cols) + " |")
    rp = sec["lr8_replication"]
    L += ["", (f"- lr8 (H-0022's primary) on these instances: G1-type {rp['G1']['n']}/12 {rp['G1']['kappas']}, "
               f"G2-type {rp['G2']['n']}/12 {rp['G2']['kappas']}, G3-type decreasing {rp['G3_decreasing']} of "
               f"qualifying {rp['G3_qualifying']}"), "", "### Absolute benefit A_w by width (sigma = 0.01)", ""]
    for arm in SEC_BASE:
        bw = sec["benefit_by_w"][arm][f"sigma={R.GATE_SIGMA}"]
        L.append(f"- {arm}: " + "; ".join(f"{disp(k)}: " + "/".join(fmt(v['A'].get(w)) for w in (8, 32, 128)) +
                                          (" dec" if v["decreasing"] else "") for k, v in bw.items()))
    L += ["", "### Slow-mode split (sigma = 0.01; d/4 slowest eigenvectors of H_lambda_t; medians over instances)", "",
          ("share = E_slow/E of the arm; slow, fast = E_slow and E - E_slow relative to base; 'unavailable (k/n "
           "finite)' when an arm or base run of the cell diverged"), "",
          "| cell | " + " | ".join(f"{a} share / slow / fast" for a in SLOW_ARMS) + " |",
          "|---|" + "---|" * len(SLOW_ARMS)]
    for ck, row in sec["slow_split"][f"sigma={R.GATE_SIGMA}"].items():
        L.append(f"| {disp(ck)} | " + " | ".join(_slow_cell(row[a]) for a in SLOW_ARMS) + " |")
    L += ["", "### Fast switch + control vs the 4x slower base switch (median E ratio, sigma = 0.01)", "",
          "| cell | base | exact | kry8 | kry4 | lr8 |", "|---|---|---|---|---|---|"]
    for ck, v in sec["fast_vs_slower_base"].items():
        L.append(f"| {disp(ck)} | " + " | ".join(fmt(v[a]) for a in ("base", "exact", "kry8", "kry4", "lr8")) + " |")
    if "d128" in sec:
        d = sec["d128"]
        L += ["", "### d = 128 (sigma = 0.01; reported only)", ""]
        for a in [k for k in d if k not in ("benefit_by_w_kry8", "slow_split")]:
            L.append(f"- {a}: {d[a]['n']}/{d[a]['of']} gate cells, kappas {d[a]['kappas']}")
        L.append("- kry8 absolute benefit A by width: " + "; ".join(
            f"{disp(k)}: " + "/".join(fmt(v['A'].get(w)) for w in (8, 32, 128)) for k, v in
            d["benefit_by_w_kry8"].items()))
    L += ["", "### Low-rank diagnostics (main, sigma = 0.01, gate cells, median over instances)", "",
          "| cell | arm | r_eff min-max | calls_used | calls_all | align | resid | max_ratio | disabled |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in pc:
        if r["set"] == "main" and r["arm"] in ("kry8", "kry4", "kry1", "lr8", "exact") and \
                r["sigma"] == R.GATE_SIGMA and r["w"] in R.GATE_W:
            L.append(f"| k{r['kappa']}, {r['phi']}, w{r['w']} | {r['arm']} | {fmt(r['r_eff_used_min'])}-"
                     f"{fmt(r['r_eff_used_max'])} | {fmt(r['calls_used'])} | {fmt(r['calls_all'])} | {fmt(r['align'])} | "
                     f"{fmt(r['resid'])} | {fmt(r['max_ratio'])} | {r['disabled_reasons']} |")
    L.append("")
    return "\n".join(L)


def _slow_cell(v: dict) -> str:
    if v["n_finite"] < v["n"]:
        return f"unavailable ({v['n_finite']}/{v['n']} finite)"
    return f"{R.fmt(v['slow_share'])} / {R.fmt(v['slow_vs_base'])} / {R.fmt(v['fast_vs_base'])}"


def _ix_from_pc(pc: list[dict]) -> dict:
    return {(r["kappa"], r["phi"], r["w"], r["sigma"]): None for r in pc if r["set"] == "main"}


def _cellix_pc(pc: list[dict], c: tuple) -> dict:
    return {r["arm"]: r for r in pc if r["set"] == "main" and (r["kappa"], r["phi"], r["w"], r["sigma"]) == c}


def cmd_summarize(args) -> None:
    out = Path(args.out)
    main_rows = load(out, "main")
    if not main_rows:
        sys.exit("no main/runs.csv.gz")
    ix = R.index(main_rows)
    ix128 = R.index(load(out, "d128"))
    dec = decide(ix)
    sec = secondary(ix, ix128)
    pc = per_cell_table(ix, "main") + per_cell_table(ix128, "d128")
    with gzip.open(out / "per_cell.csv.gz", "wt", newline="") as f:
        keys = sorted({k for r in pc for k in r})
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in pc:
            wr.writerow(r)
    prov = {s: json.loads((out / s / "provenance.json").read_text()) for s in SETS
            if (out / s / "provenance.json").exists()}
    summary = {"experiment": "E-0013", "hypothesis": "H-0035", "decision": dec, "secondary": sec,
               "provenance": prov, "summarize_git": R.git_info()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    insts = sorted({r["inst"] for r in main_rows})
    (out / "summary.md").write_text(markdown(dec, sec, pc, insts))
    s01 = sec[f"sigma={R.GATE_SIGMA}"]
    print(f"STATUS {dec['status']}: {dec['why']}")
    print(f"G1 {dec['G1']['n']}/{dec['G1']['of']} {dec['G1']['kappas']} | G2 {dec['G2']['n']}/{dec['G2']['of']} "
          f"{dec['G2']['kappas']} | G3 {dec['G3']['decreasing']} of {dec['G3']['qualifying_pairs']} | exact "
          f"{dec['G1_exact']['n']}/{dec['G1_exact']['of']} | lr8 {s01['lr8']['n']}/12 | kry4 {s01['kry4']['n']}/12 "
          f"| kry8 vs Lanczos-matched {s01[pair_name('kry8', 'matched_lz')]['n']}/12")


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
