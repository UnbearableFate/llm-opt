"""H08-P1 experiment A (E-0018): headroom gate and risk-model holdout on the two R5 prefixes.

Pre-registered in src/physopt/configs/p1_h08/e18_arms.yaml (design: research/work/T-0039/plan.md, screen
research/work/T-0039/screen/REPORT.md). All decision constants are module-level.

Inputs: the observer arrays of the calibration prefix (seed 1) and the hold prefix (seed 2), each a run
directory (or a run plus the runs resumed from it). Rows: one per (matrix, shadow rank, decision point t0),
from ``physopt.optim.h08_windows.window_table`` (t0 = 512, 640, ...; features known at t0, label on
[t0, t0 + 128)).

1. Headroom gate (H), per seed. The persistent-state budget is the three selected matrices at rank 16; the
   feasible allocations are (16,16,16) and the permutations of (8,8,32). For each decision point the
   layer-mean window cosine S(a, t0) and failure count F(a, t0) of each allocation a are read from the
   fixed-rank shadows. Oracle gains over fixed 16 (= uniform here):
       G_cos  = mean_t0 [max_a S(a, t0) - S(16,16,16; t0)]
       G_fail = mean_t0 [F(16,16,16; t0) - min_a F(a, t0)] / 3
   The shadows keep their history across t0 (no rank switches), so G is an upper bound on what any
   allocation policy within the budget can gain over fixed 16 on this gradient flow. Headroom on a seed:
   G_cos >= DELTA_COS or G_fail >= DELTA_FAIL.
2. Label check: fail = window-mean cos < TAU. Degenerate on a seed: every (matrix, controller rank 8/16/32)
   failure rate >= 1 - DEGENERATE or every one <= DEGENERATE.
3. Prediction (G-pred), fitted on the calibration seed only (all ranks 8-64), evaluated on the hold seed:
     risk      ridge logistic on (e_now, e_4, dsk, log2rho): 4 coefficients + intercept; lambda by grouped CV
               (groups = (t0 // 128) mod 5) as in P0 (physopt.p0.h08.analysis.fit_with_cv);
     residual  the same fit on e_now alone ("only the current residual");
     size      the same fit on (log2rho, log gnorm, layer dummies) ("layer size / gradient norm").
   PR-AUC (failure = positive) on the hold seed; differences risk - residual and risk - size with a 95 %
   percentile block bootstrap over hold decision points (all rows of a resampled t0 move together,
   N_BOOT draws, seed BOOT_SEED). G-pred passes when both lower bounds are > 0.
4. Runner outcome (the verdict is the scientist's, reviewed):
     no headroom on either seed                      -> "challenged: no allocation headroom" (no forks);
     headroom on a seed, labels degenerate on hold   -> "needs decision: label not evaluable";
     headroom, G-pred fails                          -> "challenged: risk model not better than simple";
     headroom, G-pred passes                         -> "continue: forks (experiment B)".
Descriptive only: per (matrix, rank) cosine and failure rates at TAUS_DESCRIPTIVE, and G-pred at a balanced
threshold (the calibration median of rank-16 window cosines).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from physopt.optim.h08_windows import load_observer, window_table
from physopt.p0.h08 import analysis as P0

TAU = 0.8
TAUS_DESCRIPTIVE = (0.6, 0.7, 0.8)
CONTROLLER_RANKS = (8, 16, 32)
BUDGET_RANK = 16
DELTA_COS = 0.01
DELTA_FAIL = 0.05
DEGENERATE = 0.05
N_BOOT = 2000
BOOT_SEED = 20261202
MIN_VALID_BOOT = 0.95
RISK_FEATURES = ("e_now", "e_4", "dsk", "log2rho")


def feasible_allocations(n_matrices: int = 3) -> list[tuple[int, ...]]:
    """Allocations from CONTROLLER_RANKS whose rank sum equals the budget (equal-shaped matrices)."""
    total = BUDGET_RANK * n_matrices
    return [a for a in itertools.product(CONTROLLER_RANKS, repeat=n_matrices) if sum(a) == total]


def _cos_cube(tab: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """[n_t0, n_matrices, n_ranks] window cosines, the t0 values and the ranks."""
    t0s = np.unique(tab["t0"])
    mats = np.unique(tab["matrix"])
    ranks = sorted(int(r) for r in np.unique(tab["rank"]))
    cube = np.full((len(t0s), len(mats), len(ranks)), np.nan)
    ti = {int(t): i for i, t in enumerate(t0s)}
    ri = {r: k for k, r in enumerate(ranks)}
    for m, r, t, c in zip(tab["matrix"], tab["rank"], tab["t0"], tab["cos_w"], strict=True):
        cube[ti[int(t)], int(m), ri[int(r)]] = c
    if np.isnan(cube).any():
        raise ValueError("window table is not a full (t0, matrix, rank) grid")
    return cube, t0s, ranks


def headroom(tab: dict[str, np.ndarray], tau: float = TAU) -> dict[str, Any]:
    cube, t0s, ranks = _cos_cube(tab)
    n_mat = cube.shape[1]
    allocs = feasible_allocations(n_mat)
    ri = {r: k for k, r in enumerate(ranks)}
    uniform = tuple([BUDGET_RANK] * n_mat)
    S = np.stack([np.mean([cube[:, j, ri[a[j]]] for j in range(n_mat)], axis=0) for a in allocs], axis=1)
    F = np.stack([np.sum([cube[:, j, ri[a[j]]] < tau for j in range(n_mat)], axis=0) for a in allocs], axis=1)
    u = allocs.index(uniform)
    g_cos = float(np.mean(S.max(axis=1) - S[:, u]))
    g_fail = float(np.mean(F[:, u] - F.min(axis=1)) / n_mat)
    static = int(np.argmax(S.mean(axis=0)))
    return {
        "allocations": [list(a) for a in allocs],
        "mean_cos": S.mean(axis=0).tolist(),
        "fail_frac": (F.mean(axis=0) / n_mat).tolist(),
        "G_cos": g_cos,
        "G_fail": g_fail,
        "best_static": list(allocs[static]),
        "best_static_gain_cos": float(S[:, static].mean() - S[:, u].mean()),
        "oracle_choice_counts": np.bincount(S.argmax(axis=1), minlength=len(allocs)).tolist(),
        "n_decision_points": int(len(t0s)),
        "headroom": bool(g_cos >= DELTA_COS or g_fail >= DELTA_FAIL),
    }


def label_check(tab: dict[str, np.ndarray], tau: float = TAU) -> dict[str, Any]:
    rates = {}
    for m in np.unique(tab["matrix"]):
        for r in CONTROLLER_RANKS:
            sel = (tab["matrix"] == m) & (tab["rank"] == r)
            rates[f"m{int(m)}_r{r}"] = float(np.mean(tab["cos_w"][sel] < tau))
    vals = np.array(list(rates.values()))
    degenerate = bool(np.all(vals >= 1 - DEGENERATE) or np.all(vals <= DEGENERATE))
    return {"tau": tau, "fail_rate": rates, "degenerate": degenerate}


def _design(tab: dict[str, np.ndarray], kind: str) -> np.ndarray:
    if kind == "risk":
        return np.column_stack([tab[k] for k in RISK_FEATURES])
    if kind == "residual":
        return tab["e_now"][:, None].astype(float)
    if kind == "size":
        mats = np.unique(tab["matrix"])
        dummies = [(tab["matrix"] == m).astype(float) for m in mats[1:]]
        return np.column_stack([tab["log2rho"], np.log(np.maximum(tab["gnorm"], 1e-30)), *dummies])
    raise ValueError(kind)


MODELS = ("risk", "residual", "size")


def fit_models(cal: dict[str, np.ndarray], tau: float = TAU) -> dict[str, Any]:
    y = (cal["cos_w"] < tau).astype(float)
    if y.min() == y.max():
        return {"fitted": False, "reason": "calibration labels are all one class", "base_rate": float(y.mean())}
    groups = (cal["t0"] // 128) % 5
    out: dict[str, Any] = {"fitted": True, "base_rate": float(y.mean()), "models": {}, "cv": {}}
    for kind in MODELS:
        X = _design(cal, kind)
        if X.shape[1] + 1 > 5:
            raise AssertionError("at most 5 coefficients including the intercept")
        model, cv = P0.fit_with_cv(X, y, groups)
        out["models"][kind] = model
        out["cv"][kind] = cv
    return out


def _pr(y: np.ndarray, s: np.ndarray) -> float:
    return P0.pr_auc(y, s) if 0 < y.sum() < len(y) else float("nan")


def evaluate_holdout(fit: dict[str, Any], hold: dict[str, np.ndarray], tau: float = TAU) -> dict[str, Any]:
    y = (hold["cos_w"] < tau).astype(float)
    res: dict[str, Any] = {"base_rate": float(y.mean()), "n": int(len(y))}
    if not fit.get("fitted"):
        return {**res, "evaluable": False, "reason": fit.get("reason")}
    if y.min() == y.max():
        return {**res, "evaluable": False, "reason": "hold labels are all one class"}
    scores = {k: P0.predict(fit["models"][k], _design(hold, k)) for k in MODELS}
    res["evaluable"] = True
    res["pr_auc"] = {k: _pr(y, s) for k, s in scores.items()}
    res["roc_auc"] = {k: P0.auc(y, s) for k, s in scores.items()}
    res["brier"] = {k: float(np.mean((s - y) ** 2)) for k, s in scores.items()}
    res["logloss"] = {k: P0.logloss(y, s) for k, s in scores.items()}
    t0s = np.unique(hold["t0"])
    rows = {int(t): np.flatnonzero(hold["t0"] == t) for t in t0s}
    rng = np.random.default_rng(BOOT_SEED)
    diffs = {"risk-residual": [], "risk-size": []}
    valid = 0
    for _ in range(N_BOOT):
        pick = rng.choice(t0s, size=len(t0s), replace=True)
        idx = np.concatenate([rows[int(t)] for t in pick])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        valid += 1
        pr = {k: _pr(yb, scores[k][idx]) for k in MODELS}
        diffs["risk-residual"].append(pr["risk"] - pr["residual"])
        diffs["risk-size"].append(pr["risk"] - pr["size"])
    res["boot_valid_frac"] = valid / N_BOOT
    res["diff"] = {}
    for k, v in diffs.items():
        point = res["pr_auc"]["risk"] - res["pr_auc"][k.split("-")[1]]
        lo, hi = (np.percentile(v, [2.5, 97.5]).tolist() if v else [float("nan")] * 2)
        res["diff"][k] = {"point": point, "ci95": [lo, hi]}
    ok = res["boot_valid_frac"] >= MIN_VALID_BOOT
    res["g_pred_pass"] = bool(
        ok and res["diff"]["risk-residual"]["ci95"][0] > 0 and res["diff"]["risk-size"]["ci95"][0] > 0
    )
    return res


def describe(tab: dict[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in np.unique(tab["matrix"]):
        for r in np.unique(tab["rank"]):
            sel = (tab["matrix"] == m) & (tab["rank"] == r)
            cw = tab["cos_w"][sel]
            out[f"m{int(m)}_r{int(r)}"] = {
                "cos_mean": float(cw.mean()),
                "cos_sd": float(cw.std()),
                "e_now_mean": float(tab["e_now"][sel].mean()),
                **{f"fail@{t}": float(np.mean(cw < t)) for t in TAUS_DESCRIPTIVE},
            }
    return out


def outcome(h_cal: dict, h_hold: dict, labels_hold: dict, pred: dict) -> str:
    if not (h_cal["headroom"] or h_hold["headroom"]):
        return "challenged: no allocation headroom"
    if labels_hold["degenerate"] or not pred.get("evaluable"):
        return "needs decision: label not evaluable"
    if not pred["g_pred_pass"]:
        return "challenged: risk model not better than simple"
    return "continue: forks (experiment B)"


def _json(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def analyze(cal_dirs: Sequence[str], hold_dirs: Sequence[str]) -> dict[str, Any]:
    cal = window_table(load_observer(cal_dirs))
    hold = window_table(load_observer(hold_dirs))
    h_cal, h_hold = headroom(cal), headroom(hold)
    l_cal, l_hold = label_check(cal), label_check(hold)
    fit = fit_models(cal)
    pred = evaluate_holdout(fit, hold)
    tau_bal = float(np.median(cal["cos_w"][cal["rank"] == BUDGET_RANK]))
    pred_bal = evaluate_holdout(fit_models(cal, tau_bal), hold, tau_bal)
    fit_public = {k: v for k, v in fit.items() if k != "models"}
    if fit.get("fitted"):
        fit_public["coefficients"] = {
            k: {"b": m["b"], "mu": m["mu"], "sd": m["sd"], "lam": m["lam"]} for k, m in fit["models"].items()
        }
    return _json(
        {
            "constants": {
                "TAU": TAU, "DELTA_COS": DELTA_COS, "DELTA_FAIL": DELTA_FAIL, "DEGENERATE": DEGENERATE,
                "N_BOOT": N_BOOT, "BOOT_SEED": BOOT_SEED, "CONTROLLER_RANKS": CONTROLLER_RANKS,
                "BUDGET_RANK": BUDGET_RANK, "RISK_FEATURES": RISK_FEATURES,
            },
            "headroom": {"cal": h_cal, "hold": h_hold},
            "labels": {"cal": l_cal, "hold": l_hold},
            "fit": fit_public,
            "holdout": pred,
            "outcome": outcome(h_cal, h_hold, l_hold, pred),
            "descriptive": {
                "cal": describe(cal), "hold": describe(hold),
                "balanced_tau": tau_bal, "holdout_at_balanced_tau": pred_bal,
            },
        }
    )


TRAIN_FILES = ("tokens", "offsets", "group_idx", "groups")  # what the text.train source reads (as E-3)


def check_text_train(manifest_path: str) -> str:
    """Size and SHA256 of the text.train files the run reads (the host holds only these); fingerprint."""
    from physopt.data.manifest import fingerprint, load_manifest, sha256_file, version_dir

    manifest = load_manifest(manifest_path)
    base = version_dir(manifest)
    files = manifest["result"]["domains"]["text"]["splits"]["train"]["files"]
    for name in TRAIN_FILES:
        rec = files[name]
        path = base / rec["path"]
        if path.stat().st_size != rec["bytes"] or sha256_file(path) != rec["sha256"]:
            raise SystemExit(f"text.train checksum mismatch: {path}")
    return fingerprint(manifest)


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["check-data"]:
        print("text.train ok", check_text_train(argv[1]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cal", nargs="+", required=True, help="calibration run dir(s)")
    ap.add_argument("--hold", nargs="+", required=True, help="hold run dir(s)")
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    result = analyze(a.cal, a.hold)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    h = result["headroom"]
    lines = [
        f"outcome: {result['outcome']}",
        f"headroom cal: G_cos {h['cal']['G_cos']:.5f} G_fail {h['cal']['G_fail']:.4f} -> {h['cal']['headroom']}",
        f"headroom hold: G_cos {h['hold']['G_cos']:.5f} G_fail {h['hold']['G_fail']:.4f} -> {h['hold']['headroom']}",
        f"labels degenerate: cal {result['labels']['cal']['degenerate']} hold {result['labels']['hold']['degenerate']}",
        f"holdout evaluable: {result['holdout'].get('evaluable')} g_pred_pass: {result['holdout'].get('g_pred_pass')}",
    ]
    (out / "summary.md").write_text("\n".join(f"- {x}" for x in lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
