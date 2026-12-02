"""H08-P1 screen analysis (T-0039 trial, not evidence).

Reads the observer arrays of one screen run and prints / writes:
  1. mean shadow cosine per rank and matrix by training phase, and window failure rates at several
     thresholds (is the 0.8 label non-degenerate?);
  2. label noise near the threshold: within-window SD of the per-step cosine, the SD of adjacent-window
     differences of cos_w, the share of windows within +-0.02 of each threshold, label flip rate;
  3. feature informativeness: single-feature ROC-AUC for fail at the threshold, and grouped-CV AUC of the
     4-feature P0-form logistic vs e_now alone (exploratory, in-sample run);
  4. allocation headroom: for the budget-feasible allocations {(16,16,16), perms of (8,8,32)}, the
     window-mean cosine and failure count of fixed 16, the best static allocation (in hindsight) and the
     per-window oracle. Shadows run at a fixed rank, so the oracle ignores lost history: an upper bound.

usage: python screen_analysis.py RUN_DIR [RUN_DIR ...] --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from physopt.optim.h08_windows import load_observer, window_table
from physopt.p0.h08 import analysis as A

THRESHOLDS = (0.6, 0.7, 0.75, 0.8, 0.85, 0.9)
ALLOCS = [(16, 16, 16), (8, 8, 32), (8, 32, 8), (32, 8, 8)]
FEATS = ("e_now", "e_4", "dsk", "log2rho")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.8)
    a = ap.parse_args()
    obs = load_observer(a.runs)
    f = obs.fields
    T = len(obs.steps)
    out: dict = {"steps": [int(obs.steps[0]), int(obs.steps[-1])], "matrices": obs.matrices, "ranks": obs.ranks}

    # 1. per-step cosine by phase
    cos = f["cos"]  # [T, M, R]
    phases = [(0, 512), (512, T // 2), (T // 2, T)]
    out["cos_by_phase"] = {
        f"{lo}-{hi}": {
            obs.matrices[j]: {str(r): float(np.nanmean(cos[lo:hi, j, k])) for k, r in enumerate(obs.ranks)}
            for j in range(len(obs.matrices))
        }
        for lo, hi in phases
    }
    tab = window_table(obs)
    n_t0 = len(np.unique(tab["t0"]))
    out["n_decision_points"] = n_t0
    fail_rates = {}
    for thr in THRESHOLDS:
        fail_rates[str(thr)] = {
            f"{obs.matrices[j]}|r{r}": float(np.mean(tab["cos_w"][(tab["matrix"] == j) & (tab["rank"] == r)] < thr))
            for j in range(len(obs.matrices))
            for r in obs.ranks
        }
    out["fail_rate"] = fail_rates

    # 2. noise
    within_sd, adj_sd, near, flips = {}, {}, {}, {}
    t0s = np.unique(tab["t0"])
    off = int(obs.steps[0])
    for j in range(len(obs.matrices)):
        for k, r in enumerate(obs.ranks):
            key = f"{obs.matrices[j]}|r{r}"
            sds = [np.std(cos[t - off : t + 128 - off, j, k]) for t in t0s]
            within_sd[key] = float(np.mean(sds))
            cw = tab["cos_w"][(tab["matrix"] == j) & (tab["rank"] == r)]
            adj_sd[key] = float(np.std(np.diff(cw)) / np.sqrt(2)) if len(cw) > 2 else float("nan")
            near[key] = {str(thr): float(np.mean(np.abs(cw - thr) < 0.02)) for thr in THRESHOLDS}
            lab = cw < a.thr
            flips[key] = float(np.mean(lab[1:] != lab[:-1])) if len(lab) > 2 else float("nan")
    out["noise"] = {"within_window_sd": within_sd, "adjacent_diff_sd": adj_sd, "near_thr_share": near,
                    f"label_flip_rate@{a.thr}": flips}

    # 3. features
    y = (tab["cos_w"] < a.thr).astype(float)
    out["base_rate"] = float(y.mean())
    feats_auc = {}
    for name in FEATS + ("gnorm",):
        x = tab[name]
        feats_auc[name] = A.auc(y, x) if 0 < y.mean() < 1 else float("nan")
    out["single_feature_auc"] = feats_auc
    if 0 < y.mean() < 1:
        groups = (tab["t0"] // 128) % 5  # time blocks as CV groups (exploratory)
        X4 = np.column_stack([tab[k] for k in FEATS])
        m4, cv4 = A.fit_with_cv(X4, y, groups)
        m1, cv1 = A.fit_with_cv(tab["e_now"][:, None], y, groups)
        out["cv"] = {"four_feature": cv4, "e_now_only": cv1,
                     "pr_auc_in_sample": {"four_feature": A.pr_auc(y, A.predict(m4, X4)),
                                          "e_now_only": A.pr_auc(y, A.predict(m1, tab["e_now"][:, None]))}}
    # 4. allocation headroom
    M = len(obs.matrices)
    cw = np.zeros((len(t0s), M, len(obs.ranks)))
    for j in range(M):
        for k, r in enumerate(obs.ranks):
            cw[:, j, k] = tab["cos_w"][(tab["matrix"] == j) & (tab["rank"] == r)]
    ridx = {r: k for k, r in enumerate(obs.ranks)}
    score = np.stack([np.mean([cw[:, j, ridx[al[j]]] for j in range(M)], axis=0) for al in ALLOCS], axis=1)
    fails = np.stack([np.sum([cw[:, j, ridx[al[j]]] < a.thr for j in range(M)], axis=0) for al in ALLOCS], axis=1)
    best_static = int(np.argmax(score.mean(0)))
    out["allocation"] = {
        "allocs": [list(x) for x in ALLOCS],
        "mean_cos": score.mean(0).tolist(),
        "fail_frac": (fails.mean(0) / M).tolist(),
        "fixed16_mean_cos": float(score[:, 0].mean()),
        "best_static": list(ALLOCS[best_static]),
        "best_static_gain_cos": float(score[:, best_static].mean() - score[:, 0].mean()),
        "oracle_gain_cos": float(score.max(1).mean() - score[:, 0].mean()),
        "oracle_gain_fail_frac": float((fails[:, 0] - fails.min(1)).mean() / M),
        "oracle_choice_counts": np.bincount(score.argmax(1), minlength=len(ALLOCS)).tolist(),
        "full_vs_r16_gap": float(1 - score[:, 0].mean()),
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    json.dump(out, sys.stdout, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
