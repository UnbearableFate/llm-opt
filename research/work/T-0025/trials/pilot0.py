"""Pilot 0 (trial, seeds 900-902): scale check of the four clocks before the grids are fixed."""
import sys, time
import numpy as np
from physopt.p0.h01 import sim as M

LRS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
LAMS = [10.0, 100.0]
runs = []
for lr in LRS:
    runs += [M.Run("fixed", 0, lr, label=f"F lr{lr:g}"), M.Run("sample", 0, lr, label=f"S lr{lr:g}")]
    for lam in LAMS:
        runs += [M.Run("fixed", lam, lr, label=f"D{lam:g} lr{lr:g}"), M.Run("sample", lam, lr, label=f"SD{lam:g} lr{lr:g}")]
seeds = [900, 901, 902]
for arrival in sys.argv[1].split(","):
    for omega in (0.0, 0.01):
        cell = M.Cell(omega, 0.1, arrival)
        t0 = time.time()
        res = M.simulate(cell, runs, seeds)
        dt = time.time() - t0
        cel = np.exp(np.log(res["cel"]).mean(0)); fe = np.exp(np.log(res["fe"]).mean(0))
        print(f"== {cell.key}  {dt:.1f}s  D_mean={res['d_mean'].mean():.3g} clip={res['clip_frac'].mean():.3f}")
        for i, rn in enumerate(runs):
            print(f"  {rn.label:16s} cel={cel[i]:.4g} fe={fe[i]:.4g} upd={res['upd_rms'][:, i].mean():.3g} r={res['r_mean'][:, i].mean():.3f}")
