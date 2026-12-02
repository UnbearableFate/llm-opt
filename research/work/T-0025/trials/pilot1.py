"""Pilot 1 (trial, seeds 900-902): lr range and lambda range per cell; best-lr summary per arm."""
import sys, time, itertools
import numpy as np
from physopt.p0.h01 import sim as M

LRS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
LAMS = [10.0, 100.0, 1000.0]
runs = []
for lr in LRS:
    runs += [M.Run("fixed", 0, lr, label="F"), M.Run("sample", 0, lr, label="S")]
    for lam in LAMS:
        runs += [M.Run("fixed", lam, lr, label=f"D{lam:g}"), M.Run("sample", lam, lr, label=f"SD{lam:g}")]
labels = sorted(set(r.label for r in runs), key=lambda s: (len(s), s))
seeds = [900, 901, 902]
arrivals = sys.argv[1].split(","); omegas = [float(w) for w in sys.argv[2].split(",")]; sigmas = [float(s) for s in sys.argv[3].split(",")]
for arrival, omega, sigma in itertools.product(arrivals, omegas, sigmas):
    cell = M.Cell(omega, sigma, arrival)
    t0 = time.time(); res = M.simulate(cell, runs, seeds); dt = time.time() - t0
    lc = np.log(res["cel"]).mean(0); lf = np.log(res["fe"]).mean(0)
    out = []
    for lab in labels:
        idx = [i for i, r in enumerate(runs) if r.label == lab]
        j = idx[int(np.argmin(lc[idx]))]
        out.append(f"{lab}:{np.exp(lc[j]):.3g}@{runs[j].lr:g}(fe {np.exp(lf[j]):.3g})")
    print(f"{cell.key:28s} {dt:4.1f}s | " + "  ".join(out), flush=True)
