"""Trial: locate setting-A divergence boundaries (pilot seeds 0-9, sigma 0.01, omega 0, T 5000)."""
import sys, time
import numpy as np
from multiprocessing import Pool
from physopt.p0.h08 import core as C
PS = [0.01 * 2 ** (k / 2) for k in range(14)]
def job(args):
    d, rr, p = args
    prob = C.make_problem(d, tuple(range(10)), 0.0, 0.01)
    out = C.run_a(prob, max(1, int(d * rr)), p, 0.2, 0.9, 5000)
    tau = out["tau"]
    return d, rr, p, float(np.mean(tau >= 0)), float(np.median(np.where(tau >= 0, tau, 5000)))
if __name__ == "__main__":
    jobs = [(d, rr, p) for d in [64, 256] for rr in [1/16, 1/4, 1] for p in PS]
    t0 = time.time()
    with Pool(12) as pool:
        res = pool.map(job, jobs)
    for d, rr, p, f, m in res:
        print(f"d={d} r/d={rr:.4f} p={p:.4f} q={p*rr:.4f} frac_div={f:.1f} med_tau={m:.0f}")
    print("time", time.time() - t0)
