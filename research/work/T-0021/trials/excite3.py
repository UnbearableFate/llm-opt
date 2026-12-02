# Trial 3 (not evidence): noise-only control. kappa 10, g 0.1 (hidden effect g^2 = 0.01: no material memory),
# sigma 0.01: does Kx mem4 beat Kx DMD on x_first anyway (history averaging the observation noise)? Also Kx16.
import collections, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import excite as E, excite2 as E2
from physopt.p0.h07 import run as RUN, system as S

def job(args):
    k, g, sg, seed, n = args
    s = S.make_system(k, g)
    d = RUN.make_data(RUN.Job("main", k, g, sg, S.NY, "sqrtC", S.SYSTEM_SEED, 8, 0.0, seed, ()), s)
    O, V = E2.kicked(s, seed, sg, n, E2.KINDS["Kx"])
    out = []
    for name in ("nomem", "mem4"):
        m = E2.select5(name, O, V)
        for r in RUN.evaluate(m, d):
            if r["eval"] in ("x_first", "y_delayed", "test") and r["eps"] in ("", 1.0):
                out.append((k, g, sg, n, name, r["eval"], r["e5"]))
    for name in ("mori0", "plain4"):
        m, _, _ = RUN.build_model(name, s, d["O_tr"])
        for r in RUN.evaluate(m, d):
            if r["eval"] == "x_first" and r["eps"] == 1.0:
                out.append((k, g, sg, n, name, r["eval"], r["e5"]))
    return out

if __name__ == "__main__":
    cells = [(10.0, 0.1, 0.01, 8), (10.0, 0.1, 0.01, 32), (10.0, 0.1, 0.0, 8), (10.0, 1.0, 0.01, 16), (10.0, 0.5, 0.01, 16)]
    with Pool(8) as p:
        rows = [r for rs in p.map(job, [c + (sd,) if False else (c[0], c[1], c[2], sd, c[3]) for c in cells for sd in range(10)]) for r in rs]
    t = collections.defaultdict(list)
    for k, g, sg, n, name, ev, e5 in rows:
        t[(k, g, sg, n, name, ev)].append(e5)
    gm = lambda v: float(np.exp(np.mean(np.log(np.maximum(v, 1e-300)))))
    for (k, g, sg, n) in cells:
        a, b = np.array(t[(k, g, sg, n, "mem4", "x_first")]), np.array(t[(k, g, sg, n, "nomem", "x_first")])
        lr = np.log(a / b); m, se = lr.mean(), lr.std(ddof=1) / np.sqrt(len(lr))
        print(f"k{k:g} g{g:g} s{sg:g} n{n}: x_first mem4 {gm(a):.3g} nomem {gm(b):.3g} ratio {np.exp(m):.3f} "
              f"[{np.exp(m - 2.262 * se):.3f}, {np.exp(m + 2.262 * se):.3f}]  mori0 {gm(t[(k, g, sg, n, 'mori0', 'x_first')]):.3g} "
              f"plain4 {gm(t[(k, g, sg, n, 'plain4', 'x_first')]):.3g} | y_delayed mem4 {gm(t[(k, g, sg, n, 'mem4', 'y_delayed')]):.3g} "
              f"nomem {gm(t[(k, g, sg, n, 'nomem', 'y_delayed')]):.3g} | test mem4 {gm(t[(k, g, sg, n, 'mem4', 'test')]):.3g}")
