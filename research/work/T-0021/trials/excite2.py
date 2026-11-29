# Trial 2 (not evidence): kick type in the training data and the lambda criterion. Same test set as excite.py.
# Kx = x-kicks only at t 20, 30; Ky = y-kicks only; Kxy = alternating (as excite.py). CV: "1s" = one-step
# leave-one-trajectory-out MSE; "5s" = 5-step free roll vs held-out observations at launches 20, 24, 30, 34
# (no kick inside any horizon). n = number of training trajectories.
import collections, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import excite as E
from physopt.p0.h07 import predictors as P, run as RUN, system as S
NX = S.NX
CV_LAUNCHES = (20, 24, 30, 34)

def kicked(s, seed, sigma, n_tr, kinds_fn):
    z0 = RUN._rng(seed, 1, s.ny).standard_normal((max(n_tr, RUN.N_TRAIN_BIG), s.n))[:n_tr] if n_tr <= 32 else \
        E.rng(seed, 41, s.ny).standard_normal((n_tr, s.n))
    r = E.rng(seed, 21, s.ny)
    Z = np.empty((n_tr, RUN.STEPS + 1, s.n)); Z[:, 0] = z0
    valid = np.ones((n_tr, RUN.STEPS + 1), bool)
    for j in range(n_tr):
        sched = dict(zip(E.KT, kinds_fn(j)))
        for t in range(RUN.STEPS):
            Z[j, t + 1] = Z[j, t] @ s.Phi.T
            if t + 1 in sched:
                kind = sched[t + 1]
                d = r.standard_normal(NX if kind == "x" else s.ny)
                Z[j, t + 1] += S.kick_vector(s, kind, Z[j, t + 1, :NX], 1.0, d)
                if kind == "x":
                    valid[j, t] = False
    e = E.rng(seed, 3, s.ny, n_tr).standard_normal((n_tr, RUN.STEPS + 1, NX))
    return S.observe(Z[..., :NX], sigma, e), valid

def select5(name, obs, valid):
    need = E.feat_fn(name)[0]
    sc = {}
    for lam in E.LAMS:
        logs = []
        for j in range(obs.shape[0]):
            keep = np.arange(obs.shape[0]) != j
            win, Y, _ = E.windows(obs[keep], valid[keep], max(need, 1))
            m = E.fit(name, win, Y, lam)
            held = obs[j:j + 1]
            for t in CV_LAUNCHES:
                pred = P.free_roll(m, held, t, 5)[:, -1]
                e = P.rel_err(pred, held[:, t + 5], held[:, t])
                logs.append(np.log(np.maximum(e, 1e-300)) if np.all(np.isfinite(e)) else np.inf)
        sc[lam] = float(np.mean(logs))
    best = min(E.LAMS, key=lambda l: (sc[l], -l))
    win, Y, _ = E.windows(obs, valid, max(need, 1))
    return E.fit(name, win, Y, best)

KINDS = {"Kx": lambda j: ("x", "x"), "Ky": lambda j: ("y", "y"),
         "Kxy": lambda j: ("x", "y") if j % 2 == 0 else ("y", "x")}
ROUTES = [("Kx", 8), ("Kx", 32), ("Ky", 8), ("Kxy", 8), ("Kxy", 32)]

def job(args):
    k, g, sg, seed = args
    s = S.make_system(k, g)
    jb = RUN.Job("main", k, g, sg, S.NY, "sqrtC", S.SYSTEM_SEED, 8, 0.0, seed, ())
    d = RUN.make_data(jb, s)
    out = []
    for kind, n in ROUTES:
        O, V = kicked(s, seed, sg, n, KINDS[kind])
        for cv, sel in (("1s", E.select), ("5s", select5)):
            for name in ("nomem", "mem4", "rf"):
                m = sel(name, O, V)
                for r in RUN.evaluate(m, d):
                    if r["eval"] in E.EVALS and r["eps"] in ("", 1.0):
                        out.append((k, g, sg, seed, f"{kind}{n}{cv}", name, r["eval"], r["e5"], m.lam))
    return out

if __name__ == "__main__":
    tasks = [(k, g, s, seed) for (k, g, s) in E.CELLS for seed in range(10)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        rows = [r for rs in p.map(job, tasks) for r in rs]
    tab = collections.defaultdict(list); lams = collections.defaultdict(list)
    for k, g, sg, seed, route, name, ev, e5, lam in rows:
        tab[(k, g, sg, route, name, ev)].append(e5)
        if ev == "test": lams[(k, g, sg, route, name)].append(lam)
    gm = lambda v: float(np.exp(np.mean(np.log(np.maximum(v, 1e-300)))))
    rts = [f"{kd}{n}{cv}" for kd, n in ROUTES for cv in ("1s", "5s")]
    for ev in E.EVALS:
        print(f"\n## {ev}: mem4 | nomem | rf  (gm over 10 seeds)")
        print("cell".ljust(15) + "".join(rt.rjust(21) for rt in rts))
        for (k, g, sg) in E.CELLS:
            print(f"k{k:g}_g{g:g}_s{sg:g}".ljust(15) + "".join(
                ("%.3g|%.3g|%.3g" % tuple(gm(tab[(k, g, sg, rt, nm, ev)]) for nm in ("mem4", "nomem", "rf"))).rjust(21)
                for rt in rts))
    print("\n## mem4 lambda counts")
    for (k, g, sg) in E.CELLS:
        print(f"k{k:g}_g{g:g}_s{sg:g}", {rt: dict(collections.Counter(lams[(k, g, sg, rt, "mem4")])) for rt in rts})
