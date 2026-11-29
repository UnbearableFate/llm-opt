# Trial (not evidence): does making the lag-ridge closure identifiable off the slow manifold fix the E-0006
# response failure? Test data = the parent's exact main-grid test set (run.make_data); only the TRAINING data or
# the closure structure changes. Routes: U (parent data), K (kicked training trajectories), P (process noise,
# 8/32/128 trajectories), S (EMA-structured kernel on U data). lambda by leave-one-trajectory-out one-step MSE.
import itertools, sys
from multiprocessing import Pool
import numpy as np
from physopt.p0.h07 import predictors as P, run as RUN, system as S
NX = S.NX
LAMS = (1e-6, 1e-4, 1e-2, 1.0)
KT = (20, 30)
CELLS = [(k, g, s) for k in (10.0, 100.0) for g in (0.5, 1.0) for s in (0.0, 0.01)]
EVALS = ("test", "x_first", "x_delayed", "y_first", "y_delayed")

def rng(seed, *s):
    return np.random.default_rng([seed, *s])

def kicked_train(s, seed, sigma, n_tr=8):
    z0 = RUN._rng(seed, 1, s.ny).standard_normal((RUN.N_TRAIN_BIG, s.n))[:n_tr]
    r = rng(seed, 21, s.ny)
    Z = np.empty((n_tr, RUN.STEPS + 1, s.n)); Z[:, 0] = z0
    valid = np.ones((n_tr, RUN.STEPS + 1), bool)  # valid[j, n]: transition n -> n+1 is dynamics
    for j in range(n_tr):
        kinds = ("x", "y") if j % 2 == 0 else ("y", "x")
        sched = dict(zip(KT, kinds))
        for t in range(RUN.STEPS):
            Z[j, t + 1] = Z[j, t] @ s.Phi.T
            if t + 1 in sched:
                kind = sched[t + 1]
                d = r.standard_normal(NX if kind == "x" else s.ny)
                Z[j, t + 1] += S.kick_vector(s, kind, Z[j, t + 1, :NX], 1.0, d)
                if kind == "x":
                    valid[j, t] = False  # the observed jump into t+1 is the exogenous kick, not dynamics
    e = RUN._rng(seed, 3, s.ny).standard_normal((RUN.N_TRAIN_BIG, RUN.STEPS + 1, NX))[:n_tr]
    return S.observe(Z[..., :NX], sigma, e), valid

def procnoise_train(s, seed, sigma, n_tr, nu=0.05):
    z0 = rng(seed, 31, s.ny).standard_normal((n_tr, s.n))
    L = S.process_noise_chol(s, nu)
    xi = rng(seed, 32, s.ny).standard_normal((n_tr, RUN.STEPS, s.n)) @ L.T
    Z = S.simulate(s, z0, RUN.STEPS, xi)
    e = rng(seed, 33, s.ny).standard_normal((n_tr, RUN.STEPS + 1, NX))
    return S.observe(Z[..., :NX], sigma, e), np.ones((n_tr, RUN.STEPS + 1), bool)

class EMA:
    """Structured kernel: u_hat = b + A x_n + sum_j W_j sum_{l<L} rho_j^l u_{n-l} (fixed decays)."""
    RHOS = (np.exp(-1.0), np.exp(-3.0)); L = 8
    need = L + 1
    name = "ema"
    @staticmethod
    def feats(win):
        x = win[..., -1, :]; u = np.diff(win, axis=-2)[..., ::-1, :]
        out = [x]
        for rho in EMA.RHOS:
            w = rho ** np.arange(EMA.L)
            out.append(np.einsum("...lj,l->...j", u, w))
        return np.concatenate(out, -1)

class Fit:
    def __init__(self, name, need, feats, W, b, mu, sd, lam):
        self.name, self.need, self._f, self.W, self.b, self.mu, self.sd, self.lam = name, need, feats, W, b, mu, sd, lam
    def predict_next(self, hist):
        phi = self._f(hist[:, -self.need:])
        return hist[:, -1] + self.b + ((phi - self.mu) / self.sd) @ self.W

def windows(obs, valid, need, lo=P.FIT_LO, hi=P.FIT_HI):
    W, Y, J = [], [], []
    for j in range(obs.shape[0]):
        for n in range(lo, hi):
            if valid[j, n] and n - need + 1 >= 0:
                W.append(obs[j, n - need + 1 : n + 1]); Y.append(obs[j, n + 1] - obs[j, n]); J.append(j)
    return np.array(W), np.array(Y), np.array(J)

def feat_fn(name):
    if name == "ema":
        return EMA.need, EMA.feats
    sp = P.ridge_spec(name)
    if sp.kind == "rf":
        rW = P.rf_weights()
        return 1, ("rf", rW)
    return sp.need, (lambda win, h=sp.h: P.lag_features(win, h))

def fit(name, win, Y, lam):
    need, f = feat_fn(name)
    if isinstance(f, tuple):  # rf: standardize the random features on the fit window
        rW = f[1]; a = win[:, -1] @ rW.T; amu, asd = a.mean(0), P._safe_sd(a.std(0))
        f = lambda w, rW=rW, amu=amu, asd=asd: np.concatenate([w[..., -1, :], np.tanh((w[..., -1, :] @ rW.T - amu) / asd)], -1)
    X = f(win[:, -need:]); mu, sd = X.mean(0), P._safe_sd(X.std(0)); Z = (X - mu) / sd
    ym = Y.mean(0); G = Z.T @ Z; l = lam * float(np.mean(np.diag(G)))
    W = np.linalg.solve(G + l * np.eye(G.shape[0]), Z.T @ (Y - ym))
    return Fit(name, need, f, W, ym, mu, sd, lam)

def select(name, obs, valid):
    need = feat_fn(name)[0]
    win, Y, J = windows(obs, valid, max(need, 1))
    sc = {}
    for lam in LAMS:
        se = 0.0
        for j in np.unique(J):
            m = fit(name, win[J != j], Y[J != j], lam)
            pred = m.predict_next(win[J == j]) - win[J == j][:, -1]
            se += float(np.sum((pred - Y[J == j]) ** 2))
        sc[lam] = se
    best = min(LAMS, key=lambda l: (sc[l], -l))
    return fit(name, win, Y, best)

def job(args):
    k, g, sg, seed = args
    s = S.make_system(k, g)
    jb = RUN.Job("main", k, g, sg, S.NY, "sqrtC", S.SYSTEM_SEED, 8, 0.0, seed, ())
    d = RUN.make_data(jb, s)
    trains = {"U": (d["O_tr"], np.ones(d["O_tr"].shape[:2], bool)), "K": kicked_train(s, seed, sg)}
    for n in (8, 32, 128):
        trains[f"P{n}"] = procnoise_train(s, seed, sg, n)
    out = []
    for route, (O, V) in trains.items():
        names = ("nomem", "mem4", "rf") + (("ema",) if route == "U" else ())
        for name in names:
            m = select(name, O, V)
            for r in RUN.evaluate(m, d):
                if r["eval"] in EVALS and r["eps"] in ("", 1.0):
                    out.append((k, g, sg, seed, route, name, r["eval"], r["e5"], m.lam))
    # parent-identical U fit (5-step CV), for reproduction
    for name in ("nomem", "mem4"):
        m, _, _ = RUN.build_model(name, s, d["O_tr"])
        for r in RUN.evaluate(m, d):
            if r["eval"] in EVALS and r["eps"] in ("", 1.0):
                out.append((k, g, sg, seed, "Upar", name, r["eval"], r["e5"], m.lam_rel))
    for name in ("mori0", "plain4"):
        m, _, _ = RUN.build_model(name, s, d["O_tr"])
        for r in RUN.evaluate(m, d):
            if r["eval"] in EVALS and r["eps"] in ("", 1.0):
                out.append((k, g, sg, seed, "ana", name, r["eval"], r["e5"], np.nan))
    return out

if __name__ == "__main__":
    tasks = [(k, g, s, seed) for (k, g, s) in CELLS for seed in range(10)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        rows = [r for rs in p.map(job, tasks) for r in rs]
    import collections
    tab = collections.defaultdict(list); lams = collections.defaultdict(list)
    for k, g, sg, seed, route, name, ev, e5, lam in rows:
        tab[(k, g, sg, route, name, ev)].append(e5); lams[(k, g, sg, route, name)].append(lam)
    gm = lambda v: float(np.exp(np.mean(np.log(np.maximum(v, 1e-300)))))
    routes = [("Upar", "nomem"), ("Upar", "mem4"), ("U", "nomem"), ("U", "mem4"), ("U", "rf"), ("U", "ema"),
              ("K", "nomem"), ("K", "mem4"), ("K", "rf"), ("P8", "nomem"), ("P8", "mem4"), ("P32", "nomem"),
              ("P32", "mem4"), ("P128", "nomem"), ("P128", "mem4"), ("P128", "rf"), ("ana", "mori0"), ("ana", "plain4")]
    for ev in EVALS:
        print(f"\n## {ev} (gm over 10 seeds, D5/R5)")
        print("cell".ljust(14) + "".join(f"{r}/{n}"[:11].rjust(12) for r, n in routes))
        for (k, g, sg) in CELLS:
            print(f"k{k:g}_g{g:g}_s{sg:g}".ljust(14) + "".join(f"{gm(tab[(k, g, sg, r, n, ev)]):12.3g}" for r, n in routes))
    print("\n## mem4/nomem same-route paired gm ratio on x_first, y_delayed, test")
    for (k, g, sg) in CELLS:
        line = f"k{k:g}_g{g:g}_s{sg:g}".ljust(14)
        for rt in ("U", "K", "P8", "P32", "P128"):
            for ev in ("x_first", "y_delayed", "test"):
                a = np.array(tab[(k, g, sg, rt, "mem4", ev)]); b = np.array(tab[(k, g, sg, rt, "nomem", ev)])
                line += f" {rt}:{ev[:3]} {gm(a / b):.2f}"
        print(line)
    print("\n## chosen lambda (counts) per route/model")
    for (k, g, sg) in CELLS:
        print(f"k{k:g}_g{g:g}_s{sg:g}", {f"{r}/{n}": dict(collections.Counter(lams[(k, g, sg, r, n)]))
              for r, n in routes if r != "ana" and n in ("mem4", "ema")})
