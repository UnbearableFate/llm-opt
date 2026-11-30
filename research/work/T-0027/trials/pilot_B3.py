import numpy as np, time, sys
sys.path.insert(0, '.')
from pilot import make_problem, grad_loss, range_basis
def run(d, r, K, omega, sigma, eta, beta, T, seed):
    lam, Ws = make_problem(d, 1000 + seed)
    rng_n = np.random.default_rng(seed); rng_b = np.random.default_rng(10**6 + seed)
    W = np.zeros((d, d)); Vref = np.zeros((d, d)); U = None; M = None
    cu, ce, ch, rs = (np.empty(T) for _ in range(4))
    for t in range(T):
        G, L = grad_loss(W, t, lam, Ws, omega, sigma, rng_n)
        if t % K == 0:
            Un = range_basis(G, r, rng_b); M = np.zeros((r, d)) if U is None else Un.T @ (U @ M); U = Un
        hist = U @ M
        rs[t] = np.linalg.norm(G - U @ (U.T @ G)) / np.linalg.norm(G)
        # history cosine: stored (projected) history vs full reference history, before this step's gradient
        nh, nr = np.linalg.norm(hist), np.linalg.norm(Vref)
        ch[t] = np.sum(hist * Vref) / (nh * nr) if nh > 0 and nr > 0 else 0.0
        V = (1 - beta) * G + beta * hist; M = U.T @ V
        Vref = (1 - beta) * G + beta * Vref
        cu[t] = np.sum(V * Vref) / (np.linalg.norm(V) * np.linalg.norm(Vref))
        ce[t] = np.linalg.norm(V - Vref) / np.linalg.norm(Vref)
        W = W - eta * V
    return cu, ce, ch, rs
T = 5000
print("d omega sigma rho K | upd_cos  rel_err  hist_cos  res | frac_win(upd_cos<0.8) frac_win(hist_cos<0.8)")
t0 = time.time()
for d in [64, 128]:
  for omega in [0, 1e-3]:
    for sigma in [0, 0.01, 0.1]:
      for rho in [1/16, 1/8, 1/4, 1/2]:
        for K in [32, 128]:
          r = int(d * rho)
          cu, ce, ch, rs = run(d, r, K, omega, sigma, 0.2, 0.9, T, 0)
          s = slice(512, T); nw = (T - 512) // 128
          w = lambda x: x[512:512 + nw * 128].reshape(nw, 128).mean(1)
          print(f"{d} {omega:g} {sigma:g} {rho:.4f} {K:3d} | {cu[s].mean():.3f}  {ce[s].mean():.3f}  {ch[s].mean():.3f}  {rs[s].mean():.3f} | {np.mean(w(cu)<0.8):.2f} {np.mean(w(ch)<0.8):.2f}", flush=True)
print("time", time.time() - t0)
