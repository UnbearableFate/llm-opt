"""Trial (not evidence): how often does the gap rule link the designed near-degenerate pair when
the left factor is estimated online from gradients of a noisy quadratic? Transport arm, lr 1e-2."""
import sys, itertools
import numpy as np
from physopt.p0.h03 import core

def haar(rng, d):
    Q, R = np.linalg.qr(rng.standard_normal((d, d))); return Q * np.sign(np.diag(R))

def expm_skew(S):
    w, V = np.linalg.eig(S); return (V @ np.diag(np.exp(w)) @ np.linalg.inv(V)).real

def run(n, delta, sigma, rot, beta_f, steps=2048, seed=0, lr=1e-2):
    rng = np.random.default_rng(seed)
    m = 4
    lam = np.array([100.0, 10.0, 1 + delta, 1.0])
    mu = np.geomspace(30, 1, n)
    UL, UR = haar(rng, m), haar(rng, n)
    S = rng.standard_normal((m, m)); S = S - S.T; S /= np.abs(np.linalg.eigvals(S)).max()
    Rstep = expm_skew(rot * S)
    Ws = rng.standard_normal((m, n)); W = np.zeros((m, n))
    Lf = np.zeros((m, m)); Rf = np.zeros((n, n)); M = np.zeros((m, n)); V = np.zeros((m, n))
    QL, QR = np.eye(m), np.eye(n)
    tr = core.ClusterTracker(m)
    linked, gaps = [], []
    sqlam, sqmu = np.sqrt(lam), np.sqrt(mu)
    for t in range(1, steps + 1):
        HL = UL @ np.diag(lam) @ UL.T; HR = UR @ np.diag(mu) @ UR.T
        G = HL @ (W - Ws) @ HR / 100.0
        G = G + sigma * (UL * sqlam) @ rng.standard_normal((m, n)) @ (UR * sqmu).T / 10.0
        UL = Rstep @ UL
        M = 0.9 * M + 0.1 * G
        Lf = beta_f * Lf + (1 - beta_f) * G @ G.T; Rf = beta_f * Rf + (1 - beta_f) * G.T @ G
        if t % 16 == 1:
            wL, QLn = core.eigh_desc(Lf); _, QRn = core.eigh_desc(Rf)
            V = core.transport_diag(V, QL, QLn, QR, QRn); QL, QR = QLn, QRn
            tr.update(wL, core.eps_lambda(Lf), t)
            if t > steps // 2:
                linked.append(bool(tr.link[2])); gaps.append(core.relative_gaps(wL, core.eps_lambda(Lf))[2])
        Y = QL.T @ G @ QR
        V = 0.95 * V + 0.05 * Y * Y
        mh = M / (1 - 0.9 ** t); vh = V / (1 - 0.95 ** t)
        W = W - lr * core.soap_direction(mh, QL, QR, vh)
    loss = 0.5 * np.trace((W - Ws).T @ HL @ (W - Ws) @ HR) / 100
    return np.mean(linked), np.median(gaps), loss, tr.n_merges, tr.n_splits

print("n delta sigma rot beta_f | frac_linked median_gap23 final_loss merges splits")
for n, delta, sigma, rot, bf in itertools.product([4, 64, 256], [0.0, 0.01], [0.1, 1.0], [0.0, 0.01], [0.95, 0.99]):
    r = [run(n, delta, sigma, rot, bf, seed=s) for s in range(3)]
    a = np.array(r)
    print(f"{n:4d} {delta:5g} {sigma:4g} {rot:5g} {bf:5g} | {a[:,0].mean():.2f} {np.median(a[:,1]):.3f} {np.median(a[:,2]):.3g} {a[:,3].mean():.1f} {a[:,4].mean():.1f}", flush=True)
