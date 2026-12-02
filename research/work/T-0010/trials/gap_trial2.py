"""Trial 2 (not evidence; engagement only, no arm comparison): one-sided SOAP on a 4 x n quadratic
(right side identity), left curvature and noise spectra (100, 10, 1+delta, 1)/100; axes of the
curvature OR the noise rotate by `rot` rad/step (random skew, fastest plane). Transport arm, lr 1e-2.
Reports: fraction of refreshes (2nd half) with the designed pair linked, median estimated pair gap,
median in-pair basis rotation between refreshes (deg, before alignment), in-pair V heterogeneity."""
import itertools
import numpy as np
from physopt.p0.h03 import core

def haar(rng, d):
    Q, R = np.linalg.qr(rng.standard_normal((d, d))); return Q * np.sign(np.diag(R))

def expm_skew(S):
    w, V = np.linalg.eig(S); return (V @ np.diag(np.exp(w)) @ np.linalg.inv(V)).real

def run(n, delta, sigma, rot, target, beta_f=0.95, steps=4096, seed=0, lr=1e-2):
    rng = np.random.default_rng(seed)
    m = 4
    lam = np.array([100.0, 10.0, 1 + delta, 1.0]) / 100
    Uc, Un = haar(rng, m), haar(rng, m)
    S = rng.standard_normal((m, m)); S = S - S.T; S /= np.abs(np.linalg.eigvals(S)).max()
    Rstep = expm_skew(rot * S)
    Ws = rng.standard_normal((m, n)); W = np.zeros((m, n))
    Lf = np.zeros((m, m)); M = np.zeros((m, n)); V = np.zeros((m, n)); QL = np.eye(m)
    tr = core.ClusterTracker(m)
    linked, gaps, angs, cvs = [], [], [], []
    for t in range(1, steps + 1):
        HL = Uc @ np.diag(lam) @ Uc.T
        G = HL @ (W - Ws) + sigma * (Un * np.sqrt(lam)) @ rng.standard_normal((m, n))
        if target == "curv": Uc = Rstep @ Uc
        else: Un = Rstep @ Un
        M = 0.9 * M + 0.1 * G
        Lf = beta_f * Lf + (1 - beta_f) * G @ G.T
        if t % 16 == 1:
            wL, QLn = core.eigh_desc(Lf)
            if t > steps // 2:
                # in-pair rotation between consecutive refreshes (Procrustes angle inside the pair span)
                Np, Op = QLn[:, 2:], QL[:, 2:]
                Rp = Np.T @ Op
                U_, s_, Wt = np.linalg.svd(Rp); Rot = U_ @ Wt
                angs.append(np.degrees(np.arccos(np.clip(abs(np.linalg.eigvals(Rot).real).min(), -1, 1))))
            V = core.transport_diag(V, QL, QLn, np.eye(n), np.eye(n)); QL = QLn
            tr.update(wL, core.eps_lambda(Lf), t)
            if t > steps // 2:
                linked.append(bool(tr.link[2])); gaps.append(core.relative_gaps(wL, core.eps_lambda(Lf))[2])
                pair = V[2:] / (1 - 0.95 ** t); r = pair[0] / pair[1]
                cvs.append(np.median(np.abs(np.log(r))))
        Y = QL.T @ G
        V = 0.95 * V + 0.05 * Y * Y
        W = W - lr * (QL @ ((QL.T @ M / (1 - 0.9 ** t)) / (np.sqrt(V / (1 - 0.95 ** t)) + 1e-8)))
    return np.mean(linked), np.median(gaps), np.median(angs), np.median(cvs)

print("n delta sigma rot target | frac_linked med_gap med_inpair_rot_deg med_|log V2/V3|")
for n, delta, sigma, rot, target in itertools.product([4, 64, 256], [0.0, 0.01], [0.1, 1.0], [0.0, 0.002, 0.01], ["curv", "noise"]):
    if rot == 0 and target == "noise": continue
    a = np.array([run(n, delta, sigma, rot, target, seed=s) for s in range(2)])
    print(f"{n:4d} {delta:5g} {sigma:4g} {rot:5g} {target:5s} | {a[:,0].mean():.2f} {np.median(a[:,1]):.3f} {np.median(a[:,2]):5.1f} {np.median(a[:,3]):.2f}", flush=True)
