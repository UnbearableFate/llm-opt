"""Pilot (trial, not evidence) for H-0030: quick look at settings A and B at small d.

Rotating quadratic: H_t = R_t diag(lam) R_t^T, W*_t = R_t W*_0, R_t = block-diag 2x2 rotations by omega*t over
coordinate pairs (lam assigned by a fixed random permutation, so pairs mix unequal curvatures).
G_t = H_t (W_t - W*_t) + N_t, N_t columns with norm sigma. Loss per column = 0.5 tr(E^T H E)/d.
"""
import numpy as np, sys, json, time

def make_problem(d, seed):
    rng = np.random.default_rng(seed)
    lam = np.geomspace(0.01, 1.0, d)[rng.permutation(d)]
    Ws = rng.standard_normal((d, d)); Ws /= np.linalg.norm(Ws, axis=0, keepdims=True)
    return lam, Ws

def rot(X, ang, inv=False):
    c, s = np.cos(ang), np.sin(ang)
    if inv: s = -s
    Y = X.copy()
    Y[0::2] = c * X[0::2] - s * X[1::2]
    Y[1::2] = s * X[0::2] + c * X[1::2]
    return Y

def grad_loss(W, t, lam, Ws, omega, sigma, rng):
    d = W.shape[0]
    Erot = rot(W, omega * t, inv=True) - Ws          # R^T E
    HE = rot(lam[:, None] * Erot, omega * t)          # R diag R^T E
    loss = 0.5 * np.sum(Erot * (lam[:, None] * Erot)) / d
    if sigma > 0:
        HE = HE + rng.standard_normal((d, d)) * (sigma / np.sqrt(d))
    return HE, loss

def range_basis(G, r, rng, over=8):
    d = G.shape[0]
    k = min(r + over, d)
    Om = rng.standard_normal((G.shape[1], k))
    Q, _ = np.linalg.qr(G @ Om)
    Ub, _, _ = np.linalg.svd(Q.T @ G, full_matrices=False)
    return Q @ Ub[:, :r]

def run_B(d, r, K, omega, sigma, eta, beta, T, seed, alloc=None):
    lam, Ws = make_problem(d, 1000 + seed)
    rng_n = np.random.default_rng(seed); rng_b = np.random.default_rng(10**6 + seed)
    W = np.zeros((d, d)); Vref = np.zeros((d, d))
    U = None; M = None; V = np.zeros((d, d))
    out = dict(loss=np.empty(T), cos=np.empty(T), res=np.empty(T))
    for t in range(T):
        G, L = grad_loss(W, t, lam, Ws, omega, sigma, rng_n)
        out['loss'][t] = L
        if r >= d:
            V = (1 - beta) * G + beta * V
            res = 0.0
        elif r == 0:
            V = (1 - beta) * G
            res = 1.0
        else:
            if t % K == 0:
                Un = range_basis(G, r, rng_b)
                M = np.zeros((r, d)) if U is None else Un.T @ (U @ M)
                U = Un
            P = U.T @ G
            res = np.linalg.norm(G - U @ P) / (np.linalg.norm(G) + 1e-30)
            V = (1 - beta) * G + beta * (U @ M)
            M = U.T @ V
        Vref = (1 - beta) * G + beta * Vref
        out['cos'][t] = np.sum(V * Vref) / (np.linalg.norm(V) * np.linalg.norm(Vref) + 1e-30)
        out['res'][t] = res
        W = W - eta * V
    return out

def run_A(d, r, p, omega, sigma, eta, beta, T, seed):
    lam, Ws = make_problem(d, 1000 + seed)
    rng_n = np.random.default_rng(seed); rng_s = np.random.default_rng(2 * 10**6 + seed)
    W = np.zeros((d, d)); V = np.zeros((d, d))
    loss = np.empty(T)
    for t in range(T):
        G, L = grad_loss(W, t, lam, Ws, omega, sigma, rng_n)
        loss[t] = L
        if not np.isfinite(L) or L > 1e12:
            loss[t:] = np.inf; break
        if p >= 1 and r >= d:
            Gt = G
        elif rng_s.random() < p:
            S, _ = np.linalg.qr(rng_s.standard_normal((d, r)))   # d x r, S^T has orthonormal rows
            Gt = (d / (p * r)) * (S @ (S.T @ G))
        else:
            Gt = 0.0
        V = (1 - beta) * Gt + beta * V
        W = W - eta * V
    return loss
