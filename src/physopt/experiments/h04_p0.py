"""H04-P0 (H-0014): learned low-rank antisymmetric cross-block coupling on two-block quadratics.

Source: docs/start/H04_nonreciprocal_flow.md section 2 (algorithm) and section 3 P0; plan research/work/T-0015/plan.md.

System (P = I, fixed preconditioner; float64, 20 instances of a cell run in lockstep):

    L(theta) = theta^T H theta / 2,   g_t = H theta_t + sigma xi_t      (xi_t shared by all arms of a cell)
    m_{t+1} = beta m_t + (1 - beta) g_t,   delta_base = -eta m_{t+1}
    delta_rot = -eta D A_C D^T g_t,  A_C = [[0, C], [-C^T, 0]],  ||delta_rot|| <= ROT_CAP ||delta_base||

    H = O diag(lambda) O^T, lambda_k = kappa^{-k/(d-1)} (log-uniform, lambda_max = 1) randomly placed on the d
    eigen-slots; O = blockdiag(O1, O2) G(phi), O1/O2 Haar on the two halves of theta, G(phi) rotates slot i with
    slot h + i by phi (cross-block angle: 0 = block-diagonal H, pi/4 = every eigenvector equally in both blocks).

Coupled arms follow the identify-control cycle of section 2 (warm-up 256 steps; basis D = blockdiag(Q1, Q2) from the
top-r singular directions of each block's last 128 displacements; identification W = 256 r steps with C = 0,
then a control segment of W steps with C fixed; then a new basis):
    est    R fitted by ridge regression from paired probes +-eps D q_j every 32 steps (6r fit, 2r held out)
    exact  R = D^T H D (exact response; no probes)
    rand   C random with the Frobenius norm of the est arm's C, active in the cycles where est accepted C
    rms    no coupling; step size eta * ||delta_base + delta_rot|| / ||delta_base|| of the est run, step by step
    mom_b  no coupling, base momentum beta in BETAS (mom_b0.9 is the uncoupled base "none")
    est_bstar  est on the per-cell best momentum beta* (secondary)

CLI:  python -m physopt.experiments.h04_p0 run --part det|noise --out OUT [--workers N]
      python -m physopt.experiments.h04_p0 summarize --out OUT
      python -m physopt.experiments.h04_p0 pilot ...            (dev instances; a trial, not evidence)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- grid and fixed constants (protected)
DIMS = (2, 16, 64, 128)
KAPPAS = (10.0, 100.0, 1000.0, 10000.0)
PHIS = (0.0, math.pi / 8, math.pi / 4)
PHI_LABELS = ("0", "pi/8", "pi/4")
ETAS = (0.05, 0.2, 0.5, 1.0)  # eta * lambda_max with lambda_max = 1
SIGMAS = (0.0, 1e-3, 1e-2)
NOISE_DIMS = (16, 64)
NOISE_PHIS = (0, 2)  # indices into PHIS: 0 and pi/4
NOISE_ETAS = (1, 3)  # indices into ETAS: 0.2 and 1.0
N_INST = 20
EVIDENCE_FIRST = 0  # evidence instances 0..19
DEV_FIRST = 1000  # calibration instances 1000..1019 (pilot only)
T_MAX = 5000
TARGET = 1e-3  # L / L0
P_STAR = -math.log(TARGET)  # progress -ln(L/L0) at the target
DIVERGE = 1e30  # L / L0 above which (or non-finite) a run counts as diverged and stops
FREEZE = (
    1e-30  # L / L0 below which an instance stops moving (float64 headroom; far below the target)
)
BETAS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99)
BETA_BASE = 0.9
SEED_TAG = 0x4804
INIT = (
    "equal"  # theta0 = O diag(lambda^{-1/2}) z: every eigenmode starts with the same expected loss
)

# section 2 algorithm (P0 values; calibrated on dev instances, then frozen)
RANK = 2  # r for d >= 16; d = 2 has one coordinate per block, r = 1
WARMUP = 256
DISP_WINDOW = 128
PROBE_EVERY = 32
W_PER_RANK = 256  # identification length W = 256 r, control segment the same length
STATE_EVERY = 8  # calibration states (s, b) recorded every 8 steps of the identification segment
STATE_VAL_FRAC = 0.25  # last quarter of the states validates the controller
PERT_FRAC = 0.1  # probe eps = 0.1 x mean ||delta|| over the last 32 steps
VAL_ERR_MAX = 0.25
COND_MAX = 1e4
NEG_FRAC_MAX = 0.1
LAMBDA_R_FRAC = 1e-3
MU_FRAC = 1e-3
GAMMA_FRAC = 0.01
HORIZON = None  # model horizon in steps (power of two); None = W, the length of the control segment C is held
PGD_ITERS = 20
N_RESTARTS = 4
IMPROVE_MIN = 0.05
AMP_MAX = 1.2
# c_max calibrated on dev instances 1000-1019 (pass cells of 24: c_max 2 -> 9, 5 -> 15, 20 -> 11)
C_MAX = 5.0
ROT_CAP = 1e9  # no relative cap (the section-2 value 0.25 is the est_doc arm)

# decision rule (H-0014; plan.md section 4)
BETTER_S = 1.10  # median paired speedup
BETTER_WINS = 15  # of 20 instances
CLOSE_S = 1.0 / 1.10  # est at most ~10 % slower than exact
GATE_MIN_ETA = 0.2
GATE_MIN_KAPPAS = 2
GATE_MIN_DIMS = 2

COUPLED = ("exact", "est", "rand")


# ---------------------------------------------------------------- instances
def spectrum(d: int, kappa: float) -> np.ndarray:
    return kappa ** (-np.arange(d) / (d - 1))


def haar(rng: np.random.Generator, n: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def cross_rotation(d: int, phi: float) -> np.ndarray:
    h = d // 2
    c, s = math.cos(phi), math.sin(phi)
    eye = np.eye(h)
    return np.block([[c * eye, -s * eye], [s * eye, c * eye]])


def instances(d: int, kappa: float, phi: float, first: int, n: int = N_INST):
    """H (n, d, d), theta0 (n, d), lambda (n, d), O (n, d, d). The same (d, idx) gives the same O1, O2, slot
    permutation and theta0 for every kappa and phi, so those two factors change nothing else."""
    h = d // 2
    hs, ths, lams, os_ = [], [], [], []
    for idx in range(first, first + n):
        rng = np.random.default_rng([SEED_TAG, 0, d, idx])
        perm = rng.permutation(d)
        o1, o2 = haar(rng, h), haar(rng, h)
        z = rng.standard_normal(d)
        lam = spectrum(d, kappa)[perm]
        blk = np.zeros((d, d))
        blk[:h, :h], blk[h:, h:] = o1, o2
        o = blk @ cross_rotation(d, phi)
        hh = o @ np.diag(lam) @ o.T
        th0 = o @ (z / np.sqrt(lam)) if INIT == "equal" else z
        hs.append(0.5 * (hh + hh.T))
        ths.append(th0)
        lams.append(lam)
        os_.append(o)
    return np.array(hs), np.array(ths), np.array(lams), np.array(os_)


def rank_of(d: int) -> int:
    return 1 if d == 2 else RANK


def cycle_starts(r: int) -> list[int]:
    w = W_PER_RANK * r
    out, s = [], WARMUP
    while s + 2 * w <= T_MAX:
        out.append(s)
        s += 2 * w
    return out


# ---------------------------------------------------------------- small linear algebra (batched over instances)
def build_a(c: np.ndarray) -> np.ndarray:
    """A_C = [[0, C], [-C^T, 0]] for c (n, r, r)."""
    n, r, _ = c.shape
    a = np.zeros((n, 2 * r, 2 * r))
    a[:, :r, r:] = c
    a[:, r:, :r] = -np.swapaxes(c, 1, 2)
    return a


def project_spectral(c: np.ndarray, cmax: float) -> np.ndarray:
    u, s, vt = np.linalg.svd(c)
    return u @ (np.minimum(s, cmax)[..., None] * vt)


def basis(disp: np.ndarray, d: int, r: int) -> np.ndarray:
    """disp (window, n, d) -> D (n, d, 2r): top-r right singular directions of each block's displacements."""
    h = d // 2
    x = np.swapaxes(disp, 0, 1)  # (n, window, d)
    dd = np.zeros((x.shape[0], d, 2 * r))
    for b, sl in enumerate((slice(0, h), slice(h, d))):
        _, _, vt = np.linalg.svd(x[:, :, sl], full_matrices=False)
        dd[:, sl, b * r : (b + 1) * r] = np.swapaxes(vt[:, :r, :], 1, 2)
    return dd


def model_matrix(c, rr, eta, beta):
    """x = (s, b) -> x+ for the projected model b+ = beta b + (1 - beta) s, u = -eta (b+ + A_C s), s+ = s + R u."""
    n, k2, _ = rr.shape
    a = build_a(c)
    eye = np.eye(k2)
    m = np.zeros((n, 2 * k2, 2 * k2))
    m[:, :k2, :k2] = eye - eta * rr @ ((1 - beta) * eye + a)
    m[:, :k2, k2:] = -eta * beta * rr
    m[:, k2:, :k2] = (1 - beta) * eye
    m[:, k2:, k2:] = beta * eye
    return m


def model_objective(c, s0, b0, rr, mm, eta, beta, horizon):
    """Mean over states of sum_{k=1..horizon} s_k^T M s_k under the projected model, in covariance form:
    T_K = sum_{k=1..K} P^k S0 P^kT by doubling (horizon a power of two).   s0, b0 (n, k, 2r); rr, mm (n, 2r, 2r)."""
    k2 = rr.shape[1]
    x0 = np.concatenate([s0, b0], axis=2)
    s_cov = np.einsum("nki,nkj->nij", x0, x0) / x0.shape[1]
    p = model_matrix(c, rr, eta, beta)
    t = p @ s_cov @ np.swapaxes(p, 1, 2)
    k = 1
    while k < horizon:
        t = t + p @ t @ np.swapaxes(p, 1, 2)
        p = p @ p
        k *= 2
    return np.einsum("nij,nji->n", mm, t[:, :k2, :k2])


def model_rollout(c, s0, b0, rr, mm, eta, beta, horizon):
    """Explicit rollout of the same model: (objective, transient amplification max_k ||s_k||_M / ||s_0||_M)."""
    a = build_a(c)
    s, b = s0, b0
    tot = np.zeros(s0.shape[:2])
    e0 = np.einsum("nki,nij,nkj->nk", s0, mm, s0)
    amp = np.ones(s0.shape[:2])
    for _ in range(horizon):
        b = beta * b + (1 - beta) * s
        u = -eta * (b + np.einsum("nij,nkj->nki", a, s))
        s = s + np.einsum("nij,nkj->nki", rr, u)
        e = np.einsum("nki,nij,nkj->nk", s, mm, s)
        tot += e
        amp = np.maximum(amp, np.sqrt(e / np.maximum(e0, 1e-300)))
    return tot.mean(axis=1), amp.max(axis=1)


def fit_controller(s_fit, b_fit, s_val, b_val, rr, eta, beta, cmax, rng, horizon):
    """Section 2.3: symmetrise and damp R, fit C (r x r) by projected gradient steps, accept or reject.
    Returns C (n, r, r) (zero where rejected), accepted (n,), reason (n,) codes, and diagnostics.
    Reason codes: 0 accepted, 1 unusable model (non-finite R or C = 0 prediction), 2 negative curvature,
    3 predicted gain < IMPROVE_MIN (or non-finite), 4 transient amplification > AMP_MAX x that of C = 0."""
    n, k2, _ = rr.shape
    r = k2 // 2
    rs = 0.5 * (rr + np.swapaxes(rr, 1, 2))
    valid = np.isfinite(rs).all((1, 2))
    rs = np.where(valid[:, None, None], rs, 1e-3 * np.eye(k2))  # placeholder rows, rejected below
    w, v = np.linalg.eigh(rs)
    absw = np.abs(w)
    neg_frac = np.where(
        absw.sum(1) > 0, np.where(w < 0, absw, 0).sum(1) / np.maximum(absw.sum(1), 1e-300), 1.0
    )
    mu = MU_FRAC * absw.mean(1)
    wp = np.maximum(w, 0) + mu[:, None]
    mm = np.einsum("nij,nj,nkj->nik", v, 1.0 / np.maximum(wp, 1e-300), v)  # (R_+ + mu I)^{-1}
    zero = np.zeros((n, r, r))
    with np.errstate(over="ignore", invalid="ignore"):
        j0_fit = model_objective(zero, s_fit, b_fit, rs, mm, eta, beta, horizon)
    valid &= np.isfinite(j0_fit) & (j0_fit > 0)
    gamma = GAMMA_FRAC * np.where(valid, j0_fit, 1.0) / cmax**2

    def obj(c):
        with np.errstate(over="ignore", invalid="ignore"):
            j = model_objective(c, s_fit, b_fit, rs, mm, eta, beta, horizon) + gamma * (c**2).sum(
                (1, 2)
            )
        return np.where(np.isfinite(j), j, np.inf)

    best_c, best_j = zero.copy(), obj(zero)
    h_fd = 1e-4 * cmax
    for _ in range(N_RESTARTS):
        g0 = rng.standard_normal((n, r, r))
        c = project_spectral(
            0.5 * cmax * g0 / np.linalg.norm(g0, ord=2, axis=(1, 2))[:, None, None], cmax
        )
        jc = obj(c)
        alpha = np.full(n, 0.25 * cmax)
        for _ in range(PGD_ITERS):
            grad = np.zeros_like(c)
            for i in range(r):
                for j in range(r):
                    e = np.zeros_like(c)
                    e[:, i, j] = h_fd
                    with np.errstate(invalid="ignore"):
                        grad[:, i, j] = (obj(c + e) - obj(c - e)) / (2 * h_fd)
            grad = np.where(
                np.isfinite(grad).all((1, 2))[:, None, None], grad, 0.0
            )  # no step on an unstable C
            grad = (
                grad / np.maximum(np.abs(grad).max((1, 2)), 1e-300)[:, None, None]
            )  # overflow-safe norm
            step = grad / np.maximum(np.linalg.norm(grad, axis=(1, 2)), 1e-300)[:, None, None]
            cn = project_spectral(c - alpha[:, None, None] * step, cmax)
            jn = obj(cn)
            ok = jn < jc
            c = np.where(ok[:, None, None], cn, c)
            jc = np.where(ok, jn, jc)
            alpha = np.where(ok, alpha * 1.5, alpha * 0.5)
        take = jc < best_j
        best_c = np.where(take[:, None, None], c, best_c)
        best_j = np.where(take, jc, best_j)
    with np.errstate(over="ignore", invalid="ignore"):
        jv0, amp0 = model_rollout(zero, s_val, b_val, rs, mm, eta, beta, horizon)
        jv, amp = model_rollout(best_c, s_val, b_val, rs, mm, eta, beta, horizon)
        gain = np.where(jv0 > 0, 1.0 - jv / np.maximum(jv0, 1e-300), 0.0)
    gain = np.where(np.isfinite(gain), gain, -np.inf)
    amp_bad = ~np.isfinite(amp) | ~np.isfinite(amp0) | (amp > AMP_MAX * amp0)
    reason = np.zeros(n, dtype=int)
    reason[gain < IMPROVE_MIN] = 3
    reason[amp_bad] = 4
    reason[neg_frac > NEG_FRAC_MAX] = 2
    reason[~valid] = 1
    acc = reason == 0
    c_out = np.where(acc[:, None, None], best_c, 0.0)
    return (
        c_out,
        acc,
        reason,
        {
            "pred_gain": np.where(np.isfinite(gain), gain, np.nan),
            "neg_frac": neg_frac,
            "c_norm": np.linalg.norm(best_c, axis=(1, 2)),
        },
    )


def fit_response(u, y, r):
    """Ridge fit of y = R u on the first 6r directions, validated on the last 2r. u, y (n, 2r, 8r)."""
    nf = 6 * r
    uf, yf, uv, yv = u[:, :, :nf], y[:, :, :nf], u[:, :, nf:], y[:, :, nf:]
    gram = uf @ np.swapaxes(uf, 1, 2)
    lam = LAMBDA_R_FRAC * np.trace(gram, axis1=1, axis2=2) / (2 * r)
    rr = (
        yf
        @ np.swapaxes(uf, 1, 2)
        @ np.linalg.inv(gram + lam[:, None, None] * np.eye(2 * r) + 1e-300 * np.eye(2 * r))
    )
    sv = np.linalg.svd(uf, compute_uv=False)
    cond = np.where(sv[:, -1] > 0, sv[:, 0] / np.maximum(sv[:, -1], 1e-300), np.inf)
    num = np.linalg.norm(yv - rr @ uv, axis=(1, 2))
    den = np.linalg.norm(yv, axis=(1, 2))
    err = np.where(den > 0, num / np.maximum(den, 1e-300), np.inf)
    ok = (cond < COND_MAX) & (err < VAL_ERR_MAX) & np.isfinite(rr).all((1, 2))
    return np.nan_to_num(rr), ok, err, cond


# ---------------------------------------------------------------- one arm of one cell (all instances at once)
def simulate(
    hh,
    th0,
    *,
    eta,
    beta,
    sigma,
    seeds,
    mode,
    cmax=None,
    rot_cap=None,
    horizon=None,
    ref=None,
    curve_every=50,
    probe_noise="indep",
):
    """Run one arm. mode: 'base' (momentum only), 'exact', 'est', 'rand', 'rms'. ref: the est run's record
    (needed by 'rand' and 'rms'). Returns per-instance results and, for est, the record used by rand / rms."""
    cmax = C_MAX if cmax is None else cmax
    rot_cap = ROT_CAP if rot_cap is None else rot_cap
    n, d = th0.shape
    r = rank_of(d)
    w = W_PER_RANK * r
    starts = cycle_starts(r) if mode in COUPLED else []
    start_set = {s: i for i, s in enumerate(starts)}
    noise = np.random.default_rng(seeds["noise"])
    prng = np.random.default_rng(seeds["probe"])
    rrng = np.random.default_rng(seeds["rand"])
    crng = np.random.default_rng(seeds["cinit"])

    th = th0.copy()
    m = np.zeros_like(th)
    l0 = 0.5 * np.einsum("ni,nij,nj->n", th, hh, th)
    disp = np.zeros((DISP_WINDOW, n, d))
    recent = np.zeros((PROBE_EVERY, n))
    t_hit = np.full(n, -1)
    evals_hit = np.full(n, -1)
    evals = np.zeros(n, dtype=np.int64)
    frozen = np.zeros(n, dtype=bool)
    diverged = np.zeros(n, dtype=bool)
    max_upd = np.zeros(n)
    tail = []
    n_curve = T_MAX // curve_every + 1
    curve = np.zeros((n, n_curve))
    curve[:, 0] = 0.0
    ratio = np.ones((T_MAX, n)) if mode == "est" else None
    cyc_log = []
    cap_steps = np.zeros(n)
    rot_steps = np.zeros(n)
    rot_norm_sum = np.zeros(n)
    base_norm_sum = np.zeros(n)

    dd = None
    cyc = -1
    c_act = None
    active = np.zeros(n, dtype=bool)
    for t in range(T_MAX):
        if t in start_set:
            cyc = start_set[t]
            dd = basis(disp, d, r)
            st_s, st_b, pu, py = [], [], [], []
            c_act = np.zeros((n, r, r))
            active = np.zeros(n, dtype=bool)
            c0 = t
        in_id = dd is not None and c0 <= t < c0 + w
        in_ctrl = dd is not None and c0 + w <= t < c0 + 2 * w

        if dd is not None and t == c0 + w:  # end of identification: fit and decide the controller
            s_all, b_all = np.stack(st_s, 1), np.stack(st_b, 1)
            nk = s_all.shape[1]
            nv = round(nk * STATE_VAL_FRAC)
            sf, bf, sv_, bv = (
                s_all[:, : nk - nv],
                b_all[:, : nk - nv],
                s_all[:, nk - nv :],
                b_all[:, nk - nv :],
            )
            info = {"cycle": cyc, "start": c0}
            if mode == "exact":
                rr = np.swapaxes(dd, 1, 2) @ hh @ dd
                ok_r = np.ones(n, dtype=bool)
                info["r_err"] = np.zeros(n)
            elif mode == "est":
                u, y = np.stack(pu, 2), np.stack(py, 2)
                rr, ok_r, err, cond = fit_response(u, y, r)
                info["r_err"], info["r_cond"] = err, cond
            if mode in ("exact", "est"):
                hz = horizon if horizon is not None else (w if HORIZON is None else HORIZON)
                c_fit, acc, reason, diag = fit_controller(
                    sf, bf, sv_, bv, rr, eta, beta, cmax, crng, hz
                )
                reason = np.where(ok_r, reason, 1)
                acc = acc & ok_r
                c_act = np.where(acc[:, None, None], c_fit, 0.0)
                info.update(diag)
                info["reason"] = reason
            else:  # rand: the est run's acceptance and norm for this cycle
                ref_cyc = ref["cycles"][cyc]
                g0 = rrng.standard_normal((n, r, r))
                cn = ref_cyc["c_fro"]
                c_act = g0 / np.linalg.norm(g0, axis=(1, 2))[:, None, None] * cn[:, None, None]
                acc = ref_cyc["accepted"].copy()
                c_act = np.where(acc[:, None, None], c_act, 0.0)
                info["reason"] = np.where(acc, 0, 5)
            active = acc & ~frozen
            info["accepted"] = acc
            info["c_fro"] = np.linalg.norm(c_act, axis=(1, 2))
            cyc_log.append(info)

        g = np.einsum("nij,nj->ni", hh, th)
        xi = noise.standard_normal((n, d))
        if sigma > 0:
            g = g + sigma * xi

        if in_id and (t - c0) % STATE_EVERY == 0:
            st_s.append(np.einsum("ndk,nd->nk", dd, g))
            st_b.append(np.einsum("ndk,nd->nk", dd, m))
        if mode == "est" and dd is not None and (in_id or in_ctrl) and (t - c0) % PROBE_EVERY == 0:
            live = ~frozen
            evals += (
                2 * live
            )  # a paired probe costs two gradient evaluations (drift probes in control too)
            if in_id:
                q = prng.standard_normal((n, 2 * r))
                q /= np.linalg.norm(q, axis=1, keepdims=True)
                eps = PERT_FRAC * recent.mean(0)
                pert = eps[:, None] * np.einsum("ndk,nk->nd", dd, q)
                xi_p = prng.standard_normal((n, d))
                xi_m = xi_p if probe_noise == "common" else prng.standard_normal((n, d))
                gp = np.einsum("nij,nj->ni", hh, th + pert) + sigma * xi_p
                gm = np.einsum("nij,nj->ni", hh, th - pert) + sigma * xi_m
                py.append(0.5 * np.einsum("ndk,nd->nk", dd, gp - gm))
                pu.append(eps[:, None] * q)

        m_new = beta * m + (1 - beta) * g
        step_eta = eta * (ref["ratio"][t] if mode == "rms" else 1.0)
        d_base = -step_eta * m_new if np.ndim(step_eta) == 0 else -step_eta[:, None] * m_new
        delta = d_base
        nb = np.linalg.norm(d_base, axis=1)
        if in_ctrl and active.any():
            s = np.einsum("ndk,nd->nk", dd, g)
            z = np.einsum("nij,nj->ni", build_a(c_act), s)
            d_rot = -eta * np.einsum("ndk,nk->nd", dd, z)
            nr = np.linalg.norm(d_rot, axis=1)
            scale = np.where(nr > rot_cap * nb, rot_cap * nb / np.maximum(nr, 1e-300), 1.0)
            d_rot = d_rot * scale[:, None]
            on = active & (nr > 0)
            cap_steps += on & (scale < 1.0)
            rot_steps += on
            rot_norm_sum += np.where(on, np.linalg.norm(d_rot, axis=1), 0.0)
            base_norm_sum += np.where(on, nb, 0.0)
            delta = d_base + d_rot
            if mode == "est":
                ratio[t] = np.where(
                    nb > 0, np.linalg.norm(delta, axis=1) / np.maximum(nb, 1e-300), 1.0
                )

        live = ~frozen
        th = np.where(live[:, None], th + delta, th)
        m = np.where(live[:, None], m_new, m)
        dn = np.where(live, np.linalg.norm(delta, axis=1), 0.0)
        max_upd = np.maximum(max_upd, dn)
        disp[t % DISP_WINDOW] = np.where(live[:, None], delta, 0.0)
        recent[t % PROBE_EVERY] = dn
        evals += live

        with np.errstate(over="ignore", invalid="ignore"):
            rel = 0.5 * np.einsum("ni,nij,nj->n", th, hh, th) / l0
        blown = ~diverged & (~np.isfinite(rel) | (rel > DIVERGE))
        if (
            blown.any()
        ):  # record the divergence, park the instance at zero so batched algebra stays finite
            diverged |= blown
            frozen |= blown
            th = np.where(blown[:, None], 0.0, th)
            m = np.where(blown[:, None], 0.0, m)
            disp[:] = np.where(blown[None, :, None], 0.0, disp)
        rel = np.where(diverged, DIVERGE, rel)
        new_hit = (t_hit < 0) & (rel <= TARGET)
        t_hit = np.where(new_hit, t + 1, t_hit)
        evals_hit = np.where(new_hit, evals, evals_hit)
        frozen |= rel <= FREEZE
        if (t + 1) % curve_every == 0:
            curve[:, (t + 1) // curve_every] = np.log10(np.maximum(rel, FREEZE))
        if t >= T_MAX - 500:
            tail.append(np.log10(np.maximum(rel, FREEZE)))

    res = {
        "t_hit": t_hit,
        "evals_hit": evals_hit,
        "log10_final": np.log10(np.maximum(rel, FREEZE)),
        "diverged": diverged.astype(float),
        "floor": np.median(np.array(tail), axis=0),
        "max_update": max_upd,
        "evals_total": evals,
        "curve": curve,
        "cap_frac": np.where(rot_steps > 0, cap_steps / np.maximum(rot_steps, 1), np.nan),
        "rot_rel": np.where(
            rot_steps > 0, rot_norm_sum / np.maximum(base_norm_sum, 1e-300), np.nan
        ),
        "cycles": cyc_log,
    }
    if mode == "est":
        res["ratio"] = ratio
    return res


# ---------------------------------------------------------------- a cell: all arms
def cell_seeds(cell: dict, first: int) -> dict:
    key = [SEED_TAG, cell["d"], cell["ki"], cell["pi"], cell["ei"], cell["si"], first]
    return {
        "noise": key + [1],
        "probe": key + [2],
        "rand": key + [3],
        "cinit": key + [4],
    }


DOC_CONSTANTS = {
    "horizon": 8,
    "cmax": 0.2,
    "rot_cap": 0.25,
}  # section 2 first-version values (secondary arm)
ARMS = tuple(f"mom_b{b}" for b in BETAS) + (
    "est", "exact", "rand", "rms", "est_bstar", "est_doc", "est_common",
)  # fmt: skip


def run_cell(cell: dict, first: int = EVIDENCE_FIRST, cmax=None, rot_cap=None) -> dict:
    d, kappa, phi = cell["d"], KAPPAS[cell["ki"]], PHIS[cell["pi"]]
    eta, sigma = ETAS[cell["ei"]], SIGMAS[cell["si"]]
    hh, th0, _, _ = instances(d, kappa, phi, first)
    seeds = cell_seeds(cell, first)
    out = {}
    kw = {"eta": eta, "sigma": sigma, "seeds": seeds, "cmax": cmax, "rot_cap": rot_cap}
    for b in BETAS:
        out[f"mom_b{b}"] = simulate(hh, th0, beta=b, mode="base", **kw)
    out["est"] = simulate(hh, th0, beta=BETA_BASE, mode="est", **kw)
    out["exact"] = simulate(hh, th0, beta=BETA_BASE, mode="exact", **kw)
    out["rand"] = simulate(hh, th0, beta=BETA_BASE, mode="rand", ref=out["est"], **kw)
    out["rms"] = simulate(hh, th0, beta=BETA_BASE, mode="rms", ref=out["est"], **kw)
    bstar = best_beta(out)
    out["est_bstar"] = (
        simulate(hh, th0, beta=bstar, mode="est", **kw) if bstar != BETA_BASE else out["est"]
    )
    kw_doc = dict(kw, **DOC_CONSTANTS)
    out["est_doc"] = simulate(hh, th0, beta=BETA_BASE, mode="est", **kw_doc)
    # secondary: the +- probes of a pair share their noise draw (a fixed probe batch); identical to est when sigma = 0
    out["est_common"] = (
        simulate(hh, th0, beta=BETA_BASE, mode="est", probe_noise="common", **kw)
        if sigma > 0
        else out["est"]
    )
    out["_bstar"] = bstar
    return out


def rank_key(res: dict):
    t = np.where(res["t_hit"] >= 0, res["t_hit"], np.inf)
    return (float(np.sort(t)[N_INST // 2]), float(np.median(res["log10_final"])))


def best_beta(out: dict) -> float:
    return min(BETAS, key=lambda b: rank_key(out[f"mom_b{b}"]))


# ---------------------------------------------------------------- paired comparison
def progress(res: dict) -> np.ndarray:
    return np.minimum(-np.log(10.0) * res["log10_final"], P_STAR)


def paired_speedup(x: dict, y: dict) -> np.ndarray:
    """Per instance: t_y / t_x when both reach the target; else progress ratio P_x / P_y at T_MAX with
    P = min(-ln(L/L0), P*) (no extrapolated arrival times)."""
    tx, ty = x["t_hit"].astype(float), y["t_hit"].astype(float)
    both = (tx > 0) & (ty > 0)
    px, py = progress(x), progress(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_prog = np.where(
            (px > 0) & (py > 0),
            px / py,
            np.where((px > 0) & (py <= 0), np.inf, np.where((px <= 0) & (py > 0), 0.0, 1.0)),
        )
        s = np.where(both, ty / tx, s_prog)
    return s


def compare(x: dict, y: dict) -> dict:
    s = paired_speedup(x, y)
    return {
        "S": float(np.median(s)),
        "wins": int((s > 1 + 1e-9).sum()),
        "losses": int((s < 1 - 1e-9).sum()),
    }


def better(c: dict) -> bool:
    return c["S"] >= BETTER_S and c["wins"] >= BETTER_WINS


def cell_list(part: str) -> list[dict]:
    cells = []
    if part == "det":
        for d, ki, pi, ei in product(DIMS, range(4), range(3), range(4)):
            cells.append({"d": d, "ki": ki, "pi": pi, "ei": ei, "si": 0})
    elif part == "noise":
        for d, ki, pi, ei, si in product(NOISE_DIMS, range(4), NOISE_PHIS, NOISE_ETAS, (1, 2)):
            cells.append({"d": d, "ki": ki, "pi": pi, "ei": ei, "si": si})
    else:
        raise ValueError(part)
    return cells


def cell_id(cell: dict) -> str:
    return (
        f"d{cell['d']}_k{int(KAPPAS[cell['ki']])}_phi{['0', 'pi8', 'pi4'][cell['pi']]}"
        f"_eta{ETAS[cell['ei']]}_sig{SIGMAS[cell['si']]}"
    )


# ---------------------------------------------------------------- records, run, summarize
PER_INSTANCE = (
    "t_hit",
    "evals_hit",
    "log10_final",
    "floor",
    "max_update",
    "evals_total",
    "cap_frac",
    "rot_rel",
    "diverged",
)


def _nan_list(a) -> list:
    return [
        None if (isinstance(x, float) and not math.isfinite(x)) else x
        for x in np.asarray(a, float).tolist()
    ]


def arm_record(res: dict) -> dict:
    rec = {k: _nan_list(res[k]) for k in PER_INSTANCE}
    cyc = []
    for c in res["cycles"]:
        acc = np.asarray(c["accepted"], bool)
        item = {
            "cycle": int(c["cycle"]),
            "start": int(c["start"]),
            "accepted": acc.astype(int).tolist(),
            "reason": np.asarray(c["reason"]).astype(int).tolist(),
            "c_fro": _nan_list(c["c_fro"]),
        }
        for k in ("pred_gain", "r_err", "neg_frac"):
            if k in c:
                item[k] = _nan_list(c[k])
        cyc.append(item)
    rec["cycles"] = cyc
    return rec


def git_state() -> dict:
    def _git(*args):
        try:
            return subprocess.run(
                ["git", *args], capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception:  # noqa: BLE001
            return None

    return {"commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain"))}


def constants() -> dict:
    names = [
        "DIMS", "KAPPAS", "PHIS", "ETAS", "SIGMAS", "NOISE_DIMS", "NOISE_PHIS", "NOISE_ETAS", "N_INST", "T_MAX",
        "TARGET", "FREEZE", "DIVERGE", "BETAS", "BETA_BASE", "INIT", "RANK", "WARMUP", "DISP_WINDOW", "PROBE_EVERY",
        "W_PER_RANK", "STATE_EVERY", "STATE_VAL_FRAC", "PERT_FRAC", "VAL_ERR_MAX", "COND_MAX", "NEG_FRAC_MAX",
        "LAMBDA_R_FRAC", "MU_FRAC", "GAMMA_FRAC", "HORIZON", "PGD_ITERS", "N_RESTARTS", "IMPROVE_MIN", "AMP_MAX",
        "C_MAX", "ROT_CAP", "DOC_CONSTANTS", "BETTER_S", "BETTER_WINS", "CLOSE_S", "GATE_MIN_ETA",
        "GATE_MIN_KAPPAS", "GATE_MIN_DIMS",
    ]  # fmt: skip
    g = globals()
    return {k: (list(g[k]) if isinstance(g[k], tuple) else g[k]) for k in names}


def _cell_job(args):
    cell, out_dir = args
    path = Path(out_dir) / "cells" / f"{cell_id(cell)}.json"
    t0 = time.time()
    res = run_cell(cell)
    rec = {
        "cell": cell,
        "cell_id": cell_id(cell),
        "d": cell["d"],
        "kappa": KAPPAS[cell["ki"]],
        "phi": PHI_LABELS[cell["pi"]],
        "eta": ETAS[cell["ei"]],
        "sigma": SIGMAS[cell["si"]],
        "beta_star": res["_bstar"],
        "seconds": round(time.time() - t0, 2),
        "arms": {a: arm_record(res[a]) for a in ARMS},
    }
    np.savez_compressed(
        path.with_suffix(".npz"), **{a: res[a]["curve"].astype(np.float32) for a in ARMS}
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.rename(path)
    return rec["cell_id"], rec["seconds"]


def cmd_run(part: str, out: Path, workers: int) -> None:
    cells = cell_list(part)
    (out / "cells").mkdir(parents=True, exist_ok=True)
    existing = [c for c in cells if (out / "cells" / f"{cell_id(c)}.json").exists()]
    if existing:
        sys.exit(
            f"refusing to overwrite {len(existing)} existing cell results in {out}/cells (use a fresh OUT)"
        )
    prov = {
        "part": part,
        "n_cells": len(cells),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": git_state(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "workers": workers,
        "constants": constants(),
    }
    (out / f"provenance_{part}.json").write_text(json.dumps(prov, indent=1))
    t0 = time.time()
    jobs = [(c, str(out)) for c in cells]
    if workers <= 1:
        for j in jobs:
            cid, sec = _cell_job(j)
            print(f"{cid} {sec:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for cid, sec in ex.map(_cell_job, jobs):
                print(f"{cid} {sec:.1f}s", flush=True)
    prov["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prov["wall_seconds"] = round(time.time() - t0, 1)
    (out / f"provenance_{part}.json").write_text(json.dumps(prov, indent=1))


def _arrays(rec: dict) -> dict:
    return {
        k: np.array([np.nan if x is None else x for x in rec[k]], float)
        for k in PER_INSTANCE
        if k in rec
    }


def _res(rec: dict) -> dict:
    a = _arrays(rec)
    return {"t_hit": a["t_hit"], "log10_final": a["log10_final"]}


def _res_evals(rec: dict) -> dict:
    a = _arrays(rec)
    return {"t_hit": a["evals_hit"], "log10_final": a["log10_final"]}


COMPARISONS = (
    ("est", "exact"), ("est", "rand"), ("est", "mom*"), ("est", "rms"), ("est", "mom_b0.9"),
    ("exact", "rand"), ("exact", "mom*"), ("exact", "rms"), ("exact", "mom_b0.9"),
    ("rand", "mom_b0.9"), ("rms", "mom_b0.9"), ("est_bstar", "mom*"), ("est_doc", "mom_b0.9"),
    ("est_common", "exact"), ("est_common", "mom*"),
)  # fmt: skip


def cell_summary(rec: dict) -> dict:
    arms = dict(rec["arms"])
    arms["mom*"] = arms[f"mom_b{rec['beta_star']}"]
    cmp = {f"{x}:{y}": compare(_res(arms[x]), _res(arms[y])) for x, y in COMPARISONS}
    cmp_evals = {"est:mom*": compare(_res_evals(arms["est"]), _res(arms["mom*"]))}
    est_pass = (
        cmp["est:exact"]["S"] >= CLOSE_S
        and better(cmp["est:rand"])
        and better(cmp["est:mom*"])
        and better(cmp["est:rms"])
    )
    exact_pass = (
        better(cmp["exact:rand"]) and better(cmp["exact:mom*"]) and better(cmp["exact:rms"])
    )

    def acc_stats(arm):
        cyc = arms[arm]["cycles"]
        if not cyc:
            return {"n_cycles": 0}
        acc = np.array([c["accepted"] for c in cyc])
        reason = np.array([c["reason"] for c in cyc])
        cf = np.array([[np.nan if x is None else x for x in c["c_fro"]] for c in cyc])
        out = {
            "n_cycles": len(cyc),
            "accept_rate": float(acc.mean()),
            "reasons": np.bincount(reason.ravel(), minlength=6).tolist(),
            "c_fro_median_accepted": float(np.nanmedian(cf[acc == 1])) if (acc == 1).any() else 0.0,
        }
        if "r_err" in cyc[0]:
            re = np.array([[np.nan if x is None else x for x in c["r_err"]] for c in cyc], float)
            out["r_err_median"] = float(np.nanmedian(re)) if np.isfinite(re).any() else None
        if "pred_gain" in cyc[0]:
            out["pred_gain_median"] = float(
                np.nanmedian(
                    np.array(
                        [[np.nan if x is None else x for x in c["pred_gain"]] for c in cyc], float
                    )
                )
            )
        return out

    def med(arm):
        a = _arrays(arms[arm])
        t = np.where(a["t_hit"] > 0, a["t_hit"], np.inf)
        return {
            "t_median": float(np.sort(t)[N_INST // 2])
            if np.isfinite(np.sort(t)[N_INST // 2])
            else None,
            "reached": int(np.isfinite(t).sum()),
            "log10_final_median": float(np.median(a["log10_final"])),
            "floor_median": float(np.median(a["floor"])),
            "max_update_median": float(np.median(a["max_update"])),
            "rot_rel_median": float(np.nanmedian(a["rot_rel"]))
            if np.isfinite(a["rot_rel"]).any()
            else None,
            "cap_frac_median": float(np.nanmedian(a["cap_frac"]))
            if np.isfinite(a["cap_frac"]).any()
            else None,
        }

    return {
        "cell_id": rec["cell_id"],
        "d": rec["d"],
        "kappa": rec["kappa"],
        "phi": rec["phi"],
        "eta": rec["eta"],
        "sigma": rec["sigma"],
        "beta_star": rec["beta_star"],
        "cmp": cmp,
        "cmp_evals": cmp_evals,
        "est_pass": bool(est_pass),
        "exact_pass": bool(exact_pass),
        "arms": {
            a: med(a)
            for a in (
                "mom_b0.9",
                "mom*",
                "est",
                "exact",
                "rand",
                "rms",
                "est_bstar",
                "est_doc",
                "est_common",
            )
        },
        "accept": {a: acc_stats(a) for a in ("est", "exact", "est_doc", "est_bstar", "est_common")},
    }


def gates(cells: list[dict]) -> dict:
    det = [c for c in cells if c["sigma"] == 0.0 and c["d"] >= 16 and c["eta"] >= GATE_MIN_ETA]
    det_pass = [c for c in det if c["est_pass"]]
    g1_k = sorted({c["kappa"] for c in det_pass})
    g1_d = sorted({c["d"] for c in det_pass})
    g1 = len(g1_k) >= GATE_MIN_KAPPAS and len(g1_d) >= GATE_MIN_DIMS
    n1 = [c for c in cells if c["sigma"] == 1e-3]
    n1_pass = [c for c in n1 if c["est_pass"]]
    n1_exact = [c for c in n1 if c["exact_pass"]]
    g2_k = sorted({c["kappa"] for c in n1_pass})
    g2 = len(g2_k) >= GATE_MIN_KAPPAS
    exact_det_k = sorted({c["kappa"] for c in det if c["exact_pass"]})
    if g1 and g2:
        status, why = "supported", "G1 and G2"
    elif not g1:
        status = "challenged"
        why = "not G1: " + (
            "the exact-response C passes in >= 2 kappa, the estimated one does not"
            if len(exact_det_k) >= GATE_MIN_KAPPAS
            else "even the exact-response C does not beat random C, mom* and matched RMS in >= 2 kappa"
        )
    else:
        status = "challenged"
        why = "G1 and not G2: " + (
            "under noise 1e-3 the exact-response C still passes in >= 2 kappa, the estimated one does not "
            "(estimation error removes the advantage)"
            if len({c["kappa"] for c in n1_exact}) >= GATE_MIN_KAPPAS
            else "under noise 1e-3 neither the estimated nor the exact-response C passes in >= 2 kappa"
        )
    return {
        "G1": {
            "pass": g1,
            "kappas": g1_k,
            "dims": g1_d,
            "n_pass_cells": len(det_pass),
            "n_cells": len(det),
        },
        "G2": {
            "pass": g2,
            "kappas": g2_k,
            "n_pass_cells": len(n1_pass),
            "n_cells": len(n1),
            "exact_pass_kappas": sorted({c["kappa"] for c in n1_exact}),
        },
        "exact_pass_kappas_det": exact_det_k,
        "status_by_rule": status,
        "why": why,
    }


def secondary(cells: list[dict]) -> dict:
    """D1-D6 aggregates (descriptive; the status uses G1 and G2 only)."""

    def kap(sel):
        return sorted({c["kappa"] for c in sel})

    gate_det = [c for c in cells if c["sigma"] == 0.0 and c["d"] >= 16 and c["eta"] >= GATE_MIN_ETA]
    noise = [c for c in cells if c["sigma"] > 0]
    out = {
        "D1_exact_pass_kappas": {
            "sigma0": kap([c for c in gate_det if c["exact_pass"]]),
            "sigma1e-3": kap([c for c in cells if c["sigma"] == 1e-3 and c["exact_pass"]]),
        },
        "D1_est_vs_exact_median_S": {
            str(s): float(
                np.median(
                    [c["cmp"]["est:exact"]["S"] for c in cells if c["sigma"] == s and c["d"] >= 16]
                )
            )
            for s in sorted({c["sigma"] for c in cells if c["d"] >= 16})
        },
        "D2_sigma1e-2_pass_kappas": kap([c for c in cells if c["sigma"] == 1e-2 and c["est_pass"]]),
        "D3_est_bstar_better_than_mom*": {
            "cells": sum(better(c["cmp"]["est_bstar:mom*"]) for c in gate_det),
            "of": len(gate_det),
        },
        "D4_est_doc_better_than_none": {
            "cells": sum(better(c["cmp"]["est_doc:mom_b0.9"]) for c in cells),
            "of": len(cells),
            "accept_rate_median": float(
                np.median([c["accept"]["est_doc"].get("accept_rate", 0.0) for c in cells])
            ),
        },
        "D5_est_common_close_and_better_than_mom*": {
            str(s): {
                "cells": sum(
                    c["cmp"]["est_common:exact"]["S"] >= CLOSE_S
                    and better(c["cmp"]["est_common:mom*"])
                    for c in noise
                    if c["sigma"] == s
                ),
                "of": sum(c["sigma"] == s for c in noise),
            }
            for s in sorted({c["sigma"] for c in noise})
        },
        "D6": {
            "est_accept_rate_median_by_sigma": {
                str(s): float(
                    np.median(
                        [
                            c["accept"]["est"].get("accept_rate", 0.0)
                            for c in cells
                            if c["sigma"] == s
                        ]
                    )
                )
                for s in sorted({c["sigma"] for c in cells})
            },
            "est_reasons_noise": np.sum(
                [c["accept"]["est"].get("reasons", [0] * 6) for c in noise], axis=0
            ).tolist()
            if noise
            else None,
            "rot_rel_median_gate_cells": float(
                np.nanmedian(
                    [
                        np.nan
                        if c["arms"]["est"]["rot_rel_median"] is None
                        else c["arms"]["est"]["rot_rel_median"]
                        for c in gate_det
                    ]
                )
            )
            if gate_det
            else None,
            "evals_speedup_est_vs_mom*_median_gate_cells": float(
                np.median([c["cmp_evals"]["est:mom*"]["S"] for c in gate_det])
            )
            if gate_det
            else None,
        },
    }
    return out


def cmd_summarize(out: Path) -> None:
    recs = [json.loads(p.read_text()) for p in sorted((out / "cells").glob("*.json"))]
    cells = [cell_summary(r) for r in recs]
    g = gates(cells)
    sec = secondary(cells)
    summary = {
        "n_cells": len(cells),
        "gates": g,
        "secondary": sec,
        "constants": constants(),
        "cells": cells,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    rows = []
    for r in recs:
        for a in ARMS:
            ar = _arrays(r["arms"][a])
            for i in range(N_INST):
                rows.append(
                    [r["cell_id"], r["d"], r["kappa"], r["phi"], r["eta"], r["sigma"], a, i]
                    + [None if not np.isfinite(ar[k][i]) else float(ar[k][i]) for k in PER_INSTANCE]
                )
    import gzip

    with gzip.open(out / "runs.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "d", "kappa", "phi", "eta", "sigma", "arm", "instance", *PER_INSTANCE])
        w.writerows(rows)
    (out / "summary.md").write_text(render_md(cells, g, sec))
    print(json.dumps({"gates": g, "secondary": sec}, indent=1))


def render_md(cells: list[dict], g: dict, sec: dict) -> str:
    lines = [
        "# H04-P0 (E-0005) summary",
        "",
        f"status_by_rule: **{g['status_by_rule']}** ({g['why']})",
        "",
        (
            f"- G1 (sigma 0, d >= 16, eta >= {GATE_MIN_ETA}): pass={g['G1']['pass']} kappas={g['G1']['kappas']} "
            f"dims={g['G1']['dims']} pass cells {g['G1']['n_pass_cells']}/{g['G1']['n_cells']}"
        ),
        (
            f"- G2 (sigma 1e-3): pass={g['G2']['pass']} kappas={g['G2']['kappas']} pass cells "
            f"{g['G2']['n_pass_cells']}/{g['G2']['n_cells']}; exact passes in kappas {g['G2']['exact_pass_kappas']}"
        ),
        f"- exact-response C passes (sigma 0, d >= 16, eta >= {GATE_MIN_ETA}) in kappas {g['exact_pass_kappas_det']}",
        "",
        "Secondary (descriptive):",
        "",
        *[f"- {k}: {json.dumps(v)}" for k, v in sec.items()],
        "",
        "S = median paired speedup over 20 instances (wins); pass = est close to exact and better than rand, mom*, rms.",
        "",
        (
            "| cell | b* | est:exact | est:rand | est:mom* | est:rms | exact:mom* | estb*:mom* | doc:none | acc | "
            "C_F | rot/base | med log10 L/L0 (none, mom*, est, exact, rms) | pass |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def f(c):
        s = c["S"]
        return f"{s:.2f} ({c['wins']})" if math.isfinite(s) else f"inf ({c['wins']})"

    for c in sorted(cells, key=lambda c: (c["sigma"], c["d"], c["kappa"], c["phi"], c["eta"])):
        a = c["accept"]["est"]
        lf = " ".join(
            f"{c['arms'][k]['log10_final_median']:.2f}"
            for k in ("mom_b0.9", "mom*", "est", "exact", "rms")
        )
        rr = c["arms"]["est"]["rot_rel_median"]
        lines.append(
            f"| {c['cell_id']} | {c['beta_star']} | {f(c['cmp']['est:exact'])} | {f(c['cmp']['est:rand'])} | "
            f"{f(c['cmp']['est:mom*'])} | {f(c['cmp']['est:rms'])} | {f(c['cmp']['exact:mom*'])} | "
            f"{f(c['cmp']['est_bstar:mom*'])} | {f(c['cmp']['est_doc:mom_b0.9'])} | "
            f"{a.get('accept_rate', 0):.2f} | {a.get('c_fro_median_accepted', 0):.2f} | "
            f"{'-' if rr is None else f'{rr:.2f}'} | {lf} | {'PASS' if c['est_pass'] else ''} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m physopt.experiments.h04_p0")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--part", choices=("det", "noise"), required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=1)
    s = sub.add_parser("summarize")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        cmd_run(a.part, a.out, a.workers)
    else:
        cmd_summarize(a.out)


if __name__ == "__main__":
    main()
