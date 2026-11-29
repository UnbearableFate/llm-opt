"""H02-P0 (H-0006): periodic preconditioner switching x momentum on the 2-D quadratic oscillator.

Source: docs/start/H02_preconditioner_resonance.md section 4 (P0); plan: research/work/T-0009/plan.md.

    L(theta) = theta^T H theta / 2,  H = diag(1, kappa),  g_t = H theta_t + sigma xi_t
    m_{t+1} = beta m_t + (1 - beta) g_t,   theta_{t+1} = theta_t - eta P_t m_{t+1}
    P_A / P_B = R(+-phi) diag(1, 1/kappa) R(+-phi)^T

Arms (schedules of P_t; a switch event alternates A <-> B, the first gap uses A):
    F  every gap K                               (period 2K)
    P  gaps [K - d, K + d] repeated, d = K/4     (period 2K)
    J  each 1024-step window holds the gap multiset of P, freshly permuted per window by a schedule seed
       (J-rep: the first window's permutation repeated, a periodic system)

Two independent computations: the augmented step matrix J(P) on x = (theta, m) gives the Floquet / product
growth rates (the prediction); trajectories run the theta/m recurrence itself (not J), so their agreement
checks the derivation. Pure numpy, float64.

CLI:  python -m physopt.experiments.h02_p0 run --arm F|P|J --out OUT
      python -m physopt.experiments.h02_p0 summarize --out OUT
      python -m physopt.experiments.h02_p0 floquet --out OUT      (F Floquet map only; a trial, not evidence)
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- grid and fixed constants (protected)
KAPPAS = (10.0, 100.0, 1000.0)
PHIS_DEG = (10.0, 30.0, 60.0)
BETAS = (0.0, 0.8, 0.9, 0.95, 0.98)
FRACTIONS = (0.25, 0.5, 0.8, 0.95)
KS = (2, 4, 8, 16, 32, 64)
KS_PJ = (4, 8, 16, 32, 64)  # K = 2 gives d = K/4 = 0.5 (not an integer gap)
AXES = ("kappa", "phi", "beta", "f", "K")
SIGMAS = (0.0, 0.01, 0.1)
N_SEEDS = 20
WINDOW = 1024  # steps per J window
PERIODS = 200  # F/P trajectory length in periods (2K steps); >= 100 required by the source
FIT_FROM = 100  # growth slope fitted over periods FIT_FROM..PERIODS
J_WINDOWS = 100  # J trajectory / product length in windows
J_FIT_FROM = 50
RENORM_EVERY = 8  # steps between renormalisations of the trajectory state (overflow guard; exact for a linear map)
AMP = 0.01  # log growth per period (2K steps) that counts as amplified: >= e-fold over 100 periods
CLUSTER_MIN = 3
SMALL_F = (0.25, 0.5)  # amplification only at f in {0.8, 0.95} = "learning rate too large"
G2_REL, G2_ABS, G2_GRID_SHARE = 0.1, 0.005, 0.95
RELIABLE_RATIO = 1e-8  # rho(M) >= RELIABLE_RATIO * ||M||_2: eigenvalue resolvable in float64
STATIONARY_TRANSIENT = (
    0.01  # noisy endpoint counts as a stationary floor only if ||M^PERIODS|| <= this x floor
)
G3_FLIP_SEEDS = 18
INIT_SEED_BASE = 0
SCHEDULE_SEED_BASE = 10_000
NOISE_SEED_BASE = 20_000
ARMS = ("F", "P", "J")
ARM_CODE = {"F": 1, "P": 2, "J": 3}


# ---------------------------------------------------------------- matrices
def hessian(kappa: float) -> np.ndarray:
    return np.diag([1.0, float(kappa)])


def rotation(phi_deg: float) -> np.ndarray:
    a = math.radians(phi_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def preconditioners(kappa: float, phi_deg: float) -> tuple[np.ndarray, np.ndarray]:
    d = np.diag([1.0, 1.0 / float(kappa)])
    ra, rb = rotation(phi_deg), rotation(-phi_deg)
    return ra @ d @ ra.T, rb @ d @ rb.T


def step_matrix(p: np.ndarray, h: np.ndarray, eta: float, beta: float) -> np.ndarray:
    """J with x_{t+1} = J x_t for x = (theta, m) (noise-free)."""
    i2 = np.eye(2)
    return np.block(
        [[i2 - eta * (1.0 - beta) * p @ h, -eta * beta * p], [(1.0 - beta) * h, beta * i2]]
    )


def noise_matrix(p: np.ndarray, eta: float, beta: float, sigma: float) -> np.ndarray:
    """N with x_{t+1} = J x_t + N xi_t (the gradient noise sigma*xi enters m, then theta through P)."""
    return np.vstack([-eta * (1.0 - beta) * sigma * p, (1.0 - beta) * sigma * np.eye(2)])


def spectral_radius(m: np.ndarray) -> np.ndarray | float:
    r = np.max(np.abs(np.linalg.eigvals(m)), axis=-1)
    return float(r) if np.ndim(r) == 0 else r


def stability_bound(p: np.ndarray, h: np.ndarray, beta: float) -> float:
    """sup{eta : rho(J(P, eta)) < 1}. P H is similar to the SPD P^1/2 H P^1/2, so its eigenvalues lam are real
    and positive; per mode the 2x2 block has trace 1 + beta - a, det beta, a = eta (1 - beta) lam, and the Jury
    conditions give 0 < a < 2 (1 + beta)."""
    lam = np.linalg.eigvals(p @ h)
    if np.any(np.abs(lam.imag) > 1e-9 * np.abs(lam.real).max()) or np.any(lam.real <= 0):
        raise ValueError(f"P H has non-real or non-positive eigenvalues: {lam}")
    return 2.0 * (1.0 + beta) / ((1.0 - beta) * float(lam.real.max()))


def stability_bound_bisect(p: np.ndarray, h: np.ndarray, beta: float, iters: int = 80) -> float:
    """Numerical check of stability_bound: bisection on rho(J(eta)) < 1 inside [0.5, 1.5] x the analytic bound."""
    est = stability_bound(p, h, beta)
    lo, hi = 0.5 * est, 1.5 * est
    if not (
        spectral_radius(step_matrix(p, h, lo, beta))
        < 1.0
        < spectral_radius(step_matrix(p, h, hi, beta))
    ):
        raise ValueError("stability bound not bracketed")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if spectral_radius(step_matrix(p, h, mid, beta)) < 1.0:
            lo = mid
        else:
            hi = mid
    return lo


def local_modes(j: np.ndarray) -> list[dict]:
    """Eigenvalues of a fixed-system step matrix with Im >= 0: modulus, rotation per step omega, and the
    switching gap K at which a period 2K equals half the mode's natural period (primary parametric resonance,
    2K = pi / omega)."""
    out = []
    for z in np.linalg.eigvals(j):
        if z.imag < -1e-12:
            continue
        w = float(abs(math.atan2(z.imag, z.real)))
        out.append(
            {
                "abs": float(abs(z)),
                "omega": w,
                "K_pred": (math.pi / (2.0 * w)) if w > 1e-12 else None,
            }
        )
    return sorted(out, key=lambda d: -d["abs"])


# ---------------------------------------------------------------- schedules
def delta(k: int) -> int:
    if k % 4:
        raise ValueError(f"K={k}: d = K/4 is not an integer")
    return k // 4


def gaps_f(k: int) -> list[int]:
    return [k, k]


def gaps_p(k: int) -> list[int]:
    d = delta(k)
    return [k - d, k + d]


def window_multiset(k: int) -> list[int]:
    """One J window: the gap multiset of WINDOW // (2K) repetitions of P (sums to WINDOW)."""
    n = WINDOW // (2 * k)
    d = delta(k)
    return [k - d] * n + [k + d] * n


def schedule_j(k: int, schedule_seed: int, n_windows: int) -> list[list[int]]:
    rng = np.random.default_rng(schedule_seed)
    base = np.array(window_multiset(k))
    return [[int(g) for g in rng.permutation(base)] for _ in range(n_windows)]


def expand(gaps: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Per-step preconditioner index (0 = A, 1 = B; gaps alternate starting with A) and age a_t = t - t_refresh."""
    idx = np.concatenate([np.full(g, i % 2, dtype=np.int64) for i, g in enumerate(gaps)])
    age = np.concatenate([np.arange(g) for g in gaps])
    return idx, age


def schedule_product(ja: np.ndarray, jb: np.ndarray, gaps: list[int]) -> np.ndarray:
    """Time-ordered product over one pass of gaps (later factors on the left); ja/jb may be stacks (..., 4, 4)."""
    cache: dict[tuple[int, int], np.ndarray] = {}
    m = np.broadcast_to(np.eye(4), ja.shape).copy()
    for i, g in enumerate(gaps):
        key = (i % 2, g)
        if key not in cache:
            cache[key] = np.linalg.matrix_power(ja if i % 2 == 0 else jb, g)
        m = cache[key] @ m
    return m


def log_spectral_radius(m: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(spectral_radius(m))


def scaled_product_logs(
    ja: np.ndarray, jb: np.ndarray, gaps: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """log rho and log ||.||_2 of the schedule product over gaps (stacks (C,4,4)), rescaling the running product
    after every gap and accumulating the log scales, so long products (a 1024-step J window) neither underflow
    nor overflow. Same value as log_spectral_radius(schedule_product(...)) where that is finite."""
    cache: dict[tuple[int, int], np.ndarray] = {}
    m = np.broadcast_to(np.eye(4), ja.shape).copy()
    acc = np.zeros(ja.shape[0])
    for i, g in enumerate(gaps):
        key = (i % 2, g)
        if key not in cache:
            cache[key] = np.linalg.matrix_power(ja if i % 2 == 0 else jb, g)
        m = cache[key] @ m
        sc = np.max(np.abs(m), axis=(-2, -1))
        m = m / sc[:, None, None]
        acc += np.log(sc)
    return log_spectral_radius(m) + acc, np.log(np.linalg.norm(m, 2, axis=(-2, -1))) + acc


def gaps_pbal(k: int) -> list[int]:
    """Secondary control S6 (not in G1-G3): periodic like P, but A and B each take one short and one long gap per
    period 4K, so per window A and B dwell WINDOW/2 steps each (P gives A only short gaps)."""
    d = delta(k)
    return [k - d, k + d, k + d, k - d]


def stationary_noise(
    bs: dict, gaps: list[int], m: np.ndarray, log_rho: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For unit gradient noise (sigma = 1): RMS ||x|| of the stationary distribution at period boundaries,
    sqrt(trace S) with S = M S M^T + Q and Q the noise covariance one period accumulates (NaN unless rho(M) < 1),
    and ||M^PERIODS||_2, the largest deterministic transient left at the trajectory endpoint from ||x_0|| = 1."""
    c = m.shape[0]
    idx = expand(gaps)[0]
    pp = np.stack([bs["pa"], bs["pb"]], axis=1)
    jj = np.stack([bs["ja"], bs["jb"]], axis=1)
    q = np.zeros((c, 4, 4))
    for t in idx:
        nn = np.stack(
            [noise_matrix(pp[ci, t], bs["eta"][ci], bs["beta"][ci], 1.0) for ci in range(c)]
        )
        q = jj[:, t] @ q @ np.swapaxes(jj[:, t], -1, -2) + nn @ np.swapaxes(nn, -1, -2)
    rms = np.full(c, np.nan)
    ok = log_rho < 0
    if np.any(ok):
        kron = np.einsum("cij,ckl->cikjl", m[ok], m[ok]).reshape(-1, 16, 16)
        sig = np.linalg.solve(np.eye(16)[None] - kron, q[ok].reshape(-1, 16, 1)).reshape(-1, 4, 4)
        rms[ok] = np.sqrt(np.trace(sig, axis1=-2, axis2=-1))
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        trans = np.linalg.norm(np.linalg.matrix_power(m, PERIODS), 2, axis=(-2, -1))
    return rms, trans


def lyapunov_per_step(
    ja: np.ndarray, jb: np.ndarray, windows: list[list[int]], fit_from: int
) -> np.ndarray:
    """Growth rate per step of the product over a gap sequence (stacks over the leading axis), from a fixed start
    vector, renormalised after every gap; mean log growth per window over windows[fit_from:], divided by WINDOW."""
    c = ja.shape[0]
    v = np.full((c, 4), 0.5)
    pw: dict[tuple[int, int], np.ndarray] = {}
    per_window = []
    for gaps in windows:
        acc = np.zeros(c)
        for i, g in enumerate(gaps):
            key = (i % 2, g)
            if key not in pw:
                pw[key] = np.linalg.matrix_power(ja if i % 2 == 0 else jb, g)
            v = np.einsum("cij,cj->ci", pw[key], v)
            n = np.linalg.norm(v, axis=1)
            acc += np.log(n)
            v = v / n[:, None]
        per_window.append(acc)
    return np.mean(np.array(per_window)[fit_from:], axis=0) / WINDOW


# ---------------------------------------------------------------- base systems
def base_systems() -> dict:
    """The 180 fixed systems (kappa, phi, beta, f) stacked along axis 0."""
    keys = list(product(KAPPAS, PHIS_DEG, BETAS, FRACTIONS))
    hs, pas, pbs, ja, jb, eta_star, eta_bis, eta, modes = [], [], [], [], [], [], [], [], []
    for kappa, phi, beta, f in keys:
        h = hessian(kappa)
        pa, pb = preconditioners(kappa, phi)
        es = stability_bound(pa, h, beta)
        e = f * es
        hs.append(h)
        pas.append(pa)
        pbs.append(pb)
        eta_star.append(es)
        eta_bis.append(stability_bound_bisect(pa, h, beta))
        eta.append(e)
        ja.append(step_matrix(pa, h, e, beta))
        jb.append(step_matrix(pb, h, e, beta))
        modes.append(local_modes(ja[-1]))
    ja, jb = np.array(ja), np.array(jb)
    return {
        "keys": keys,
        "h": np.array(hs),
        "hdiag": np.array([np.diag(h) for h in hs]),
        "pa": np.array(pas),
        "pb": np.array(pbs),
        "beta": np.array([k[2] for k in keys]),
        "eta_star": np.array(eta_star),
        "eta_bisect": np.array(eta_bis),
        "eta": np.array(eta),
        "ja": ja,
        "jb": jb,
        "rho_a": spectral_radius(ja),
        "rho_b": spectral_radius(jb),
        "modes": modes,
    }


def initial_thetas(n: int | None = None) -> np.ndarray:
    out = []
    for s in range(N_SEEDS if n is None else n):
        v = np.random.default_rng(INIT_SEED_BASE + s).standard_normal(2)
        out.append(v / np.linalg.norm(v))
    return np.array(out)


# ---------------------------------------------------------------- trajectories (the recurrence, not J)
def simulate(
    pa: np.ndarray,
    pb: np.ndarray,
    hdiag: np.ndarray,
    eta: np.ndarray,
    beta: np.ndarray,
    idx: np.ndarray,
    record_every: int,
    sigma: float,
    theta0: np.ndarray,
    rng: np.random.Generator | None,
) -> np.ndarray:
    """Run m <- beta m + (1-beta)(H theta + sigma xi); theta <- theta - eta P_t m for C systems x S runs.

    pa, pb (C,2,2); hdiag (C,2); eta, beta (C,); idx (T,) shared or (S,T) per run (0 = P_A, 1 = P_B);
    theta0 (S,2) unit vectors, m0 = 0. The state is kept as x = s * y with log s accumulated and y renormalised
    every RENORM_EVERY steps (exact for the linear map; the noise enters y scaled by 1/s), so nothing overflows.
    Returns log ||x_t|| at t = 0, record_every, 2 record_every, ... (C, S, T // record_every + 1)."""
    c, s = pa.shape[0], theta0.shape[0]
    per_run = idx.ndim == 2
    n_steps = idx.shape[-1]
    pp = np.stack([pa, pb], axis=1)  # (C,2,2,2)
    th = np.broadcast_to(theta0, (c, s, 2)).copy()
    m = np.zeros((c, s, 2))
    logs = np.zeros((c, s))
    b = beta[:, None, None]
    e = eta[:, None, None]
    hd = hdiag[:, None, :]
    out = np.zeros((c, s, n_steps // record_every + 1))
    k = 1
    for t in range(n_steps):
        g = hd * th
        if sigma > 0.0:
            scale = sigma * np.exp(np.minimum(-logs, 700.0))
            g = g + scale[..., None] * rng.standard_normal((c, s, 2))
        m = b * m + (1.0 - b) * g
        if per_run:
            upd = np.einsum("csij,csj->csi", pp[:, idx[:, t]], m)
        else:
            upd = np.einsum("cij,csj->csi", pp[:, idx[t]], m)
        th = th - e * upd
        last = (t + 1) % record_every == 0
        if last or (t + 1) % RENORM_EVERY == 0:
            n = np.sqrt(np.sum(th * th, axis=-1) + np.sum(m * m, axis=-1))
            logs = logs + np.log(n)
            th = th / n[..., None]
            m = m / n[..., None]
        if last:
            out[..., k] = logs
            k += 1
    return out


def fit_slope(logs: np.ndarray, fit_from: int) -> np.ndarray:
    """Least-squares slope of logs[..., fit_from:] against the record index (growth per record interval)."""
    y = logs[..., fit_from:]
    x = np.arange(y.shape[-1], dtype=float)
    x = x - x.mean()
    return np.sum((y - y.mean(axis=-1, keepdims=True)) * x, axis=-1) / np.sum(x * x)


# ---------------------------------------------------------------- arms
def _system_row(bs: dict, ci: int) -> dict:
    kappa, phi, beta, f = bs["keys"][ci]
    return {
        "kappa": kappa,
        "phi": phi,
        "beta": beta,
        "f": f,
        "eta_star": float(bs["eta_star"][ci]),
        "eta_bisect": float(bs["eta_bisect"][ci]),
        "eta": float(bs["eta"][ci]),
        "rho_fixed": float(max(bs["rho_a"][ci], bs["rho_b"][ci])),
        "rho_a": float(bs["rho_a"][ci]),
        "rho_b": float(bs["rho_b"][ci]),
    }


def floquet_rows(arm: str, bs: dict) -> list[dict]:
    """Deterministic matrix results per (system, K) for arm F or P (and J's products for J)."""
    rows = []
    for k in KS if arm == "F" else KS_PJ:
        if arm in ("F", "P"):
            gaps = gaps_f(k) if arm == "F" else gaps_p(k)
            lr, lnm = scaled_product_logs(bs["ja"], bs["jb"], gaps)
            m = schedule_product(
                bs["ja"], bs["jb"], gaps
            )  # <= 128 steps: finite (noise prediction only)
            rms, trans = stationary_noise(bs, gaps, m, lr)
            for ci in range(len(bs["keys"])):
                r = _system_row(bs, ci)
                r.update(K=k, period=2 * k, log_rho=float(lr[ci]), norm_M=float(np.exp(lnm[ci])))
                r["reliable"] = bool(lr[ci] - lnm[ci] >= math.log(RELIABLE_RATIO))
                r["amplified"] = bool(r["rho_fixed"] < 1.0 and r["log_rho"] >= AMP)
                r["stationary_rms_unit"] = None if np.isnan(rms[ci]) else float(rms[ci])
                r["transient_end"] = float(trans[ci])
                rows.append(r)
        else:
            gam = np.zeros((len(bs["keys"]), N_SEEDS))
            rep = np.zeros((len(bs["keys"]), N_SEEDS))
            rep_ok = np.zeros((len(bs["keys"]), N_SEEDS), dtype=bool)
            a_dwell = []
            for sd in range(N_SEEDS):
                windows = schedule_j(k, SCHEDULE_SEED_BASE + sd, J_WINDOWS)
                gam[:, sd] = lyapunov_per_step(bs["ja"], bs["jb"], windows, J_FIT_FROM)
                lr_rep, lnm_rep = scaled_product_logs(bs["ja"], bs["jb"], windows[0])
                rep[:, sd] = lr_rep / WINDOW
                rep_ok[:, sd] = lr_rep - lnm_rep >= math.log(RELIABLE_RATIO)
                a_dwell.extend(int(sum(w[0::2])) for w in windows)
            lr_pbal, _ = scaled_product_logs(bs["ja"], bs["jb"], gaps_pbal(k))
            for ci in range(len(bs["keys"])):
                r = _system_row(bs, ci)
                r.update(K=k, period=2 * k, gamma_J=gam[ci].tolist(), gamma_Jrep=rep[ci].tolist())
                r["Jrep_reliable"] = rep_ok[ci].tolist()
                r["gamma_Pbal"] = float(lr_pbal[ci]) / (4 * k)
                r["J_A_dwell_per_window"] = {
                    "min": min(a_dwell),
                    "mean": float(np.mean(a_dwell)),
                    "max": max(a_dwell),
                    "P": (k - delta(k)) * (WINDOW // (2 * k)),
                }
                r["amplified_J"] = [
                    bool(r["rho_fixed"] < 1.0 and g * 2 * k >= AMP) for g in gam[ci]
                ]
                rows.append(r)
    return rows


def trajectory_stats(arm: str, bs: dict, k: int, sigma_i: int, theta0: np.ndarray) -> dict:
    sigma = SIGMAS[sigma_i]
    rng = np.random.default_rng([NOISE_SEED_BASE, ARM_CODE[arm], k, sigma_i]) if sigma > 0 else None
    if arm in ("F", "P"):
        gaps = gaps_f(k) if arm == "F" else gaps_p(k)
        idx = np.tile(expand(gaps)[0], PERIODS)
        logs = simulate(
            bs["pa"], bs["pb"], bs["hdiag"], bs["eta"], bs["beta"], idx, 2 * k, sigma, theta0, rng
        )
        fit_from = FIT_FROM
    else:
        idx = np.stack(
            [
                expand([g for w in schedule_j(k, SCHEDULE_SEED_BASE + sd, J_WINDOWS) for g in w])[0]
                for sd in range(theta0.shape[0])
            ]
        )
        logs = simulate(
            bs["pa"], bs["pb"], bs["hdiag"], bs["eta"], bs["beta"], idx, WINDOW, sigma, theta0, rng
        )
        fit_from = J_FIT_FROM
    return {
        "slope": fit_slope(logs, fit_from),  # per period (F/P) or per window (J)
        "grew": logs[..., -1] > logs[..., fit_from],
        "final_log": logs[..., -1],
        "max_log": logs.max(axis=-1),
    }


def _json_default(o):
    if isinstance(o, (np.generic,)):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def run_arm(arm: str, out: Path) -> dict:
    if (out / arm / "result.json").exists():
        raise FileExistsError(
            f"{out / arm / 'result.json'} exists: use a fresh OUT for every attempt"
        )
    t0, c0 = time.time(), time.process_time()
    bs = base_systems()
    rows = floquet_rows(arm, bs)
    theta0 = initial_thetas()
    by_key = {(r["kappa"], r["phi"], r["beta"], r["f"], r["K"]): r for r in rows}
    for k in KS if arm == "F" else KS_PJ:
        for si, sigma in enumerate(SIGMAS):
            st = trajectory_stats(arm, bs, k, si, theta0)
            for ci, key in enumerate(bs["keys"]):
                r = by_key[(*key, k)]
                r.setdefault("traj", {})[str(sigma)] = {
                    "slope": st["slope"][ci].tolist(),
                    "grew": st["grew"][ci].tolist(),
                    "final_log": st["final_log"][ci].tolist(),
                    "max_log": st["max_log"][ci].tolist(),
                }
    result = {
        "arm": arm,
        "rows": rows,
        "modes": [{"key": list(k), "modes": md} for k, md in zip(bs["keys"], bs["modes"])],
        "provenance": provenance(out),
        "wall_seconds": time.time() - t0,
        "cpu_seconds": time.process_time() - c0,
    }
    (out / arm).mkdir(parents=True, exist_ok=True)
    (out / arm / "result.json").write_text(json.dumps(result, default=_json_default))
    return result


# ---------------------------------------------------------------- criteria (protected)
def grid_index(row: dict) -> tuple[int, ...]:
    return (
        KAPPAS.index(row["kappa"]),
        PHIS_DEG.index(row["phi"]),
        BETAS.index(row["beta"]),
        FRACTIONS.index(row["f"]),
        KS.index(row["K"]),
    )


def clusters(points: set[tuple[int, ...]]) -> list[set[tuple[int, ...]]]:
    """Connected components under grid adjacency (one axis index differs by 1, all others equal). K adjacency
    is by index in KS, so on the K >= 4 sub-grid K=4 and K=8 are neighbours as on the full grid."""
    left, comps = set(points), []
    while left:
        stack = [left.pop()]
        comp = set(stack)
        while stack:
            p = stack.pop()
            for ax in range(len(p)):
                for d in (-1, 1):
                    q = p[:ax] + (p[ax] + d,) + p[ax + 1 :]
                    if q in left:
                        left.remove(q)
                        comp.add(q)
                        stack.append(q)
        comps.append(comp)
    return sorted(comps, key=len, reverse=True)


def criteria(f_rows: list[dict], p_rows: list[dict], j_rows: list[dict]) -> dict:
    """G1-G3 of research/work/T-0009/plan.md, evaluated on the arm results."""
    amp = {grid_index(r): r for r in f_rows if r["amplified"]}
    comps = clusters(set(amp))
    small = {i for i, x in enumerate(FRACTIONS) if x in SMALL_F}
    qual = [c for c in comps if len(c) >= CLUSTER_MIN and any(p[3] in small for p in c)]
    g1 = bool(qual)

    def g2_ok(r: dict) -> bool:
        sl = np.array(r["traj"]["0.0"]["slope"])
        tol = max(G2_REL * abs(r["log_rho"]), G2_ABS)
        return bool(abs(float(np.median(sl)) - r["log_rho"]) <= tol)

    in_qual = [amp[p] for c in qual for p in c]
    g2_cluster = all(g2_ok(r) and all(r["traj"]["0.0"]["grew"]) for r in in_qual)
    graded = [r for r in f_rows if abs(r["log_rho"]) >= AMP and r["reliable"]]
    share = float(np.mean([g2_ok(r) for r in graded])) if graded else 0.0
    g2 = bool(g1 and g2_cluster and share >= G2_GRID_SHARE)

    jmap = {grid_index(r): r for r in j_rows}
    differ: dict[tuple[int, ...], dict] = {}
    for r in p_rows:
        gi = grid_index(r)
        j = jmap[gi]
        k = r["K"]
        g_p = r["log_rho"] / (2 * k)
        gj = np.array(j["gamma_J"])
        n_amp_j = int(sum(j["amplified_J"]))
        flip = (r["amplified"] and N_SEEDS - n_amp_j >= G3_FLIP_SEEDS) or (
            (not r["amplified"]) and n_amp_j >= G3_FLIP_SEEDS
        )
        rate = abs(g_p - float(np.median(gj))) * 2 * k >= AMP and (g_p < gj.min() or g_p > gj.max())
        if flip or rate:
            differ[gi] = {
                "flip": bool(flip),
                "rate": bool(rate),
                "amp_any": bool(r["amplified"] or float(np.median(gj)) * 2 * k >= AMP),
                "p_more_unstable": bool(g_p > float(np.median(gj))),
            }
    dcomps = clusters(set(differ))
    g3_comps = [c for c in dcomps if len(c) >= CLUSTER_MIN and any(differ[p]["amp_any"] for p in c)]
    g3 = bool(g3_comps)

    status = (
        "supported"
        if (g1 and g2 and g3)
        else ("challenged" if (not g1 or (g2 and not g3)) else "check")
    )
    return {
        "G1": g1,
        "G1_detail": {
            "n_amplified": len(amp),
            "cluster_sizes": [len(c) for c in comps],
            "qualifying_cluster_sizes": [len(c) for c in qual],
            "n_amplified_small_f": sum(1 for p in amp if p[3] in small),
        },
        "G2": g2,
        "G2_detail": {
            "cluster_configs": len(in_qual),
            "cluster_all_match_and_grow": bool(g2_cluster),
            "grid_graded": len(graded),
            "grid_share_match": share,
            "unreliable_excluded": sum(
                1 for r in f_rows if abs(r["log_rho"]) >= AMP and not r["reliable"]
            ),
        },
        "G3": g3,
        "G3_detail": {
            "n_differ": len(differ),
            "n_flip": sum(d["flip"] for d in differ.values()),
            "n_rate": sum(d["rate"] for d in differ.values()),
            "n_p_more_unstable": sum(d["p_more_unstable"] for d in differ.values()),
            "cluster_sizes": [len(c) for c in dcomps],
            "qualifying_cluster_sizes": [len(c) for c in g3_comps],
            "qualifying_p_more_unstable": sum(
                differ[p]["p_more_unstable"] for c in g3_comps for p in c
            ),
            "qualifying_configs": sum(len(c) for c in g3_comps),
        },
        "status_by_rule": status,
    }


# ---------------------------------------------------------------- secondary reports (not in the verdict)
def noise_report(rows: list[dict], sigma: float) -> dict:
    """S3 for one arm and one noise level, by the Floquet class of each cell (reported apart from G1-G3).

    amplified (log rho >= AMP): per seed, did log||x|| grow over periods FIT_FROM..PERIODS (the divergence
    fraction), and the median-slope error against log rho (G2 tolerance). marginal (|log rho| < AMP): grew fraction
    only. decaying (log rho <= -AMP): a stationary noise floor only where the deterministic transient left at the
    endpoint, ||M^PERIODS||, is <= STATIONARY_TRANSIENT x the predicted floor sigma*sqrt(trace S); there the RMS of
    the 20 endpoint norms is compared with the prediction. Other decaying cells are finite-horizon endpoints."""
    s = str(sigma)
    amp = [r for r in rows if r["log_rho"] >= AMP]
    marg = [r for r in rows if abs(r["log_rho"]) < AMP]
    dec = [r for r in rows if r["log_rho"] <= -AMP]
    out: dict = {"n_amplified": len(amp), "n_marginal": len(marg), "n_decaying": len(dec)}
    if amp:
        grew = np.array([r["traj"][s]["grew"] for r in amp], dtype=float)
        err = np.array([abs(float(np.median(r["traj"][s]["slope"])) - r["log_rho"]) for r in amp])
        tol = np.array([max(G2_REL * abs(r["log_rho"]), G2_ABS) for r in amp])
        out["amplified"] = {
            "divergence_fraction_seeds": float(grew.mean()),
            "cells_all_seeds_grew": int((grew.min(axis=1) == 1).sum()),
            "slope_abs_err_median": float(np.median(err)),
            "slope_abs_err_max": float(err.max()),
            "share_within_G2_tol": float(np.mean(err <= tol)),
        }
    if marg:
        out["marginal_grew_fraction_seeds"] = float(
            np.mean([r["traj"][s]["grew"] for r in marg], dtype=float)
        )
    stat, fin = [], []
    for r in dec:
        floor = None if r["stationary_rms_unit"] is None else sigma * r["stationary_rms_unit"]
        if floor is not None and r["transient_end"] <= STATIONARY_TRANSIENT * floor:
            rms = math.sqrt(float(np.mean(np.exp(2.0 * np.array(r["traj"][s]["final_log"])))))
            stat.append(math.log10(rms / floor))
        else:
            fin.append(float(np.median(r["traj"][s]["final_log"])) / math.log(10))
    if stat:
        st = np.array(stat)
        out["stationary_floor"] = {
            "n_cells": len(st),
            "log10_rms_over_pred_median": float(np.median(st)),
            "log10_rms_over_pred_p10_p90": [
                float(np.percentile(st, 10)),
                float(np.percentile(st, 90)),
            ],
            "share_within_factor_1.5": float(np.mean(np.abs(st) <= math.log10(1.5))),
        }
    out["finite_horizon_decaying"] = {
        "n_cells": len(fin),
        "median_final_log10_norm": float(np.median(fin)) if fin else None,
    }
    return out


def pbal_report(p_rows: list[dict], j_rows: list[dict]) -> dict:
    """S6 (descriptive, not G3): where P and J flip classification as in G3, does the balanced-dwell periodic
    schedule Pbal side with P (periodicity) or with J (dwell balance)? Closer per-step growth rate decides."""
    jmap = {grid_index(r): r for r in j_rows}
    flips = side_p = 0
    for r in p_rows:
        j = jmap[grid_index(r)]
        k = r["K"]
        n_amp_j = int(sum(j["amplified_J"]))
        flip = (r["amplified"] and N_SEEDS - n_amp_j >= G3_FLIP_SEEDS) or (
            (not r["amplified"]) and n_amp_j >= G3_FLIP_SEEDS
        )
        if flip:
            flips += 1
            g_p, g_j, g_b = r["log_rho"] / (2 * k), float(np.median(j["gamma_J"])), j["gamma_Pbal"]
            side_p += int(abs(g_b - g_p) < abs(g_b - g_j))
    dwell = {str(r["K"]): r["J_A_dwell_per_window"] for r in j_rows}
    return {
        "n_flip_cells": flips,
        "pbal_closer_to_P": side_p,
        "pbal_closer_to_J": flips - side_p,
        "amplified_P": sum(r["amplified"] for r in p_rows),
        "amplified_Pbal": sum(r["gamma_Pbal"] * 2 * r["K"] >= AMP for r in j_rows),
        "J_A_dwell_per_window_by_K": dwell,
    }


def secondary(
    f_rows: list[dict], p_rows: list[dict], j_rows: list[dict], modes: list[dict]
) -> dict:
    mode_by = {tuple(m["key"]): m["modes"] for m in modes}
    out: dict = {}
    out["S1_amplified_by_beta"] = {
        str(b): sum(r["amplified"] for r in f_rows if r["beta"] == b) for b in BETAS
    }
    out["S1_amplified_by_f"] = {
        str(f): sum(r["amplified"] for r in f_rows if r["f"] == f) for f in FRACTIONS
    }
    out["S1_amplified_by_kappa_phi"] = {
        f"{k:g}/{p:g}": sum(r["amplified"] for r in f_rows if r["kappa"] == k and r["phi"] == p)
        for k in KAPPAS
        for p in PHIS_DEG
    }
    peaks, bands = [], {"none": 0, "interior_peak": 0, "peak_at_K2": 0, "peak_at_K64": 0}
    for key in product(KAPPAS, PHIS_DEG, BETAS, FRACTIONS):
        rs = sorted(
            (r for r in f_rows if (r["kappa"], r["phi"], r["beta"], r["f"]) == key),
            key=lambda r: r["K"],
        )
        rate = [r["log_rho"] / (2 * r["K"]) for r in rs]
        i = int(np.argmax(rate))
        amp_ks = [r["K"] for r in rs if r["amplified"]]
        if not amp_ks:
            bands["none"] += 1
        elif i == 0:
            bands["peak_at_K2"] += 1
        elif i == len(rs) - 1:
            bands["peak_at_K64"] += 1
        else:
            bands["interior_peak"] += 1
        if amp_ks:
            peaks.append(
                {
                    "key": list(key),
                    "amplified_K": amp_ks,
                    "peak_K": rs[i]["K"],
                    "peak_rate_per_step": rate[i],
                    "K_pred_modes": [m["K_pred"] for m in mode_by[key]],
                }
            )
    out["S2_band_shape"] = bands
    out["S1_peaks"] = peaks
    out["S3_noise"] = {
        arm: {str(sig): noise_report(rows, sig) for sig in SIGMAS[1:]}
        for arm, rows in (("F", f_rows), ("P", p_rows))
    }
    jrep_vs_fresh = [
        abs(float(np.median(r["gamma_Jrep"])) - float(np.median(r["gamma_J"]))) * 2 * r["K"]
        for r in j_rows
    ]
    out["S4_Jrep_vs_Jfresh_median_abs_diff_per_period"] = float(np.median(jrep_vs_fresh))
    j_traj_ok = [
        abs(float(np.median(r["traj"]["0.0"]["slope"])) / WINDOW - float(np.median(r["gamma_J"])))
        * 2
        * r["K"]
        <= max(G2_REL * abs(float(np.median(r["gamma_J"]))) * 2 * r["K"], G2_ABS)
        for r in j_rows
        if abs(float(np.median(r["gamma_J"]))) * 2 * r["K"] >= AMP
    ]
    out["S4_J_traj_vs_product_share"] = float(np.mean(j_traj_ok)) if j_traj_ok else None
    p_ok = [
        abs(float(np.median(r["traj"]["0.0"]["slope"])) - r["log_rho"])
        <= max(G2_REL * abs(r["log_rho"]), G2_ABS)
        for r in p_rows
        if abs(r["log_rho"]) >= AMP and r["reliable"]
    ]
    out["S5_P_traj_vs_floquet_share"] = float(np.mean(p_ok)) if p_ok else None
    out["S5_amplified_F_vs_P_K_ge_4"] = {
        "F": sum(r["amplified"] for r in f_rows if r["K"] >= 4),
        "P": sum(r["amplified"] for r in p_rows),
        "J_median": int(
            sum(bool(np.median([float(a) for a in r["amplified_J"]]) >= 0.5) for r in j_rows)
        ),
    }
    out["S6_balanced_dwell_control"] = pbal_report(p_rows, j_rows)
    out["eta_star_max_rel_err_vs_bisect"] = float(
        max(abs(r["eta_star"] - r["eta_bisect"]) / r["eta_star"] for r in f_rows)
    )
    out["max_rho_fixed"] = float(max(r["rho_fixed"] for r in f_rows))
    return out


def summarize(out: Path) -> dict:
    res = {a: json.loads((out / a / "result.json").read_text()) for a in ARMS}
    crit = criteria(res["F"]["rows"], res["P"]["rows"], res["J"]["rows"])
    sec = secondary(res["F"]["rows"], res["P"]["rows"], res["J"]["rows"], res["F"]["modes"])
    commits = {a: res[a]["provenance"]["commit"] for a in ARMS}
    dirty = {a: res[a]["provenance"]["dirty"] for a in ARMS}
    summary = {
        "criteria": crit,
        "secondary": sec,
        "arms": {
            a: {
                "commit": commits[a],
                "dirty": dirty[a],
                "wall_seconds": res[a]["wall_seconds"],
                "cpu_seconds": res[a]["cpu_seconds"],
            }
            for a in ARMS
        },
        "one_clean_commit": len(set(commits.values())) == 1 and not any(dirty.values()),
        "constants": {
            "AMP": AMP,
            "CLUSTER_MIN": CLUSTER_MIN,
            "SMALL_F": SMALL_F,
            "PERIODS": PERIODS,
            "FIT_FROM": FIT_FROM,
            "J_WINDOWS": J_WINDOWS,
            "N_SEEDS": N_SEEDS,
            "WINDOW": WINDOW,
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    (out / "summary.md").write_text(render_md(summary, res["F"]["rows"]))
    write_tables(out, res)
    return summary


def write_tables(out: Path, res: dict) -> None:
    """Compact per-config CSV tables (medians over seeds) for the record; result.json keeps every seed."""
    keys = ["kappa", "phi", "beta", "f", "K", "eta", "rho_fixed"]
    for arm in ARMS:
        rows = res[arm]["rows"]
        if arm == "J":
            cols = keys + ["gamma_J_med", "gamma_J_min", "gamma_J_max", "gamma_Jrep_med", "n_amp_J"]
            cols += ["gamma_Pbal"]
        else:
            cols = keys + ["log_rho", "norm_M", "reliable", "amplified"]
            cols += ["stationary_rms_unit", "transient_end"]
        cols += [f"slope_med_s{s}" for s in SIGMAS] + [f"n_grew_s{s}" for s in SIGMAS]
        lines = [",".join(cols)]
        for r in rows:
            vals = [r[k] for k in keys]
            if arm == "J":
                gj = r["gamma_J"]
                vals += [float(np.median(gj)), min(gj), max(gj), float(np.median(r["gamma_Jrep"]))]
                vals += [int(sum(r["amplified_J"])), r["gamma_Pbal"]]
            else:
                vals += [r["log_rho"], r["norm_M"], int(r["reliable"]), int(r["amplified"])]
                vals += [r["stationary_rms_unit"], r["transient_end"]]
            vals += [float(np.median(r["traj"][str(s)]["slope"])) for s in SIGMAS]
            vals += [int(sum(r["traj"][str(s)]["grew"])) for s in SIGMAS]
            lines.append(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in vals))
        (out / f"configs_{arm}.csv").write_text("\n".join(lines) + "\n")


def render_md(summary: dict, f_rows: list[dict]) -> str:
    c = summary["criteria"]
    lines = [
        "# E · H02-P0 parametric oscillator: summary",
        "",
        f"status by the pre-registered rule: **{c['status_by_rule']}**  (G1 {c['G1']}, G2 {c['G2']}, G3 {c['G3']})",
        f"one clean commit: {summary['one_clean_commit']}",
        "",
        "## Criteria",
        "```",
        json.dumps(c, indent=2, default=_json_default),
        "```",
        "## Amplified F configs: log rho(M_F) per period, rows (kappa, phi, beta), columns f x K",
        "",
    ]
    hdr = "| kappa | phi | beta | " + " | ".join(f"f{f}/K{k}" for f in FRACTIONS for k in KS) + " |"
    lines += [hdr, "|" + "---|" * (3 + len(FRACTIONS) * len(KS))]
    by = {(r["kappa"], r["phi"], r["beta"], r["f"], r["K"]): r for r in f_rows}
    for kappa, phi, beta in product(KAPPAS, PHIS_DEG, BETAS):
        cells = []
        for f in FRACTIONS:
            for k in KS:
                r = by[(kappa, phi, beta, f, k)]
                cells.append(f"**{r['log_rho']:.2f}**" if r["amplified"] else ".")
        lines.append(f"| {kappa:g} | {phi:g} | {beta:g} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Secondary (not in the verdict)",
        "```",
        json.dumps(
            {k: v for k, v in summary["secondary"].items() if k != "S1_peaks"},
            indent=2,
            default=_json_default,
        ),
        "```",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- provenance and CLI
def provenance(out: Path) -> dict:
    def git(*a: str) -> str:
        try:
            return subprocess.run(
                ["git", *a], capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""

    status = [ln for ln in git("status", "--porcelain").splitlines() if ln]
    try:
        rel = str(out.resolve().relative_to(Path(git("rev-parse", "--show-toplevel")).resolve()))
        status = [ln for ln in status if not ln[3:].startswith(rel)]
    except ValueError:
        pass
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(status),
        "dirty_files": status[:20],
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "host": platform.node(),
        "argv": sys.argv,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="h02_p0")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=ARMS, required=True)
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--out", type=Path, required=True)
    fq = sub.add_parser("floquet")
    fq.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        res = run_arm(a.arm, a.out)
        print(f"arm {a.arm}: {len(res['rows'])} rows, {res['wall_seconds']:.1f} s wall")
    elif a.cmd == "summarize":
        sm = summarize(a.out)
        print(json.dumps(sm["criteria"], indent=2))
    else:
        bs = base_systems()
        rows = floquet_rows("F", bs)
        (a.out / "floquet_F.json").write_text(
            json.dumps({"rows": rows, "provenance": provenance(a.out)})
        )
        n_amp = sum(r["amplified"] for r in rows)
        print(f"F Floquet: {len(rows)} configs, {n_amp} amplified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
