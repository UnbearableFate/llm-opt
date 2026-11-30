"""H06-P0 core: two quadratics, the switching path, GD tracking and the counterdiabatic controls.

docs/start/H06_counterdiabatic_training.md § 4 P0 (algorithm § 2); design and rule:
src/physopt/configs/h06_p0/DESIGN.md. Pure numpy float64.

System (one instance = one index i; the same Q, centres and noise draws for every kappa, phi, w, sigma):
    L_D(theta) = (theta - c_D)^T H_D (theta - c_D) / 2,  D in {A, B}
    H_A = Q diag(lam) Q^T, lam_k = kappa^{k/(d-1)} (k = 0..d-1, geometric on [1, kappa])
    H_B = R H_A R^T, R rotates eigen-slot k with slot k + d/2 by phi for even k < d/2 (d = 2: slot 0 with 1)
    c_A, c_B independent unit-norm Gaussian directions
    L(theta, lambda) = (1 - lambda) L_A + lambda L_B, theta*(lambda) solved exactly.
Path (doc § 2 with the switch width in steps): u_t = (t - 0.5)/T,
    lambda_t = 0.2 + 0.6 clip((u_t - (1 - w/T)/2) / (w/T), 0, 1),  t = 1..T+1  (lambda_t + lambda_{T+1-t} = 1)
Base: plain GD, eta = 1/lam_max = 1/kappa, theta_1 = theta*(lambda_1) = theta*(0.2).
Gradient noise (relative, isotropic, per domain, per step): g~_D = g_D + sigma ||g_D|| xi_D, xi_D ~ N(0, I/d).
    g = (1 - lambda_t) g~_A + lambda_t g~_B;  h_t = g~_B - g~_A (the observed domain difference).
Control (applied with the base step): delta_t = -alpha (lambda_{t+1} - lambda_t) * v_t with
    exact:   v_t = H_lambda_t^{-1} h_t (true Hessian, every step; oracle)
    diag:    v_t = h_t / diag(H_lambda_t) (true diagonal, every step; oracle)
    lowrank: v_t = U a cached from the last refresh (every K steps, doc § 2 steps 2-3):
             basis 'hist' (the doc): principal directions of the last 2r refresh differences (Gram/SVD),
                 keep singular values > 1e-3 x max, at most r; the current h joins the history after the solve
             basis 'krylov' (diagnostic): Arnoldi basis of span[h, H h, ..., H^{r-1} h] (r - 1 extra products)
             basis 'rand' (diagnostic): a fresh Gaussian r-dimensional subspace per refresh
             C = sym(U^T H_lambda U) (r_eff products), mu = c_mu max(tr(C)/r_eff, 1e-8),
             a = (C + mu I)^{-1} U^T h; disabled until the next refresh if non-finite or residual > 1e-3
    cap (optional, doc § 2 step 4): ||delta|| <= cap x EMA_0.9(||base step||)
Extra plain updates (call-matched baselines): after step t's update, n_t further GD steps at lambda_t with
fresh noise from an arm-specific stream (the path does not advance).
"""

from __future__ import annotations

import numpy as np

T_DEFAULT = 1024
LAM0, LAM1 = 0.2, 0.8
SV_REL = 1e-3  # doc § 2 step 2
RES_MAX = 1e-3  # doc § 2 step 3
EMA_COEF = 0.9  # doc § 2 (norm EMA)
DIVERGE = 1e12  # tracking error above this = divergence

SEED_SYS = 60601
SEED_NOISE = 60602
SEED_EXTRA = 60603
SEED_RAND = 60604


def window_start(T: int = T_DEFAULT) -> int:
    """First step (1-indexed) of the metric window: the first ramp step of the widest switch (w = 128)."""
    return T // 2 - 63


def rotation(Q: np.ndarray, phi: float) -> np.ndarray:
    d = Q.shape[0]
    R = np.eye(d)
    if phi == 0.0:
        return R
    c, s = np.cos(phi), np.sin(phi)
    half = max(d // 2, 1)
    for i in range(0, half, 2):
        j = i + half
        if j >= d:
            break
        qi, qj = Q[:, i], Q[:, j]
        R += (c - 1.0) * (np.outer(qi, qi) + np.outer(qj, qj)) + s * (np.outer(qj, qi) - np.outer(qi, qj))
    return R


def make_system(d: int, kappa: float, phi: float, inst: int) -> dict:
    rng = np.random.default_rng([SEED_SYS, d, inst])
    Q, Rq = np.linalg.qr(rng.standard_normal((d, d)))
    Q = Q * np.sign(np.diag(Rq))
    lam = float(kappa) ** (np.arange(d) / max(d - 1, 1))
    HA = (Q * lam) @ Q.T
    R = rotation(Q, phi)
    HB = R @ HA @ R.T
    HA = 0.5 * (HA + HA.T)
    HB = 0.5 * (HB + HB.T)
    cA = rng.standard_normal(d)
    cA /= np.linalg.norm(cA)
    cB = rng.standard_normal(d)
    cB /= np.linalg.norm(cB)
    return {"d": d, "kappa": float(kappa), "phi": float(phi), "inst": inst, "HA": HA, "HB": HB, "cA": cA,
            "cB": cB, "lam_max": float(lam[-1]), "lam_min": float(lam[0])}


def path(T: int, w: int) -> np.ndarray:
    """lambda_t for t = 1..T+1 (index t - 1)."""
    t = np.arange(1, T + 2, dtype=float)
    u = (t - 0.5) / T
    W = w / T
    return LAM0 + (LAM1 - LAM0) * np.clip((u - (1.0 - W) / 2.0) / W, 0.0, 1.0)


def hess(S: dict, lam: float) -> np.ndarray:
    return (1.0 - lam) * S["HA"] + lam * S["HB"]


def theta_star(S: dict, lam: float) -> np.ndarray:
    b = (1.0 - lam) * S["HA"] @ S["cA"] + lam * S["HB"] @ S["cB"]
    return np.linalg.solve(hess(S, lam), b)


def noise(d: int, inst: int, T: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([SEED_NOISE, d, inst])
    XA = rng.standard_normal((T, d)) / np.sqrt(d)
    XB = rng.standard_normal((T, d)) / np.sqrt(d)
    return XA, XB


def ramp_steps(lams: np.ndarray) -> np.ndarray:
    """Steps t (1-indexed) with lambda_{t+1} != lambda_t."""
    return np.nonzero(np.diff(lams) != 0.0)[0] + 1


def spread(n: int, steps: np.ndarray, T: int) -> np.ndarray:
    """n extra updates spread evenly over the given steps (several per step when n > len(steps))."""
    plan = np.zeros(T, dtype=int)
    m = len(steps)
    for k in range(int(n)):
        plan[steps[int((k + 0.5) * m / n)] - 1] += 1
    return plan


def _basis(kind: str, r: int, hist: list, h: np.ndarray, H: np.ndarray, rng_rand) -> tuple[np.ndarray, int]:
    """Returns (U, basis products used)."""
    d = h.size
    r = min(r, d)
    if kind == "hist":
        if not hist:
            return np.zeros((d, 0)), 0
        M = np.array(hist[-2 * r:]).T
        Ug, sv, _ = np.linalg.svd(M, full_matrices=False)
        if sv.size == 0 or not np.isfinite(sv[0]) or sv[0] <= 0.0:
            return np.zeros((d, 0)), 0
        keep = sv > SV_REL * sv[0]
        U = Ug[:, keep][:, :r]
        U, _ = np.linalg.qr(U)
        return U, 0
    if kind == "krylov":
        # Arnoldi: q_0 = h/||h||, q_k = orthonormalised H q_{k-1}; stops early if the space is invariant
        nh = np.linalg.norm(h)
        if not np.isfinite(nh) or nh <= 0.0:
            return np.zeros((d, 0)), 0
        qs = [h / nh]
        used = 0
        for _ in range(r - 1):
            v = H @ qs[-1]
            used += 1
            nv0 = np.linalg.norm(v)
            Qm = np.array(qs).T
            for _rep in range(2):
                v = v - Qm @ (Qm.T @ v)
            nv = np.linalg.norm(v)
            if not np.isfinite(nv) or nv <= SV_REL * nv0:
                break
            qs.append(v / nv)
        return np.array(qs).T, used
    if kind == "rand":
        U, _ = np.linalg.qr(rng_rand.standard_normal((d, r)))
        return U, 0
    raise ValueError(kind)


def simulate(S: dict, w: int, sigma: float, arm: dict, T: int = T_DEFAULT, extra_plan: np.ndarray | None = None,
             extra_tag: int = 0, traj: bool = False) -> dict:
    """One run. arm: {kind: base|exact|diag|lowrank, r, K, cmu, alpha, cap, basis}."""
    d = S["d"]
    HA, HB, cA, cB = S["HA"], S["HB"], S["cA"], S["cB"]
    eta = 1.0 / S["lam_max"]
    kind = arm.get("kind", "base")
    alpha = float(arm.get("alpha", 1.0))
    cap = arm.get("cap")
    r = int(arm.get("r", 8))
    K = int(arm.get("K", 32))
    cmu = float(arm.get("cmu", 0.1))
    basis = arm.get("basis", "hist")

    lams = path(T, w)
    uniq, inv = np.unique(lams, return_inverse=True)
    stars = np.array([theta_star(S, l) for l in uniq])[inv]
    XA, XB = noise(d, S["inst"], T)
    rng_extra = np.random.default_rng([SEED_EXTRA, d, S["inst"], extra_tag])
    rng_rand = np.random.default_rng([SEED_RAND, d, S["inst"]])
    ramp = ramp_steps(lams)
    t_r0, t_r1 = int(ramp[0]), int(ramp[-1])

    th = stars[0].copy()
    err = np.full(T + 1, np.nan)
    hist: list[np.ndarray] = []
    Ua = None
    ua_refresh = None
    age = 10**9
    ema = None
    refreshes: list[dict] = []
    used_ids: set[int] = set()
    n_ctrl = n_cap = 0
    max_ratio = 0.0
    sum_delta = np.zeros(d)
    n_extra = 0
    diverged = False
    tr = np.zeros((T + 1, d)) if traj else None

    def gpair(x, xa, xb):
        gA = HA @ (x - cA)
        gB = HB @ (x - cB)
        if sigma > 0.0:
            gA = gA + sigma * np.linalg.norm(gA) * xa
            gB = gB + sigma * np.linalg.norm(gB) * xb
        return gA, gB

    for t in range(1, T + 1):
        l, ln = lams[t - 1], lams[t]
        dl = ln - l
        e = float(np.sum((th - stars[t - 1]) ** 2))
        err[t - 1] = e
        if traj:
            tr[t - 1] = th
        if not np.isfinite(e) or e > DIVERGE:
            diverged = True
            break
        gA, gB = gpair(th, XA[t - 1], XB[t - 1])
        g = (1.0 - l) * gA + l * gB
        h = gB - gA
        base = -eta * g
        nb = float(np.linalg.norm(base))
        ema = nb if ema is None else EMA_COEF * ema + (1.0 - EMA_COEF) * nb
        delta = None
        if kind == "exact" and dl != 0.0:
            delta = -alpha * dl * np.linalg.solve(hess(S, l), h)
        elif kind == "diag" and dl != 0.0:
            delta = -alpha * dl * h / np.diag(hess(S, l))
        elif kind == "lowrank":
            if (t - 1) % K == 0:
                H = hess(S, l)
                rec = {"t": t, "r_eff": 0, "calls": 0, "ok": False, "reason": ""}
                try:
                    U, bcalls = _basis(basis, r, hist, h, H, rng_rand)
                    re = U.shape[1]
                    rec["r_eff"] = re
                    rec["calls"] = bcalls + re
                    if re == 0:
                        Ua, rec["reason"] = None, "rank0"
                    else:
                        C = U.T @ (H @ U)
                        C = 0.5 * (C + C.T)
                        mu = cmu * max(np.trace(C) / re, 1e-8)
                        A = C + mu * np.eye(re)
                        b = U.T @ h
                        a = np.linalg.solve(A, b)
                        res = np.linalg.norm(A @ a - b) / max(np.linalg.norm(b), 1e-300)
                        if not np.all(np.isfinite(a)) or not np.isfinite(res) or res > RES_MAX:
                            Ua, rec["reason"] = None, "residual"
                        else:
                            Ua, ua_refresh, age, rec["ok"] = U @ a, t, 0, True
                except np.linalg.LinAlgError:
                    Ua, rec["reason"] = None, "linalg"
                refreshes.append(rec)
                hist.append(h.copy())
            if Ua is not None and age < K and dl != 0.0:
                delta = -alpha * dl * Ua
                used_ids.add(ua_refresh)
            age += 1
        if delta is not None:
            nd = float(np.linalg.norm(delta))
            n_ctrl += 1
            if cap is not None and nd > cap * ema:
                delta = delta * (cap * ema / max(nd, 1e-300))
                nd = float(cap * ema)
                n_cap += 1
            max_ratio = max(max_ratio, nd / max(nb, 1e-300))
            sum_delta += delta
            th = th + base + delta
        else:
            th = th + base
        if extra_plan is not None and extra_plan[t - 1] > 0:
            for _ in range(int(extra_plan[t - 1])):
                xa = rng_extra.standard_normal(d) / np.sqrt(d)
                xb = rng_extra.standard_normal(d) / np.sqrt(d)
                eA, eB = gpair(th, xa, xb)
                th = th - eta * ((1.0 - l) * eA + l * eB)
                n_extra += 1
    if not diverged:
        e = float(np.sum((th - stars[T]) ** 2))
        err[T] = e
        if traj:
            tr[T] = th
        if not np.isfinite(e) or e > DIVERGE:
            diverged = True

    w0 = window_start(T)
    dstar = stars[T] - stars[0]
    used = [rf for rf in refreshes if rf["t"] in used_ids]
    out = {
        "diverged": diverged,
        "E": float(np.sum(err[w0 - 1:T])) if not diverged else float("inf"),
        "E_ramp": float(np.sum(err[t_r0:t_r1 + 1])) if not diverged else float("inf"),
        "E_post": float(np.sum(err[t_r1 + 1:T])) if not diverged else float("inf"),
        "e_end": float(err[T]) if not diverged else float("inf"),
        "align": float(sum_delta @ dstar / (dstar @ dstar)),
        "resid": float(np.linalg.norm(sum_delta - dstar) / np.linalg.norm(dstar)) if n_ctrl else 1.0,
        "n_ctrl": n_ctrl,
        "cap_frac": n_cap / n_ctrl if n_ctrl else 0.0,
        "max_ratio": max_ratio,
        "n_refresh": len(refreshes),
        "n_refresh_used": len(used),
        "calls_used": int(sum(rf["calls"] for rf in used)),
        "calls_all": int(sum(rf["calls"] for rf in refreshes)),
        "r_eff_used_min": int(min((rf["r_eff"] for rf in used), default=0)),
        "r_eff_used_max": int(max((rf["r_eff"] for rf in used), default=0)),
        "n_disabled": int(sum(1 for rf in refreshes if not rf["ok"])),
        "disabled_reasons": ",".join(sorted({rf["reason"] for rf in refreshes if not rf["ok"]})),
        "n_extra": n_extra,
        "exact_products": int(d * n_ctrl) if kind == "exact" else 0,
        "used_refreshes": [(rf["t"], rf["calls"]) for rf in used],
    }
    if traj:
        out["traj"] = tr
        out["stars"] = stars
        out["err"] = err
    return out
