"""H08-P0 analysis (E-0011): window features and labels, the frozen risk indicator, AUC, boundaries, FSS fits.

All decision constants are module-level and pre-registered in src/physopt/configs/h08_p0/arms.yaml.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

# ------------------------------------------------------------------ windows (setting B)
BURN = 512  # first decision point; e_4 needs the residual at t0 - 385 and the sketch change on [t0 - 128, t0)
STEP = 128  # decision interval (source § 2.2: controller every 128 steps)
WINDOW = 128  # label window (source § 2.2: next 128 steps)
COS_THR = 0.8  # label: window-mean update cosine vs the full-momentum reference < 0.8
RELERR_THR = float(
    np.sqrt(2 - 2 * COS_THR)
)  # magnitude-aware variant: equal-norm equivalent of cos 0.8 (0.632)
FEATURES = ("e_now", "e_4", "dsk", "log2K", "log2rho")


def decision_points(T: int, L: int = WINDOW) -> np.ndarray:
    return np.arange(BURN, T - L + 1, STEP)


def window_table(tr: dict, rho: float, K: int, L: int = WINDOW) -> dict:
    """Per (seed, decision point t0): features known at t0 (before the step-t0 refresh) and labels on [t0, t0+L).

    e_now = residual at step t0 - 1; e_4 = mean of e_now over the decision points t0, t0-128, t0-256, t0-384;
    dsk = mean sketch direction change over [t0 - 128, t0); log2K; log2rho (actual r/d).
    Labels: fail = mean cos on [t0, t0 + L) < 0.8; fail_rel = mean relerr on the window > 0.632.
    """
    T = tr["cos"].shape[1]
    t0s = decision_points(T, L)
    n = tr["cos"].shape[0]
    res, cos, rel, dsk = tr["res"], tr["cos"], tr["relerr"], tr["dsk"]
    e_now = res[:, t0s - 1]
    e_4 = np.mean(np.stack([res[:, t0s - 1 - k * STEP] for k in range(4)]), axis=0)
    dsk_m = np.stack([np.mean(dsk[:, t - STEP : t], axis=1) for t in t0s], axis=1)
    cos_w = np.stack([np.mean(cos[:, t : t + L], axis=1) for t in t0s], axis=1)
    rel_w = np.stack([np.mean(rel[:, t : t + L], axis=1) for t in t0s], axis=1)
    shape = (n, len(t0s))
    return {
        "seed_idx": np.broadcast_to(np.arange(n)[:, None], shape).ravel(),
        "t0": np.broadcast_to(t0s[None, :], shape).ravel(),
        "e_now": e_now.ravel(),
        "e_4": e_4.ravel(),
        "dsk": dsk_m.ravel(),
        "log2K": np.full(n * len(t0s), np.log2(K)),
        "log2rho": np.full(n * len(t0s), np.log2(rho)),
        "cos_w": cos_w.ravel(),
        "rel_w": rel_w.ravel(),
        "fail": (cos_w < COS_THR).ravel().astype(np.int8),
        "fail_rel": (rel_w > RELERR_THR).ravel().astype(np.int8),
    }


# ------------------------------------------------------------------ ridge logistic indicator
LAMBDAS = (
    1e-4,
    1e-2,
    1.0,
)  # L2 on standardised coefficients (mean log-loss + lam ||b||^2); intercept free
N_FOLDS = 5  # grouped CV, group = seed mod 5


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def fit_logistic(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 100) -> dict:
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    b = np.zeros(Z.shape[1])
    pen = np.full(Z.shape[1], lam)
    pen[0] = 0.0
    n = len(y)
    for _ in range(iters):
        pr = _sigmoid(Z @ b)
        g = Z.T @ (pr - y) / n + 2 * pen * b
        h = (Z * (pr * (1 - pr))[:, None]).T @ Z / n + np.diag(2 * pen) + 1e-10 * np.eye(len(b))
        step = np.linalg.solve(h, g)
        b -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return {"b": b, "mu": mu, "sd": sd, "lam": lam}


def predict(model: dict, X: np.ndarray) -> np.ndarray:
    Z = np.column_stack([np.ones(len(X)), (X - model["mu"]) / model["sd"]])
    return _sigmoid(Z @ model["b"])


def logloss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC (Mann-Whitney, ties averaged); NaN if one class is absent."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    rk = rankdata(s)
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision (failure = positive), threshold-based: tied scores form one threshold (RV-0031 F8),
    AP = sum_k (R_k - R_{k-1}) P_k over the distinct score thresholds in decreasing order."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, float)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-s, kind="mergesort")
    ss, yy = s[o], y[o]
    last = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]  # last index of each tied block
    tp = np.cumsum(yy)[last].astype(float)
    prec = tp / (last + 1.0)
    rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def fit_with_cv(X, y, groups) -> tuple[dict, dict]:
    """Choose lam by grouped CV log-loss (ties -> larger lam), refit on all calibration windows.
    Returns (model, cv) with cv = {lam: logloss}, the out-of-fold AUC at the chosen lam."""
    folds = np.asarray(groups) % N_FOLDS
    cv = {}
    oof = {}
    for lam in LAMBDAS:
        pr = np.empty(len(y))
        for f in range(N_FOLDS):
            te = folds == f
            m = fit_logistic(X[~te], y[~te], lam)
            pr[te] = predict(m, X[te])
        cv[lam] = logloss(y, pr)
        oof[lam] = pr
    best = min(cv.values())
    lam = max(k for k, v in cv.items() if v <= best + 1e-12)
    model = fit_logistic(X, y, lam)
    return model, {
        "logloss": {str(k): v for k, v in cv.items()},
        "lam": lam,
        "auc_cv": auc(y, oof[lam]),
    }


def cell_mae(cells: np.ndarray, y: np.ndarray, p: np.ndarray) -> float:
    """Mean over cells of |mean predicted risk - observed failure fraction|."""
    out = []
    for c in np.unique(cells):
        m = cells == c
        out.append(abs(float(np.mean(p[m]) - np.mean(y[m]))))
    return float(np.mean(out)) if out else float("nan")


def evaluate(model, X, y, cells, base_rate: float) -> dict:
    p = predict(model, X)
    brier = float(np.mean((p - y) ** 2))
    brier0 = float(np.mean((base_rate - y) ** 2))
    return {
        "n": len(y),
        "fail_rate": float(np.mean(y)),
        "auc": auc(y, p),
        "pr_auc": pr_auc(y, p),
        "brier": brier,
        "bss": float(1 - brier / brier0) if brier0 > 0 else float("nan"),
        "citl": float(np.mean(p) - np.mean(y)),
        "cell_mae": cell_mae(cells, y, p),
        "n_cells": len(np.unique(cells)),
    }


# ------------------------------------------------------------------ boundaries along rho
def top_bracket(rhos, fracs):
    """Highest crossing of the failure fraction through 0.5 along increasing rho: (rho_lo, rho_hi) with
    frac(rho_lo) >= 0.5 > frac(rho_hi) and every rho above rho_hi passing (< 0.5); None if no such pair."""
    o = np.argsort(rhos)
    r, f = np.asarray(rhos)[o], np.asarray(fracs)[o]
    for i in range(len(r) - 2, -1, -1):
        if f[i] >= 0.5 and np.all(f[i + 1 :] < 0.5):
            return float(r[i]), float(r[i + 1])
    return None


def crossing(rhos, fracs):
    """log2 rho where the failure fraction crosses 0.5 at the top bracket (linear in log2 rho); None if none."""
    br = top_bracket(rhos, fracs)
    if br is None:
        return None
    o = np.argsort(rhos)
    r, f = np.asarray(rhos)[o], np.asarray(fracs)[o]
    i = int(np.where(r == br[0])[0][0])
    x0, x1, f0, f1 = np.log2(r[i]), np.log2(r[i + 1]), f[i], f[i + 1]
    return float(x0 + (f0 - 0.5) / (f0 - f1) * (x1 - x0)) if f0 != f1 else float(0.5 * (x0 + x1))


# ------------------------------------------------------------------ finite-size scaling vs smooth models
P_CLIP = 1e-6
T0, D0 = 2500.0, 128.0
FSS_MARGIN = 0.9  # FSS wins: held-out deviance <= 0.9 x best smooth AND bootstrap 95 % CI of the difference < 0
N_BOOT = 1000
RESOLVED_DEV = (
    0.05  # best smooth held-out deviance below this: every model near-perfect, no visible width
)
MIN_CLUSTERS = (
    8  # distinct independent held-out clusters (d, seed) the bootstrap needs (RV-0031 F6)
)
BETA_MIN = 0.1  # sharp claim: FSS width ~ d^-beta_d with beta_d >= 0.1 (RV-0031 F2)
NARROW_RATIO = (
    0.8  # and the per-d logistic width at the largest held-out d < 0.8 x that at the smallest fit d
)
WIDTH_RIDGE = 1e-3  # weak L2 on the per-d slope so separable data give a finite (small) width


def _dev(k, n, p):
    p = np.clip(p, P_CLIP, 1 - P_CLIP)
    return -2.0 * (k * np.log(p) + (n - k) * np.log(1 - p))


def _ns_basis(x, knots):
    """Natural cubic spline basis (Hastie et al.): [x, N_1 .. N_{K-2}] for K knots."""
    kn = np.asarray(knots, float)
    K = len(kn)

    def dk(j):
        a = np.maximum(x - kn[j], 0) ** 3 - np.maximum(x - kn[-1], 0) ** 3
        return a / (kn[-1] - kn[j])

    cols = [x]
    for j in range(K - 2):
        cols.append(dk(j) - dk(K - 2))
    return np.column_stack(cols)


class Models:
    """z(x, T, d) for the three model families; x = log2 control (p or rho), larger x = fewer failures."""

    def __init__(self, x_fit, use_T: bool):
        self.use_T = use_T
        lo, hi = float(np.min(x_fit)), float(np.max(x_fit))
        if not hi > lo:
            raise ValueError("the control variable does not vary in the fit rows")
        self.knots = np.linspace(
            lo, hi, 4
        )  # boundary knots at the fit range, two interior knots evenly spaced

    def z(self, name, th, x, T, d):
        lt = np.log2(T / T0) if self.use_T else 0.0
        ld = np.log2(d / D0)
        if (
            name == "fss"
        ):  # (x_c - x) * exp(lw) * (T/T0)^a * (d/d0)^b + c; width ~ T^-a d^-b (powers)
            xc, lw, a, b, c = th if self.use_T else (th[0], th[1], 0.0, th[2], th[3])
            lnT = np.log(T / T0) if self.use_T else 0.0
            return (xc - x) * np.exp(np.clip(lw + a * lnT + b * np.log(d / D0), -30, 30)) + c
        if name == "logistic":  # c0 + c1 x + c2 log2(T/T0) + c3 log2(d/d0)
            c0, c1, c2, c3 = th if self.use_T else (th[0], th[1], 0.0, th[2])
            return c0 + c1 * x + c2 * lt + c3 * ld
        if (
            name == "spline"
        ):  # natural cubic spline in x (4 knots on the fit range) + c2 log2 T + c3 log2 d
            B = _ns_basis(np.asarray(x, float), self.knots)
            c0, s1, s2, s3 = th[:4]
            c2, c3 = (th[4], th[5]) if self.use_T else (0.0, th[4])
            return c0 + B @ np.array([s1, s2, s3]) + c2 * lt + c3 * ld
        raise KeyError(name)

    def n_par(self, name):
        return {"fss": 5, "logistic": 4, "spline": 6}[name] - (0 if self.use_T else 1)


def fit_family(rows: dict, fit_mask, use_T: bool, seed: int = 0) -> dict:
    """Fit fss / logistic / spline by maximum likelihood on rows[fit_mask]; return parameters and held-out
    deviance per trial on ~fit_mask. rows: x, T, d, k, n (aggregated binomial), cluster (seed id)."""
    x, T, d, k, n = (np.asarray(rows[c], float) for c in ("x", "T", "d", "k", "n"))
    M = Models(x[fit_mask], use_T)
    g = np.random.default_rng(seed)
    out = {}
    for name in ("fss", "logistic", "spline"):
        best = None
        for s in range(12):
            th0 = g.normal(0, 1, M.n_par(name))
            if name == "fss":
                th0[0] = np.median(x[fit_mask]) + g.normal(0, 0.5)

            def f(th, name=name):
                z = M.z(name, th, x[fit_mask], T[fit_mask], d[fit_mask])
                return float(np.sum(_dev(k[fit_mask], n[fit_mask], _sigmoid(np.clip(z, -50, 50)))))

            r = minimize(
                f,
                th0,
                method="Nelder-Mead",
                options={"maxiter": 20000, "xatol": 1e-7, "fatol": 1e-9},
            )
            r = minimize(f, r.x, method="BFGS") if np.all(np.isfinite(r.x)) else r
            if best is None or r.fun < best.fun:
                best = r
        th = best.x
        p = _sigmoid(np.clip(M.z(name, th, x, T, d), -50, 50))
        out[name] = {
            "theta": [float(v) for v in th],
            "dev_fit": float(best.fun / n[fit_mask].sum()),
            "p": p,
        }
    return out


def per_d_width(rows: dict, T_sel=None) -> dict:
    """Descriptive width per d: logistic logit P = c + s x fitted per d on all rows (fit and held out; one T
    when T_sel is given), weak L2 WIDTH_RIDGE on s; width = 1 / |s| (in units of x = log2 control)."""
    x, T, d, k, n = (np.asarray(rows[c], float) for c in ("x", "T", "d", "k", "n"))
    out = {}
    for dv in np.unique(d):
        m = (d == dv) if T_sel is None else (d == dv) & (T == T_sel)
        if not m.any():
            continue
        xm, km, nm = x[m], k[m], n[m]

        def f(th, xm=xm, km=km, nm=nm):
            z = np.clip(th[0] + th[1] * xm, -50, 50)
            return float(np.sum(_dev(km, nm, _sigmoid(z))) / nm.sum() + WIDTH_RIDGE * th[1] ** 2)

        r = minimize(f, np.array([0.0, -1.0]), method="Nelder-Mead", options={"maxiter": 5000})
        out[int(dv)] = float(1.0 / max(abs(r.x[1]), 1e-12))
    return out


def fss_test(rows: dict, fit_mask, use_T: bool) -> dict:
    """Pre-registered layer-A test. FSS wins iff held-out deviance per trial dev_fss <= 0.9 x min(smooth) and the
    cluster bootstrap 95 % CI of dev_fss - dev_best_smooth lies below 0. The sharp claim additionally needs
    (RV-0031 F2, F6): resolved (best smooth deviance >= 0.05), >= 8 distinct held-out clusters, a fitted
    narrowing beta_d >= 0.1 (width ~ d^-beta_d; with T also beta_T >= 0) and an observed narrowing (per-d
    logistic width at the largest held-out d < 0.8 x the width at the smallest fit d)."""
    fits = fit_family(rows, fit_mask, use_T)
    k, n = np.asarray(rows["k"], float), np.asarray(rows["n"], float)
    d = np.asarray(rows["d"], float)
    ho = ~np.asarray(fit_mask)
    cl = np.asarray(rows["cluster"])
    devs = {m: float(_dev(k[ho], n[ho], fits[m]["p"][ho]).sum() / n[ho].sum()) for m in fits}
    smooth = min(("logistic", "spline"), key=lambda m: devs[m])
    ucl = np.unique(cl[ho])
    g = np.random.default_rng(12345)
    per = {
        m: np.array(
            [
                _dev(k[ho & (cl == c)], n[ho & (cl == c)], fits[m]["p"][ho & (cl == c)]).sum()
                for c in ucl
            ]
        )
        for m in ("fss", smooth)
    }
    ncl = np.array([n[ho & (cl == c)].sum() for c in ucl])
    diffs = []
    for _ in range(N_BOOT):
        idx = g.integers(0, len(ucl), len(ucl))
        diffs.append((per["fss"][idx].sum() - per[smooth][idx].sum()) / ncl[idx].sum())
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    win = bool(devs["fss"] <= FSS_MARGIN * devs[smooth] and hi < 0)
    th = fits["fss"]["theta"]
    beta_T = float(th[2]) if use_T else None
    beta_d = float(th[3] if use_T else th[2])
    widths = per_d_width(rows, T_sel=float(np.max(np.asarray(rows["T"], float))) if use_T else None)
    d_fit_min, d_ho_max = int(np.min(d[~ho])), int(np.max(d[ho]))
    narrow_obs = bool(widths[d_ho_max] < NARROW_RATIO * widths[d_fit_min])
    resolved = bool(devs[smooth] >= RESOLVED_DEV)
    replicated = bool(len(ucl) >= MIN_CLUSTERS)
    narrowing = bool(beta_d >= BETA_MIN and (beta_T is None or beta_T >= 0) and narrow_obs)
    return {
        "dev_heldout": devs,
        "dev_fit": {m: fits[m]["dev_fit"] for m in fits},
        "theta": {m: fits[m]["theta"] for m in fits},
        "best_smooth": smooth,
        "diff_ci": [float(lo), float(hi)],
        "fss_wins": win,
        "resolved": resolved,
        "n_heldout_clusters": int(len(ucl)),
        "replicated": replicated,
        "beta_d": beta_d,
        "beta_T": beta_T,
        "width_per_d": widths,
        "narrowing_observed": narrow_obs,
        "narrowing": narrowing,
        "sharp": bool(win and resolved and replicated and narrowing),
        "n_fit_trials": float(n[np.asarray(fit_mask)].sum()),
        "n_heldout_trials": float(n[ho].sum()),
    }
