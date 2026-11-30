"""H07-P0b training data with off-manifold excitation, and the closure fits (research/work/T-0021/plan.md § 2).

The system, the test set and the predictors' form are E-0006's (system.py, predictors.py, run.make_data); only the
TRAINING data and the fitting procedure live here. Training routes, n training trajectories of STEPS steps each:

- U: the unperturbed trajectories (for n <= 32 exactly E-0006's training set: same z0 and observation noise).
- Kx / Ky / Kxy: the same initial states and observation noise, with kicks at KICK_TIMES (eps 1 of the clean
  ||x_t||, run.py's kick_vector convention): Kx x-kicks only, Ky y-kicks only, Kxy alternating (x then y on even
  trajectories, y then x on odd). An x-kick moves the observed state itself, so the observed transition into it is
  an exogenous jump, not dynamics: it is dropped from the regression targets (valid mask). A y-kick moves only the
  hidden state; the following x transitions are dynamics and stay.
- P: full-state process noise (system.process_noise_chol, stationary x RMS NU per coordinate), own streams.

Draws are made for the largest size and sliced, so n trajectories are the first n of a larger set (shared
prefixes), and the kick directions do not depend on the route (common random numbers).

Fits: ridge as predictors.fit_ridge (standardized inputs, lam = lam_rel * mean diag(Z^T Z), intercept unpenalized)
on the valid transitions n -> n + 1, n in [FIT_LO, FIT_HI). lam_rel in LAMS is chosen by grouped
cross-validation (group = trajectory index mod CV_GROUPS; leave-one-trajectory-out when n <= CV_GROUPS):
  - "free5": 5-step free roll from CV_LAUNCHES on each held-out trajectory, scored against its own observations
    (mean log relative error), as predictors.cv_score; no kick lies inside any launch's horizon.
  - "one": summed squared one-step error of u on the held-out valid transitions.
Ties go to the larger lam_rel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physopt.p0.h07 import predictors as P
from physopt.p0.h07 import system as S
from physopt.p0.h07.system import NX

STEPS = 48
KICK_TIMES = (20, 30)
EPS_TRAIN = 1.0
LAMS = (1e-6, 1e-4, 1e-2, 1.0)
CV_LAUNCHES = (20, 24, 30, 34)
CV_K = 5
CV_GROUPS = 8
N_KICK_MAX = 32  # kick routes draw 32 trajectories (E-0006's large training set) and slice
N_PROC_MAX = 512
NU = 0.05
EMA_RHOS = (float(np.exp(-1.0)), float(np.exp(-3.0)))
EMA_LAGS = 8
KICK_ROUTES = {
    "Kx": lambda j: ("x", "x"),
    "Ky": lambda j: ("y", "y"),
    "Kxy": lambda j: ("x", "y") if j % 2 == 0 else ("y", "x"),
}

assert all(t + CV_K < k or t >= k for t in CV_LAUNCHES for k in KICK_TIMES), (
    "a CV horizon crosses a kick"
)


def _rng(seed: int, stream: int, ny: int, *extra: int) -> np.random.Generator:
    """Same convention as run._rng: draws depend on (seed, stream, ny) only."""
    return np.random.default_rng([seed, stream, ny, *extra])


# ----------------------------------------------------------------------------- training data


@dataclass
class Train:
    route: str
    X: np.ndarray  # clean observed coordinates (n, STEPS + 1, NX)
    O: np.ndarray  # observations
    valid: np.ndarray  # (n, STEPS + 1) bool: valid[j, t] <=> transition t -> t + 1 is dynamics
    Z: np.ndarray  # full clean state (n, STEPS + 1, n_state)


def _observe(s: S.System, X: np.ndarray, sigma: float, seed: int, n: int) -> np.ndarray:
    # E-0006's training observation noise: run._rng(seed, 3, ny) drawn for 32 trajectories, sliced
    e = _rng(seed, 3, s.ny).standard_normal((N_KICK_MAX, STEPS + 1, NX))[:n]
    return S.observe(X, sigma, e)


def kick_train(s: S.System, route: str, seed: int, sigma: float, n: int) -> Train:
    """route in {"U", "Kx", "Ky", "Kxy"}; n <= N_KICK_MAX."""
    if n > N_KICK_MAX:
        raise ValueError(f"kick routes draw at most {N_KICK_MAX} trajectories")
    z0 = _rng(seed, 1, s.ny).standard_normal((N_KICK_MAX, s.n))[:n]  # = run.make_data's z0_tr
    dx = _rng(seed, 21, s.ny).standard_normal((N_KICK_MAX, len(KICK_TIMES), NX))[:n]
    dy = _rng(seed, 22, s.ny).standard_normal((N_KICK_MAX, len(KICK_TIMES), s.ny))[:n]
    Z = np.empty((n, STEPS + 1, s.n))
    Z[:, 0] = z0
    valid = np.ones((n, STEPS + 1), dtype=bool)
    valid[:, STEPS] = False  # no transition out of the last state
    kinds = KICK_ROUTES[route] if route != "U" else None
    for t in range(STEPS):
        Z[:, t + 1] = Z[:, t] @ s.Phi.T
        if kinds is None or t + 1 not in KICK_TIMES:
            continue
        slot = KICK_TIMES.index(t + 1)
        for j in range(n):
            kind = kinds(j)[slot]
            d = dx[j, slot] if kind == "x" else dy[j, slot]
            Z[j, t + 1] += S.kick_vector(s, kind, Z[j, t + 1, :NX], EPS_TRAIN, d)
            if kind == "x":
                valid[j, t] = False
    X = Z[..., :NX]
    return Train(route, X, _observe(s, X, sigma, seed, n), valid, Z)


def proc_train(s: S.System, seed: int, sigma: float, n: int, nu: float = NU) -> Train:
    """Full-state OU forcing z_{t+1} = Phi z_t + xi_t (E-0006 S4's discretization); own streams 31-33."""
    if n > N_PROC_MAX:
        raise ValueError(f"process-noise route draws at most {N_PROC_MAX} trajectories")
    z0 = _rng(seed, 31, s.ny).standard_normal((N_PROC_MAX, s.n))[:n]
    L = S.process_noise_chol(s, nu)
    xi = _rng(seed, 32, s.ny).standard_normal((N_PROC_MAX, STEPS, s.n))[:n] @ L.T
    Z = S.simulate(s, z0, STEPS, xi)
    X = Z[..., :NX]
    e = _rng(seed, 33, s.ny).standard_normal((N_PROC_MAX, STEPS + 1, NX))[:n]
    valid = np.ones((n, STEPS + 1), dtype=bool)
    valid[:, STEPS] = False
    return Train("P", X, S.observe(X, sigma, e), valid, Z)


# ----------------------------------------------------------------------------- models


def ema_features(win: np.ndarray) -> np.ndarray:
    """win (..., EMA_LAGS + 1, NX) -> [x_n, sum_{l<L} rho_1^l u_{n-l}, sum_{l<L} rho_2^l u_{n-l}]."""
    x_n = win[..., -1, :]
    u = np.diff(win, axis=-2)[..., ::-1, :]  # u_n first
    out = [x_n]
    for rho in EMA_RHOS:
        out.append(np.einsum("...lj,l->...j", u, rho ** np.arange(EMA_LAGS)))
    return np.concatenate(out, axis=-1)


@dataclass
class EmaRidge:
    """Structured (exponential-sum) kernel: u_hat_{n+1} = b + A x_n + sum_j W_j sum_l rho_j^l u_{n-l}."""

    lam_rel: float
    mu: np.ndarray
    sd: np.ndarray
    W: np.ndarray
    b: np.ndarray
    name: str = "ema"
    need: int = EMA_LAGS + 1

    def predict_next(self, hist: np.ndarray) -> np.ndarray:
        phi = ema_features(hist[:, -self.need :])
        return hist[:, -1] + self.b + ((phi - self.mu) / self.sd) @ self.W


def need_of(name: str) -> int:
    return EMA_LAGS + 1 if name == "ema" else P.ridge_spec(name).need


def windows(
    obs: np.ndarray, valid: np.ndarray, need: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Valid fit transitions -> windows (m, need, NX), targets u_{n+1} (m, NX), trajectory index (m,).
    Order: by n, then trajectory (predictors.fit_windows' order when every transition is valid)."""
    wins, ys, js = [], [], []
    for n in range(P.FIT_LO, P.FIT_HI):
        if n - need + 1 < 0:
            raise ValueError("window reaches before the trajectory start")
        keep = np.flatnonzero(valid[:, n])
        wins.append(obs[keep, n - need + 1 : n + 1])
        ys.append(obs[keep, n + 1] - obs[keep, n])
        js.append(keep)
    return np.concatenate(wins), np.concatenate(ys), np.concatenate(js)


def _ridge_solve(X: np.ndarray, Y: np.ndarray, lam_rel: float):
    mu, sd = X.mean(axis=0), P._safe_sd(X.std(axis=0))
    Z = (X - mu) / sd
    ym = Y.mean(axis=0)
    G = Z.T @ Z
    lam = lam_rel * float(np.mean(np.diag(G)))
    W = np.linalg.solve(G + lam * np.eye(G.shape[0]), Z.T @ (Y - ym))
    return mu, sd, W, ym


def fit(name: str, win: np.ndarray, Y: np.ndarray, lam_rel: float):
    """Ridge fit on given windows/targets; lag and rf models are predictors.Ridge (identical to fit_ridge)."""
    if name == "ema":
        mu, sd, W, ym = _ridge_solve(ema_features(win), Y, lam_rel)
        return EmaRidge(lam_rel, mu, sd, W, ym)
    spec = P.ridge_spec(name)
    win = win[:, -spec.need :]
    rf_W = rf_mu = rf_sd = None
    if spec.kind == "rf":
        rf_W = P.rf_weights()
        a = win[:, -1, :] @ rf_W.T
        rf_mu, rf_sd = a.mean(axis=0), P._safe_sd(a.std(axis=0))
    X = P._features(spec, win, rf_W, rf_mu, rf_sd)
    mu, sd, W, ym = _ridge_solve(X, Y, lam_rel)
    return P.Ridge(spec, lam_rel, mu, sd, W, ym, rf_W, rf_mu, rf_sd)


def groups(n: int) -> np.ndarray:
    return np.arange(n) % CV_GROUPS


def cv_scores(name: str, tr: Train, criterion: str) -> dict[float, float]:
    need = need_of(name)
    win, Y, J = windows(tr.O, tr.valid, need)
    grp = groups(tr.O.shape[0])
    out = {}
    for lam in LAMS:
        if criterion == "one":
            se = 0.0
            for gi in np.unique(grp):
                held = np.isin(J, np.flatnonzero(grp == gi))
                m = fit(name, win[~held], Y[~held], lam)
                with np.errstate(all="ignore"):
                    pred = m.predict_next(win[held]) - win[held][:, -1]
                se += float(np.sum((pred - Y[held]) ** 2))
            out[lam] = se if np.isfinite(se) else float("inf")
        elif criterion == "free5":
            logs, bad = [], False
            for gi in np.unique(grp):
                hj = np.flatnonzero(grp == gi)
                m = fit(name, win[~np.isin(J, hj)], Y[~np.isin(J, hj)], lam)
                held = tr.O[hj]
                with np.errstate(all="ignore"):
                    for t in CV_LAUNCHES:
                        pred = P.free_roll(m, held, t, CV_K)[:, -1]
                        e = P.rel_err(pred, held[:, t + CV_K], held[:, t])
                        if not np.all(np.isfinite(e)):
                            bad = True
                        logs.append(np.log(np.maximum(e, 1e-300)))
            out[lam] = float("inf") if bad else float(np.mean(np.concatenate(logs)))
        else:
            raise ValueError(criterion)
    return out


def select_and_fit(name: str, tr: Train, criterion: str):
    """Returns (model, {lam_rel: cv score})."""
    scores = cv_scores(name, tr, criterion)
    best = min(LAMS, key=lambda lam: (scores[lam], -lam))
    win, Y, _ = windows(tr.O, tr.valid, need_of(name))
    return fit(name, win, Y, best), scores
