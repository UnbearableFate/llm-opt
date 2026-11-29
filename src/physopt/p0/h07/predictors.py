"""H07-P0 predictors of the observed x (doc § 2 transposed to P0; research/work/T-0017/plan.md § 2).

Every predictor maps an observed history hist (B, L, NX) to the next position (B, NX) and is used in free roll:
after the launch only its own outputs enter the history (`free_roll`).

- ridge memory, doc parametrization with u_n = x_n - x_{n-1}:
      u_hat_{n+1} = b + A_x x_n + sum_{l < h} K_l u_{n-l},   x_hat_{n+1} = x_n + u_hat_{n+1}
  h = 0 is the Markov (DMD) model `nomem`. Inputs are standardized on the fit window, the ridge penalty is
  lam_rel * mean diag(Z^T Z) on the standardized inputs, the intercept is not penalized.
- rf: no history, inputs [x_n, tanh(standardized W x_n)] with a fixed W (RF_FEATURES x NX), the same input size
  as mem4 (NX + 4 NX).
- linext: x_hat_{n+1} = 2 x_n - x_{n-1}.
- analytic closures (system.Closure) with the orthogonal term dropped.

lam_rel is chosen per model by leave-one-training-trajectory-out CV on the 5-step free-roll error measured
against the held-out trajectory's own (noisy) observations; nothing else enters the fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physopt.p0.h07.system import NX, Closure

FIT_LO, FIT_HI = 16, 40  # fit transitions n -> n + 1 for n in [FIT_LO, FIT_HI)
LAMS = (1e-4, 1e-2, 1.0)
CV_LAUNCHES = (20, 24, 28)
CV_K = 5
RF_SEED = 2026
RF_FEATURES = 32


# ----------------------------------------------------------------------------- free roll and errors


def free_roll(model, obs: np.ndarray, t: int, k: int) -> np.ndarray:
    """obs (B, T, NX) observed; launch after observing index t. Returns (B, k + 1, NX): [:, 0] = obs[:, t],
    [:, j] = the model's j-step prediction. Observations after t are never read."""
    hist = np.array(obs[:, : t + 1], dtype=float)
    out = [hist[:, -1]]
    for _ in range(k):
        nxt = model.predict_next(hist)
        hist = np.concatenate([hist, nxt[:, None, :]], axis=1)
        out.append(nxt)
    return np.stack(out, axis=1)


def rel_err(pred: np.ndarray, truth_end: np.ndarray, truth_start: np.ndarray) -> np.ndarray:
    """||pred - truth_end|| / ||truth_end - truth_start|| per row (1 = the 'stay put' predictor)."""
    return np.linalg.norm(pred - truth_end, axis=-1) / np.linalg.norm(
        truth_end - truth_start, axis=-1
    )


# ----------------------------------------------------------------------------- models


class LinExt:
    name = "linext"
    need = 2

    def predict_next(self, hist: np.ndarray) -> np.ndarray:
        return 2.0 * hist[:, -1] - hist[:, -2]


@dataclass
class Analytic:
    closure: Closure

    @property
    def name(self) -> str:
        return self.closure.name

    def predict_next(self, hist: np.ndarray) -> np.ndarray:
        n = hist.shape[1] - 1
        lags = n if self.closure.lags is None else min(self.closure.lags, n)
        out = hist[:, -1] @ self.closure.F.T
        if lags > 0:
            past = hist[:, :n][:, ::-1][:, :lags]  # x_{n-1}, x_{n-2}, ..., x_{n-lags}
            out = out + np.einsum("blj,lij->bi", past, self.closure.K[:lags])
        return out


def lag_features(win: np.ndarray, h: int) -> np.ndarray:
    """win (..., h + 1, NX) = x_{n-h}, ..., x_n -> [x_n, u_n, u_{n-1}, ..., u_{n-h+1}] (..., NX (h + 1))."""
    x_n = win[..., -1, :]
    if h == 0:
        return x_n
    u = np.diff(win, axis=-2)[..., ::-1, :]  # u_n first
    return np.concatenate([x_n, u.reshape(u.shape[:-2] + (h * NX,))], axis=-1)


def rf_weights() -> np.ndarray:
    return np.random.default_rng(RF_SEED).standard_normal((RF_FEATURES, NX))


@dataclass
class Spec:
    name: str
    kind: str  # "lag" | "rf"
    h: int = 0

    @property
    def need(self) -> int:
        return 1 if self.kind == "rf" else self.h + 1


@dataclass
class Ridge:
    spec: Spec
    lam_rel: float
    mu: np.ndarray
    sd: np.ndarray
    W: np.ndarray
    b: np.ndarray
    rf_W: np.ndarray | None = None
    rf_mu: np.ndarray | None = None
    rf_sd: np.ndarray | None = None

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def need(self) -> int:
        return self.spec.need

    def features(self, win: np.ndarray) -> np.ndarray:
        return _features(self.spec, win, self.rf_W, self.rf_mu, self.rf_sd)

    def predict_next(self, hist: np.ndarray) -> np.ndarray:
        phi = self.features(hist[:, -self.need :])
        u = self.b + ((phi - self.mu) / self.sd) @ self.W
        return hist[:, -1] + u


def _features(spec: Spec, win: np.ndarray, rf_W, rf_mu, rf_sd) -> np.ndarray:
    if spec.kind == "lag":
        return lag_features(win, spec.h)
    x_n = win[..., -1, :]
    a = (x_n @ rf_W.T - rf_mu) / rf_sd
    return np.concatenate([x_n, np.tanh(a)], axis=-1)


def _safe_sd(v: np.ndarray) -> np.ndarray:
    return np.where(v > 1e-300, v, 1.0)


def fit_windows(obs: np.ndarray, need: int) -> tuple[np.ndarray, np.ndarray]:
    """obs (N, T, NX) -> windows (N * (FIT_HI - FIT_LO), need, NX) and targets u_{n+1} = x_{n+1} - x_n."""
    wins, ys = [], []
    for n in range(FIT_LO, FIT_HI):
        wins.append(obs[:, n - need + 1 : n + 1])
        ys.append(obs[:, n + 1] - obs[:, n])
    return np.concatenate(wins, axis=0), np.concatenate(ys, axis=0)


def fit_ridge(spec: Spec, obs: np.ndarray, lam_rel: float) -> Ridge:
    win, Y = fit_windows(obs, spec.need)
    rf_W = rf_mu = rf_sd = None
    if spec.kind == "rf":
        rf_W = rf_weights()
        a = win[:, -1, :] @ rf_W.T
        rf_mu, rf_sd = a.mean(axis=0), _safe_sd(a.std(axis=0))
    X = _features(spec, win, rf_W, rf_mu, rf_sd)
    mu, sd = X.mean(axis=0), _safe_sd(X.std(axis=0))
    Z = (X - mu) / sd
    ym = Y.mean(axis=0)
    G = Z.T @ Z
    lam = lam_rel * float(np.mean(np.diag(G)))
    W = np.linalg.solve(G + lam * np.eye(G.shape[0]), Z.T @ (Y - ym))
    return Ridge(spec, lam_rel, mu, sd, W, ym, rf_W, rf_mu, rf_sd)


def cv_score(spec: Spec, obs: np.ndarray, lam_rel: float) -> float:
    """Mean log 5-step free-roll error over leave-one-trajectory-out folds and CV_LAUNCHES, scored against the
    held-out trajectory's observations. +inf when any prediction is not finite."""
    logs = []
    for j in range(obs.shape[0]):
        keep = np.arange(obs.shape[0]) != j
        m = fit_ridge(spec, obs[keep], lam_rel)
        held = obs[j : j + 1]
        for t in CV_LAUNCHES:
            pred = free_roll(m, held, t, CV_K)[:, -1]
            e = rel_err(pred, held[:, t + CV_K], held[:, t])
            if not np.all(np.isfinite(e)):
                return float("inf")
            logs.append(np.log(np.maximum(e, 1e-300)))
    return float(np.mean(logs))


def select_and_fit(spec: Spec, obs: np.ndarray) -> tuple[Ridge, dict[float, float]]:
    scores = {lam: cv_score(spec, obs, lam) for lam in LAMS}
    best = min(LAMS, key=lambda lam: (scores[lam], -lam))  # ties -> larger lam
    return fit_ridge(spec, obs, best), scores


def ridge_spec(name: str) -> Spec:
    if name == "nomem":
        return Spec("nomem", "lag", 0)
    if name == "rf":
        return Spec("rf", "rf")
    if name.startswith("mem"):
        return Spec(name, "lag", int(name[3:]))
    raise ValueError(name)
