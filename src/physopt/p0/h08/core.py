"""H08-P0 core (E-0011): rotating quadratic closed loop, settings A and B, scalar intermittent Kalman unit.

FP64 numpy on CPU, batched over seeds (every seed has its own random streams, so results do not depend on the
batch). See research/work/T-0027/plan.md (branch sr/T-0027) and the manifest src/physopt/configs/h08_p0/arms.yaml.

Problem (source § 3, step 2): W in R^{d x d}, L_t(W) = 0.5 tr[(W - W*_t)^T H_t (W - W*_t)] / d (per column),
H_t = R_t diag(lam) R_t^T, W*_t = R_t W*_0. lam log-spaced on [0.01, 1], assigned to coordinates by a fixed random
permutation; R_t rotates every coordinate pair (i, i + d/2) by omega * t (so a pair mixes two unequal curvatures;
the pairing is a relabelling of coordinates, chosen for contiguous memory).
Columns of W*_0 have unit norm; gradient noise N_t has i.i.d. N(0, sigma^2 / d) entries (column norm ~ sigma), so
target and noise norms per column do not grow with d. W_0 = 0.

Optimizer: V_t = (1 - beta) Gtilde_t + beta * (history), W_{t+1} = W_t - eta V_t, P = I, no bias correction.
  Setting A (intermittent sketch): with probability p, Y = S_t G (S_t: r x d, Haar orthonormal rows) and
    Gtilde = d S_t^T Y / (p r); otherwise Gtilde = 0 and only the decayed history moves W. History is full.
  Setting B (full gradient, history-only compression): Gtilde = G; history = U_t M_{t-1}, M_t = U_t^T V_t.
    U refreshed every K steps from the current G (Gaussian range finder, oversampling 8, QR, small SVD, top r);
    at a refresh M <- U_new^T U_old M (lost directions are not restored). r = d: full momentum; r = 0: no history.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAM_MIN, LAM_MAX = 0.01, 1.0
OVERSAMPLE = 8
SKETCH_DIM = 16
SKETCH_SEED = 2026

# random-stream ids (each seed has its own generator per stream: np.random.default_rng([seed, stream, d]))
ST_PROBLEM, ST_NOISE, ST_BASIS, ST_OBS, ST_SKETCH, ST_ALLOC, ST_KALMAN = 1, 2, 3, 4, 5, 6, 7


def rngs(seeds, stream, d):
    return [np.random.default_rng([int(s), stream, int(d)]) for s in seeds]


@dataclass
class Problem:
    d: int
    seeds: tuple
    lam: np.ndarray  # (S, d)
    ws0: np.ndarray  # (S, d, d), unit-norm columns
    omega: float
    sigma: float

    @property
    def n(self):
        return len(self.seeds)


def make_problem(d: int, seeds, omega: float, sigma: float) -> Problem:
    if d % 2:
        raise ValueError("d must be even (pairwise rotation planes)")
    lam = np.empty((len(seeds), d))
    ws0 = np.empty((len(seeds), d, d))
    for i, g in enumerate(rngs(seeds, ST_PROBLEM, d)):
        lam[i] = np.geomspace(LAM_MIN, LAM_MAX, d)[g.permutation(d)]
        x = g.standard_normal((d, d))
        ws0[i] = x / np.linalg.norm(x, axis=0, keepdims=True)
    return Problem(d, tuple(seeds), lam, ws0, float(omega), float(sigma))


def rotate(x: np.ndarray, c: float, s: float) -> np.ndarray:
    """Rotate the row pairs (i, i + d/2) of x (..., d, n) by the angle with cosine c and sine s."""
    h = x.shape[-2] // 2
    y = np.empty_like(x)
    a, b = x[..., :h, :], x[..., h:, :]
    np.multiply(a, c, out=y[..., :h, :])
    y[..., :h, :] -= s * b
    np.multiply(a, s, out=y[..., h:, :])
    y[..., h:, :] += c * b
    return y


def gradient_dist(
    prob: Problem, w: np.ndarray, t: int, noise_rngs, lam=None, ws0=None, need_grad: bool = True
):
    """Return (G_t, L_t, D_t) for the seeds in w (S', d, d): G = H_t (W - W*_t) + N_t, L = 0.5 tr(E^T H E) / d
    (noise-free loss), D = ||W - W*_t||_F / ||W*_t||_F (target-normalised tracking distance; ||W*_t||_F^2 = d).
    lam / ws0 default to all seeds of prob; noise_rngs are the matching per-seed streams.
    need_grad=False returns G = None and draws no noise."""
    lam = prob.lam if lam is None else lam
    ws0 = prob.ws0 if ws0 is None else ws0
    th = prob.omega * t
    c, s = np.cos(th), np.sin(th)
    er = rotate(w, c, -s)
    er -= ws0  # R_t^T (W - W*_t)
    her = lam[:, :, None] * er
    loss = 0.5 * np.einsum("sij,sij->s", er, her) / prob.d
    dist = np.sqrt(np.einsum("sij,sij->s", er, er) / prob.d)
    if not need_grad:
        return None, loss, dist
    g = rotate(her, c, s)
    if prob.sigma > 0:
        scale = prob.sigma / np.sqrt(prob.d)
        buf = np.empty_like(g)
        for i, q in enumerate(noise_rngs):
            q.standard_normal(out=buf[i])
        buf *= scale
        g += buf
    return g, loss, dist


def gradient(
    prob: Problem, w: np.ndarray, t: int, noise_rngs, lam=None, ws0=None, need_grad: bool = True
):
    """(G_t, L_t) of gradient_dist."""
    g, loss, _ = gradient_dist(prob, w, t, noise_rngs, lam, ws0, need_grad)
    return g, loss


def range_basis(g: np.ndarray, r: int, basis_rngs) -> np.ndarray:
    """Top-r left basis of each G (S, d, n): Gaussian range finder (oversampling 8, no power iteration), QR,
    SVD of Q^T G, U = Q Ub[:, :r]. Sketch width min(r + 8, d)."""
    _, d, n = g.shape
    k = min(r + OVERSAMPLE, d)
    om = np.stack([q.standard_normal((n, k)) for q in basis_rngs])
    qm, _ = np.linalg.qr(g @ om)
    ub, _, _ = np.linalg.svd(np.swapaxes(qm, 1, 2) @ g, full_matrices=False)
    return qm @ ub[:, :, :r]


class CountSketch:
    """Fixed 16-dim CountSketch of vec(G) (hash and signs from seed 2026, shared by all runs of a given d)."""

    def __init__(self, d: int, n_seeds: int):
        g = np.random.default_rng([SKETCH_SEED, d])
        self.h = g.integers(0, SKETCH_DIM, d * d)
        self.sg = g.choice([-1.0, 1.0], d * d)
        self.idx = (self.h[None, :] + SKETCH_DIM * np.arange(n_seeds)[:, None]).ravel()
        self.n = n_seeds

    def __call__(self, g: np.ndarray) -> np.ndarray:
        w = (g.reshape(self.n, -1) * self.sg).ravel()
        return np.bincount(self.idx, weights=w, minlength=SKETCH_DIM * self.n).reshape(
            self.n, SKETCH_DIM
        )


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine per leading index (Frobenius inner product of the remaining axes); 1 where a norm is 0."""
    a2, b2 = a.reshape(len(a), -1), b.reshape(len(b), -1)
    num = np.einsum("si,si->s", a2, b2)
    den = np.sqrt(np.einsum("si,si->s", a2, a2) * np.einsum("si,si->s", b2, b2))
    out = np.ones_like(num)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def _norm(a: np.ndarray) -> np.ndarray:
    a2 = a.reshape(len(a), -1)
    return np.sqrt(np.einsum("si,si->s", a2, a2))


# --------------------------------------------------------------------------------------------- setting B
TRACE_KEYS = ("loss", "dist", "cos", "relerr", "res", "dsk", "hcos")


class BRun:
    """History-only compression (setting B) for every seed of one problem, stepped one step at a time.

    rank r = d: full momentum (U = I); r = 0: no history (V = (1 - beta) G). Ranks may differ per seed and change
    only at refresh steps (t % K == 0); a refresh rebuilds U from the current G with the rank in force and
    transports M <- U_new^T U_old M (new directions start with zero history). Every run carries a shadow
    full-momentum reference fed the same gradient stream (labels only; it never acts on W).
    Traces (S, T): loss; dist (||W - W*_t||_F / ||W*_t||_F); cos (update V vs reference Vref); relerr (||V - Vref|| / ||Vref||); res (projection
    residual of G on the basis in use at step t, after any refresh); dsk (1 - cos of consecutive 16-dim
    CountSketches of G; NaN at t = 0); hcos (stored history U M_{t-1} vs reference history Vref_{t-1}); rank.
    """

    def __init__(self, prob: Problem, rank, K: int, eta: float, beta: float, T: int):
        self.prob, self.K, self.eta, self.beta, self.T = (
            prob,
            int(K),
            float(eta),
            float(beta),
            int(T),
        )
        d, n = prob.d, prob.n
        self.ranks = np.broadcast_to(np.asarray(rank, dtype=int), (n,)).copy()
        self.noise, self.basis = rngs(prob.seeds, ST_NOISE, d), rngs(prob.seeds, ST_BASIS, d)
        self.sk = CountSketch(d, n)
        self.w = np.zeros((n, d, d))
        self.v = np.zeros((n, d, d))
        self.vref = np.zeros((n, d, d))
        self.us: list = [None] * n
        self.ms: list = [None] * n
        self.c_prev = None
        self.tr = {k: np.full((n, T), np.nan) for k in TRACE_KEYS}
        self.tr["rank"] = np.zeros((n, T), dtype=np.int16)

    def set_ranks(self, ranks):
        self.ranks = np.asarray(ranks, dtype=int).copy()

    def step(self, t: int):
        prob, beta, d, n = self.prob, self.beta, self.prob.d, self.prob.n
        g, loss, dist = gradient_dist(prob, self.w, t, self.noise)
        tr = self.tr
        tr["loss"][:, t] = loss
        tr["dist"][:, t] = dist
        c_now = self.sk(g)
        if self.c_prev is not None:
            tr["dsk"][:, t] = 1.0 - _cos(c_now, self.c_prev)
        self.c_prev = c_now
        gn2 = np.einsum("sij,sij->s", g, g)
        hist = np.zeros_like(g)
        res = np.empty(n)
        refresh = t % self.K == 0
        for i in range(n):
            ri = int(self.ranks[i])
            if ri >= d:
                hist[i] = self.v[i]
                res[i] = 0.0
                self.us[i] = None
                continue
            if ri <= 0:
                res[i] = 1.0
                self.us[i] = None
                continue
            if refresh or self.us[i] is None or self.us[i].shape[1] != ri:
                if not refresh:
                    raise RuntimeError("rank changed outside a refresh step")
                un = range_basis(g[i : i + 1], ri, self.basis[i : i + 1])[0]
                self.ms[i] = (
                    np.zeros((ri, d)) if self.us[i] is None else (un.T @ self.us[i]) @ self.ms[i]
                )
                self.us[i] = un
            u, m = self.us[i], self.ms[i]
            hist[i] = u @ m
            pg = u.T @ g[i]
            res[i] = np.sqrt(max(0.0, 1.0 - float(np.sum(pg * pg)) / gn2[i])) if gn2[i] > 0 else 0.0
            self.ms[i] = (1 - beta) * pg + beta * m  # = U^T V_t since U^T U = I
        if t > 0:
            tr["hcos"][:, t] = _cos(hist, self.vref)
        self.v = (1 - beta) * g + beta * hist
        self.vref = (1 - beta) * g + beta * self.vref
        tr["cos"][:, t] = _cos(self.v, self.vref)
        nr = _norm(self.vref)
        tr["relerr"][:, t] = np.where(
            nr > 0, _norm(self.v - self.vref) / np.where(nr > 0, nr, 1.0), 0.0
        )
        tr["res"][:, t] = res
        tr["rank"][:, t] = self.ranks
        self.w = self.w - self.eta * self.v


def run_b(prob: Problem, r: int, K: int, eta: float, beta: float, T: int) -> dict:
    """Fixed-rank setting B for every seed; returns the traces (see BRun)."""
    run = BRun(prob, r, K, eta, beta, T)
    for t in range(T):
        run.step(t)
    return run.tr


# --------------------------------------------------------------------------------------------- setting A
A_CHECK_EVERY = 16  # loss checks between observations (divergence time resolution <= 16 steps)


def run_a(
    prob: Problem, r: int, p: float, eta: float, beta: float, T: int, div_factor: float = 1e4
) -> dict:
    """Intermittent unbiased gradient sketch (setting A), event-driven per seed (exactly the per-step recursion).

    Arrivals: one Bernoulli(p) draw per step from the seed's observation stream (drawn up front). Between
    arrivals no gradient enters: V_s = beta V_{s-1}, W_{s+1} = W_s - eta V_s, applied in closed form. At an
    arrival t: G_t (with noise from the seed's noise stream, drawn only at arrivals), Y = S_t G_t with S_t
    (r x d, Haar orthonormal rows, sketch stream) and Gtilde = d S_t^T Y / (p r) (r = d: S_t = I, Gtilde = G/p).
    The loss is checked at every arrival, every 16 steps and at T - 1. Divergence: the first checked step whose
    loss is non-finite or exceeds div_factor * L_0; the seed stops there (tau = that step; -1 if it survives T).
    Returns tau (S,), n_obs (S,), loss_last and dist_last (means of the checked loss and target-normalised
    distance over the last 1000 steps; NaN if diverged), l0.
    """
    d, n = prob.d, prob.n
    taus = np.full(n, -1, dtype=int)
    n_obs = np.zeros(n, dtype=int)
    loss_last = np.full(n, np.nan)
    dist_last = np.full(n, np.nan)
    l0s = np.empty(n)
    geo = np.cumsum(beta ** np.arange(1, T + 2))  # geo[k-1] = sum_{j=1..k} beta^j
    for i, seed in enumerate(prob.seeds):
        obs = np.random.default_rng([int(seed), ST_OBS, d])
        skr = np.random.default_rng([int(seed), ST_SKETCH, d])
        noi = [np.random.default_rng([int(seed), ST_NOISE, d])]
        lam, ws0 = prob.lam[i : i + 1], prob.ws0[i : i + 1]
        hits = np.flatnonzero(obs.random(T) < p) if p > 0 else np.empty(0, dtype=int)
        events = np.union1d(np.union1d(hits, np.arange(0, T, A_CHECK_EVERY)), [T - 1])
        hitset = set(hits.tolist())
        w = np.zeros((1, d, d))
        v = np.zeros((1, d, d))  # V_{t_cur - 1}
        t_cur = 0
        l0 = None
        tail, tail_d = [], []
        for t in events:
            k = int(t - t_cur)
            if k > 0:  # steps t_cur .. t-1 without arrivals
                w -= (eta * geo[k - 1]) * v
                v *= beta**k
            t_cur = int(t)
            hit = t in hitset
            g, loss, dist = gradient_dist(prob, w, int(t), noi, lam, ws0, need_grad=hit)
            lv = float(loss[0])
            if l0 is None:
                l0 = lv
            if not np.isfinite(lv) or lv > div_factor * l0:
                taus[i] = int(t)
                break
            if t >= T - 1000:
                tail.append(lv)
                tail_d.append(float(dist[0]))
            if hit:
                n_obs[i] += 1
                if r >= d:
                    gt = g / p
                else:
                    sm, _ = np.linalg.qr(skr.standard_normal((d, r)))  # d x r, S = sm^T
                    gt = (d / (p * r)) * (sm @ (sm.T @ g[0]))[None]
                v = (1 - beta) * gt + beta * v  # V_t
                w -= eta * v  # W_{t+1}
                t_cur = int(t) + 1
        l0s[i] = l0
        if taus[i] < 0 and tail:
            loss_last[i] = float(np.mean(tail))
            dist_last[i] = float(np.mean(tail_d))
    return {"tau": taus, "n_obs": n_obs, "loss_last": loss_last, "dist_last": dist_last, "l0": l0s}


# --------------------------------------------------------------------------------------------- Kalman unit
def riccati_fixed_point(a: float, q: float, rv: float) -> float:
    """Prior-free steady-state posterior variance of x_{t+1} = a x_t + w, y = x + v observed every step."""
    # prior Pp = a^2 Pf + q, Pf = Pp rv / (Pp + rv); solve for Pp: Pp^2 - (a^2 rv + q - rv) Pp - q rv = 0
    b = a * a * rv + q - rv
    pp = 0.5 * (b + np.sqrt(b * b + 4 * q * rv))
    return pp * rv / (pp + rv)


def run_kalman(a: float, p: float, T: int, seeds, q: float = 1.0, rv: float = 1.0) -> dict:
    """Scalar hidden state x_{t+1} = a x_t + w_t (w ~ N(0, q)), observed y_t = x_t + v_t (v ~ N(0, rv)) with
    probability p; optimal (Kalman) estimator with known arrivals. x_0 ~ N(0, 1), xhat_0 = 0, P_0 = 1.
    The estimation error e = x - xhat is propagated directly (RV-0031 F1: x and xhat both grow like a^t at
    a > 1, so their FP64 difference loses the O(1) error): predict e <- a e + w, P <- a^2 P + q; at an arrival
    with gain k = P / (P + rv): e <- (1 - k) e - k v, P <- (1 - k) P. This is algebraically the filter on x.
    Returns err2 = e_t^2 and P_t (posterior variance) after the step-t update, shape (S, T)."""
    n = len(seeds)
    gs = rngs(seeds, ST_KALMAN, 1)
    e = np.array([g.standard_normal() for g in gs])  # x_0 - xhat_0 with xhat_0 = 0
    pv = np.ones(n)
    err2 = np.empty((n, T))
    ptr = np.empty((n, T))
    for t in range(T):
        wv = np.array([g.standard_normal() for g in gs]) * np.sqrt(q)
        hit = np.array([g.random() < p for g in gs])
        vv = np.array([g.standard_normal() for g in gs]) * np.sqrt(rv)
        e = a * e + wv
        pv = a * a * pv + q
        gain = np.where(hit, pv / (pv + rv), 0.0)
        e = (1 - gain) * e - gain * vv
        pv = (1 - gain) * pv
        err2[:, t] = e**2
        ptr[:, t] = pv
    return {"err2": err2, "P": ptr}
