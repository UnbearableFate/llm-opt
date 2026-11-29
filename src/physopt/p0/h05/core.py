"""H05-P0 core: momentum quadratics, exact (oracle) and trajectory-estimated slow-mode pulse control.

Source: docs/start/H05_mpemba_state_control.md § 2 (algorithm) and § 3 (P0). Plan and decision rule:
src/physopt/configs/h05_p0/DESIGN.md; manifest arms.yaml there. Pure numpy, float64.

System (one cell = d, kappa, beta, eta*lam_max, sigma; n instances vectorised):
    H = Q diag(lam) Q^T (Q random orthogonal per instance), lam log-uniform on [1/kappa, 1] (lam_max = 1)
    g = H (theta - theta*) + sigma xi;  m' = beta m + (1 - beta) g;  theta' = theta - eta m'
A pulse injects momentum after the base update: m' += delta_m_k for k = 0..H-1 (steps t0 .. t0+H-1).
In z = (theta - theta*, m) the base map is linear: z' = J z (+ noise), J = [[I - eta(1-beta)H, -eta beta I],
[(1-beta)H, beta I]]; per Hessian eigenvalue a 2x2 block J_i, used by the exact group (the oracle).

The estimated group sees only theta, m along the trajectory, the checkpoint state at t0, K shadow updates
from it and symmetric momentum probes from it (doc § 2.1-2.4); it never reads H, theta*, J or Q.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- algorithm constants (doc § 2; protected)
WIN_LO, WIN_HI = 0.90, 0.995  # eigenvalue window, bootstrap interval must lie inside (§ 2.2)
R_DIRS = 4  # basis directions per state type (§ 2.1)
FIT_WIN = 256  # transitions in the identification window (§ 2.1)
FIT_FRAC = 0.75  # first 75 % fit, last 25 % validation (§ 2.2)
RIDGE = 1e-3  # x mean squared entry of the centred design matrix (§ 2.2); 1e-4 / 1e-2 reported only
RIDGE_CHECK = (1e-4, 1e-3, 1e-2)
N_BOOT = 20  # block-bootstrap refits (§ 2.2)
BOOT_BLOCK = 16  # transitions per bootstrap block
MATCH_COS = 0.9  # |cos| between unit left vectors for a mode to count as matched
PRED_GAIN = 0.20  # one-step validation error <= (1 - 0.20) x persistence error (§ 2.2)
COND_MAX = 1e4  # design-matrix condition number (§ 2.2)
RESID_AC = 0.5  # lag-1 residual autocorrelation above which (with RESID_REL) the fit is rejected
RESID_REL = 0.1  # ... only when residual RMS >= RESID_REL x persistence error RMS
DEGEN_REL = (
    0.2  # another eigenvalue within DEGEN_REL x (1 - mu) of the target: near-degenerate (§ 2.2)
)
RANK_TOL = 1e-6  # basis directions with singular value < RANK_TOL x the largest are dropped
K_SHADOW = 8  # independent shadow updates at the checkpoint (§ 2.3)
AMP_RELSE = 0.3  # relative standard error of the amplitude (§ 2.3)
ADJ_SHIFT = (
    32  # adjacent window = identification window shifted back by this many steps (§ 2.3 sign check)
)
N_VAL_PROBES = 2  # held-out random momentum probe directions (validation)
PROBE_EPS = 1e-3  # probe size in units of the per-direction scale
H_PULSE = 3  # pulse length (§ 2.4 default)
DROP_MIN = 0.5  # predicted amplitude drop after clipping (§ 2.4)
TRANSIENT_MAX = 1.5  # predicted finite-horizon state amplification vs no pulse (§ 2.4)
TRANSIENT_HORIZON = 20  # steps after the pulse covered by the transient check
ANDERSON_DEPTH = 5  # Anderson history (residual differences)
PROBE_WEIGHT = 1.0  # each probe row counts as one ordinary transition row in the fit
WARMUP_FRAC = 0.02  # warm-up = first 2 % of the steps (docs/start/README.md § 2.4), for the cap's low-norm scale
# controller variants (identification gates are the same for all):
#   'doc' (PRIMARY) = § 2.4 as written: per-step cap 10 % of the current momentum norm, and in the low-norm case
#       (current norm below the warm-up RMS momentum norm) 10 % of the warm-up RMS: scale = max(||m_t0||, rms_wu)
#   'doc_cur' = same with the stricter reading scale = ||m_t0|| (reported, not decisive)
#   'open' = mechanism probe: lowest doc controllability check, no cap, no transient gate (not decisive)
VARIANTS = {
    "doc": {"ctrl": 0.1, "cap": 0.1, "cap_scale": "warmup_floor", "transient": True},
    "doc_cur": {"ctrl": 0.1, "cap": 0.1, "cap_scale": "current", "transient": True},
    "open": {"ctrl": 0.05, "cap": float("inf"), "cap_scale": "current", "transient": False},
}


def cap_abs(v: dict, m_t0: np.ndarray, m_wu_rms: float) -> float:
    scale = float(np.linalg.norm(m_t0))
    if v["cap_scale"] == "warmup_floor":
        scale = max(scale, float(m_wu_rms))
    return v["cap"] * scale


# ---------------------------------------------------------------- problem and base dynamics
@dataclass
class Cell:
    d: int
    kappa: float
    beta: float
    etalam: float
    sigma: float
    T: int
    t0: int
    actuator_eps: float | None = None  # N3: actuator nearly orthogonal to the target direction
    spectrum: str = "loguniform"  # 'loguniform' | 'iso'

    @property
    def eta(self) -> float:
        return self.etalam  # lam_max = 1

    def key(self) -> str:
        a = "" if self.actuator_eps is None else f"_act{self.actuator_eps:g}"
        return f"{self.spectrum}_d{self.d}_k{self.kappa:g}_b{self.beta:g}_e{self.etalam:g}_s{self.sigma:g}{a}"


def spectrum(cell: Cell) -> np.ndarray:
    if cell.spectrum == "iso":
        return np.ones(cell.d)
    if cell.d == 1:
        return np.array([1.0 / cell.kappa])
    return np.geomspace(1.0 / cell.kappa, 1.0, cell.d)


@dataclass
class Instances:
    """n instances of one cell (all arrays carry a leading instance axis)."""

    lam: np.ndarray  # (d,)
    Q: np.ndarray  # (n, d, d) eigenbasis columns
    H: np.ndarray  # (n, d, d)
    theta_star: np.ndarray  # (n, d)
    theta0: np.ndarray  # (n, d)
    noise_seed: np.ndarray  # (n,) seeds of the main noise stream
    aux_seed: np.ndarray  # (n,) seeds of shadow / probe / bootstrap streams
    P: np.ndarray | None = None  # (n, d, d) actuator projector (None = identity)


def random_orthogonal(rng: np.random.Generator, d: int) -> np.ndarray:
    a = rng.standard_normal((d, d))
    q, r = np.linalg.qr(a)
    return q * np.sign(np.diag(r))


def make_instances(cell: Cell, seeds: list[int]) -> Instances:
    lam = spectrum(cell)
    Qs, Hs, ts, t0s = [], [], [], []
    for s in seeds:
        rng = np.random.default_rng([s, 1])
        Q = random_orthogonal(rng, cell.d)
        Qs.append(Q)
        Hs.append((Q * lam) @ Q.T)
        ts.append(rng.standard_normal(cell.d))
        t0s.append(ts[-1] + rng.standard_normal(cell.d))  # theta0 - theta* ~ N(0, I)
    inst = Instances(
        lam=lam,
        Q=np.array(Qs),
        H=np.array(Hs),
        theta_star=np.array(ts),
        theta0=np.array(t0s),
        noise_seed=np.array([s * 7919 + 11 for s in seeds]),
        aux_seed=np.array([s * 7919 + 13 for s in seeds]),
    )
    if cell.actuator_eps is not None:
        inst.P = np.array([actuator_projector(cell, inst, i) for i in range(len(seeds))])
    return inst


def target_block(cell: Cell, lam: np.ndarray) -> int | None:
    """Hessian eigen-index of the slowest real in-window mode of J (None if there is none)."""
    best, idx = -1.0, None
    for i, l in enumerate(lam):
        for mu in block_eigs(l, cell.eta, cell.beta)[0]:
            if abs(mu.imag) < 1e-12 and WIN_LO < mu.real < WIN_HI and mu.real > best:
                best, idx = mu.real, i
    return idx


def actuator_projector(cell: Cell, inst: Instances, i: int) -> np.ndarray:
    """N3 actuator: the orthogonal complement of the target eigen-direction v, with one basis vector tilted
    by angle asin(eps) toward v, so the actuator reaches v only through eps (doc § 3 negative 3)."""
    k = target_block(cell, inst.lam)
    if k is None:
        k = 0
    Q = inst.Q[i]
    v = Q[:, k]
    others = [j for j in range(cell.d) if j != k]
    if not others:  # d = 1: the actuator is eps-scaled along v itself
        return cell.actuator_eps**2 * np.outer(v, v)
    w = Q[:, others[0]]
    eps = cell.actuator_eps
    tilt = np.sqrt(1 - eps**2) * w + eps * v
    A = np.column_stack([tilt] + [Q[:, j] for j in others[1:]])
    return A @ A.T


def block_eigs(lam: float, eta: float, beta: float):
    """Eigenvalues, left vectors (rows) and right vectors (columns) of the 2x2 block, biorthogonal."""
    J = np.array([[1 - eta * (1 - beta) * lam, -eta * beta], [(1 - beta) * lam, beta]])
    w, V = np.linalg.eig(J)
    L = np.linalg.inv(V)
    return w, L, V, J


def mode_stationary_sd(cell: Cell, lam_b: float, mu: float) -> float:
    """Stationary SD of the amplitude of the block mode mu (unit left vector of the 2x2 block) under the gradient
    noise: Sigma = Jb Sigma Jb^T + N, N = sigma^2 (1-beta)^2 [[eta^2, -eta], [-eta, 1]] (xi projected on the
    eigen-direction is N(0, 1)). Measurement only (N2 qualification)."""
    if cell.sigma == 0:
        return 0.0
    w, Lb, _, Jb = block_eigs(lam_b, cell.eta, cell.beta)
    k = int(np.argmin(np.abs(w - mu)))
    lb = Lb[k].real / np.linalg.norm(Lb[k].real)
    N = (
        cell.sigma**2
        * (1 - cell.beta) ** 2
        * np.array([[cell.eta**2, -cell.eta], [-cell.eta, 1.0]])
    )
    Sig = np.linalg.solve(np.eye(4) - np.kron(Jb, Jb), N.ravel()).reshape(2, 2)
    return float(np.sqrt(max(float(lb @ Sig @ lb), 0.0)))


def full_J(cell: Cell, H: np.ndarray) -> np.ndarray:
    d = cell.d
    eta, beta = cell.eta, cell.beta
    I = np.eye(d)
    return np.block([[I - eta * (1 - beta) * H, -eta * beta * I], [(1 - beta) * H, beta * I]])


def hvp(inst: Instances, theta: np.ndarray) -> np.ndarray:
    """H (theta - theta*) for all instances (batched matmul)."""
    return np.matmul(inst.H, (theta - inst.theta_star)[..., None])[..., 0]


def loss(theta: np.ndarray, inst: Instances, He: np.ndarray | None = None) -> np.ndarray:
    e = theta - inst.theta_star
    if He is None:
        He = hvp(inst, theta)
    return 0.5 * (e * He).sum(1)


def base_step(theta, m, inst: Instances, cell: Cell, xi, lr_mult=1.0, He=None):
    g = (hvp(inst, theta) if He is None else He) + cell.sigma * xi
    m = cell.beta * m + (1 - cell.beta) * g
    theta = theta - cell.eta * lr_mult * m
    return theta, m


def base_step_one(theta, m, H, theta_star, cell: Cell, xi):
    """Single-instance base step (shadows, probes, Anderson)."""
    g = H @ (theta - theta_star) + cell.sigma * xi
    m = cell.beta * m + (1 - cell.beta) * g
    return theta - cell.eta * m, m


# ---------------------------------------------------------------- trajectories
@dataclass
class Intervention:
    kind: str  # 'none' | 'pulse' | 'mzero' | 'lr' | 'anderson'
    dm: np.ndarray | None = None  # (H, n, d) raw momentum increments (pulse)
    lr_mult: float = 1.0
    lr_steps: int = 3
    anderson_K: int = 1  # map evaluations averaged per Anderson point (sigma > 0: K_SHADOW)


def simulate(cell: Cell, inst: Instances, iv: Intervention, record_hist: bool = False) -> dict:
    """Run T steps for all instances with the paired main noise stream. Returns the loss curve (T+1, n),
    the state at t0 + H_PULSE (for mode measurement), the history window (base only) and extra grad evals."""
    n = inst.theta0.shape[0]
    rngs = [np.random.default_rng(int(s)) for s in inst.noise_seed]
    theta = inst.theta0.copy()
    m = np.zeros_like(theta)
    L = np.empty((cell.T + 1, n))
    He = hvp(inst, theta)
    L[0] = loss(theta, inst, He)
    lo = cell.t0 - FIT_WIN - ADJ_SHIFT
    hist_th, hist_m = [], []
    snap = None
    extra = np.zeros(n)
    chunk = 256
    buf = None
    n_wu = max(1, round(WARMUP_FRAC * cell.T))
    wu_acc = np.zeros(n)
    for t in range(cell.T):
        if record_hist and lo <= t <= cell.t0:
            hist_th.append(theta.copy())
            hist_m.append(m.copy())
        if cell.sigma > 0:
            if (
                t % chunk == 0
            ):  # per-instance stream drawn in chunks; identical for every arm (paired)
                buf = np.stack([r.standard_normal((chunk, cell.d)) for r in rngs], 1)
            xi = buf[t % chunk]
        else:
            xi = np.zeros_like(theta)
        if iv.kind == "mzero" and t == cell.t0:
            m = np.zeros_like(m)
        mult = iv.lr_mult if (iv.kind == "lr" and cell.t0 <= t < cell.t0 + iv.lr_steps) else 1.0
        if iv.kind == "anderson" and t == cell.t0:
            th_new, m_new = base_step(theta, m, inst, cell, xi, mult, He)
            theta, m, extra = anderson_jump(
                cell, inst, hist_th, hist_m, theta, m, th_new, m_new, iv
            )
        else:
            theta, m = base_step(theta, m, inst, cell, xi, mult, He)
        if iv.kind == "pulse" and cell.t0 <= t < cell.t0 + iv.dm.shape[0]:
            m = m + iv.dm[t - cell.t0]
        if t + 1 <= n_wu:
            wu_acc += (m**2).sum(1)
        if t + 1 == cell.t0 + H_PULSE:
            snap = np.concatenate([theta - inst.theta_star, m], axis=1)
        He = hvp(inst, theta)
        L[t + 1] = loss(theta, inst, He)
    out = {"L": L, "snap": snap, "extra": extra, "m_wu_rms": np.sqrt(wu_acc / n_wu)}
    if record_hist:
        out["hist_theta"] = np.stack(hist_th, 1)  # (n, W+1, d), last = state at t0
        out["hist_m"] = np.stack(hist_m, 1)
    return out


def anderson_jump(cell, inst, hist_th, hist_m, theta, m, th_next, m_next, iv):
    """One safeguarded Anderson (type II) extrapolation at t0 on the full state z = (theta, m), depth
    ANDERSON_DEPTH, from the trajectory's last points. sigma = 0: F(z_i) = z_{i+1} from the trajectory and
    one extra evaluation for the safeguard. sigma > 0: F averaged over K draws at each point (doc § 3:
    averaged map, cost counted) and K for the safeguard. Requires record_hist (anderson arm records it)."""
    n, d = theta.shape
    depth = ANDERSON_DEPTH
    Z = [np.concatenate([a, b], 1) for a, b in zip(hist_th[-(depth + 1) :], hist_m[-(depth + 1) :])]
    # hist includes z_{t0} as its last element (recorded before the step at t0)
    th_out, m_out = th_next.copy(), m_next.copy()
    extra = np.zeros(n)
    for j in range(n):
        rng = np.random.default_rng([int(inst.aux_seed[j]), 77])
        H, ts = inst.H[j], inst.theta_star[j]

        def Fbar(z, rng=rng, H=H, ts=ts):
            acc = np.zeros(2 * d)
            for _ in range(iv.anderson_K):
                xi = rng.standard_normal(d) if cell.sigma > 0 else np.zeros(d)
                a, b = base_step_one(z[:d], z[d:], H, ts, cell, xi)
                acc += np.concatenate([a, b])
            return acc / iv.anderson_K

        zs = [z[j] for z in Z]  # z_{t0-depth} .. z_{t0}
        if cell.sigma > 0:
            Fs = [Fbar(z) for z in zs]
            extra[j] += len(zs) * iv.anderson_K
        else:
            Fs = [zs[i + 1] for i in range(depth)] + [np.concatenate([th_next[j], m_next[j]])]
        X = np.array(zs).T
        Fm = np.array(Fs).T
        Rm = Fm - X  # (2d, depth+1)
        dR = Rm[:, 1:] - Rm[:, :1]
        gam, *_ = np.linalg.lstsq(dR, -Rm[:, 0], rcond=None)
        alpha = np.concatenate([[1 - gam.sum()], gam])
        xn = Fm @ alpha
        fn = Fbar(xn) - xn
        extra[j] += iv.anderson_K
        if np.linalg.norm(fn) < np.linalg.norm(Rm[:, -1]) and np.all(np.isfinite(xn)):
            th_out[j], m_out[j] = xn[:d], xn[d:]
    return th_out, m_out, extra


# ---------------------------------------------------------------- exact (oracle) group
def exact_modes(cell: Cell, inst: Instances, j: int):
    """All modes of the full J for instance j: list of (mu, unit left vector, right vector) in z coords."""
    modes = []
    Q = inst.Q[j]
    for i, l in enumerate(inst.lam):
        w, Lb, Vb, _ = block_eigs(l, cell.eta, cell.beta)
        for k in range(2):
            lv = np.concatenate([Lb[k, 0] * Q[:, i], Lb[k, 1] * Q[:, i]])
            rv = np.concatenate([Vb[0, k] * Q[:, i], Vb[1, k] * Q[:, i]])
            nrm = np.linalg.norm(lv)
            modes.append((w[k], lv / nrm, rv * nrm, i))
    return modes


def ctrl_matrix(Jm: np.ndarray, B: np.ndarray, H: int) -> np.ndarray:
    cols, P = [], np.eye(Jm.shape[0])
    for _ in range(H):
        cols.append(P @ B)
        P = Jm @ P
    return np.concatenate(cols[::-1], axis=1)  # [J^{H-1}B, ..., B]


def solve_pulse(c: np.ndarray, mu: float, a: float, gamma: float, H: int, r: int) -> np.ndarray:
    """Min-energy pulse u* = -c^T mu^H a / (c c^T + gamma), shape (H, r)."""
    u = -c * (mu**H * a) / (c @ c + gamma)
    return u.reshape(H, r)


@dataclass
class Plan:
    executed: bool
    reason: str
    dm: np.ndarray  # (H, d) raw momentum increments (zeros if not executed)
    diag: dict = field(default_factory=dict)


def clip_steps(u: np.ndarray, raw_of_u, cap_abs: float) -> np.ndarray:
    """Scale each step's control so its raw momentum norm is <= cap_abs (per-step clip, doc § 2.4)."""
    out = u.copy()
    for k in range(u.shape[0]):
        nrm = np.linalg.norm(raw_of_u(u[k]))
        if nrm > cap_abs:
            out[k] = u[k] * (cap_abs / nrm)
    return out


def transient_ratio(Jm, dev0, B, u, horizon) -> float:
    base, pul = dev0.copy(), dev0.copy()
    worst = 0.0
    for k in range(horizon):
        base = Jm @ base
        pul = Jm @ pul + (B @ u[k] if k < u.shape[0] else 0.0)
        nb = np.linalg.norm(base)
        if nb > 0:
            worst = max(worst, np.linalg.norm(pul) / nb)
    return worst


def plan_exact(
    cell: Cell, inst: Instances, j: int, theta_t0, m_t0, variants: dict, m_wu_rms: float = 0.0
) -> dict:
    """Oracle controller (true J, x*, modes; full momentum space through the actuator) with the same target
    rule, gamma, clip and gates as the estimated group. Controllability is normalised by the spectral norm of
    C_H: the doc's Frobenius ratio is defined for the r-dim model, and in the full d-dim space it would shrink
    as 1/sqrt(d). No degeneracy or identification gates (the oracle knows the modes). Returns {variant: Plan}."""
    d = cell.d
    zero = np.zeros((H_PULSE, d))
    modes = exact_modes(cell, inst, j)
    cand = [md for md in modes if abs(md[0].imag) < 1e-12 and WIN_LO < md[0].real < WIN_HI]
    if not cand:
        return {v: Plan(False, "no_real_mode_in_window", zero, {}) for v in variants}
    mu, lv, _rv, blk = max(cand, key=lambda md: md[0].real)
    mu = float(mu.real)
    lv = lv.real
    z = np.concatenate([theta_t0 - inst.theta_star[j], m_t0])
    a = float(lv @ z)
    P = np.eye(d) if inst.P is None else inst.P[j]
    Jm = full_J(cell, inst.H[j])
    B = np.vstack([np.zeros((d, d)), P])
    C = ctrl_matrix(Jm, B, H_PULSE)
    c = lv @ C
    C2 = float(np.linalg.norm(C, 2))
    ctrl = float(np.linalg.norm(c) / C2)
    base_diag = {
        "mu": mu,
        "block": int(blk),
        "lam": float(inst.lam[blk]),
        "a": a,
        "ctrl": ctrl,
        "stat_sd": mode_stationary_sd(cell, float(inst.lam[blk]), mu),
        "m_norm": float(np.linalg.norm(m_t0)),
        "m_wu_rms": float(m_wu_rms),
        "lv": lv,
    }
    out = {}
    for name, v in variants.items():
        diag = dict(base_diag)
        gamma = (v["ctrl"] * C2) ** 2
        u = solve_pulse(c, mu, a, gamma, H_PULSE, d)
        cap = cap_abs(v, m_t0, m_wu_rms)
        u = clip_steps(u, lambda q: P @ q, cap)
        pred = mu**H_PULSE * a + c @ u.ravel()
        drop = 1 - abs(pred) / abs(mu**H_PULSE * a) if a != 0 else 0.0
        tr = transient_ratio(Jm, z, B, u, H_PULSE + TRANSIENT_HORIZON)
        dm = np.array([P @ uk for uk in u])
        diag.update(
            pred_drop=float(drop),
            transient=float(tr),
            cap_abs=float(cap),
            pulse_norms=[float(np.linalg.norm(q)) for q in dm],
        )
        if ctrl < v["ctrl"]:
            out[name] = Plan(False, "uncontrollable", zero, diag)
        elif drop < DROP_MIN:
            out[name] = Plan(False, "pred_drop", zero, diag)
        elif v["transient"] and tr > TRANSIENT_MAX:
            out[name] = Plan(False, "transient", zero, diag)
        else:
            out[name] = Plan(True, "executed", dm, diag)
    return out


# ---------------------------------------------------------------- estimated group
def basis(D: np.ndarray, r: int) -> np.ndarray:
    """Top-r left singular vectors of D (d x T), dropping directions below RANK_TOL x the largest."""
    U, s, _ = np.linalg.svd(D, full_matrices=False)
    if s.size == 0 or s[0] == 0:
        return U[:, :0]
    keep = min(r, int((s >= RANK_TOL * s[0]).sum()))
    return U[:, :keep]


@dataclass
class Coords:
    Qt: np.ndarray  # (d, rt)
    Qm: np.ndarray  # (d, rm)
    st: np.ndarray  # (rt,)
    sm: np.ndarray  # (rm,)
    theta_ref: np.ndarray

    @property
    def rt(self) -> int:
        return self.Qt.shape[1]

    @property
    def rm(self) -> int:
        return self.Qm.shape[1]

    def x(self, theta: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Scaled low-dimensional state; theta, m may carry a leading time axis."""
        p = (theta - self.theta_ref) @ self.Qt / self.st
        q = m @ self.Qm / self.sm
        return np.concatenate([p, q], axis=-1)

    def raw_dm(self, u: np.ndarray) -> np.ndarray:
        """Raw momentum increment for a scaled control u (rm,) (before the actuator)."""
        return self.Qm @ (self.sm * u)


def make_coords(th: np.ndarray, mm: np.ndarray, theta_ref: np.ndarray) -> Coords:
    Qt = basis((th - theta_ref).T, R_DIRS)
    Qm = basis(mm.T, R_DIRS)
    p = (th - theta_ref) @ Qt
    q = mm @ Qm
    st = np.sqrt((p**2).mean(0))
    sm = np.sqrt((q**2).mean(0))
    st = np.where(st > 0, st, 1.0)
    sm = np.where(sm > 0, sm, 1.0)
    return Coords(Qt, Qm, st, sm, theta_ref)


def fit_affine(X, Y, ridge_scale, Xp=None, Yp=None, wp=0.0):
    """Ridge affine fit Y ~ J X + b on centred data (b unpenalised), plus optional probe rows Yp ~ J Xp
    (differential, no intercept) weighted by wp. Objective sum_t ||y_t - J x_t - b||^2 + rho ||J||_F^2 with
    rho = ridge_scale x mean squared entry of the centred design matrix (doc § 2.2, literal reading)."""
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    p = X.shape[1]
    rho = ridge_scale * float((Xc**2).mean())
    G = Xc.T @ Xc + rho * np.eye(p)
    Rhs = Xc.T @ Yc
    if Xp is not None and len(Xp):
        G = G + wp**2 * Xp.T @ Xp
        Rhs = Rhs + wp**2 * Xp.T @ Yp
    Jt = np.linalg.solve(G, Rhs)
    J = Jt.T
    b = ym - J @ xm
    return J, b


def left_modes(J: np.ndarray):
    w, V = np.linalg.eig(J)
    L = np.linalg.inv(V)
    L = L / np.linalg.norm(L, axis=1, keepdims=True)
    return w, L


def match(lv: np.ndarray, w: np.ndarray, L: np.ndarray):
    """Real mode of (w, L) whose unit left vector is closest in |cos| to lv; returns (cos, mu, sign-aligned lv)."""
    best = (-1.0, None, None)
    for k in range(len(w)):
        if abs(w[k].imag) > 1e-9 * max(1.0, abs(w[k])) or np.abs(L[k].imag).max() > 1e-9:
            continue
        v = L[k].real
        cs = float(abs(v @ lv) / (np.linalg.norm(v) * np.linalg.norm(lv)))
        if cs > best[0]:
            best = (cs, float(w[k].real), v * np.sign(v @ lv))
    return best


def ar_design(Xall: np.ndarray, p: int):
    """Order-p AR design: row t (t = p-1 .. len-2) has features [x_t, x_{t-1}, ..] and target x_{t+1}."""
    T = len(Xall)
    S = np.hstack([Xall[p - 1 - i : T - 1 - i] for i in range(p)])
    return S, Xall[p:]


def companion(A: np.ndarray, b: np.ndarray, p: int):
    r = A.shape[0]
    if p == 1:
        return A, b
    J = np.zeros((p * r, p * r))
    J[:r] = A
    J[r:, :-r] = np.eye((p - 1) * r)
    return J, np.concatenate([b, np.zeros((p - 1) * r)])


def fit_order(Xall, p, nfit, ridge, Ep, Yp, rows=None):
    """Fit the order-p affine AR on the transitions t < nfit (or the given row indices) plus probe rows."""
    S, Y = ar_design(Xall, p)
    t = np.arange(p - 1, len(Xall) - 1)
    idx = np.nonzero(t < nfit)[0] if rows is None else rows
    Xp = np.hstack([Ep] + [np.zeros_like(Ep)] * (p - 1))
    A, b = fit_affine(S[idx], Y[idx], ridge, Xp, Yp, PROBE_WEIGHT)
    return A, b, S, Y, t


def plan_estimated(
    cell: Cell, inst: Instances, j: int, hist_th, hist_m, variants: dict, m_wu_rms: float = 0.0
) -> dict:
    """Doc § 2 pipeline from the trajectory window and the checkpoint only. hist_* (FIT_WIN+1+ADJ_SHIFT, d), last
    row = state at t0. Identification (§ 2.1-2.3) is shared; each controller variant (name -> dict(ctrl, cap,
    transient)) applies its own controllability threshold, clip and transient gate (§ 2.4). Every gate is
    evaluated for the diagnostics; the first failing one is the reason. Probes and shadows are collected before
    the fit (§ 2.4 steps 3-4); prep_evals counts the map evaluations actually made. Returns {variant: Plan}."""
    d = cell.d
    zero = np.zeros((H_PULSE, d))
    rng = np.random.default_rng([int(inst.aux_seed[j]), 5])
    H, ts = inst.H[j], inst.theta_star[j]  # used ONLY inside the black-box map F below
    P = np.eye(d) if inst.P is None else inst.P[j]  # the method knows its own actuator

    n_calls = 0

    def F(theta, m, xi):
        nonlocal n_calls
        n_calls += 1
        return base_step_one(theta, m, H, ts, cell, xi)

    def noise():
        return rng.standard_normal(d) if cell.sigma > 0 else np.zeros(d)

    theta_t0, m_t0 = hist_th[-1], hist_m[-1]
    th, mm = hist_th[ADJ_SHIFT:], hist_m[ADJ_SHIFT:]  # main window: FIT_WIN + 1 states ending at t0
    co = make_coords(th, mm, theta_t0)
    r = co.rt + co.rm
    Xall = co.x(th, mm)
    nfit = round(FIT_FRAC * FIT_WIN)
    diag: dict = {"rt": co.rt, "rm": co.rm}
    reason = None

    def fail(why):
        nonlocal reason
        if reason is None:
            reason = why

    def all_fail(why):
        return {v: Plan(False, why, zero, diag) for v in variants}

    if co.rm == 0:  # nothing to probe or control: stop before any evaluation
        diag["prep_evals"] = n_calls
        return all_fail("no_momentum_basis")

    # symmetric momentum probes at the checkpoint (common noise draw for +/-), written through the actuator P:
    # fit probes along the momentum basis directions, held-out validation probes along random unit directions of
    # the momentum subspace. The fit and validation use the actual input, i.e. the scaled projection of P dm.
    def probe(u_scaled):
        xi = noise()
        dm = P @ co.raw_dm(u_scaled) * PROBE_EPS
        yp = co.x(*F(theta_t0, m_t0 + dm, xi))
        ym = co.x(*F(theta_t0, m_t0 - dm, xi))
        inp = np.concatenate([np.zeros(co.rt), co.Qm.T @ (dm / PROBE_EPS) / co.sm])
        return inp, (yp - ym) / (2 * PROBE_EPS)

    pr_fit = [probe(e) for e in np.eye(co.rm)]
    Ep = np.array([q[0] for q in pr_fit])  # actual probe inputs (scaled state coordinates)
    Yp = np.array([q[1] for q in pr_fit])
    uv = rng.standard_normal((N_VAL_PROBES, co.rm))
    pr_val = [probe(u / np.linalg.norm(u)) for u in uv]
    Ev = np.array([q[0] for q in pr_val])
    Yv = np.array([q[1] for q in pr_val])
    # K independent shadow updates at the checkpoint (§ 2.3), collected with the probes before the fit
    x0 = Xall[-1]
    shadow_dx = np.array([co.x(*F(theta_t0, m_t0, noise())) - x0 for _ in range(K_SHADOW)])
    diag["prep_evals"] = n_calls

    # order 1, or order 2 (one lagged state) only if it lowers the one-step validation error (§ 2.2) and its
    # design passes the condition-number gate (a lagged slow state is nearly collinear with the current one)
    fits = {}
    for p in (1, 2):
        A, b, S, Y, t = fit_order(Xall, p, nfit, RIDGE, Ep, Yp)
        val = np.nonzero(t >= nfit)[0]
        fr = np.nonzero(t < nfit)[0]
        # condition number of the actual (unregularised) design: centred transitions + weighted probe rows
        Xp = np.hstack([Ep] + [np.zeros_like(Ep)] * (p - 1))
        D = np.vstack([S[fr] - S[fr].mean(0), PROBE_WEIGHT * Xp])
        sv = np.linalg.svd(D, compute_uv=False)
        cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
        svt = np.linalg.svd(S[fr] - S[fr].mean(0), compute_uv=False)
        cond_traj = float(svt[0] / svt[-1]) if svt[-1] > 0 else float("inf")
        e1p = float(np.sqrt(((S[val] @ A.T + b - Y[val]) ** 2).mean()))
        fits[p] = (A, b, S, Y, t, e1p, cond, cond_traj)
    p = 2 if (fits[2][5] < fits[1][5] and fits[2][6] <= COND_MAX) else 1
    A, b, S, Y, t, e1, cond, cond_traj = fits[p]
    J, bJ = companion(A, b, p)
    diag.update(
        order=p,
        err1_order1=fits[1][5],
        err1_order2=fits[2][5],
        cond_order1=fits[1][6],
        cond_order2=fits[2][6],
        cond_traj=cond_traj,
    )
    fit_rows = np.nonzero(t < nfit)[0]
    val = np.nonzero(t >= nfit)[0]
    diag["cond"] = cond
    if cond > COND_MAX:
        fail("design_cond")
    p1 = float(np.sqrt(((S[val][:, :r] - Y[val]) ** 2).mean()))
    diag.update(err1=e1, pers1=p1)
    if not e1 <= (1 - PRED_GAIN) * p1:
        fail("pred_1step")
    e10, p10 = [], []
    for s0 in val:
        if s0 + 10 > len(Y):
            break
        z = S[s0]
        for _ in range(10):
            z = J @ z + bJ
        target = Y[s0 + 9]  # x_{t+10}
        e10.append(((z[:r] - target) ** 2).mean())
        p10.append(((S[s0][:r] - target) ** 2).mean())
    e10, p10 = float(np.sqrt(np.mean(e10))), float(np.sqrt(np.mean(p10)))
    diag.update(err10=e10, pers10=p10)
    if not e10 <= p10:
        fail("pred_10step")
    Evp = np.hstack([Ev] + [np.zeros_like(Ev)] * (p - 1))  # actual held-out inputs
    ev = float(np.sqrt(((Evp @ A.T - Yv) ** 2).sum()))
    pv = float(np.sqrt(((Ev - Yv) ** 2).sum()))
    diag.update(probe_err=ev, probe_pers=pv)
    if not ev <= (1 - PRED_GAIN) * pv:
        fail("probe_validation")
    res = Y[fit_rows] - (S[fit_rows] @ A.T + b)
    rr = float((res**2).sum())
    ac = float((res[:-1] * res[1:]).sum() / rr) if rr > 0 else 0.0
    rel = float(np.sqrt((res**2).mean()) / p1) if p1 > 0 else 0.0
    diag.update(resid_ac=ac, resid_rel=rel)
    if ac > RESID_AC and rel >= RESID_REL:
        fail("residual_correlated")
    for rs in RIDGE_CHECK:  # ridge sensitivity (diagnostic only)
        Ar, br, *_ = fit_order(Xall, p, nfit, rs, Ep, Yp)
        diag[f"ridge_err1_{rs:g}"] = float(np.sqrt(((S[val] @ Ar.T + br - Y[val]) ** 2).mean()))

    # candidate: the slowest real eigenvalue in the window (no fallback to faster modes)
    w, L = left_modes(J)
    isreal = [
        abs(w[k].imag) <= 1e-9 * max(1.0, abs(w[k])) and np.abs(L[k].imag).max() <= 1e-9
        for k in range(len(w))
    ]
    cand = [k for k in range(len(w)) if isreal[k] and WIN_LO < w[k].real < WIN_HI]
    diag["eigs"] = [[float(z.real), float(z.imag)] for z in w]
    if not cand:
        fail("no_real_mode_in_window")
        return all_fail(reason)
    k = max(cand, key=lambda q: w[q].real)
    mu = float(w[k].real)
    lv = L[k].real
    diag["mu"] = mu
    # lifted functional: l^T x~ = w1 . (z_t - z_ref) + w2 . (z_{t-1} - z_ref) (z = (theta, m)); the caller maps
    # it to the true modes (ground truth only)
    diag["w"] = np.concatenate([co.Qt @ (lv[: co.rt] / co.st), co.Qm @ (lv[co.rt : r] / co.sm)])
    diag["w_lag"] = (
        np.concatenate([co.Qt @ (lv[r : r + co.rt] / co.st), co.Qm @ (lv[r + co.rt :] / co.sm)])
        if p == 2
        else None
    )
    others = [abs(w[q] - mu) for q in range(len(w)) if q != k]
    gap = float(min(others) / (1 - mu)) if others else float("inf")
    diag["rel_gap"] = gap
    if gap < DEGEN_REL:
        fail("degenerate")

    # moving-block bootstrap over the fit transitions (probe rows kept)
    nb = len(fit_rows) // BOOT_BLOCK
    mus, coss = [], []
    for _ in range(N_BOOT):
        starts = rng.integers(0, len(fit_rows) - BOOT_BLOCK + 1, size=nb)
        rows = np.concatenate([fit_rows[s0 : s0 + BOOT_BLOCK] for s0 in starts])
        Ab, bb, *_ = fit_order(Xall, p, nfit, RIDGE, Ep, Yp, rows=rows)
        cs, mub, _ = match(lv, *left_modes(companion(Ab, bb, p)[0]))
        coss.append(cs)
        mus.append(mub if mub is not None else np.nan)
    mus = np.array(mus, dtype=float)
    fin = np.isfinite(mus)
    diag.update(
        boot_cos_min=float(np.min(coss)),
        boot_mu_min=float(mus[fin].min()) if fin.any() else None,
        boot_mu_max=float(mus[fin].max()) if fin.any() else None,
    )
    if not (np.min(coss) >= MATCH_COS and fin.all() and mus.min() > WIN_LO and mus.max() < WIN_HI):
        fail("bootstrap")

    # amplitude from the K shadow updates at the checkpoint (§ 2.3): a = l^T rbar / (mu - 1)
    lagpart = [x0 - Xall[-2]] if p == 2 else []
    rs_ = np.array([np.concatenate([dx] + lagpart) for dx in shadow_dx])
    ak = rs_ @ lv / (mu - 1)
    a = float(ak.mean())
    se = float(ak.std(ddof=1) / np.sqrt(K_SHADOW))
    relse = se / abs(a) if a != 0 else float("inf")
    rbar = rs_.mean(0)
    diag.update(a_hat=a, a_relse=float(relse))
    if not relse < AMP_RELSE:
        fail("amplitude_se")
    half = K_SHADOW // 2
    if not (np.sign(ak[:half].mean()) == np.sign(a) == np.sign(ak[half:].mean())):
        fail("amplitude_sign_batches")
    # adjacent window (shifted back by ADJ_SHIFT; same basis, scales, order and probes): its own mode and its
    # own amplitude at its end, from the trajectory's last K_SHADOW transitions before that earlier checkpoint
    # (passive data, no extra evaluation; a real positive mode keeps its sign along the trajectory)
    Xa = co.x(hist_th[: FIT_WIN + 1], hist_m[: FIT_WIN + 1])
    Aa, ba, *_ = fit_order(Xa, p, nfit, RIDGE, Ep, Yp)
    csa, mua, lva = match(lv, *left_modes(companion(Aa, ba, p)[0]))
    ra = []
    for s_ in range(FIT_WIN - K_SHADOW, FIT_WIN):
        parts = [Xa[s_ + 1] - Xa[s_]] + ([Xa[s_] - Xa[s_ - 1]] if p == 2 else [])
        ra.append(np.concatenate(parts))
    ok_adj = mua is not None and mua != 1 and lva is not None
    a_adj = float(np.mean(np.array(ra) @ lva) / (mua - 1)) if ok_adj else float("nan")
    diag.update(adj_cos=csa, adj_mu=mua, a_adj=a_adj)
    if not (csa >= MATCH_COS and np.sign(a_adj) == np.sign(a)):
        fail("amplitude_sign_adjacent")

    # controllability with the known actuator: injected raw dm = P Qm diag(sm) u enters the current momentum
    Bm = (co.Qm.T @ P @ co.Qm) * co.sm[None, :] / co.sm[:, None]
    B = np.zeros((J.shape[0], co.rm))
    B[co.rt : r] = Bm
    C = ctrl_matrix(J, B, H_PULSE)
    c = lv @ C
    CF = float(np.linalg.norm(C))
    ctrl = float(np.linalg.norm(c) / CF) if CF > 0 else 0.0
    diag["ctrl"] = ctrl
    dev0 = np.linalg.pinv(J - np.eye(J.shape[0])) @ rbar
    diag["m_norm"] = float(np.linalg.norm(m_t0))
    diag["m_wu_rms"] = float(m_wu_rms)
    out = {}
    for name, v in variants.items():
        dg = dict(diag)
        why = reason
        if why is None and ctrl < v["ctrl"]:
            why = "uncontrollable"
        gamma = (v["ctrl"] * CF) ** 2
        u = solve_pulse(c, mu, a, gamma, H_PULSE, co.rm)
        cap = cap_abs(v, m_t0, m_wu_rms)
        u = clip_steps(u, lambda q: P @ co.raw_dm(q), cap)
        pred = mu**H_PULSE * a + c @ u.ravel()
        drop = 1 - abs(pred) / abs(mu**H_PULSE * a) if a != 0 else 0.0
        tr = transient_ratio(J, dev0, B, u, H_PULSE + TRANSIENT_HORIZON)
        dm = np.array([P @ co.raw_dm(uk) for uk in u])
        dg.update(
            pred_drop=float(drop),
            transient=float(tr),
            cap_abs=float(cap),
            pulse_norms=[float(np.linalg.norm(q)) for q in dm],
        )
        if why is None and drop < DROP_MIN:
            why = "pred_drop"
        if why is None and v["transient"] and tr > TRANSIENT_MAX:
            why = "transient"
        out[name] = (
            Plan(False, why, zero, dg) if why is not None else Plan(True, "executed", dm, dg)
        )
    return out
