"""H01-P0 simulator: dual-clock expert momentum on a drifting 4-expert linear regression (FP64 numpy, CPU).

Source: docs/start/H01_moe_dual_clock.md § 2 (state and update order) and § 4 P0; plan research/work/T-0025/plan.md.

Task (per seed):  x ~ N(0, I_16),  y = T_e x + sigma * eps  (T_e in R^{4 x 16}, fixed),  expert input h = R(t) x.
R(t) rotates a fixed random 2-D plane by omega * t, so the optimal expert map W_e*(t) = T_e R(t)^T moves; the label
is never T_e h. Population excess of expert e: ||W_e - W_e*(t)||_F^2 / D_OUT (E[h h^T] = I).

Arrival: 64 samples per step. uniform: 16 to each expert (rows 16e .. 16e + 15 of the step's draw); burstB: expert
(t // B) mod 4 receives all 64; skewB: the hot expert (t // B) mod 4 receives 40 (rows 0..39) and the other three 8
each (rows 40.., in expert order), so every expert is active on every step with n in {40, 8} (the routing where the
global 1/N and conditional 1/n_e gradient normalizations differ on active updates). Every 4B-step cycle gives each
expert the same exposure.

Expert state (§ 2): m (first moment), c (scalar evidence mass), v (AdamW second moment), a (active-step count);
W starts at 0. Per step, in order:
    1. g_e = (1/N_norm) sum_{i -> e} (W_e h_i - y_i) h_i^T  (N_norm = N "global", or n_e "cond");
       global-norm clip of all experts' g at CLIP.
    2. at probe steps (t > 0, t mod 32 = 0): Z_e = P R(t) X_e^probe (fixed 32 inputs per expert, fixed 32-dim
       random projection P); D_e = min(1, ||Z_new - Z_old||^2 / (||Z_old||^2 + 1e-12)); cache Z_new. Else D = 0.
    3. b = beta_ref (fixed clock) or exp(-n/tau) (sample clock, tau = nbar / -log beta_ref, nbar = kN/E);
       1 - b by -expm1(-n/tau); r = max(R_MIN, exp(-lam D)).
    4. n = 0: m = b r m, c = b r c.  n > 0: m = b r m + (1 - b) g, c = b r c + (1 - b).
    5. n = 0: no g, no v, no parameter or weight-decay update.
    6. c < 1e-12: m = c = 0, skip the parameter update.
    7. a += 1; v = beta2 v + (1 - beta2) g^2.
    8. m_hat = m / c; v_hat = v / (1 - beta2^a).
    9. W = (1 - lr wd) W - lr * phi * m_hat / (sqrt(v_hat) + eps).
    10. a run whose new W, m, v or c has a non-finite value stops: it keeps its last finite state (returned in
        `failures`), its step is recorded in fail_step, its metrics are NaN; the other runs continue.
phi = 1, except: Excitation Phi_PS (gamma 1: max(1, u_e / mean_e u), u_e = n_e / N; arXiv 2602.21798 eq. 7) on the
update; or the per-expert update norm of a lockstep partner run (magnitude matching: ||u_partner|| / ||u_self||).

All runs of a cell see the same data stream (common random numbers), so arm differences are paired per seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- fixed constants (protected)
D_IN, D_OUT, E, N = 16, 4, 4, 64
TOPK = 1
NBAR = TOPK * N / E  # 16 samples per expert per step on average
STEPS = 4096
WARM = 1024  # CEL accumulates over steps WARM .. STEPS - 1
PROBE_EVERY = 32
PROBE_N = 32
PROBE_DIM = 32
BETA_REF = 0.9
TAU = NBAR / -math.log(BETA_REF)
BETA2 = 0.95
EPS = 1e-8
CLIP = 1.0
R_MIN = 0.1
C_MIN = 1e-12
D_EPS = 1e-12
WD = 0.0
CHUNK = 256  # data are drawn per seed in chunks of CHUNK steps: X (CHUNK, N, D_IN), then eps (CHUNK, N, D_OUT)
MC_SAMPLES = 4096  # independent-sample final MSE
ARRIVALS = ("uniform", "burst4", "burst16", "burst64")
SKEW = "skew64"
SKEW_HOT, SKEW_COLD = 40, 8
OMEGAS = (0.0, 0.002, 0.01)
SIGMAS = (0.0, 0.1)
GNORMS = ("global", "cond")


@dataclass(frozen=True)
class Cell:
    omega: float  # rotation angle per step
    sigma: float  # label noise std
    arrival: str  # uniform | burst4 | burst16 | burst64 | skew64
    gnorm: str = (
        "global"  # global: 1/N; cond: 1/n_e (conditional mean gradient, magnitude independent of n)
    )

    @property
    def kind(self) -> str:
        return "uniform" if self.arrival == "uniform" else self.arrival.rstrip("0123456789")

    @property
    def block(self) -> int:
        return 0 if self.arrival == "uniform" else int(self.arrival.removeprefix(self.kind))

    @property
    def key(self) -> str:
        return f"w{self.omega:g}_s{self.sigma:g}_{self.arrival}_{self.gnorm}"


@dataclass(frozen=True)
class Run:
    clock: str  # fixed | sample
    lam: float = 0.0  # drift discount strength; 0 = none
    lr: float = 1e-3
    dsrc: str = "probe"  # probe: measured D; const: D = dconst(seed, expert) at probe steps
    dconst_omega: float = (
        0.0  # const: use the mean D a probe measures at this per-step angle (same seed)
    )
    excite: bool = False  # Excitation Phi_PS, gamma 1
    mag_from: int = -1  # index of the lockstep partner whose per-expert update norm this run takes
    label: str = field(default="", compare=False)


@dataclass
class Task:
    T: np.ndarray  # (E, D_OUT, D_IN)
    puv: np.ndarray  # (D_IN, D_IN) projector onto the rotation plane
    auv: np.ndarray  # (D_IN, D_IN) v u^T - u v^T
    probe: np.ndarray  # (E, PROBE_N, D_IN)
    proj: np.ndarray  # (PROBE_DIM, D_IN)


def make_task(seed: int) -> Task:
    rng = np.random.default_rng([seed, 1])
    T = rng.standard_normal((E, D_OUT, D_IN)) / math.sqrt(D_IN)
    q, _ = np.linalg.qr(rng.standard_normal((D_IN, 2)))
    u, v = q[:, 0], q[:, 1]
    probe = rng.standard_normal((E, PROBE_N, D_IN))
    proj = rng.standard_normal((PROBE_DIM, D_IN)) / math.sqrt(PROBE_DIM)
    return Task(
        T=T,
        puv=np.outer(u, u) + np.outer(v, v),
        auv=np.outer(v, u) - np.outer(u, v),
        probe=probe,
        proj=proj,
    )


def rotation(task: Task, angle: float) -> np.ndarray:
    """R = I + (cos a - 1)(uu^T + vv^T) + sin a (v u^T - u v^T): R u = cos a u + sin a v."""
    return np.eye(D_IN) + (math.cos(angle) - 1.0) * task.puv + math.sin(angle) * task.auv


def routed_rows(arrival: str, t: int) -> dict[int, slice]:
    """Rows of the step's 64-sample draw that each active expert receives."""
    if arrival == "uniform":
        q = N // E
        return {e: slice(q * e, q * (e + 1)) for e in range(E)}
    if arrival.startswith("burst"):
        return {(t // int(arrival.removeprefix("burst"))) % E: slice(0, N)}
    assert arrival.startswith("skew"), arrival
    hot = (t // int(arrival.removeprefix("skew"))) % E
    rows = {hot: slice(0, SKEW_HOT)}
    start = SKEW_HOT
    for e in range(E):
        if e != hot:
            rows[e] = slice(start, start + SKEW_COLD)
            start += SKEW_COLD
    assert start == N
    return rows


def routing(arrival: str, t: int) -> np.ndarray:
    """n_e at step t (int array of length E)."""
    n = np.zeros(E, dtype=np.int64)
    for e, sl in routed_rows(arrival, t).items():
        n[e] = sl.stop - sl.start
    return n


def probe_z(task: Task, R: np.ndarray) -> np.ndarray:
    """(E, PROBE_DIM, PROBE_N): fixed projection of the expert inputs h = R x on the fixed probe inputs."""
    return np.matmul(task.probe, (task.proj @ R).T).swapaxes(-1, -2)


def drift_signal(z_old: np.ndarray, z_new: np.ndarray) -> np.ndarray:
    num = ((z_new - z_old) ** 2).sum(axis=(-2, -1))
    den = (z_old**2).sum(axis=(-2, -1)) + D_EPS
    return np.minimum(1.0, num / den)


def probe_series(task: Task, omega: float, steps: int = STEPS) -> np.ndarray:
    """(n_probes, E): D at every probe step t = 32, 64, ... < steps for a rotation of omega per step."""
    z_old = probe_z(task, rotation(task, 0.0))
    out = []
    for t in range(PROBE_EVERY, steps, PROBE_EVERY):
        z = probe_z(task, rotation(task, omega * t))
        out.append(drift_signal(z_old, z))
        z_old = z
    return np.array(out)


class DataStream:
    """Per-seed data in fixed chunks, shared by every run, cell and noise level (common random numbers)."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng([seed, 2])
        self.start = -CHUNK
        self.x = self.eps = None

    def get(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        if t >= self.start + CHUNK:
            assert t == self.start + CHUNK, "data must be read in step order"
            self.start = t
            self.x = self.rng.standard_normal((CHUNK, N, D_IN))
            self.eps = self.rng.standard_normal((CHUNK, N, D_OUT))
        return self.x[t - self.start], self.eps[t - self.start]


def mc_mse(task: Task, seed: int, W: np.ndarray, sigma: float, R: np.ndarray) -> np.ndarray:
    """Independent-sample final MSE per run, mean over experts: W (R, E, O, I) -> (R,)."""
    rng = np.random.default_rng([seed, 3])
    out = np.zeros(W.shape[0])
    for e in range(E):
        x = rng.standard_normal((MC_SAMPLES, D_IN))
        y = x @ task.T[e].T + sigma * rng.standard_normal((MC_SAMPLES, D_OUT))
        h = x @ R.T
        pred = np.matmul(h[None], W[:, e].swapaxes(-1, -2))  # (R, n, O)
        out += ((pred - y[None]) ** 2).mean(axis=(1, 2))
    return out / E


def simulate(
    cell: Cell, runs: list[Run], seeds: list[int], steps: int = STEPS, warm: int = WARM
) -> dict:
    """Run every run on every seed of one cell. Returns arrays indexed [seed, run] (rec: [seed, run, phase])."""
    S, Rn = len(seeds), len(runs)
    for i, rn in enumerate(runs):
        assert rn.clock in ("fixed", "sample") and rn.dsrc in ("probe", "const")
        if rn.mag_from >= 0:
            assert rn.mag_from != i and runs[rn.mag_from].mag_from < 0, (
                "magnitude partner must be a plain run"
            )
    tasks = [make_task(s) for s in seeds]
    streams = [DataStream(s) for s in seeds]
    T = np.stack([tk.T for tk in tasks])  # (S, E, O, I)
    puv = np.stack([tk.puv for tk in tasks])
    auv = np.stack([tk.auv for tk in tasks])

    lr = np.array([rn.lr for rn in runs])[None, :, None]  # (1, R, 1)
    lam = np.array([rn.lam for rn in runs])
    sample = np.array([rn.clock == "sample" for rn in runs])
    const = np.array([rn.dsrc == "const" for rn in runs])
    excite = np.array([rn.excite for rn in runs])
    mag_idx = np.array([rn.mag_from for rn in runs])
    has_mag = mag_idx >= 0
    # const-D values per (seed, run, expert)
    dconst = np.zeros((S, Rn, E))
    dcache: dict[tuple[int, float], np.ndarray] = {}
    for ri, rn in enumerate(runs):
        if rn.dsrc == "const":
            for si, tk in enumerate(tasks):
                k = (si, rn.dconst_omega)
                if k not in dcache:
                    dcache[k] = probe_series(tk, rn.dconst_omega, steps).mean(axis=0)
                dconst[si, ri] = dcache[k]

    W = np.zeros((S, Rn, E, D_OUT, D_IN))
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    c = np.zeros((S, Rn, E))
    a = np.zeros((S, Rn, E), dtype=np.int64)

    blk = cell.block
    nphase = max(blk, 1)
    cel = np.zeros((S, Rn))
    rec = np.zeros((S, Rn, nphase))
    rec_n = np.zeros(nphase)
    upd_ph = np.zeros(
        (S, Rn, nphase)
    )  # update RMS by phase in the active window (mean over active experts)
    upd_acc = np.zeros((S, Rn))  # sum over active expert-steps (t >= warm) of the update RMS
    upd_n = 0
    r_sum = np.zeros((S, Rn))
    r_n = 0
    d_sum = np.zeros(S)
    fail_step = np.full((S, Rn), -1, dtype=np.int64)
    fail_what: dict[tuple[int, int], list[str]] = {}
    alive = np.ones((S, Rn), dtype=bool)
    clip_hits = np.zeros((S, Rn))

    def rot_all(angle: float) -> np.ndarray:
        return (
            np.eye(D_IN)[None] + (math.cos(angle) - 1.0) * puv + math.sin(angle) * auv
        )  # (S, I, I)

    z_old = np.stack([probe_z(tk, rotation(tk, 0.0)) for tk in tasks])  # (S, E, PD, PN)
    for t in range(steps):
        Rt = rot_all(cell.omega * t)
        n = routing(cell.arrival, t)
        rows = routed_rows(cell.arrival, t)
        Wstar = np.matmul(T, Rt.swapaxes(-1, -2)[:, None])  # T_e R^T, (S, E, O, I)

        # ---- excess before this step's update; routed (online) excess for CEL (routed experts only)
        if t >= warm:
            routed = np.zeros((S, Rn))
            for e in rows:
                routed += (
                    (n[e] / N) * ((W[:, :, e] - Wstar[:, None, e]) ** 2).sum(axis=(-2, -1)) / D_OUT
                )
            cel += routed
            ph = t % blk if blk else 0
            rec[:, :, ph] += routed
            rec_n[ph] += 1

        # ---- 1. gradients and global clipping
        g = np.zeros_like(W)
        xs, es = zip(*(st.get(t) for st in streams))
        x_all, e_all = np.stack(xs), np.stack(es)  # (S, N, I), (S, N, O)
        for e, sl in rows.items():
            x = x_all[:, sl]  # (S, n, I)
            y = np.matmul(x, T[:, e].swapaxes(-1, -2)) + cell.sigma * e_all[:, sl]
            h = np.matmul(x, Rt.swapaxes(-1, -2))
            pred = np.matmul(h[:, None], W[:, :, e].swapaxes(-1, -2))  # (S, R, n, O)
            resid = pred - y[:, None]
            norm = N if cell.gnorm == "global" else (sl.stop - sl.start)
            g[:, :, e] = np.matmul(resid.swapaxes(-1, -2), h[:, None]) / norm
        gn = np.sqrt((g**2).sum(axis=(-3, -2, -1)))  # (S, R)
        scale = np.minimum(1.0, CLIP / np.maximum(gn, 1e-300))
        clip_hits += gn > CLIP
        g *= scale[..., None, None, None]

        # ---- 2. probe
        D = np.zeros((S, E))
        probe_now = t > 0 and t % PROBE_EVERY == 0
        if probe_now:
            z = np.stack([probe_z(tk, Rt[si]) for si, tk in enumerate(tasks)])
            D = drift_signal(z_old, z)
            z_old = z
            d_sum += D.mean(-1)
        Drun = np.where(
            const[None, :, None], dconst if probe_now else 0.0, D[:, None, :]
        )  # (S, R, E)

        # ---- 3. clocks
        nn = n[None, None, :].astype(float)
        b = np.where(sample[None, :, None], np.exp(-nn / TAU), BETA_REF)
        w = np.where(sample[None, :, None], -np.expm1(-nn / TAU), 1.0 - BETA_REF)
        r = np.maximum(R_MIN, np.exp(-lam[None, :, None] * Drun))
        if probe_now:
            r_sum += r.mean(-1)
            r_n += 1

        # ---- 4. evidence decay / injection (new state; committed below for live runs with finite values)
        active = n > 0  # (E,)
        br = b * r
        m_new = m * br[..., None, None]
        c_new = c * br
        m_new[:, :, active] += w[:, :, active, None, None] * g[:, :, active]
        c_new[:, :, active] += w[:, :, active]

        # ---- 6. evidence floor
        tiny = (c_new < C_MIN) & active[None, None, :]
        if tiny.any():
            m_new[tiny] = 0.0
            c_new[tiny] = 0.0
        upd_ok = active[None, None, :] & ~tiny  # (S, R, E)

        # ---- 7-8. second moment and update direction (active experts only)
        ae = np.flatnonzero(active)
        a_new = a.copy()
        a_new[:, :, ae] += upd_ok[:, :, ae]
        va = v[:, :, ae]
        ga = g[:, :, ae]
        ok_a = upd_ok[:, :, ae][..., None, None]
        v_new = v.copy()
        v_new[:, :, ae] = np.where(ok_a, BETA2 * va + (1.0 - BETA2) * ga**2, va)
        aa = np.maximum(a_new[:, :, ae], 1)
        mhat = m_new[:, :, ae] / np.maximum(c_new[:, :, ae], C_MIN)[..., None, None]
        vhat = v_new[:, :, ae] / (1.0 - BETA2**aa)[..., None, None]
        u = mhat / (np.sqrt(vhat) + EPS)  # (S, R, nA, O, I)

        # ---- 9. modifiers and parameter update
        phi = np.ones(u.shape[:3])
        if excite.any():
            util = n / N
            phi_ex = np.maximum(1.0, util / util.mean())[ae]  # (nA,)
            phi = np.where(excite[None, :, None], phi_ex[None, None, :], phi)
        if has_mag.any():
            un = np.sqrt((u**2).sum(axis=(-2, -1)))  # (S, R, nA)
            partner = un[:, np.where(has_mag, mag_idx, 0)]
            phi = np.where(has_mag[None, :, None], partner / np.maximum(un, 1e-300), phi)
        step = lr[..., None, None] * phi[..., None, None] * u
        step = np.where(ok_a, step, 0.0)
        W_new = W.copy()
        W_new[:, :, ae] = (1.0 - lr[..., None, None] * WD) * W[:, :, ae] - step
        if t >= warm:
            rms = np.sqrt((step**2).mean(axis=(-2, -1)))  # (S, R, nA)
            upd_acc += rms.sum(-1)
            upd_n += len(ae)
            upd_ph[:, :, ph] += rms.mean(-1)

        # ---- 10. non-finite values stop that run with its last finite state
        fin = {
            "W": np.isfinite(W_new).all(axis=(-3, -2, -1)),
            "m": np.isfinite(m_new).all(axis=(-3, -2, -1)),
            "v": np.isfinite(v_new).all(axis=(-3, -2, -1)),
            "c": np.isfinite(c_new).all(axis=-1),
        }
        ok = fin["W"] & fin["m"] & fin["v"] & fin["c"]
        newly = alive & ~ok
        if newly.any():
            fail_step[newly] = t
            for si, ri in zip(*np.nonzero(newly)):
                fail_what[(int(si), int(ri))] = [k for k, f in fin.items() if not f[si, ri]]
            alive &= ok
        if alive.all():
            W, m, v, c, a = W_new, m_new, v_new, c_new, a_new
        else:
            k5 = alive[..., None, None, None]
            k3 = alive[..., None]
            W = np.where(k5, W_new, W)
            m = np.where(k5, m_new, m)
            v = np.where(k5, v_new, v)
            c = np.where(k3, c_new, c)
            a = np.where(k3, a_new, a)

    Rend = rot_all(cell.omega * (steps - 1))
    Wstar = np.matmul(T, Rend.swapaxes(-1, -2)[:, None])
    fe_e = ((W - Wstar[:, None]) ** 2).sum(axis=(-2, -1)) / D_OUT  # (S, R, E)
    mse = np.stack(
        [mc_mse(tk, s, W[si], cell.sigma, Rend[si]) for si, (s, tk) in enumerate(zip(seeds, tasks))]
    )
    nwin = steps - warm
    n_last = routing(cell.arrival, steps - 1)
    dead = ~alive
    failures = [
        {"seed": seeds[si], "seed_index": si, "run": ri, "label": runs[ri].label, "step": int(fail_step[si, ri]),
         "nonfinite": fail_what[(si, ri)], "W": W[si, ri].copy(), "m": m[si, ri].copy(), "v": v[si, ri].copy(),
         "c": c[si, ri].copy(), "a": a[si, ri].copy()}
        for si, ri in ((int(i), int(j)) for i, j in zip(*np.nonzero(dead)))
    ]  # fmt: skip

    def nan_dead(x: np.ndarray) -> np.ndarray:
        x = np.array(x, dtype=float)
        x[dead] = np.nan
        return x

    return {
        "cel": nan_dead(cel / nwin),
        "fe_r": nan_dead((fe_e * (n_last / N)[None, None]).sum(-1)),
        "fe_all": nan_dead(fe_e.mean(-1)),
        "fe_expert": nan_dead(fe_e),
        "mse_mc": nan_dead(mse),
        "rec": nan_dead(rec / np.maximum(rec_n, 1)),
        "upd_phase": nan_dead(upd_ph / np.maximum(rec_n, 1)),
        "upd_rms": nan_dead(upd_acc / max(upd_n, 1)),
        "r_mean": r_sum / max(r_n, 1),
        "d_mean": d_sum / max(r_n, 1),
        "clip_frac": clip_hits / steps,
        "fail_step": fail_step,
        "failures": failures,
    }
