"""H05-P0 step 0: oracle feasibility map for momentum-pulse control (trial, not evidence).

System (EMA momentum, fixed preconditioner P = I, deterministic):
  g = H (theta - theta*);  m' = beta m + (1-beta) g;  theta' = theta - eta m';  then m' += u (control).
P = I makes the dynamics rotation invariant, so we work in Hessian eigen-coordinates: d independent 2x2 blocks
  J_i = [[1 - eta(1-beta)lam_i, -eta beta], [(1-beta) lam_i, beta]].
Spectrum: lam log-uniform on [1/kappa, 1] with both endpoints (lam_max = 1, eta = etalam).
For each cell this script reports, with exact knowledge of J, x* and the state at t0 = 300:
  - the slowest real mode in the doc window (0.90, 0.995), whether slower modes exist outside it,
    its relative gap to the nearest other eigenvalue, normalized controllability ||c|| / ||C_H||_F;
  - the predicted amplitude drop of the doc's controller (min-energy u*, gamma = 0, per-step clip to
    cap * ||m_t0||) for H in {1, 3, 5} and caps {0.05, 0.1, 0.2, inf};
  - the ceiling: steps to L/L0 <= 1e-3 without control vs with that mode's amplitude set to 0 at t0.
"""
import itertools, json, sys
import numpy as np

T0, TMAX, TARGET = 300, 1000, 1e-3


def blocks(lam, eta, beta):
    J = np.zeros((lam.size, 2, 2))
    J[:, 0, 0] = 1 - eta * (1 - beta) * lam
    J[:, 0, 1] = -eta * beta
    J[:, 1, 0] = (1 - beta) * lam
    J[:, 1, 1] = beta
    return J


def run(J, x0, steps):
    xs = [x0]
    x = x0
    for _ in range(steps):
        x = np.einsum('dij,dj->di', J, x)
        xs.append(x)
    return np.array(xs)  # (steps+1, d, 2)


def loss(xs, lam):
    return 0.5 * (lam * xs[..., 0] ** 2).sum(-1)


def first_hit(L, L0, start=0):
    idx = np.nonzero(L[start:] / L0 <= TARGET)[0]
    return int(idx[0] + start) if idx.size else None


def cell(d, kappa, beta, etalam, n_inst=20, seed=0):
    lam = np.geomspace(1.0 / kappa, 1.0, d) if d > 1 else np.array([1.0 / kappa])
    eta = etalam
    J = blocks(lam, eta, beta)
    out = dict(d=d, kappa=kappa, beta=beta, etalam=etalam)
    # eigen-decomposition per block
    modes = []  # (mu, block, left vec (2,), right vec (2,), is_real)
    for i in range(d):
        w, V = np.linalg.eig(J[i])
        L = np.linalg.inv(V)  # rows: left eigvecs, biorthogonal to V columns
        for k in range(2):
            modes.append((w[k], i, L[k], V[:, k]))
    mus = np.array([m[0] for m in modes])
    absmu = np.abs(mus)
    out['slowest_abs_mu'] = float(absmu.max())
    out['slowest_is_real'] = bool(abs(mus[absmu.argmax()].imag) < 1e-12)
    real = np.abs(mus.imag) < 1e-12
    elig = real & (mus.real > 0.90) & (mus.real < 0.995)
    out['n_eligible'] = int(elig.sum())
    out['slower_outside_window'] = bool((absmu > (mus.real[elig].max() if elig.any() else 0) + 1e-12).any()) if elig.any() else None
    if not elig.any() or beta == 0:
        out['eligible'] = False
        out['note'] = 'beta=0: momentum overwritten each step, c = 0' if beta == 0 and elig.any() else 'no real mode in (0.90,0.995)'
        return out
    out['eligible'] = True
    k = int(np.argmax(np.where(elig, mus.real, -1)))
    mu, blk, lv, rv = modes[k]
    mu = mu.real; lv = lv.real; rv = rv.real
    others = np.delete(mus, k)
    gap = np.min(np.abs(others - mu))
    out['mu'] = float(mu); out['rel_gap'] = float(gap / (1 - mu))
    out['lam_of_mode'] = float(lam[blk]); out['fast_or_slow_companion'] = 'slow' if mu >= np.abs(np.linalg.eigvals(J[blk])).max() - 1e-12 else 'fast'
    ln = lv / np.linalg.norm(lv)  # doc: unit 2-norm left mode (in the full 2d space only block blk is nonzero)
    res = {}
    rng = np.random.default_rng(seed)
    hits_base, hits_ceiling, drops = [], [], {}
    for inst in range(n_inst):
        e0 = rng.standard_normal(d)  # theta0 - theta* in eigen coords; m0 = 0
        x0 = np.stack([e0, np.zeros(d)], -1)
        xs = run(J, x0, TMAX)
        Ls = loss(xs, lam)
        hb = first_hit(Ls, Ls[0])
        hits_base.append(hb)
        # ceiling: remove mode k amplitude at T0 exactly (x -= a v_k)
        x = xs[T0].copy()
        a_true = lv @ x[blk]  # biorthogonal amplitude
        xc = x.copy(); xc[blk] -= a_true * rv
        xs2 = run(J, xc, TMAX - T0)
        L2 = np.concatenate([Ls[:T0], loss(xs2, lam)])
        hits_ceiling.append(first_hit(L2, Ls[0]))
        mnorm = np.linalg.norm(x[:, 1])
        a = ln @ x[blk]
        for H in (1, 3, 5):
            # c_j = ln^T J^{H-1-j} B = mu^{H-1-j} ln_m  (only block blk); unit control direction e_blk in momentum
            cvec = np.array([mu ** (H - 1 - j) * ln[1] for j in range(H)])
            CH_F = np.sqrt(sum(np.linalg.norm(np.linalg.matrix_power(J[blk], H - 1 - j)[:, 1]) ** 2 for j in range(H)))
            res.setdefault(f'ctrl_H{H}', float(np.linalg.norm(cvec) / CH_F))
            ustar = -cvec * (mu ** H * a) / (cvec @ cvec)
            for cap in (0.05, 0.1, 0.2, np.inf):
                u = np.clip(ustar, -cap * mnorm, cap * mnorm)
                drop = 1 - abs(mu ** H * a + cvec @ u) / abs(mu ** H * a)
                drops.setdefault(f'H{H}_cap{cap}', []).append(drop)
                if cap == np.inf:
                    drops.setdefault(f'H{H}_need_over_m', []).append(float(np.abs(ustar).max() / mnorm))
    out.update(res)
    out['drop_median'] = {k_: float(np.median(v)) for k_, v in drops.items()}
    nb = [h for h in hits_base if h is not None]; nc = [h for h in hits_ceiling if h is not None]
    out['base_hits'] = f'{len(nb)}/{n_inst}'; out['base_hit_median'] = float(np.median(nb)) if nb else None
    out['ceiling_hits'] = f'{len(nc)}/{n_inst}'; out['ceiling_hit_median'] = float(np.median(nc)) if nc else None
    return out


if __name__ == '__main__':
    rows = []
    for d, kappa, beta, etalam in itertools.product([2, 16, 64, 128], [10, 100, 1000, 10000], [0.0, 0.9, 0.99], [0.05, 0.2, 0.5]):
        rows.append(cell(d, kappa, beta, etalam))
    json.dump(rows, open(sys.argv[1], 'w'), indent=1)
