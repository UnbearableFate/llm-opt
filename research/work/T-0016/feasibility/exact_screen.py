"""H05-P0 step 1 (trial, not evidence): exact-knowledge pulse control vs baselines on momentum quadratics.

Eigen-coordinates (P = I, isotropic noise => rotation invariant). Per step:
  g = lam*e + sigma*xi;  m = beta m + (1-beta) g;  e = e - eta m;  [pulse: m += u_k after the base update]
Target mode: slowest real eigenvalue of J in (0.90, 0.995) ('win'), or the slowest real mode at all ('any',
oracle ceiling, not an algorithm the doc allows). Exact amplitude a = l^T x (unit-norm left vector, x* known).
Controller: min-energy u* over H steps, each step clipped to cap*||m_t0||; gate: predicted drop >= 0.5.
Arms (paired init and noise): base, pulse (gated), pulse_ungated, mzero (m=0 at t0), rand (same per-step norms,
random momentum direction), lr1.5/lr2 (eta x c for 3 steps), anderson (sigma=0; depth 5, one extrapolation at t0).
"""
import itertools, json, sys
import numpy as np

T0, TMAX, TARGET, NI = 300, 1000, 1e-3, 20


def spectrum(kind, d, kappa):
    if kind == 'iso':
        return np.ones(d)
    if kind == 'gap' and d > 2:
        return np.concatenate([[1 / kappa], np.geomspace(min(1.0, 5 / kappa), 1.0, d - 1)])
    return np.geomspace(1 / kappa, 1.0, d)


def target_mode(lam, eta, beta, which):
    best = None
    for i, l in enumerate(lam):
        Jb = np.array([[1 - eta * (1 - beta) * l, -eta * beta], [(1 - beta) * l, beta]])
        w, V = np.linalg.eig(Jb)
        L = np.linalg.inv(V)
        for k in range(2):
            if abs(w[k].imag) > 1e-12:
                continue
            mu = w[k].real
            if which == 'win' and not (0.90 < mu < 0.995):
                continue
            if best is None or mu > best[0]:
                best = (mu, i, L[k].real, V[:, k].real, Jb)
    return best


def simulate(lam, eta, beta, sigma, e0, xi, arm, plan=None):
    n, d = e0.shape
    e = e0.copy(); m = np.zeros_like(e)
    L = np.empty((TMAX + 1, n)); L[0] = 0.5 * (lam * e ** 2).sum(1)
    hist = []
    snap = None
    for t in range(TMAX):
        et = eta * (plan['lr'] if arm.startswith('lr') and T0 <= t < T0 + 3 else 1.0)
        if arm == 'mzero' and t == T0:
            m[:] = 0
        if arm == 'anderson' and T0 - 5 <= t <= T0:
            hist.append(np.concatenate([e, m], 1))
        g = lam * e + sigma * xi[t]
        m = beta * m + (1 - beta) * g
        e = e - et * m
        if arm == 'anderson' and t == T0:
            X = np.stack(hist + [np.concatenate([e, m], 1)], 0)  # x_{T0-5..T0+1}
            Fx, x = X[1:], X[:-1]; R = Fx - x  # (6, n, 2d)
            for j in range(n):
                Rj = R[:, j, :].T  # (2d, 6)
                dR = Rj[:, 1:] - Rj[:, :1]
                gam, *_ = np.linalg.lstsq(dR, -Rj[:, 0], rcond=None)
                alpha = np.concatenate([[1 - gam.sum()], gam])
                xn = Fx[:, j, :].T @ alpha
                # safeguard: accept only if the residual at xn is smaller than at x_T0
                en, mn = xn[:d], xn[d:]
                mn2 = beta * mn + (1 - beta) * (lam * en); en2 = en - eta * mn2
                if np.linalg.norm(np.concatenate([en2, mn2]) - xn) < np.linalg.norm(R[-1, j]):
                    e[j], m[j] = en, mn
        if plan is not None and arm in ('pulse', 'pulse_ungated', 'rand') and T0 <= t < T0 + plan['H']:
            k = t - T0
            if arm == 'rand':
                m = m + plan['rand_dir'][k] * np.abs(plan['u'][:, k])[:, None]
            else:
                mask = plan['go'] if arm == 'pulse' else np.ones(n, bool)
                m[:, plan['blk']] += np.where(mask, plan['u'][:, k], 0.0)
        if t == T0 + plan['H'] - 1 if plan else False:
            snap = np.stack([e[:, plan['blk']], m[:, plan['blk']]], 1)
        L[t + 1] = 0.5 * (lam * e ** 2).sum(1)
    return L, snap


def hit(L):
    r = L / L[0]
    out = []
    for j in range(L.shape[1]):
        idx = np.nonzero(r[T0:, j] <= TARGET)[0]
        out.append(int(idx[0] + T0) if idx.size else -1)
    return np.array(out)


def cell(spec, d, kappa, beta, etalam, sigma, H, cap, which, seed=0):
    lam = spectrum(spec, d, kappa); eta = etalam
    rng = np.random.default_rng(seed)
    e0 = rng.standard_normal((NI, d)); xi = rng.standard_normal((TMAX, NI, d))
    row = dict(spec=spec, d=d, kappa=kappa, beta=beta, etalam=etalam, sigma=sigma, H=H, cap=cap, which=which)
    tm = target_mode(lam, eta, beta, which) if beta > 0 else None
    Lb, _ = simulate(lam, eta, beta, sigma, e0, xi, 'base')
    hb = hit(Lb)
    row['base_hit_after_t0'] = int((hb >= 0).sum()); row['base_hit_before_t0'] = int(((Lb[:T0 + 1] / Lb[0]) <= TARGET).any(0).sum())
    if tm is None:
        row['mode'] = None
        return row
    mu, blk, lv, rv, Jb = tm
    ln = lv / np.linalg.norm(lv)
    row.update(mode=dict(mu=mu, lam=float(lam[blk]), rel_gap=float(np.min(np.abs(np.delete(lam, blk) - lam[blk])) / max(lam[blk], 1e-12))))
    # state at T0 from the base run (same noise) -> rerun base to T0 to get x
    e = e0.copy(); m = np.zeros_like(e)
    for t in range(T0):
        g = lam * e + sigma * xi[t]; m = beta * m + (1 - beta) * g; e = e - eta * m
    a = ln[0] * e[:, blk] + ln[1] * m[:, blk]
    c = np.array([mu ** (H - 1 - j) * ln[1] for j in range(H)])
    CHF = np.sqrt(sum(np.linalg.norm(np.linalg.matrix_power(Jb, H - 1 - j)[:, 1]) ** 2 for j in range(H)))
    row['ctrl'] = float(np.linalg.norm(c) / CHF)
    ustar = -np.outer(mu ** H * a, c) / (c @ c)
    mn = np.linalg.norm(m, axis=1)
    u = np.clip(ustar, -cap * mn[:, None], cap * mn[:, None])
    pdrop = 1 - np.abs(mu ** H * a + u @ c) / np.abs(mu ** H * a)
    go = pdrop >= 0.5
    rd = rng.standard_normal((H, NI, d)); rd /= np.linalg.norm(rd, axis=2, keepdims=True)
    plan = dict(H=H, blk=blk, u=u, go=go, rand_dir=rd)
    row['gate_pass'] = int(go.sum()); row['pred_drop_med'] = float(np.median(pdrop))
    arms = {}
    _, snap_b = simulate(lam, eta, beta, sigma, e0, xi, 'base', plan)
    ab = snap_b @ ln
    for arm in ['pulse', 'pulse_ungated', 'mzero', 'rand', 'lr1.5', 'lr2'] + (['anderson'] if sigma == 0 else []):
        p = dict(plan, lr=1.5 if arm == 'lr1.5' else 2.0)
        La, snap = simulate(lam, eta, beta, sigma, e0, xi, arm, p)
        ha = hit(La)
        both = (ha >= 0) & (hb >= 0)
        amp = snap @ ln
        mdrop = 1 - np.abs(amp) / np.maximum(np.abs(ab), 1e-300)
        arms[arm] = dict(
            mode_drop_med=float(np.median(mdrop)),
            dsteps_med=float(np.median((hb - ha)[both])) if both.any() else None,
            hits=int((ha >= 0).sum()),
            logL_ratio={K: float(np.median(np.log10(La[T0 + K] / Lb[T0 + K]))) for K in (100, 300, 500) if T0 + K <= TMAX})
    row['arms'] = arms
    return row


if __name__ == '__main__':
    rows = []
    grid = itertools.product(['loguniform', 'gap'], [2, 16, 128], [10, 100, 1000, 10000], [0.9, 0.99], [0.05, 0.2, 0.5], [0.0, 1e-2])
    for spec, d, kappa, beta, etalam, sigma in grid:
        if spec == 'gap' and d == 2:
            continue
        for cap in (0.1, 1e9):
            for which in ('win', 'any'):
                rows.append(cell(spec, d, kappa, beta, etalam, sigma, 3, cap, which))
    for d, beta, etalam in itertools.product([2, 16], [0.9, 0.99], [0.05, 0.2, 0.5]):
        rows.append(cell('iso', d, 1, beta, etalam, 0.0, 3, 1e9, 'win'))
    json.dump(rows, open(sys.argv[1], 'w'), indent=1, default=float)
