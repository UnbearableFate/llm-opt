"""H07-P0 system (docs/start/H07_mori_zwanzig_training.md § 4 P0; choices in research/work/T-0017/plan.md).

Observed x in R^8, hidden y in R^ny (32 by default):

    dx/dt = -A x - B y,   dy/dt = -B^T x - C y,   A = I + B C^-1 B^T,

so M = [[A, B], [B^T, C]] is positive definite and the Schur complement of C is I (adiabatic elimination of y
gives dx/dt = -x). C = kappa R diag(lam) R^T with lam log-spaced in [1, SPREAD]; B = g B0 / ||B0 C^-1/2||_2
("sqrtC", primary: ||B C^-1 B^T||_2 = g^2 for every kappa) or B = g B0 / ||B0||_2 ("spectral", literal
secondary). The discrete map is Phi = expm(-M DT), computed from the eigendecomposition of the symmetric M.

Discrete Mori–Zwanzig closures of x (exact identities, orthogonal term dropped when used as predictors):

- plain projection (y -> 0): x_{n+1} = Pxx x_n + sum_l Pxy Pyy^l Pyx x_{n-1-l} + Pxy Pyy^n y_0
- Mori projection (y -> E[y|x] = -G x, G = C^-1 B^T, under the equilibrium measure exp(-z^T M z / 2)):
  with y~ = y + G x, Omega = Pxx - Pxy G, Psi = Pyy + G Pxy, Gamma = Pyx + G Pxx - Psi G,
  x_{n+1} = Omega x_n + sum_l Pxy Psi^l Gamma x_{n-1-l} + Pxy Psi^n y~_0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NX = 8
NY = 32
DT = 0.1
SPREAD = 4.0
SYSTEM_SEED = 2026
MAX_LAGS = 64  # analytic kernels are precomputed up to this many lags (trajectories are 48 steps)


@dataclass(frozen=True)
class System:
    kappa: float
    g: float
    ny: int
    norm: str
    system_seed: int
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    M: np.ndarray
    evals: np.ndarray  # eigenvalues of M (ascending)
    evecs: np.ndarray
    Phi: np.ndarray  # expm(-M DT)

    @property
    def n(self) -> int:
        return NX + self.ny

    @property
    def G(self) -> np.ndarray:
        """C^-1 B^T: E[y | x] = -G x under the equilibrium measure."""
        return np.linalg.solve(self.C, self.B.T)

    def blocks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        P = self.Phi
        return P[:NX, :NX], P[:NX, NX:], P[NX:, :NX], P[NX:, NX:]

    def expm(self, t: float) -> np.ndarray:
        return (self.evecs * np.exp(-self.evals * t)) @ self.evecs.T


def haar(n: int, rng: np.random.Generator) -> np.ndarray:
    Q, R = np.linalg.qr(rng.standard_normal((n, n)))
    return Q * np.sign(np.diag(R))


def make_system(
    kappa: float, g: float, ny: int = NY, norm: str = "sqrtC", system_seed: int = SYSTEM_SEED
) -> System:
    """R and B0 depend only on (system_seed, ny): every (kappa, g, norm) cell shares them."""
    rng = np.random.default_rng([system_seed, ny])
    R = haar(ny, rng)
    B0 = rng.standard_normal((NX, ny))
    lam = kappa * np.geomspace(1.0, SPREAD, ny)
    C = (R * lam) @ R.T
    C = (C + C.T) / 2
    if norm == "sqrtC":
        scale = np.linalg.norm(B0 @ ((R / np.sqrt(lam)) @ R.T), 2)
    elif norm == "spectral":
        scale = np.linalg.norm(B0, 2)
    else:
        raise ValueError(norm)
    B = g * B0 / scale
    A = np.eye(NX) + B @ np.linalg.solve(C, B.T)
    A = (A + A.T) / 2
    M = np.block([[A, B], [B.T, C]])
    w, V = np.linalg.eigh(M)
    if not w[0] > 0:
        raise ValueError("M is not positive definite")
    Phi = (V * np.exp(-w * DT)) @ V.T
    return System(float(kappa), float(g), ny, norm, system_seed, A, B, C, M, w, V, Phi)


# ----------------------------------------------------------------------------- closures


@dataclass(frozen=True)
class Closure:
    """x_{n+1} = F x_n + sum_{l < L} K[l] x_{n-1-l}; L = min(lags, n) (lags None = all available)."""

    name: str
    F: np.ndarray
    K: np.ndarray  # (MAX_LAGS, NX, NX)
    lags: int | None


def _powers_kernel(left: np.ndarray, mid: np.ndarray, right: np.ndarray) -> np.ndarray:
    out = np.empty((MAX_LAGS, NX, NX))
    P = np.eye(mid.shape[0])
    for l in range(MAX_LAGS):
        out[l] = left @ P @ right
        P = P @ mid
    return out


def mori_parts(s: System) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Pxx, Pxy, Pyx, Pyy = s.blocks()
    G = s.G
    Om = Pxx - Pxy @ G
    Psi = Pyy + G @ Pxy
    Gam = Pyx + G @ Pxx - Psi @ G
    return Om, Psi, Gam, Pxy


def mori_closure(s: System, lags: int | None) -> Closure:
    Om, Psi, Gam, Pxy = mori_parts(s)
    name = f"mori{'full' if lags is None else lags}"
    return Closure(name, Om, _powers_kernel(Pxy, Psi, Gam), lags)


def plain_closure(s: System, lags: int | None) -> Closure:
    Pxx, Pxy, Pyx, Pyy = s.blocks()
    name = f"plain{'full' if lags is None else lags}"
    return Closure(name, Pxx, _powers_kernel(Pxy, Pyy, Pyx), lags)


# ----------------------------------------------------------------------------- trajectories, noise, kicks


def process_noise_chol(s: System, nu: float) -> np.ndarray:
    """Square root of Q = T M^-1 (I - Phi^2), the exact OU discretization of dz = -M z dt + sqrt(2T) dW;
    T is set so the stationary x variance per coordinate, T tr((M^-1)_xx) / NX, equals nu^2."""
    Minv = (s.evecs / s.evals) @ s.evecs.T
    T = nu**2 * NX / np.trace(Minv[:NX, :NX])
    q = T / s.evals * (1.0 - np.exp(-2.0 * s.evals * DT))
    return s.evecs * np.sqrt(q)


def simulate(
    s: System,
    z0: np.ndarray,
    steps: int,
    xi: np.ndarray | None = None,
) -> np.ndarray:
    """z0 (..., n) -> Z (..., steps + 1, n). xi (..., steps, n) are additive process-noise increments
    (already multiplied by the Cholesky factor), or None for the deterministic flow."""
    Z = np.empty(z0.shape[:-1] + (steps + 1, s.n))
    Z[..., 0, :] = z0
    for t in range(steps):
        Z[..., t + 1, :] = Z[..., t, :] @ s.Phi.T
        if xi is not None:
            Z[..., t + 1, :] += xi[..., t, :]
    return Z


def observe(X: np.ndarray, sigma: float, xi: np.ndarray) -> np.ndarray:
    """Relative observation noise: x_obs(t) = x(t) + sigma ||x(t)|| / sqrt(NX) xi_t (xi ~ N(0, I))."""
    if sigma == 0:
        return X.copy()
    scale = sigma * np.linalg.norm(X, axis=-1, keepdims=True) / np.sqrt(NX)
    return X + scale * xi


def kick_vector(
    s: System, kind: str, x_tp: np.ndarray, eps: float, direction: np.ndarray
) -> np.ndarray:
    """Full-state kick of size eps ||x_tp||: an x-kick in `direction` (NX), or a y-kick in `direction` (ny)
    scaled so that its static x-footprint ||B C^-1 delta_y|| equals eps ||x_tp||."""
    target = eps * np.linalg.norm(x_tp)
    d = np.zeros(s.n)
    if kind == "x":
        d[:NX] = direction * target / np.linalg.norm(direction)
    elif kind == "y":
        foot = np.linalg.norm(s.B @ np.linalg.solve(s.C, direction))
        d[NX:] = direction * target / foot
    else:
        raise ValueError(kind)
    return d
