"""H03-P0 core (FP64, numpy): the diagonal SOAP update map in a two-sided eigenbasis, with
second-moment transport, basis alignment and spectral-cluster sharing.

Definitions follow docs/start/H03_degenerate_subspace_soap.md § 2:

- Eigenvalues are sorted in descending order; relative gap
  a_i = |l_i - l_{i+1}| / max(|l_i|, |l_{i+1}|, eps_l),  eps_l = max(1e-8, 1e-6 tr(F)/d).
- Clusters: adjacent pairs with a_i < tau_in (0.03) merge after 2 consecutive refreshes, split after
  2 consecutive refreshes with a_i > tau_out = 2 tau_in; at most 8 per axis; never across the spectral
  floor eps_l. Left x right clusters form 2-D state blocks.
- V_use = (1 - w) V + w GroupMean(V); after a cluster change the weight ramps 0 -> w over 4 steps;
  no sharing before step 128. The base V is never overwritten.
- Transport at a refresh: T_L = Q_L,new^T Q_L,old, T_R = Q_R,old^T Q_R,new, Y_new = T_L Y_old T_R.
  Diagonal approximation V_new = (T_L o T_L) V_old (T_R o T_R); exact (full C) is diag(K^T C K).
- Update direction U = Q_L [(Q_L^T M Q_R) / (sqrt(V_use) + eps)] Q_R^T with M kept in original
  coordinates.

Conventions: matrices are m x n; vec is row-major (numpy reshape), so for G = Q_L Y Q_R^T,
vec(G) = kron(Q_L, Q_R) vec(Y).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TAU_IN = 0.03
TAU_OUT = 2 * TAU_IN
MAX_CLUSTER = 8
CONSECUTIVE = 2
RAMP_STEPS = 4
SHARE_START = 128
EPS_ADAM = 1e-8


# ----------------------------------------------------------------------------- spectra and gaps


def eigh_desc(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FP64 symmetric eigendecomposition, eigenvalues in descending order."""
    w, Q = np.linalg.eigh(np.asarray(F, dtype=np.float64))
    return w[::-1].copy(), Q[:, ::-1].copy()


def eps_lambda(F: np.ndarray) -> float:
    d = F.shape[0]
    return max(1e-8, 1e-6 * float(np.trace(F)) / d)


def relative_gaps(w: np.ndarray, eps: float) -> np.ndarray:
    """a_i for adjacent eigenvalues of a descending spectrum w (length d-1)."""
    num = np.abs(w[:-1] - w[1:])
    den = np.maximum(np.maximum(np.abs(w[:-1]), np.abs(w[1:])), eps)
    return num / den


def across_floor(w: np.ndarray, eps: float) -> np.ndarray:
    """Adjacent pairs that lie on the two sides of the spectral floor eps (never merged)."""
    return (w[:-1] >= eps) != (w[1:] >= eps)


def chains(link: np.ndarray, d: int, max_size: int = MAX_CLUSTER) -> list[np.ndarray]:
    """Contiguous groups of 0..d-1; pair i joins i and i+1 when link[i]. Runs longer than
    max_size are cut into consecutive pieces of max_size (a budget truncation)."""
    groups: list[list[int]] = []
    cur = [0]
    for i in range(d - 1):
        if link[i] and len(cur) < max_size:
            cur.append(i + 1)
        else:
            groups.append(cur)
            cur = [i + 1]
    groups.append(cur)
    return [np.array(g, dtype=int) for g in groups]


def gap_groups(
    w: np.ndarray, eps: float, tau: float = TAU_IN, max_size: int = MAX_CLUSTER
) -> list[np.ndarray]:
    """Static partition: chains of adjacent relative gaps below tau (no hysteresis)."""
    a = relative_gaps(w, eps)
    link = (a < tau) & ~across_floor(w, eps)
    return chains(link, len(w), max_size)


def averaging_matrix(groups: list[np.ndarray], d: int) -> np.ndarray:
    """A with A[i, j] = 1/|g| when i, j are in the same group g; GroupMean(V) = A_L V A_R."""
    A = np.zeros((d, d))
    for g in groups:
        A[np.ix_(g, g)] = 1.0 / len(g)
    return A


def group_labels(groups: list[np.ndarray], d: int) -> np.ndarray:
    lab = np.empty(d, dtype=int)
    for k, g in enumerate(groups):
        lab[g] = k
    return lab


# ----------------------------------------------------------------------------- transport


def transfer_left(QL_new: np.ndarray, QL_old: np.ndarray) -> np.ndarray:
    return QL_new.T @ QL_old


def transfer_right(QR_new: np.ndarray, QR_old: np.ndarray) -> np.ndarray:
    return QR_old.T @ QR_new


def transport_diag(
    V: np.ndarray, QL_old: np.ndarray, QL_new: np.ndarray, QR_old: np.ndarray, QR_new: np.ndarray
) -> np.ndarray:
    """Diagonal-approximation transport V_new = (T_L o T_L) V_old (T_R o T_R)."""
    TL = transfer_left(QL_new, QL_old)
    TR = transfer_right(QR_new, QR_old)
    return (TL * TL) @ V @ (TR * TR)


def exact_diag(C: np.ndarray, QL: np.ndarray, QR: np.ndarray) -> np.ndarray:
    """diag(K^T C K) reshaped to m x n: the exact second moment of Y = Q_L^T G Q_R per coordinate,
    for C = E[vec(G) vec(G)^T] in original coordinates."""
    m, n = QL.shape[0], QR.shape[0]
    K = np.kron(QL, QR)
    return np.einsum("ak,ab,bk->k", K, C, K).reshape(m, n)


def exact_transport_full(C_old_basis: np.ndarray, TL: np.ndarray, TR: np.ndarray) -> np.ndarray:
    """Full second moment of Y_new = T_L Y_old T_R from that of Y_old (row-major vec):
    vec(Y_new) = kron(T_L, T_R^T) vec(Y_old), so C_new = K C_old K^T."""
    K = np.kron(TL, TR.T)
    return K @ C_old_basis @ K.T


# ----------------------------------------------------------------------------- alignment


def align_to(Q_new: np.ndarray, Q_old: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Procrustes alignment of the new basis to the old one inside each group of columns
    (a singleton group is a sign alignment). The span of each group is unchanged."""
    Q = Q_new.copy()
    for g in groups:
        N = Q_new[:, g]
        O = Q_old[:, g]
        U, _, Wt = np.linalg.svd(N.T @ O)
        Q[:, g] = N @ (U @ Wt)
    return Q


def recon_residual(F: np.ndarray, Q: np.ndarray) -> float:
    """||F - Q diag(Q^T F Q) Q^T||_F / ||F||_F: how far Q is from diagonalising F."""
    D = np.diag(np.diag(Q.T @ F @ Q))
    return float(np.linalg.norm(F - Q @ D @ Q.T) / max(np.linalg.norm(F), 1e-300))


def orth_error(Q: np.ndarray) -> float:
    return float(np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1])))


# ----------------------------------------------------------------------------- update map


def shared_V(
    V: np.ndarray, AL: np.ndarray, AR: np.ndarray, omega: np.ndarray | float
) -> np.ndarray:
    """V_use = (1 - Omega) V + Omega GroupMean(V); Omega may be a scalar or an m x n array."""
    return (1.0 - omega) * V + omega * (AL @ V @ AR)


def soap_direction(
    M: np.ndarray, QL: np.ndarray, QR: np.ndarray, V_use: np.ndarray, eps: float = EPS_ADAM
) -> np.ndarray:
    """U = Q_L [(Q_L^T M Q_R) / (sqrt(V_use) + eps)] Q_R^T (bias correction is the caller's)."""
    MQ = QL.T @ M @ QR
    return QL @ (MQ / (np.sqrt(V_use) + eps)) @ QR.T


def rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    """S = ||a - b||_F / (||b||_F + 1e-12) (docs H03 § 5)."""
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


# ----------------------------------------------------------------------------- hysteresis tracker


@dataclass
class ClusterTracker:
    """Per-axis spectral clusters with hysteresis (§ 2.1), updated at each refresh.

    `link[i]` says whether sorted positions i and i+1 are in one cluster. A pair merges after
    `consecutive` refreshes in a row with a_i < tau_in and splits after `consecutive` refreshes in a
    row with a_i > tau_out (or across the floor). Coordinates whose group changes restart their
    ramp; the per-coordinate sharing weight is clip((t - start)/ramp_steps, 0, 1) with
    start = max(change step, share_start).
    """

    d: int
    tau_in: float = TAU_IN
    tau_out: float = TAU_OUT
    consecutive: int = CONSECUTIVE
    max_size: int = MAX_CLUSTER
    ramp_steps: int = RAMP_STEPS
    share_start: int = SHARE_START
    link: np.ndarray = field(init=False)
    cnt_in: np.ndarray = field(init=False)
    cnt_out: np.ndarray = field(init=False)
    groups: list[np.ndarray] = field(init=False)
    changed_at: np.ndarray = field(init=False)
    n_merges: int = field(default=0, init=False)
    n_splits: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.link = np.zeros(self.d - 1, dtype=bool)
        self.cnt_in = np.zeros(self.d - 1, dtype=int)
        self.cnt_out = np.zeros(self.d - 1, dtype=int)
        self.groups = [np.array([i]) for i in range(self.d)]
        self.changed_at = np.zeros(self.d, dtype=int)

    def update(self, w: np.ndarray, eps: float, step: int) -> None:
        a = relative_gaps(w, eps)
        floor = across_floor(w, eps)
        below = (a < self.tau_in) & ~floor
        above = (a > self.tau_out) | floor
        self.cnt_in = np.where(~self.link & below, self.cnt_in + 1, 0)
        self.cnt_out = np.where(self.link & above, self.cnt_out + 1, 0)
        merge = ~self.link & (self.cnt_in >= self.consecutive)
        split = self.link & (self.cnt_out >= self.consecutive)
        self.n_merges += int(merge.sum())
        self.n_splits += int(split.sum())
        self.link = (self.link | merge) & ~split
        self.cnt_in[merge] = 0
        self.cnt_out[split] = 0
        new_groups = chains(self.link, self.d, self.max_size)
        old_lab = group_labels(self.groups, self.d)
        new_lab = group_labels(new_groups, self.d)
        for i in range(self.d):
            old_members = set(np.flatnonzero(old_lab == old_lab[i]).tolist())
            new_members = set(np.flatnonzero(new_lab == new_lab[i]).tolist())
            if old_members != new_members:
                self.changed_at[i] = step
        self.groups = new_groups

    def ramp(self, step: int) -> np.ndarray:
        start = np.maximum(self.changed_at, self.share_start)
        return np.clip((step - start) / self.ramp_steps, 0.0, 1.0)

    def sizes(self) -> list[int]:
        return [len(g) for g in self.groups]


def block_omega(omega: float, ramp_L: np.ndarray, ramp_R: np.ndarray) -> np.ndarray:
    """Omega_ij = omega * min(ramp_L[i], ramp_R[j])."""
    return omega * np.minimum.outer(ramp_L, ramp_R)
