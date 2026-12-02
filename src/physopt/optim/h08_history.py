"""History kernels of the H08 optimizer (docs/start/H08 § 2.1): range finder, transport, MLorc
recompression, projection residual and the byte formulas.

The online optimizer (:mod:`physopt.optim.h08_rowcol`) and the offline shadow observer
(:mod:`physopt.optim.h08_observer`) both call these functions, so that a shadow at rank ``r`` and an
online ``lowrank(r)`` run execute the same operations on the same inputs (the consistency the window
labels rely on).

Frame. Every function here works in the *oriented frame*: ``G`` is ``m x n`` with ``m <= n``. A tall
matrix is transposed by the caller (:func:`orient`); ``U`` is ``m x r`` with orthonormal columns and
the low-rank momentum ``M`` is ``r x n``.

Seeds. The Gaussian test matrix of a refresh is drawn on the CPU from a generator seeded by
``(base seed, parameter index, refresh index)`` (:func:`refresh_seed`), then moved to the device, so a
basis does not depend on the device that built it (up to the linear algebra of QR/SVD). The refresh
index is the global update count divided by the refresh interval.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

MODES = ("full", "lowrank", "none", "mlorc")
# a compressed-history mode needs a rank; full and none do not have one (rank 0)
RANKED_MODES = ("lowrank", "mlorc")


class HistoryError(ValueError):
    """An impossible history request (mode, rank or shape)."""


# ---------------------------------------------------------------------------------------------
# frame and seeds
# ---------------------------------------------------------------------------------------------
def orient(x: Tensor) -> tuple[Tensor, bool]:
    """``(x, False)`` when ``x`` has at most as many rows as columns, else ``(xᵀ, True)`` (a view)."""
    if x.ndim != 2:
        raise HistoryError(f"expected a matrix, got shape {tuple(x.shape)}")
    if x.shape[0] <= x.shape[1]:
        return x, False
    return x.mT, True


def seed_for(tag: str, base_seed: int, param_index: int, index: int) -> int:
    """63-bit seed of ``(tag, base seed, parameter index, refresh (or step) index)``."""
    digest = hashlib.blake2b(
        f"h08:{tag}:{int(base_seed)}:{int(param_index)}:{int(index)}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little") & (2**63 - 1)


def refresh_seed(base_seed: int, param_index: int, refresh_index: int) -> int:
    return seed_for("basis", base_seed, param_index, refresh_index)


def mlorc_seed(base_seed: int, param_index: int, step: int) -> int:
    return seed_for("mlorc", base_seed, param_index, step)


def sketch_width(rank: int, oversampling: int, rows: int) -> int:
    """``min(r + oversampling, m)``: the sketch cannot be wider than the smaller side."""
    return min(rank + oversampling, rows)


@torch.no_grad()
def gaussian(
    rows: int, cols: int, seed: int, *, device: torch.device, dtype: torch.dtype
) -> Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(rows, cols, generator=generator, dtype=dtype).to(device)


# ---------------------------------------------------------------------------------------------
# range finder and randomized SVD
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def randomized_svd(
    a: Tensor, rank: int, seed: int, oversampling: int
) -> tuple[Tensor, Tensor, Tensor]:
    """``a ≈ U diag(S) Vh`` of exactly ``rank`` terms: Gaussian range finder of width
    ``min(rank + oversampling, m)`` (no power iteration), QR, SVD of ``Qᵀ a``, ``U = Q Ũ[:, :rank]``."""
    m, n = a.shape
    if not 1 <= rank <= m:
        raise HistoryError(f"rank {rank} needs 1 <= rank <= {m} (the smaller side of {m}x{n})")
    if oversampling < 0:
        raise HistoryError("oversampling must be >= 0")
    width = sketch_width(rank, oversampling, m)
    omega = gaussian(n, width, seed, device=a.device, dtype=a.dtype)
    q, _ = torch.linalg.qr(a @ omega)
    ub, s, vh = torch.linalg.svd(q.mT @ a, full_matrices=False)
    return (q @ ub[:, :rank]).contiguous(), s[:rank].contiguous(), vh[:rank].contiguous()


@torch.no_grad()
def range_basis(g: Tensor, rank: int, seed: int, oversampling: int) -> Tensor:
    """The refresh rule of § 2.1: ``U`` (``m x rank``, orthonormal columns) from the current gradient."""
    return randomized_svd(g, rank, seed, oversampling)[0]


# ---------------------------------------------------------------------------------------------
# momentum arithmetic (one place, so online and offline runs agree bit for bit)
# ---------------------------------------------------------------------------------------------
def one_minus(beta1: float) -> float:
    return 1.0 - beta1


@torch.no_grad()
def full_v(g: Tensor, m_prev: Tensor, beta1: float) -> Tensor:
    """``V = (1 - β1) G + β1 M`` for a full momentum buffer (a new tensor)."""
    return torch.mul(m_prev, beta1).add_(g, alpha=one_minus(beta1))


@torch.no_grad()
def lowrank_v(g: Tensor, u: Tensor, m_low: Tensor, beta1: float) -> Tensor:
    """``V = (1 - β1) G + β1 U M``: the whole current gradient plus the projected history."""
    return (u @ m_low).mul_(beta1).add_(g, alpha=one_minus(beta1))


@torch.no_grad()
def mlorc_v(g: Tensor, u: Tensor, s: Tensor, vh: Tensor, beta1: float) -> Tensor:
    """``V = (1 - β1) G + β1 U S Vᵀ`` for a momentum stored as a rank-r SVD."""
    return ((u * s) @ vh).mul_(beta1).add_(g, alpha=one_minus(beta1))


@torch.no_grad()
def lowrank_m(u: Tensor, v: Tensor) -> Tensor:
    """``M = Uᵀ V``."""
    return u.mT @ v


@torch.no_grad()
def transport(m_low: Tensor, u_old: Tensor, u_new: Tensor) -> Tensor:
    """``M <- U_newᵀ U_old M``: what the old history looks like in the new basis (lost directions
    are not restored; directions new to the span start from what the overlap gives)."""
    return (u_new.mT @ u_old) @ m_low


@torch.no_grad()
def project_dense(u_new: Tensor, dense: Tensor) -> Tensor:
    """``M <- U_newᵀ M_full``: the full-to-low-rank conversion (``U_old = I``)."""
    return u_new.mT @ dense


@torch.no_grad()
def lost_history_norm(m_low: Tensor, u_old: Tensor, u_new: Tensor) -> Tensor:
    """``‖U_old M - U_new U_newᵀ U_old M‖_F``: the old history the new basis cannot hold."""
    h = u_old @ m_low
    return torch.linalg.vector_norm(h - u_new @ (u_new.mT @ h))


@torch.no_grad()
def lost_dense_norm(dense: Tensor, u_new: Tensor) -> Tensor:
    return torch.linalg.vector_norm(dense - u_new @ (u_new.mT @ dense))


@torch.no_grad()
def residual(u: Tensor, g: Tensor) -> Tensor:
    """``‖G - U Uᵀ G‖_F / ‖G‖_F`` (0 for a zero gradient), as a 0-d tensor (no host sync)."""
    num = torch.linalg.vector_norm(g - u @ (u.mT @ g))
    den = torch.linalg.vector_norm(g)
    return torch.where(den > 0, num / torch.where(den > 0, den, torch.ones_like(den)), 0 * den)


@torch.no_grad()
def cosine(a: Tensor, b: Tensor) -> Tensor:
    """Frobenius cosine; 1 when both are zero, 0 when exactly one is (0-d tensor)."""
    na, nb = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    both = (na > 0) & (nb > 0)
    safe = torch.where(both, na * nb, torch.ones_like(na))
    value = torch.where(both, (a * b).sum() / safe, (na == nb).to(na.dtype)).clamp(-1, 1)
    return value


# ---------------------------------------------------------------------------------------------
# byte accounting (persistent state per matrix; FP32 unless the tensors say otherwise)
# ---------------------------------------------------------------------------------------------
def tensor_bytes(t: Tensor) -> int:
    return t.numel() * t.element_size()


def entry_bytes(obj: Any, *, skip: tuple[str, ...] = ()) -> int:
    """Actual storage (numel x element size) of every tensor inside a state value."""
    if isinstance(obj, Tensor):
        return tensor_bytes(obj)
    if isinstance(obj, Mapping):
        return sum(entry_bytes(v) for k, v in obj.items() if k not in skip)
    if isinstance(obj, (list, tuple)):
        return sum(entry_bytes(v) for v in obj)
    return 0


def formula_bytes(mode: str, m: int, n: int, rank: int = 0, itemsize: int = 4) -> int:
    """Persistent state of one matrix (momentum + row/column second moment) from § 2.2:
    full ``mn+m+n``; lowrank ``r(m+n)+m+n``; mlorc ``r(m+n)+r+m+n``; none ``m+n`` (times the element size)."""
    m, n = min(m, n), max(m, n)
    if mode == "full":
        return itemsize * (m * n + m + n)
    if mode == "lowrank":
        return itemsize * (rank * (m + n) + m + n)
    if mode == "mlorc":
        return itemsize * (rank * (m + n) + rank + m + n)
    if mode == "none":
        return itemsize * (m + n)
    raise HistoryError(f"unknown mode {mode!r}")


def refresh_workspace_bytes(m: int, n: int, rank: int, oversampling: int, itemsize: int = 4) -> int:
    """Temporary tensors of one refresh (not state): Ω (n x w), Y and Q (m x w), B = QᵀG (w x n),
    its SVD factors (w x w, w, w x n) and the new basis (m x r). A lower bound: it leaves out the
    work arrays inside the QR/SVD routines."""
    m, n = min(m, n), max(m, n)
    w = sketch_width(rank, oversampling, m)
    return itemsize * (n * w + 2 * m * w + w * n + w * w + w + w * n + m * rank)


def check_mode(mode: str, rank: int, m: int) -> None:
    """Validate ``(mode, rank)`` for a matrix whose smaller side is ``m``."""
    if mode not in MODES:
        raise HistoryError(f"mode must be one of {MODES}, got {mode!r}")
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise HistoryError(f"rank must be an integer, got {rank!r}")
    if mode in RANKED_MODES:
        if not 1 <= rank <= m:
            raise HistoryError(f"{mode} needs 1 <= rank <= {m}, got {rank}")
    elif rank != 0:
        raise HistoryError(f"mode {mode!r} has no rank (give rank 0), got {rank}")
