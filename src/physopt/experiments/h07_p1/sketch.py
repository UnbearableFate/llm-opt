"""Causal weighted low-rank basis of past updates (H07 section 2), and its exact window reference.

The recursion. With columns ``c_n = d_n / eta_n`` (the de-decayed displacement in learning-rate
units) and ``rho = exp(-1/tau)``, ``tau = 256``, the weighted sketch is ::

    S <- [ sqrt(rho) S , sqrt(1 - rho) c_n ],   then compress S to its top ``2r`` columns,

where compressing keeps the leading left singular directions with their singular values. After
``n`` steps the exact (uncompressed) sketch has columns ``sqrt(1 - rho) rho^{(n-k)/2} c_k``.
``U_r`` is the top-``r`` left singular vectors of the sketch.

Implementation. ``S = U diag(sigma)`` is stored as its orthonormal left factor ``U`` (``D x 2r``,
FP32, on the sketch device) and the singular values ``sigma`` (FP64). One append is the
numerically stable form of "append a column, thin SVD, keep ``2r``": project the new column on
``U`` (``m = U^T c``, residual ``p = c - U m``, one more pass when ``p`` is short, the usual
twice-is-enough rule), and take the SVD of the small matrix

    K = [[ sqrt(rho) diag(sigma),  m ],
         [ 0,                      ||p|| ]]            ((k+1) x (k+1), FP64)  =  A Theta B^T.

The new left factor is ``[U, p/||p||] A[:, :2r]`` (a chunked FP32 product, written in place over
the old columns) and the new singular values are ``Theta[:2r]``. This is exactly the left SVD of
``[sqrt(rho) S, sqrt(1-rho) c]`` without squaring its condition number through a Gram matrix.
Only the small ``K`` and its SVD are FP64; the large column storage and its products are FP32.
``basis(r)`` returns the leading ``r`` columns, cleaned to orthonormality in FP64 (the drift of
the FP32 rotations is ~1e-6).

Causality. The sketch only ever sees the columns appended so far. A basis taken at some step is
a copy; later appends do not change it.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch

from physopt.experiments.h07_p1.linalg import (
    CHUNK_ROWS,
    basis_coefficients,
    orthonormal_error,
    orthonormalized,
)

TAU = 256.0
RHO = math.exp(-1.0 / TAU)

# a residual below this fraction of the new column is rounding noise, not a new direction
_NEW_DIRECTION = 1e-6


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class WeightedSketch:
    """Incremental weighted thin SVD keeping ``2 * rank`` columns (see the module docstring)."""

    def __init__(
        self,
        rows: int,
        rank: int,
        *,
        rho: float = RHO,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        chunk: int = CHUNK_ROWS,
    ) -> None:
        if rows < 1 or rank < 1 or not 0.0 < rho < 1.0:
            raise ValueError("rows and rank must be positive and rho must lie in (0, 1)")
        if dtype != torch.float32 and dtype != torch.float64:
            raise ValueError("choose float32 (the specified storage) or float64 (tests)")
        self.rows, self.rank, self.rho = rows, rank, float(rho)
        self.capacity = 2 * rank
        self.device = torch.device(device)
        self.chunk = chunk
        # one spare column holds the new direction before it is rotated in
        self._buf = torch.zeros(rows, self.capacity + 1, dtype=dtype, device=self.device)
        self.k = 0
        self.sigma = torch.zeros(0, dtype=torch.float64)
        self.appended = 0
        self.stats: dict[str, Any] = {
            "appends": 0,
            "second_projection_passes": 0,
            "new_direction_dropped": 0,
            "seconds": 0.0,
        }

    # ---- state -------------------------------------------------------------------------------
    @property
    def columns(self) -> torch.Tensor:
        """Orthonormal left factor ``U`` (view, ``D x k``)."""
        return self._buf[:, : self.k]

    @property
    def persistent_bytes(self) -> int:
        return self._buf.numel() * self._buf.element_size()

    def singular_values(self) -> torch.Tensor:
        return self.sigma.clone()

    # ---- update ------------------------------------------------------------------------------
    @torch.no_grad()
    def append(self, column: torch.Tensor) -> None:
        """Add ``c_n = d_n / eta_n`` (any device, converted to the sketch's)."""
        t0 = time.perf_counter()
        _sync(self.device)
        buf, k = self._buf, self.k
        c = column.to(device=self.device, dtype=buf.dtype).reshape(-1)
        if c.numel() != self.rows:
            raise ValueError(f"column has {c.numel()} entries, the sketch has {self.rows} rows")
        c = c * math.sqrt(1.0 - self.rho)
        norm_c = float(torch.linalg.vector_norm(c, dtype=torch.float64))
        m = torch.zeros(k, dtype=torch.float64)
        p = c
        norm_p = norm_c
        if k and norm_c > 0.0:
            basis = buf[:, :k]
            m_dev = torch.mv(basis.mT, c)
            p = c - torch.mv(basis, m_dev)
            norm_p = float(torch.linalg.vector_norm(p, dtype=torch.float64))
            if norm_p < norm_c * math.sqrt(0.5):  # twice is enough
                m2 = torch.mv(basis.mT, p)
                p = p - torch.mv(basis, m2)
                m_dev = m_dev + m2
                norm_p = float(torch.linalg.vector_norm(p, dtype=torch.float64))
                self.stats["second_projection_passes"] += 1
            m = m_dev.to(torch.float64).cpu()
        new = norm_p > _NEW_DIRECTION * norm_c and norm_c > 0.0
        if norm_c > 0.0 and not new:
            self.stats["new_direction_dropped"] += 1
        cols = k + int(new)  # columns of [U q] that enter the small SVD
        if cols == 0:  # an all-zero first column: nothing to store
            self.appended += 1
            self.stats["appends"] += 1
            return
        # K has one row per column of [U q] and the new column's coordinates in its last column
        kmat = torch.zeros(cols, k + 1, dtype=torch.float64)
        if k:
            kmat[:k, :k] = torch.diag(math.sqrt(self.rho) * self.sigma)
            kmat[:k, k] = m
        if new:
            kmat[k, k] = norm_p
            buf[:, k].copy_(p / norm_p)
        left, theta, _ = torch.linalg.svd(kmat, full_matrices=False)
        keep = min(self.capacity, int(theta.numel()))
        rot = left[:, :keep].to(device=self.device, dtype=buf.dtype)
        for a in range(0, self.rows, self.chunk):
            b = min(self.rows, a + self.chunk)
            buf[a:b, :keep] = buf[a:b, :cols] @ rot
        self.k = keep
        self.sigma = theta[:keep].clone()
        self.appended += 1
        self.stats["appends"] += 1
        _sync(self.device)
        self.stats["seconds"] += time.perf_counter() - t0

    # ---- output ------------------------------------------------------------------------------
    @torch.no_grad()
    def basis(self, rank: int | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        """The leading ``rank`` columns (default ``self.rank``) as a new orthonormal ``D x rank``
        tensor, and a record of the cleanup (orthonormality before / after, singular values)."""
        r = self.rank if rank is None else rank
        if not 1 <= r <= self.k:
            raise ValueError(f"basis rank {r} needs {r} columns; the sketch holds {self.k}")
        raw = self._buf[:, :r].clone()
        before = orthonormal_error(raw)
        clean = orthonormalized(raw, chunk=self.chunk)
        info = {
            "rank": r,
            "orthonormal_error_before_cleanup": before,
            "orthonormal_error": orthonormal_error(clean),
            "singular_values": [float(s) for s in self.sigma[:r]],
            "appended": self.appended,
            "dtype": str(clean.dtype),
        }
        return clean, info


class WindowColumns:
    """The exact weighted columns of one window on the host, for the sketch-vs-exact diagnostic.

    Holds ``c_k = sqrt(1 - rho) d_k / eta_k`` for ``k = 1..n`` (``n x D``, FP32, on the CPU:
    64 x 41.7M x 4 B = 10.7 GB) and builds the exact top-``r`` left singular subspace of the
    weighted columns ``rho^{(n-k)/2} c_k`` through their FP64 Gram matrix (n x n).
    """

    def __init__(self, rows: int, capacity: int, *, rho: float = RHO) -> None:
        self.rows, self.capacity, self.rho = rows, capacity, float(rho)
        self._data = torch.empty(capacity, rows, dtype=torch.float32, device="cpu")
        self.n = 0

    @torch.no_grad()
    def append(self, column: torch.Tensor) -> None:
        if self.n >= self.capacity:
            raise ValueError("window is full")
        c = column.reshape(-1).to(torch.float32) * math.sqrt(1.0 - self.rho)
        self._data[self.n].copy_(c.cpu())
        self.n += 1

    def weights(self) -> torch.Tensor:
        k = torch.arange(1, self.n + 1, dtype=torch.float64)
        return torch.exp(0.5 * math.log(self.rho) * (self.n - k))

    @torch.no_grad()
    def exact_basis(
        self, rank: int, device: torch.device | str, *, chunk: int = CHUNK_ROWS
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(U, singular values)`` of the exact top-``rank`` subspace; ``U`` is ``D x rank`` FP32."""
        n, device = self.n, torch.device(device)
        if not 1 <= rank <= n:
            raise ValueError("rank must lie in [1, n]")
        w = self.weights().to(device)
        gram = torch.zeros(n, n, dtype=torch.float64, device=device)
        for a in range(0, self.rows, chunk):
            x = self._data[:, a : a + chunk].to(device=device, dtype=torch.float64)
            x = x * w[:, None]
            gram += x @ x.mT
        gram = 0.5 * (gram + gram.mT)
        values, vectors = torch.linalg.eigh(gram)
        order = torch.argsort(values, descending=True)[:rank]
        lam = values[order].clamp_min(torch.finfo(torch.float64).tiny)
        coef = vectors[:, order] / lam.sqrt()  # n x rank
        out = torch.empty(self.rows, rank, dtype=torch.float32, device=device)
        for a in range(0, self.rows, chunk):
            b = min(self.rows, a + chunk)
            x = self._data[:, a:b].to(device=device, dtype=torch.float64) * w[:, None]
            out[a:b] = (x.mT @ coef).to(torch.float32)
        return orthonormalized(out, chunk=chunk), lam.sqrt().cpu()

    def release(self) -> None:
        self._data = torch.empty(0, self.rows, dtype=torch.float32)
        self.n = 0


@torch.no_grad()
def principal_angles(first: torch.Tensor, second: torch.Tensor) -> dict[str, Any]:
    """Principal angles (degrees, ascending) between the column spans of two orthonormal bases."""
    cos = torch.linalg.svdvals(basis_coefficients(first, second)).clamp(max=1.0)
    angles = torch.rad2deg(torch.arccos(cos))
    angles, _ = torch.sort(angles)
    return {
        "angles_deg": [float(a) for a in angles.cpu()],
        "max_angle_deg": float(angles.max()),
        "mean_angle_deg": float(angles.mean()),
        "min_cosine": float(cos.min()),
    }
