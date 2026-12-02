"""Basis products on flat vectors, with FP64 accumulation where the result is a recorded number.

A basis ``U`` is ``D x k`` in FP32. ``D`` is tens of millions, so a product over the whole row
dimension accumulated in FP32 loses digits exactly where it matters (``U^T theta`` is the
difference of two large sums). The coefficient products here therefore cast row chunks to FP64:
``basis_coefficients`` returns FP64, ``basis_apply`` writes FP32 (or adds into FP32).
"""

from __future__ import annotations

import torch

CHUNK_ROWS = 1 << 20


@torch.no_grad()
def basis_coefficients(
    basis: torch.Tensor, vectors: torch.Tensor, *, chunk: int = CHUNK_ROWS
) -> torch.Tensor:
    """``U^T V`` accumulated in FP64. ``vectors`` is ``(D,)`` or ``(D, m)``; result ``(k,)`` or ``(k, m)``."""
    single = vectors.ndim == 1
    rhs = vectors[:, None] if single else vectors
    if basis.ndim != 2 or rhs.shape[0] != basis.shape[0]:
        raise ValueError("basis must be (D, k) and vectors (D,) or (D, m)")
    acc = torch.zeros(basis.shape[1], rhs.shape[1], dtype=torch.float64, device=basis.device)
    for a in range(0, basis.shape[0], chunk):
        b = min(basis.shape[0], a + chunk)
        acc += basis[a:b].to(torch.float64).mT @ rhs[a:b].to(torch.float64)
    return acc[:, 0] if single else acc


@torch.no_grad()
def basis_apply(
    basis: torch.Tensor,
    coefficients: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    minus_from: torch.Tensor | None = None,
    chunk: int = CHUNK_ROWS,
) -> torch.Tensor:
    """``U c`` for a coefficient vector ``(k,)`` (or ``v - U c`` with ``minus_from=v``),
    accumulated in FP64 and stored once in ``out`` (FP32)."""
    if coefficients.shape != (basis.shape[1],):
        raise ValueError("coefficients must have one entry per basis column")
    out = (
        torch.empty(basis.shape[0], dtype=basis.dtype, device=basis.device) if out is None else out
    )
    c64 = coefficients.to(device=basis.device, dtype=torch.float64)
    for a in range(0, basis.shape[0], chunk):
        b = min(basis.shape[0], a + chunk)
        product = basis[a:b].to(torch.float64) @ c64
        if minus_from is not None:
            product = minus_from[a:b].to(torch.float64) - product
        out[a:b] = product.to(out.dtype)
    return out


@torch.no_grad()
def residual_fraction(
    basis: torch.Tensor, vector: torch.Tensor, *, chunk: int = CHUNK_ROWS
) -> float:
    """``||v - U U^T v|| / ||v||`` with every product and the residual in FP64 (0 for ``v = 0``)."""
    coeff = basis_coefficients(basis, vector, chunk=chunk)
    resid = torch.zeros((), dtype=torch.float64, device=basis.device)
    total = torch.zeros((), dtype=torch.float64, device=basis.device)
    for a in range(0, basis.shape[0], chunk):
        b = min(basis.shape[0], a + chunk)
        v = vector[a:b].to(torch.float64)
        r = v - basis[a:b].to(torch.float64) @ coeff
        resid += r @ r
        total += v @ v
    return 0.0 if float(total) == 0.0 else float((resid / total).sqrt())


@torch.no_grad()
def norm64(vector: torch.Tensor, *, chunk: int = CHUNK_ROWS) -> float:
    """Euclidean norm with FP64 accumulation."""
    total = torch.zeros((), dtype=torch.float64, device=vector.device)
    for a in range(0, vector.shape[0], chunk):
        piece = vector[a : a + chunk].to(torch.float64)
        total += piece @ piece
    return float(total.sqrt())


@torch.no_grad()
def orthonormal_error(basis: torch.Tensor) -> float:
    """``max |U^T U - I|`` with FP64 accumulation (0 for an empty basis)."""
    if basis.shape[1] == 0:
        return 0.0
    gram = basis_coefficients(basis, basis)
    eye = torch.eye(basis.shape[1], dtype=torch.float64, device=gram.device)
    return float((gram - eye).abs().max())


@torch.no_grad()
def orthonormalized(basis: torch.Tensor, *, chunk: int = CHUNK_ROWS) -> torch.Tensor:
    """``U (U^T U)^(-1/2)``: the nearest orthonormal basis of the same span, for a basis whose
    columns are orthonormal only up to FP32 rounding. New tensor, FP32."""
    gram = basis_coefficients(basis, basis)
    values, vectors = torch.linalg.eigh(gram)
    if bool((values <= 0).any()):
        raise ValueError("basis columns are linearly dependent")
    inv_sqrt = (vectors * values.rsqrt()) @ vectors.mT
    rot = inv_sqrt.to(device=basis.device, dtype=basis.dtype)
    out = torch.empty_like(basis)
    for a in range(0, basis.shape[0], chunk):
        b = min(basis.shape[0], a + chunk)
        out[a:b] = basis[a:b] @ rot
    return out
