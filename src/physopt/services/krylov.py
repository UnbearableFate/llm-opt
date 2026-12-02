"""Matrix-free Lanczos and Arnoldi with the current response as the starting direction."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class KrylovResult:
    basis: Tensor
    projected: Tensor  # Qᵀ A Q
    matvecs: int
    tail_norm: float  # norm of the last product's component outside the computed span


@torch.no_grad()
def krylov(
    matvec: Callable[[Tensor], Tensor],
    h: Tensor,
    rank: int,
    *,
    symmetric: bool = True,
    rtol: float | None = None,
) -> KrylovResult:
    """Build a fully reorthogonalized, h-started Krylov basis and its projected operator.

    Use Lanczos for a self-adjoint operator and Arnoldi (symmetric=False) otherwise.
    The projection requires one actual product per attained basis vector, including
    the last. Zero h produces an empty basis. Relative breakdown ends the iteration
    after charging the product that found it.
    """
    if h.ndim != 1 or not h.numel() or h.dtype not in (torch.float32, torch.float64):
        raise ValueError("h must be a nonempty float32 or float64 vector")
    if rank < 0:
        raise ValueError("rank must be nonnegative")
    if rtol is None:
        rtol = 16 * torch.finfo(h.dtype).eps
    if not math.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative")
    norm = torch.linalg.vector_norm(h)
    if not norm.isfinite():
        raise ValueError("h must have finite norm")
    if rank == 0 or norm == 0:
        return KrylovResult(h.new_empty(h.numel(), 0), h.new_empty(0, 0), 0, 0.0)

    rank = min(rank, h.numel())
    vectors = h.new_empty(rank, h.numel())  # contiguous input vectors for the operator
    vectors[0] = h / norm
    projected = h.new_zeros(rank, rank)
    for j in range(rank):
        product = matvec(vectors[j])
        if product.shape != h.shape or product.device != h.device or product.dtype != h.dtype:
            raise ValueError("matvec must return a vector with h's shape, dtype and device")
        product_norm = torch.linalg.vector_norm(product)
        if not product_norm.isfinite():
            raise ValueError("matvec returned a product with nonfinite norm")

        active = vectors[: j + 1]
        coefficients = active @ product
        residual = product - coefficients @ active
        # A second pass keeps repeated and nearly converged modes orthogonal.
        correction = active @ residual
        residual = residual - correction @ active
        coefficients = coefficients + correction
        if symmetric:
            projected[j, j] = coefficients[-1]
        else:
            projected[: j + 1, j] = coefficients
        tail = torch.linalg.vector_norm(residual)
        if j + 1 == rank or tail <= rtol * product_norm:
            break
        vectors[j + 1] = residual / tail
        projected[j + 1, j] = tail
        if symmetric:
            projected[j, j + 1] = tail

    size = j + 1
    return KrylovResult(
        vectors[:size].mT.clone(), projected[:size, :size].clone(), size, float(tail)
    )
