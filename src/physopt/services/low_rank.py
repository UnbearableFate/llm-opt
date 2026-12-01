"""Streaming left singular spaces and passive, history-only momentum diagnostics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@torch.no_grad()
def project(basis: Tensor, values: Tensor) -> Tensor:
    """Apply U Uᵀ to a vector or to each column of a matrix. U has orthonormal columns."""
    return basis @ (basis.mT @ values)


@torch.no_grad()
def relative_residual(basis: Tensor, values: Tensor) -> float:
    """Relative Euclidean or Frobenius projection error, with zero error for zero input."""
    norm = torch.linalg.vector_norm(values)
    if norm == 0:
        return 0.0
    return float(torch.linalg.vector_norm(values - project(basis, values)) / norm)


def _tensor_bytes(tensor: Tensor) -> int:
    return tensor.numel() * tensor.element_size()


class StreamingSVD:
    """Single-pass randomized left SVD of the concatenated input columns.

    Keep Y = Σ X(Xᵀ Ω) for a fixed Gaussian Ω. The Nyström approximation to X Xᵀ is
    Y (Ωᵀ Y)† Yᵀ. An SVD of the whitened Y gives left vectors and approximate singular
    values. The sketch has bounded storage independent of trajectory length. Both sketch
    matrices and the factorization use FP64 because the covariance squares the singular
    spectrum. ``dtype`` controls the returned factors. Right singular vectors would
    require access to the original columns.
    """

    def __init__(
        self,
        rows: int,
        rank: int,
        *,
        oversampling: int = 8,
        seed: int = 0,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if rows < 1 or rank < 1 or oversampling < 0:
            raise ValueError("rows and rank must be positive, oversampling nonnegative")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("choose float32 or float64 output factors")
        self.rank = min(rank, rows)
        self._output_dtype = dtype
        width = min(rows, rank + oversampling)
        rng = torch.Generator(device=device).manual_seed(seed)
        self._omega = torch.randn(rows, width, generator=rng, dtype=torch.float64, device=device)
        self._sketch = torch.zeros_like(self._omega)

    @torch.no_grad()
    def update(self, columns: Tensor) -> None:
        if columns.ndim == 1:
            columns = columns[:, None]
        if columns.ndim != 2 or columns.shape[0] != self._omega.shape[0]:
            raise ValueError("expected a vector or matrix with the sketch's row dimension")
        columns = columns.to(self._omega)
        self._sketch.addmm_(columns, columns.mT @ self._omega)

    @torch.no_grad()
    def factors(self) -> tuple[Tensor, Tensor]:
        """Return compact (U, singular values) in descending order, omitting null modes."""
        gram = self._omega.mT @ self._sketch
        eigvals, eigvecs = torch.linalg.eigh((gram + gram.mT) * 0.5)
        threshold = eigvals[-1] * (torch.finfo(gram.dtype).eps * gram.shape[0])
        keep = eigvals > threshold.clamp_min(0)
        if not keep.any():
            return (
                self._sketch.new_empty(self._sketch.shape[0], 0, dtype=self._output_dtype),
                eigvals.new_empty(0, dtype=self._output_dtype),
            )
        whitened = (self._sketch @ eigvecs[:, keep]) * eigvals[keep].rsqrt()
        left, singular, _ = torch.linalg.svd(whitened, full_matrices=False)
        basis = left[:, : self.rank].to(
            dtype=self._output_dtype,
            memory_format=torch.contiguous_format,
            copy=True,
        )
        return basis, singular[: self.rank].to(self._output_dtype, copy=True)

    @property
    def persistent_bytes(self) -> int:
        return _tensor_bytes(self._omega) + _tensor_bytes(self._sketch)

    def state_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "output_dtype": self._output_dtype,
            "omega": self._omega.clone(),
            "sketch": self._sketch.clone(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> StreamingSVD:
        obj = cls.__new__(cls)
        obj.rank = state["rank"]
        obj._output_dtype = state["output_dtype"]
        obj._omega = state["omega"].detach().clone()
        obj._sketch = state["sketch"].detach().clone()
        return obj


MOMENTUM_RANKS = (8, 16, 32, 64)


@dataclass(frozen=True)
class MomentumObservation:
    effective_rank: int
    cosine: float
    residual: float
    persistent_bytes: int  # basis and coefficients if this rank ran by itself


class MomentumShadows:
    """Track H08's history-only approximation at ranks 8/16/32/64 on one gradient stream.

    Each candidate uses a prefix of the same orthonormal left basis. Supply gradients with
    the same orientation as the basis (transpose first if desired). The current gradient
    contributes in full to each observed update. Only its saved history is projected.
    """

    @torch.no_grad()
    def __init__(self, basis: Tensor, reference: Tensor, *, beta: float = 0.9) -> None:
        """Initialise from full momentum; supply a zero matrix for a fresh stream."""
        if basis.ndim != 2 or reference.ndim != 2 or basis.shape[0] != reference.shape[0]:
            raise ValueError("basis and reference must be matrices with the same row dimension")
        if not 0 <= beta < 1:
            raise ValueError("beta must lie in [0, 1)")
        self.beta = beta
        self._reference = reference.detach().clone(memory_format=torch.contiguous_format)
        self._basis = (
            basis[:, : MOMENTUM_RANKS[-1]]
            .to(reference)
            .clone(
                memory_format=torch.contiguous_format,
            )
        )
        self._coefficients = {r: self._basis[:, :r].mT @ self._reference for r in MOMENTUM_RANKS}

    @torch.no_grad()
    def refresh(self, basis: Tensor) -> None:
        """Transport the available history into a new basis."""
        if basis.ndim != 2 or basis.shape[0] != self._reference.shape[0]:
            raise ValueError("new basis must have the same row dimension")
        new = (
            basis[:, : MOMENTUM_RANKS[-1]]
            .to(self._basis)
            .clone(
                memory_format=torch.contiguous_format,
            )
        )
        overlap = new.mT @ self._basis
        self._coefficients = {
            r: overlap[:r, : coefficients.shape[0]] @ coefficients
            for r, coefficients in self._coefficients.items()
        }
        self._basis = new

    @torch.no_grad()
    def update(
        self, gradient: Tensor, *, transform: Callable[[Tensor], Tensor] | None = None
    ) -> dict[int, MomentumObservation]:
        """Compare update directions, optionally after a shared pure preconditioning transform."""
        if gradient.shape != self._reference.shape:
            raise ValueError("gradient and reference shapes must match")
        gradient = gradient.to(self._reference)
        fresh = (1 - self.beta) * gradient
        ref = fresh + self.beta * self._reference
        ref_update = ref if transform is None else transform(ref)
        ref_norm = torch.linalg.vector_norm(ref_update)
        observations = {}
        next_coefficients = {}
        for rank, coefficients in self._coefficients.items():
            basis = self._basis[:, :rank]
            update = fresh + self.beta * (basis @ coefficients)
            next_coefficients[rank] = basis.mT @ update
            if transform is not None:
                update = transform(update)
            norm = torch.linalg.vector_norm(update)
            if norm == 0 or ref_norm == 0:
                cosine = float((norm == 0) & (ref_norm == 0))
            else:
                cosine = float(((update / norm) * (ref_update / ref_norm)).sum().clamp(-1, 1))
            observations[rank] = MomentumObservation(
                basis.shape[1],
                cosine,
                relative_residual(basis, gradient),
                _tensor_bytes(basis) + _tensor_bytes(next_coefficients[rank]),
            )
        self._reference = ref
        self._coefficients = next_coefficients
        return observations

    @property
    def reference_bytes(self) -> int:
        return _tensor_bytes(self._reference)

    @property
    def persistent_bytes(self) -> int:
        """Tensor storage of this joint observation, including its shared basis and reference."""
        return (
            self.reference_bytes
            + _tensor_bytes(self._basis)
            + sum(_tensor_bytes(c) for c in self._coefficients.values())
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "beta": self.beta,
            "basis": self._basis.clone(),
            "reference": self._reference.clone(),
            "coefficients": {r: c.clone() for r, c in self._coefficients.items()},
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> MomentumShadows:
        obj = cls.__new__(cls)
        obj.beta = state["beta"]
        obj._basis = state["basis"].detach().clone()
        obj._reference = state["reference"].detach().clone()
        obj._coefficients = {r: c.detach().clone() for r, c in state["coefficients"].items()}
        return obj
