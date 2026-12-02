"""The weighted sketch: exact below 2r columns, equal to an explicit weighted SVD, orthonormal,
FP32 columns with FP64 small SVD, causal."""

import math

import numpy as np
import pytest
import torch

from physopt.experiments.h07_p1.linalg import (
    basis_apply,
    basis_coefficients,
    orthonormal_error,
    residual_fraction,
)
from physopt.experiments.h07_p1.sketch import (
    RHO,
    TAU,
    WeightedSketch,
    WindowColumns,
    principal_angles,
)

D = 3000


def _columns(n, seed=0, d=D):
    """Columns with a decaying spectrum (a few strong directions plus noise)."""
    g = np.random.default_rng(seed)
    strong = g.standard_normal((d, 5)) * np.array([5.0, 3.0, 2.0, 1.0, 0.5])
    cols = []
    for _ in range(n):
        cols.append(strong @ g.standard_normal(5) + 0.3 * g.standard_normal(d))
    return np.stack(cols, axis=1)  # d x n


def _weighted_svd_basis(cols, rho, r):
    """Explicit weighted columns sqrt(1-rho) rho^((n-k)/2) c_k and their top-r left singular vectors."""
    n = cols.shape[1]
    w = np.sqrt(1 - rho) * rho ** ((n - 1 - np.arange(n)) / 2)
    u, s, _ = np.linalg.svd(cols * w, full_matrices=False)
    return u[:, :r], s[:r]


def _explicit_compressing_svd(cols, rho, cap):
    """The recursion exactly as written: S <- [sqrt(rho) S, sqrt(1-rho) c], keep the top `cap` columns."""
    s = np.zeros((cols.shape[0], 0))
    for k in range(cols.shape[1]):
        s = np.concatenate([np.sqrt(rho) * s, np.sqrt(1 - rho) * cols[:, [k]]], axis=1)
        u, sig, _ = np.linalg.svd(s, full_matrices=False)
        s = (u * sig)[:, :cap]
    u, sig, _ = np.linalg.svd(s, full_matrices=False)
    return u, sig


def _angle(a, b):
    a, b = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
    cos = torch.linalg.svdvals(a.T @ b).clamp(max=1.0)
    return float(torch.rad2deg(torch.arccos(cos.min())))


def test_constants():
    assert TAU == 256.0
    assert RHO == math.exp(-1 / 256)


@pytest.mark.parametrize("rank", [2, 4])
def test_exact_when_columns_do_not_exceed_2r(rank):
    cols = _columns(2 * rank, seed=1)
    sketch = WeightedSketch(D, rank, rho=RHO)
    for k in range(cols.shape[1]):
        sketch.append(torch.from_numpy(cols[:, k]).float())
    assert sketch.k == 2 * rank
    expected, values = _weighted_svd_basis(cols, RHO, rank)
    basis, info = sketch.basis(rank)
    assert _angle(basis, expected) < 0.05  # degrees: FP32 columns
    assert np.allclose(sketch.singular_values().numpy()[:rank], values, rtol=1e-4)
    # all 2r directions span the same space as the exact weighted columns
    full_expected, _ = _weighted_svd_basis(cols, RHO, 2 * rank)
    assert _angle(sketch.basis(2 * rank)[0], full_expected) < 0.05
    assert info["orthonormal_error"] < 1e-5


def test_weighting_equals_the_explicit_weighted_svd():
    rank, n = 3, 40
    cols = _columns(n, seed=2)
    rho = math.exp(-1 / 16)  # short memory so the weights matter within 40 steps
    sketch = WeightedSketch(D, rank, rho=rho)
    for k in range(n):
        sketch.append(torch.from_numpy(cols[:, k]).float())
    # the same algorithm in FP64 with an explicit S
    u_ref, sig_ref = _explicit_compressing_svd(cols, rho, 2 * rank)
    assert _angle(sketch.basis(rank)[0], u_ref[:, :rank]) < 0.1
    assert np.allclose(sketch.singular_values().numpy()[:rank], sig_ref[:rank], rtol=1e-3)
    # weights matter: an unweighted sketch of the same columns differs from the weighted one
    flat = WeightedSketch(D, rank, rho=1 - 1e-9)
    for k in range(n):
        flat.append(torch.from_numpy(cols[:, k]).float())
    assert not np.allclose(
        flat.singular_values().numpy()[:rank], sketch.singular_values().numpy()[:rank], rtol=1e-2
    )


def test_basis_is_orthonormal_fp32_and_small_svd_is_fp64():
    rank = 3
    sketch = WeightedSketch(D, rank, rho=RHO)
    for k in range(25):
        sketch.append(torch.from_numpy(_columns(1, seed=100 + k)[:, 0]).float())
    assert sketch.columns.dtype == torch.float32  # FP32 column storage
    assert sketch.singular_values().dtype == torch.float64  # FP64 small SVD
    basis, info = sketch.basis(rank)
    assert basis.dtype == torch.float32 and basis.shape == (D, rank)
    assert orthonormal_error(basis) < 1e-6
    assert info["orthonormal_error"] < 1e-6
    assert sketch.k == 2 * rank


def test_float64_sketch_for_reference():
    sketch = WeightedSketch(D, 2, rho=RHO, dtype=torch.float64)
    cols = _columns(12, seed=7)
    for k in range(12):
        sketch.append(torch.from_numpy(cols[:, k]))
    # 12 > 2r columns: compression is active, so compare with the explicit compressing recursion
    expected, sig = _explicit_compressing_svd(cols, RHO, 4)
    # (arccos near 1 resolves angles only to ~1e-6 degrees in FP64)
    assert _angle(sketch.basis(2)[0], expected[:, :2]) < 1e-4
    assert np.allclose(sketch.singular_values().numpy(), sig, rtol=1e-9)


def test_zero_and_repeated_columns_do_not_break_the_update():
    sketch = WeightedSketch(50, 2, rho=RHO)
    v = torch.randn(50)
    sketch.append(torch.zeros(50))  # zero first column: nothing stored
    assert sketch.k == 0
    sketch.append(v)
    sketch.append(v)  # in the span already: no new direction
    sketch.append(torch.zeros(50))
    assert sketch.k == 1
    assert sketch.stats["new_direction_dropped"] >= 1
    basis, _ = sketch.basis(1)
    assert abs(float(basis[:, 0] @ (v / v.norm()))) == pytest.approx(1.0, abs=1e-5)


def test_causality_later_columns_cannot_change_a_taken_basis():
    cols = _columns(30, seed=3)
    other = _columns(30, seed=4)
    first, second = WeightedSketch(D, 2, rho=RHO), WeightedSketch(D, 2, rho=RHO)
    for k in range(10):
        for s in (first, second):
            s.append(torch.from_numpy(cols[:, k]).float())
    taken_a, _ = first.basis(2)
    taken_b, _ = second.basis(2)
    assert torch.equal(taken_a, taken_b)
    for k in range(10, 30):
        first.append(torch.from_numpy(cols[:, k]).float())
        second.append(torch.from_numpy(other[:, k]).float())  # different "future" data
    assert torch.equal(taken_a, taken_b)  # copies, untouched by what came after
    later_a, _ = first.basis(2)
    later_b, _ = second.basis(2)
    assert not torch.allclose(later_a, later_b)  # the live sketches did follow their data


def test_window_exact_basis_and_principal_angles():
    rank, n = 2, 12
    cols = _columns(n, seed=5)
    window = WindowColumns(D, n, rho=RHO)
    sketch = WeightedSketch(D, rank, rho=RHO)
    for k in range(n):
        c = torch.from_numpy(cols[:, k]).float()
        window.append(c)
        sketch.append(c)
    exact, values = window.exact_basis(rank, "cpu")
    expected, sing = _weighted_svd_basis(cols, RHO, rank)
    assert _angle(exact, expected) < 0.05
    assert np.allclose(values.numpy(), sing, rtol=1e-4)
    assert orthonormal_error(exact) < 1e-5
    angles = principal_angles(sketch.basis(rank)[0], exact)
    assert angles["max_angle_deg"] < 0.1  # 2r = 4 columns hold all of 12 columns' top-2 space
    unrelated = torch.linalg.qr(torch.randn(D, rank))[0]
    assert principal_angles(unrelated, exact)["max_angle_deg"] > 45


def test_linalg_helpers_use_fp64_accumulation():
    g = torch.Generator().manual_seed(0)
    basis = torch.linalg.qr(torch.randn(2_000_000, 3, generator=g, dtype=torch.float64))[0]
    basis = basis.float().contiguous()  # FP32 storage of an FP64-orthonormal basis
    v = torch.randn(2_000_000, generator=g)
    c = basis_coefficients(basis, v)
    assert c.dtype == torch.float64
    ref = basis.double().T @ v.double()
    assert torch.allclose(c, ref, rtol=0, atol=1e-10)
    p = basis_apply(basis, c)
    assert p.dtype == torch.float32
    assert residual_fraction(basis, p) < 1e-6
    # complement: v - U c, orthogonal to the basis
    comp = basis_apply(basis, c, minus_from=v)
    assert float(torch.linalg.vector_norm(basis_coefficients(basis, comp))) < 1e-4
    assert torch.allclose(comp + p, v, atol=1e-6)
