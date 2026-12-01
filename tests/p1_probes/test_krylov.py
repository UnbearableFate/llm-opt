import math

import pytest
import torch

from physopt.p0.h06 import core as h06
from physopt.services.krylov import krylov


def test_h06_p0b_krylov_span_and_projected_curvature():
    system = h06.make_system(32, 100, math.pi / 4, 900)
    theta = h06.theta_star(system, 0.2)
    h = system["HB"] @ (theta - system["cB"]) - system["HA"] @ (theta - system["cA"])
    matrix = h06.hess(system, 0.2)
    oracle, basis_calls = h06._basis("krylov", 8, [], h, matrix, None)
    H = torch.from_numpy(matrix)
    count = 0

    def matvec(v):
        nonlocal count
        count += 1
        return H @ v

    got = krylov(matvec, torch.from_numpy(h), 8, rtol=h06.SV_REL)
    U = torch.from_numpy(oracle)
    Q = got.basis
    assert got.matvecs == count == basis_calls + 1 == 8
    torch.testing.assert_close(Q[:, 0], torch.from_numpy(h) / torch.from_numpy(h).norm())
    torch.testing.assert_close(Q @ Q.mT, U @ U.mT)
    torch.testing.assert_close(got.projected, Q.mT @ H @ Q)


def test_lanczos_recovers_distinct_spectrum_with_early_breakdown():
    eigenvalues = torch.tensor([1, 1, 4, 4, 7, 7], dtype=torch.float64)
    h = torch.ones_like(eigenvalues)
    got = krylov(eigenvalues.mul, h, 10)
    assert got.basis.shape == (6, 3)
    assert got.matvecs == 3
    torch.testing.assert_close(got.basis.mT @ got.basis, torch.eye(3, dtype=h.dtype))
    torch.testing.assert_close(torch.linalg.eigvalsh(got.projected), eigenvalues[::2])
    assert got.tail_norm < 1e-13
    rank_one = krylov(eigenvalues.mul, h, 1)
    assert rank_one.matvecs == 1
    assert rank_one.projected.item() == pytest.approx(4)
    null = krylov(torch.zeros_like, h, 5)
    assert null.matvecs == 1 and null.tail_norm == 0


def test_arnoldi_projects_nonsymmetric_operator():
    A = torch.tensor([[1, 3, -1], [2, 1, 4], [0, -1, 2]], dtype=torch.float64)
    h = torch.tensor([1, -1, 2], dtype=A.dtype)
    got = krylov(lambda v: A @ v, h, 3, symmetric=False)
    Q = got.basis
    assert got.matvecs == 3
    torch.testing.assert_close(Q.mT @ Q, torch.eye(3, dtype=h.dtype))
    torch.testing.assert_close(got.projected, Q.mT @ A @ Q)
    torch.testing.assert_close(Q @ got.projected @ Q.mT, A)


def test_zero_start_skips_every_product():
    def forbidden(_):
        pytest.fail("zero start must not call matvec")

    got = krylov(forbidden, torch.zeros(11), 8)
    assert got.basis.shape == (11, 0)
    assert got.projected.shape == (0, 0)
    assert got.matvecs == 0
