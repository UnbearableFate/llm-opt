"""History kernels: range finder, seeds, transport, lost history, MLorc recompression, byte formulas."""

import pytest
import torch

from physopt.optim import h08_history as H


def rand(m, n, seed=0, dtype=torch.float64):
    return torch.randn(m, n, generator=torch.Generator().manual_seed(seed), dtype=dtype)


@pytest.mark.parametrize("r", [1, 4, 8, 16, 24])
def test_basis_has_exactly_r_orthonormal_columns(r):
    g = rand(24, 60)
    u = H.range_basis(g, r, seed=5, oversampling=8)
    assert u.shape == (24, r)
    assert torch.allclose(u.mT @ u, torch.eye(r, dtype=u.dtype), atol=1e-10)


def test_rank_equal_to_the_smaller_side_spans_everything():
    g = rand(12, 30)
    u = H.range_basis(g, 12, seed=1, oversampling=8)  # sketch width min(20, 12) = 12
    assert u.shape == (12, 12)
    assert torch.allclose(u @ u.mT, torch.eye(12, dtype=u.dtype), atol=1e-10)
    assert float(H.residual(u, g)) < 1e-10


def test_basis_is_reproducible_from_seeds_and_depends_on_every_seed_part():
    g = rand(16, 40)
    seed = H.refresh_seed(7, 3, 5)
    a = H.range_basis(g, 4, seed, 8)
    assert torch.equal(a, H.range_basis(g, 4, seed, 8))
    for other in (H.refresh_seed(8, 3, 5), H.refresh_seed(7, 4, 5), H.refresh_seed(7, 3, 6)):
        assert other != seed
        assert not torch.equal(a, H.range_basis(g, 4, other, 8))
    # the tests of different modes never share a stream
    assert H.mlorc_seed(7, 3, 5) != seed
    assert 0 <= seed < 2**63


def test_the_test_matrix_is_a_function_of_seed_and_shape_only():
    # (that it is also the same on CUDA is checked in test_cuda.py)
    a = H.gaussian(20, 5, 99, device=torch.device("cpu"), dtype=torch.float32)
    assert a.shape == (20, 5) and a.dtype == torch.float32
    assert torch.equal(a, H.gaussian(20, 5, 99, device=torch.device("cpu"), dtype=torch.float32))
    assert not torch.equal(
        a, H.gaussian(20, 5, 100, device=torch.device("cpu"), dtype=torch.float32)
    )
    # a float64 draw is its own draw, not the float32 one widened
    assert (
        H.gaussian(20, 5, 99, device=torch.device("cpu"), dtype=torch.float64).dtype
        == torch.float64
    )


def test_basis_captures_a_low_rank_gradient_better_than_chance():
    a, b = rand(32, 4, 1), rand(4, 80, 2)
    g = a @ b + 1e-3 * rand(32, 80, 3)
    u = H.range_basis(g, 4, seed=2, oversampling=8)
    assert float(H.residual(u, g)) < 5e-3
    assert float(H.residual(H.range_basis(g, 1, 2, 8), g)) > 0.3


def test_rank_beyond_the_smaller_side_is_refused():
    with pytest.raises(H.HistoryError):
        H.range_basis(rand(8, 20), 9, seed=0, oversampling=8)
    with pytest.raises(H.HistoryError):
        H.range_basis(rand(8, 20), 0, seed=0, oversampling=8)


def test_orient_transposes_a_tall_matrix_only():
    wide, tall = rand(8, 20), rand(20, 8)
    same, flag = H.orient(wide)
    assert same is wide and flag is False
    o, flag = H.orient(tall)
    assert flag and o.shape == (8, 20) and torch.equal(o, tall.mT)
    sq = rand(8, 8)
    assert H.orient(sq)[1] is False


def test_transport_formula_and_lost_history():
    g = rand(16, 40)
    u_old = H.range_basis(g, 6, 1, 8)
    u_new = H.range_basis(rand(16, 40, 9), 4, 2, 8)
    m = rand(6, 40, 5)
    moved = H.transport(m, u_old, u_new)
    assert moved.shape == (4, 40)
    assert torch.allclose(moved, u_new.mT @ u_old @ m)
    lost = H.lost_history_norm(m, u_old, u_new)
    h = u_old @ m
    assert torch.allclose(lost, torch.linalg.matrix_norm(h - u_new @ (u_new.mT @ h)))
    # keeping the same basis loses nothing; a full basis loses nothing
    assert float(H.lost_history_norm(m, u_old, u_old)) < 1e-12
    full = H.range_basis(rand(16, 40, 4), 16, 3, 8)
    assert float(H.lost_history_norm(m, u_old, full)) < 1e-12
    # raising the rank to a basis that contains the old span keeps the whole history
    wide = torch.linalg.qr(torch.cat([u_old, rand(16, 4, 8)], dim=1))[0]
    assert float(H.lost_history_norm(m, u_old, wide)) < 1e-10


def test_projection_of_dense_history_is_transport_with_identity_old_basis():
    dense = rand(16, 40, 6)
    u_new = H.range_basis(rand(16, 40, 2), 5, 1, 8)
    assert torch.allclose(
        H.project_dense(u_new, dense), H.transport(dense, torch.eye(16, dtype=dense.dtype), u_new)
    )
    assert torch.allclose(
        H.lost_dense_norm(dense, u_new),
        torch.linalg.matrix_norm(dense - u_new @ (u_new.mT @ dense)),
    )


def test_residual_and_cosine_edge_cases():
    u = torch.linalg.qr(rand(10, 3))[0]
    z = torch.zeros(10, 20, dtype=torch.float64)
    assert float(H.residual(u, z)) == 0.0
    g = rand(10, 20, 4)
    assert float(H.residual(torch.eye(10, dtype=g.dtype), g)) < 1e-12
    assert float(H.cosine(z, z)) == 1.0
    assert float(H.cosine(z, g)) == 0.0
    assert float(H.cosine(g, g)) == pytest.approx(1.0)
    assert float(H.cosine(g, -g)) == pytest.approx(-1.0)


def test_mlorc_reconstruction_error_is_small_on_a_low_rank_matrix():
    a, b = rand(32, 5, 1), rand(5, 90, 2)
    x = a @ b
    u, s, vh = H.randomized_svd(x, 5, seed=4, oversampling=8)
    assert u.shape == (32, 5) and s.shape == (5,) and vh.shape == (5, 90)
    rel = torch.linalg.matrix_norm((u * s) @ vh - x) / torch.linalg.matrix_norm(x)
    assert float(rel) < 1e-10
    # a noisy matrix: the error is the discarded tail, not more than a few times the best rank-5 error
    noisy = x + 0.01 * rand(32, 90, 3)
    u, s, vh = H.randomized_svd(noisy, 5, seed=4, oversampling=8)
    best = torch.linalg.svdvals(noisy)
    tail = float(torch.sqrt((best[5:] ** 2).sum()))
    err = float(torch.linalg.matrix_norm((u * s) @ vh - noisy))
    assert err < 1.5 * tail
    assert torch.allclose(u.mT @ u, torch.eye(5, dtype=u.dtype), atol=1e-10)


def test_byte_formulas():
    m, n, r = 512, 1376, 16
    assert H.formula_bytes("full", m, n) == 4 * (m * n + m + n)
    assert H.formula_bytes("lowrank", m, n, r) == 4 * (r * (m + n) + m + n)
    assert H.formula_bytes("mlorc", m, n, r) == 4 * (r * (m + n) + r + m + n)
    assert H.formula_bytes("none", m, n) == 4 * (m + n)
    # the matrix may be given in either orientation
    assert H.formula_bytes("lowrank", n, m, r) == H.formula_bytes("lowrank", m, n, r)
    # three matrices at rank 16 are the budget of the H08 controller
    assert 3 * H.formula_bytes("lowrank", m, n, 16) == 3 * 4 * (16 * 1888 + 1888)
    # workspace is reported separately and is not zero
    assert H.refresh_workspace_bytes(m, n, 64, 8) > H.refresh_workspace_bytes(m, n, 8, 8) > 0


def test_entry_bytes_counts_actual_storage_and_skips_marked_keys():
    entry = {
        "a": torch.zeros(3, 4),
        "b": {"c": torch.zeros(5, dtype=torch.float64)},
        "n": 3,
        "obs": {"x": torch.zeros(100)},
    }
    assert H.entry_bytes(entry, skip=("obs",)) == 3 * 4 * 4 + 5 * 8
    assert H.entry_bytes(entry) == 3 * 4 * 4 + 5 * 8 + 400


@pytest.mark.parametrize(
    "mode,rank,ok",
    [
        ("full", 0, True),
        ("none", 0, True),
        ("lowrank", 16, True),
        ("lowrank", 33, False),
        ("lowrank", 0, False),
        ("full", 4, False),
        ("mlorc", 8, True),
        ("mlorc", 0, False),
        ("sparse", 0, False),
    ],
)
def test_check_mode(mode, rank, ok):
    if ok:
        H.check_mode(mode, rank, 32)
    else:
        with pytest.raises(H.HistoryError):
            H.check_mode(mode, rank, 32)
