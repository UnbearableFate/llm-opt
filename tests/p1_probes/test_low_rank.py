import pytest
import torch

from physopt.services.low_rank import (
    MOMENTUM_RANKS,
    MomentumShadows,
    StreamingSVD,
    project,
    relative_residual,
)


def test_streaming_svd_matches_rank_deficient_reference_and_resumes(tmp_path):
    rng = torch.Generator().manual_seed(17)
    left, _ = torch.linalg.qr(torch.randn(36, 5, generator=rng, dtype=torch.float64))
    right, _ = torch.linalg.qr(torch.randn(53, 5, generator=rng, dtype=torch.float64))
    singular = torch.tensor([9.0, 6.0, 4.0, 2.0, 1.0], dtype=torch.float64)
    data = (left * singular) @ right.mT
    torch_rng = torch.get_rng_state()
    sketch = StreamingSVD(36, 8, seed=90, dtype=data.dtype)
    empty, empty_singular = sketch.factors()
    assert empty.shape == (36, 0) and empty_singular.numel() == 0
    before = sketch.persistent_bytes
    sketch.update(data[:, 0])
    sketch.update(data[:, 1:18])
    path = tmp_path / "sketch.pt"
    torch.save(sketch.state_dict(), path)
    resumed = StreamingSVD.from_state_dict(torch.load(path))
    sketch.update(data[:, 18:])
    resumed.update(data[:, 18:])
    assert torch.equal(torch.get_rng_state(), torch_rng)
    assert sketch.persistent_bytes == resumed.persistent_bytes == before == 2 * 36 * 16 * 8
    basis, values = sketch.factors()
    basis_resumed, values_resumed = resumed.factors()
    torch.testing.assert_close(basis_resumed, basis, atol=0, rtol=0)
    torch.testing.assert_close(values_resumed, values, atol=0, rtol=0)
    torch.testing.assert_close(values, singular)
    torch.testing.assert_close(basis.mT @ basis, torch.eye(5, dtype=basis.dtype))
    torch.testing.assert_close(project(basis, data), data)
    assert relative_residual(basis, data) < 1e-12
    assert relative_residual(empty, data[:, 0]) == pytest.approx(1)
    assert relative_residual(empty, torch.zeros(36, dtype=basis.dtype)) == 0


def test_oversampled_sketch_approximates_top_singular_space_of_full_rank_stream():
    scales = torch.logspace(0, -8, 100, dtype=torch.float64)
    sketch = StreamingSVD(100, 4, oversampling=16, seed=1, dtype=scales.dtype)
    for chunk in scales.diag().split(11, dim=1):
        sketch.update(chunk)
    basis, values = sketch.factors()
    torch.testing.assert_close(values, scales[:4], rtol=0.01, atol=0)
    optimal = torch.linalg.vector_norm(scales[4:]) / torch.linalg.vector_norm(scales)
    assert relative_residual(basis, scales.diag()) <= float(optimal) * 1.05


def test_default_sketch_retains_rank_64_on_steep_fp32_ffn_spectrum():
    scales = torch.arange(1, 513, dtype=torch.float32).pow(-2)
    matrix = torch.zeros(512, 1376)
    matrix[:, :512] = scales.diag()
    sketch = StreamingSVD(512, 64, seed=11)
    for chunk in matrix.split(64, dim=1):
        sketch.update(chunk)
    basis, values = sketch.factors()
    assert basis.shape == (512, 64) and values.shape == (64,)
    assert basis.dtype == values.dtype == matrix.dtype
    torch.testing.assert_close(basis.mT @ basis, torch.eye(64))
    optimal = float(torch.linalg.vector_norm(scales[64:]) / torch.linalg.vector_norm(scales))
    assert relative_residual(basis, matrix) <= optimal * 1.25
    assert sketch.persistent_bytes == 2 * 512 * (64 + 8) * 8


def test_momentum_shadows_match_dense_history_transport_and_restore(tmp_path):
    rng = torch.Generator().manual_seed(10)
    ref = torch.randn(64, 80, generator=rng, dtype=torch.float64)
    beta = 0.9
    basis = torch.eye(ref.shape[0], dtype=ref.dtype)
    shadows = MomentumShadows(basis, ref, beta=beta)
    history = {rank: project(basis[:, :rank], ref) for rank in MOMENTUM_RANKS}
    scale = torch.linspace(0.3, 1.5, ref.shape[1], dtype=ref.dtype)

    def transform(x):
        return x * scale

    resumed = None
    for step in range(4):
        # A deficient basis discards history. Re-expansion transports only what survived.
        if step in (1, 2):
            width = 12 if step == 1 else 64
            basis, _ = torch.linalg.qr(torch.randn(64, width, generator=rng, dtype=ref.dtype))
            shadows.refresh(basis)
            if resumed is not None:
                resumed.refresh(basis)
            history = {rank: project(basis[:, :rank], old) for rank, old in history.items()}
        gradient = torch.randn(ref.shape, generator=rng, dtype=ref.dtype)
        ref = (1 - beta) * gradient + beta * ref
        observed = shadows.update(gradient, transform=transform)
        for rank, old in history.items():
            q = basis[:, :rank]
            update = (1 - beta) * gradient + beta * old
            history[rank] = project(q, update)
            cosine = torch.nn.functional.cosine_similarity(
                transform(update).flatten(), transform(ref).flatten(), dim=0
            )
            observation = observed[rank]
            assert observation.cosine == pytest.approx(float(cosine), abs=1e-13)
            assert observation.residual == pytest.approx(relative_residual(q, gradient))
            assert observation.effective_rank == q.shape[1]
            assert observation.persistent_bytes == q.shape[1] * sum(ref.shape) * 8
        torch.testing.assert_close(shadows.state_dict()["reference"], ref)
        assert shadows.reference_bytes == ref.numel() * 8
        assert shadows.persistent_bytes == 8 * (
            ref.numel() + basis.numel() + sum(min(rank, basis.shape[1]) * 80 for rank in history)
        )
        if resumed is not None:
            assert resumed.update(gradient, transform=transform) == observed
        if step == 1:
            path = tmp_path / "momentum.pt"
            torch.save(shadows.state_dict(), path)
            resumed = MomentumShadows.from_state_dict(torch.load(path))


def test_zero_basis_keeps_current_gradient_and_reports_missing_history():
    zeros = torch.zeros(16, 10)
    shadows = MomentumShadows(zeros[:, :0], zeros)
    assert all(result.cosine == 1 for result in shadows.update(zeros).values())
    for result in shadows.update(torch.ones_like(zeros)).values():
        assert result.cosine == pytest.approx(1)
        assert result.residual == pytest.approx(1)
        assert result.persistent_bytes == 0
    assert all(result.cosine == 0 for result in shadows.update(zeros).values())
