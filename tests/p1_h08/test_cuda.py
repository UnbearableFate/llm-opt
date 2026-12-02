"""The same guarantees on the CUDA device (skipped when there is none): the refresh basis, the shadow
consistency and the bitwise resume do not depend on where the tensors live.

The Gaussian test matrix is drawn on the CPU and moved, so a basis is a function of (seed, matrix) only;
QR / SVD on the device are deterministic from run to run but are not bit-equal to the CPU ones, so
CPU/CUDA agreement is checked for the subspace, not for the bits.
"""

from __future__ import annotations

import h08_helpers as T
import numpy as np
import pytest
import torch

from physopt.optim import h08_history as H
from physopt.optim import h08_windows as W
from physopt.runtime.checkpoint import load_checkpoint, save_checkpoint

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available: the H08 CUDA checks were NOT run"
)
K = 4
OBS = T.observer_config(ranks=(4, 8, 16))


@pytest.fixture(autouse=True)
def deterministic_cuda():
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before)


def lowrank(r0=8, r1=16):
    return {T.DOWN0: ("lowrank", r0), T.DOWN1: ("lowrank", r1)}


def low_rank_matrix(m=64, n=192, rank=6, noise=1e-3, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(m, rank, generator=g) * torch.tensor([10.0, 8, 6, 4, 3, 2])[:rank]
    return a @ torch.randn(rank, n, generator=g) + noise * torch.randn(m, n, generator=g)


def test_the_test_matrix_is_the_same_on_cpu_and_cuda():
    cpu = H.gaussian(48, 20, 1234, device=torch.device("cpu"), dtype=torch.float32)
    gpu = H.gaussian(48, 20, 1234, device=torch.device("cuda"), dtype=torch.float32)
    assert gpu.device.type == "cuda" and torch.equal(cpu, gpu.cpu())


def test_a_refresh_basis_on_cuda_is_deterministic_orthonormal_and_spans_the_cpu_one():
    a = low_rank_matrix()
    seed = H.refresh_seed(7, 3, 5)
    u_cpu = H.range_basis(a, 6, seed, 8)
    u1 = H.range_basis(a.cuda(), 6, seed, 8)
    u2 = H.range_basis(a.cuda(), 6, seed, 8)
    assert torch.equal(u1, u2)  # the same device, seed and input: the same bits
    eye = torch.eye(6, device="cuda")
    assert torch.allclose(u1.mT @ u1, eye, atol=1e-5)
    # the same subspace as on the CPU (not the same bits)
    p_cpu, p_gpu = u_cpu @ u_cpu.mT, (u1 @ u1.mT).cpu()
    assert torch.linalg.matrix_norm(p_cpu - p_gpu) < 1e-3
    # a different refresh index gives a different draw of the same subspace
    assert not torch.equal(u1, H.range_basis(a.cuda(), 6, H.refresh_seed(7, 3, 6), 8))


def test_cuda_byte_accounting_equals_the_formulas():
    runner = T.make_runner(T.extras(lowrank(), K=K), device="cuda")
    T.train(runner, 5)
    opt = T.inner(runner)
    assert (
        opt.state_bytes(T.FULL0)
        == opt.formula_bytes(T.FULL0)
        == H.formula_bytes("lowrank", 32, 64, 8)
    )
    assert opt.state_bytes(T.FULL1) == H.formula_bytes("lowrank", 32, 64, 16)
    events = opt.drain_events()
    assert events and all(e["refresh_ms"] > 0 and e["workspace_bytes"] > 0 for e in events)


def test_cuda_shadow_at_rank_r_equals_the_online_lowrank_r_history(tmp_path):
    matrix = T.extras(lowrank(8, 16), K=K, seed=9, observer=OBS)
    runner = T.make_runner(matrix, device="cuda")
    T.train(runner, 14)
    runner.optimizer.flush_observer(tmp_path / "run", 14)
    obs = W.load_observer([tmp_path / "run"])
    f = obs.fields
    for j, rank in ((0, 8), (1, 16)):
        k = obs.ranks.index(rank)
        assert np.array_equal(f["run_cos"][:, j], f["cos"][:, j, k]), (j, rank)
        assert np.array_equal(f["run_relerr"][:, j], f["relerr"][:, j, k]), (j, rank)
    assert np.isfinite(f["cos"]).all() and (f["cos"] <= 1.0 + 1e-6).all()


SCENARIOS = {
    "lowrank_mid_window": (lowrank(), {}, (6,)),
    "after_rank_change": (
        lowrank(),
        {5: (T.FULL0, "lowrank", 4), 6: (T.FULL1, "lowrank", 8)},
        (10,),
    ),
    "full_to_lowrank_and_mlorc": (
        None,
        {5: (T.FULL0, "lowrank", 8), 9: (T.FULL1, "mlorc", 8)},
        (7, 10),
    ),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
@pytest.mark.parametrize("observer", [False, True])
def test_cuda_resume_is_bitwise_identical(name, observer, tmp_path):
    history, requests, ckpts = SCENARIOS[name]
    matrix = T.extras(history, K=K, seed=9, observer=OBS if observer else None)
    steps = 15
    cont = T.make_runner(matrix, device="cuda")
    done = 0
    for c in ckpts:
        T.train(cont, c - done, {i: r for i, r in requests.items() if done <= i < c})
        done = c
        save_checkpoint(cont, tmp_path / f"step-{c}")
    T.train(cont, steps - done, {i: r for i, r in requests.items() if i >= done})
    want = T.digests(cont)
    for c in ckpts:
        resumed = T.make_runner(matrix, model_seed=123, device="cuda")
        assert load_checkpoint(resumed, tmp_path / f"step-{c}")["ok"]
        T.train(resumed, steps - c, {i: r for i, r in requests.items() if i >= c})
        assert T.digests(resumed) == want, (name, observer, c)
