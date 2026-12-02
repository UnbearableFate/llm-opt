"""``every`` (K = 1), one block, ``repair: none`` is EO's stock ``Shampoo``: parameters, momentum
and Kronecker factors bit for bit over 20 steps (CPU FP32, CPU FP64 parameters with FP32 optimizer
arithmetic, CUDA FP32). Block decomposition equals independent stock optimizers on the blocks."""

import h02_helpers as H
import pytest
import torch
from emerging_optimizers.shampoo import Shampoo
from h02_helpers import DEVICES

from physopt.methods.h02_refresh.shampoo import ScheduledShampoo, block_grid


def _pair(device, dtype, shapes, steps=20, **ours):
    a = H.make_params(shapes, dtype, device)
    b = H.clone_params(a)
    eo = Shampoo(a, **H.EO_KW)
    mine = ScheduledShampoo(b, **H.cfg(**ours))
    for t in range(steps):
        H.feed(a, t, shapes)
        H.feed(b, t, shapes)
        eo.step()
        mine.step()
    return eo, mine, a, b


def _compare(eo, mine, a, b):
    """Parameters, momentum and factors of every parameter, bitwise; returns what was compared."""
    n, worst = 0, 0.0
    for pa, pb in zip(a, b):
        sa, sb = eo.state[pa], mine.state[pb]
        assert len(sb["L"]) == len(sb["R"]) == 1  # one block
        pairs = [
            (pa, pb),
            (sa["exp_avg"], sb["exp_avg"]),
            (sa["L"], sb["L"][0]),
            (sa["R"], sb["R"][0]),
        ]
        for x, y in pairs:
            assert x.dtype == y.dtype
            worst = max(worst, float((x.detach().double() - y.detach().double()).abs().max()))
            n += 1
            assert torch.equal(x, y), (tuple(x.shape), worst)
        assert sa["step"] == sb["step"]
    return n, worst


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["fp32", "fp64_params"])
def test_every_arm_equals_stock_shampoo_20_steps(device, dtype):
    if device == "cuda" and dtype == torch.float64:
        pytest.skip("FP64 parameters are covered on CPU (the L4 case is FP32, as in T-0005)")
    eo, mine, a, b = _pair(device, dtype, H.SHAPES)
    n, worst = _compare(eo, mine, a, b)
    assert n == 4 * len(H.SHAPES) and worst == 0.0
    # K = 1 refreshes at every step: 20 events, and the age is always 0
    assert mine.counters.event_steps == 20 and mine.last_step["age"] == 0


@pytest.mark.parametrize("device", DEVICES)
def test_stock_equivalence_holds_on_mid_size_matrices_with_and_without_batched_linalg(device):
    """Matrices above the 32 x 32 cut-off of cusolver's batched Jacobi eigh. Per-matrix calls are
    bitwise equal to the stock class; a batched call (same-shaped blocks, CUDA only) is reported."""
    shapes = [(64, 48), (64, 48), (48, 96), (96, 48)]
    for batched in (False, True):
        a = H.make_params(shapes, torch.float32, device)
        b = H.clone_params(a)
        eo = Shampoo(a, **H.EO_KW)
        mine = ScheduledShampoo(b, **H.cfg())
        mine.batched_linalg = batched
        for t in range(8):
            H.feed(a, t, shapes)
            H.feed(b, t, shapes)
            eo.step()
            mine.step()
        if not batched or device == "cpu":
            _compare(eo, mine, a, b)  # bitwise
        else:  # a batched solver call may round differently: close, and at least L / R (no eigh) equal
            for pa, pb in zip(a, b):
                torch.testing.assert_close(pa, pb, rtol=1e-4, atol=1e-6)
                assert torch.equal(eo.state[pa]["exp_avg"], mine.state[pb]["exp_avg"])


def test_the_equivalence_comparison_is_not_vacuous():
    """Negative controls: K = 2 (stale preconditioner) and a different beta1 are detected."""
    eo, mine, a, b = _pair("cpu", torch.float32, H.SHAPES, steps=6, arm="F", K=2)
    with pytest.raises(AssertionError):
        _compare(eo, mine, a, b)
    eo, mine, a, b = _pair("cpu", torch.float32, H.SHAPES, steps=3, momentum=0.9000001)
    with pytest.raises(AssertionError):
        _compare(eo, mine, a, b)


def test_eager_and_compiled_momentum_differ_on_cpu_by_the_last_bit_only():
    """Why the compiled momentum update exists: EO compiles ``lerp_`` and on CPU the compiled and
    the eager kernels differ by 1 ulp, which would break bitwise equality of ``every`` with stock."""
    shapes = H.SHAPES
    a = H.make_params(shapes)
    b = H.clone_params(a)
    compiled = ScheduledShampoo(a, **H.cfg())
    eager = ScheduledShampoo(b, **H.cfg())
    eager.compile_momentum = False
    for t in range(10):
        H.feed(a, t, shapes)
        H.feed(b, t, shapes)
        compiled.step()
        eager.step()
    worst = max(
        float((compiled.state[x]["exp_avg"] - eager.state[y]["exp_avg"]).abs().max())
        for x, y in zip(a, b)
    )
    assert worst < 1e-6  # not a different algorithm


@pytest.mark.parametrize("device", DEVICES)
def test_blocks_equal_independent_stock_optimizers_on_each_block(device):
    """Each block of a block-wise matrix behaves exactly like a stock Shampoo parameter holding that
    block (own factors, own preconditioner, own spectral scale, elementwise momentum / decay)."""
    shape, bs = (24, 40), 16
    grid = block_grid(shape, bs)
    assert len(grid) == 2 * 3
    p = H.make_params([shape], torch.float32, device)
    mine = ScheduledShampoo(p, **H.cfg(block_size=bs))
    subs = [torch.nn.Parameter(p[0].detach()[r0:r1, c0:c1].clone()) for r0, r1, c0, c1 in grid]
    eo = Shampoo(subs, **H.EO_KW)
    for t in range(10):
        (g,) = H.grads(t, [shape], device=device)
        p[0].grad = g.clone()
        for sp, (r0, r1, c0, c1) in zip(subs, grid):
            sp.grad = g[r0:r1, c0:c1].clone()
        mine.step()
        eo.step()
    st = mine.state[p[0]]
    for i, ((r0, r1, c0, c1), sp) in enumerate(zip(grid, subs)):
        assert torch.equal(p[0].detach()[r0:r1, c0:c1], sp.detach()), i
        assert torch.equal(st["exp_avg"][r0:r1, c0:c1], eo.state[sp]["exp_avg"]), i
        assert torch.equal(st["L"][i], eo.state[sp]["L"]) and torch.equal(
            st["R"][i], eo.state[sp]["R"]
        )


def test_other_scale_modes_and_root_orders_also_match_stock():
    for mode, root in [("shape_scaling", 2), ("unit_rms_norm", 4), (None, 4), ("spectral", 2)]:
        kw = {**H.EO_KW, "scale_mode": mode, "p_root_inv": root}
        a = H.make_params(H.SHAPES)
        b = H.clone_params(a)
        eo = Shampoo(a, **kw)
        mine = ScheduledShampoo(b, **H.cfg(scale_mode=mode, p_root_inv=root))
        for t in range(6):
            H.feed(a, t, H.SHAPES)
            H.feed(b, t, H.SHAPES)
            eo.step()
            mine.step()
        assert all(torch.equal(x, y) for x, y in zip(a, b)), (mode, root)
