"""d_n = theta_{n+1} - (1 - eta_n wd_g) theta_n is AdamW's own update term."""

import math

import pytest
import torch
from h07p1_helpers import tiny_spec

from physopt.experiments.evidence import RunDir
from physopt.experiments.h07_p1.layout import Displacement, DisplacementTap, ParamLayout
from physopt.experiments.h07_p1.replay import build_runner
from physopt.models.dense import DENSE_SPECS, build_dense
from physopt.runtime.dist import DistEnv


def _runner(tiny, tmp_path, **spec_kwargs):
    spec = tiny_spec(tiny["manifest"], **spec_kwargs)
    runner = build_runner(spec, DistEnv(), RunDir(tmp_path / "ev", writer=True))
    for _ in range(2):  # past the zero-LR first step: AdamW state and a nonzero schedule
        assert runner.train_step().accepted
    return runner


def _adamw_term(layout, runner, lr):
    """-lr * m_hat / (sqrt(v_hat) + eps) from the optimizer's own state, in FP64, flat."""
    beta1, beta2 = runner.config.betas
    pieces = []
    for p, m, v in zip(
        layout.params,
        layout.adam_state(runner, "exp_avg"),
        layout.adam_state(runner, "exp_avg_sq"),
        strict=True,
    ):
        step = int(next(o.state[p]["step"] for o in [runner.optimizer.parts[0].opt]))
        bc1, bc2 = 1 - beta1**step, 1 - beta2**step
        m, v = m.double(), v.double()
        pieces.append((-lr / bc1 * m / (v.sqrt() / math.sqrt(bc2) + runner.config.eps)).reshape(-1))
    return torch.cat(pieces)


@pytest.mark.parametrize(
    ("precision", "clip_norm", "tolerance"),
    [
        ("fp64", 1e-6, 1e-9),  # every step clipped
        ("fp64", 1e6, 1e-9),  # never clipped
        ("fp32", 1e-6, 2e-4),
        ("fp32", 1e6, 2e-4),
    ],
)
def test_displacement_equals_the_adamw_update_term(tiny, tmp_path, precision, clip_norm, tolerance):
    runner = _runner(tiny, tmp_path, precision=precision, clip_norm=clip_norm)
    layout = ParamLayout(runner)
    tap = DisplacementTap(runner, layout)
    groups = {g["weight_decay"] for g in runner.optimizer.param_groups}
    assert groups == {0.0, 0.1}  # decay and no-decay groups both exist
    for _ in range(3):
        out = tap.step()
        assert isinstance(out, Displacement)
        assert out.result.clipped == (clip_norm == 1e-6)
        assert out.lr > 0
        reference = _adamw_term(layout, runner, out.lr)
        d = out.d.double()
        assert d.shape == reference.shape == (layout.size,)
        error = torch.linalg.vector_norm(d - reference) / torch.linalg.vector_norm(reference)
        assert float(error) <= tolerance, float(error)


def test_displacement_is_independent_of_decay_and_covers_no_decay_groups(tiny, tmp_path):
    runner = _runner(tiny, tmp_path, precision="fp64")
    layout = ParamLayout(runner)
    tap = DisplacementTap(runner, layout)
    out = tap.step()
    # the decayed state differs from theta_n exactly where weight decay applies
    changed = (out.decayed - out.theta_before).abs()
    for slot, (lr, wd) in zip(layout.slots, layout.decay_scalars(), strict=True):
        piece = changed[slot.offset : slot.offset + slot.numel]
        if wd == 0.0:
            assert float(piece.max()) == 0.0, slot.name
        else:
            assert float(piece.max()) > 0.0, slot.name
            ratio = (
                out.decayed[slot.offset : slot.offset + slot.numel]
                / out.theta_before[slot.offset : slot.offset + slot.numel]
            )
            assert torch.allclose(
                ratio[out.theta_before[slot.offset : slot.offset + slot.numel] != 0],
                torch.tensor(1 - lr * wd, dtype=ratio.dtype),
            )
    # theta_{n+1} = decayed + d
    assert torch.equal(layout.read(), out.decayed + out.d)


def test_layout_order_and_dense42m_size():
    adapter = build_dense("dense_42m")
    assert adapter.num_parameters() == DENSE_SPECS["dense_42m"].formula_params() == 41_689_600

    class _Shim:  # ParamLayout reads adapter + optimizer groups of a Runner
        pass

    shim = _Shim()
    shim.adapter = adapter
    shim.optimizer = torch.optim.AdamW([{"params": adapter.params, "weight_decay": 0.1}], lr=1e-3)
    layout = ParamLayout(shim)
    assert layout.size == 41_689_600
    assert layout.dtype == torch.float32
    assert [s.name for s in layout.slots] == adapter.names()  # the documented order
    assert layout.slots[0].offset == 0
    assert layout.slots[-1].offset + layout.slots[-1].numel == layout.size
    assert layout.slots[0].name == "model.embed_tokens.weight"  # tied LM head appears once
    assert not any(s.name == "lm_head.weight" for s in layout.slots)
