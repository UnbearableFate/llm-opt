"""Helpers of the H02-P1 tests: complete optimizer configurations, deterministic gradient streams,
state snapshots and bitwise comparison."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from physopt.methods.h02_refresh.shampoo import ScheduledShampoo

# test devices: CPU always, CUDA when the machine has one (a skip with a reason otherwise)
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"),
    ),
]

# the stock EO Shampoo's constructor arguments (values of the P1 recipe)
EO_KW: dict[str, Any] = {
    "lr": 0.01,
    "momentum": 0.9,
    "shampoo_beta": 0.95,
    "eps": 1e-8,
    "weight_decay": 0.1,
    "p_root_inv": 4,
    "scale_mode": "spectral",
}
BASE: dict[str, Any] = {
    **EO_KW,
    "block_size": 1024,
    "arm": "every",
    "K": 1,
    "delta": None,
    "window": 1024,
    "q": 4,
    "schedule_seed": 0,
    "repair": "none",
}
SHAPES = [(16, 16), (32, 16), (16, 32)]


def cfg(**overrides: Any) -> dict[str, Any]:
    out = dict(BASE)
    out.update(overrides)
    return out


def make_params(shapes, dtype=torch.float32, device="cpu", seed=0) -> list[torch.nn.Parameter]:
    g = torch.Generator().manual_seed(seed)
    return [
        torch.nn.Parameter(torch.randn(*s, generator=g, dtype=dtype).to(device)) for s in shapes
    ]


def clone_params(params) -> list[torch.nn.Parameter]:
    return [torch.nn.Parameter(p.detach().clone()) for p in params]


def grads(step: int, shapes, dtype=torch.float32, device="cpu", seed=1, scale=0.1):
    """The gradients of ``step`` (a pure function of the arguments)."""
    g = torch.Generator().manual_seed(seed * 100003 + step)
    return [(torch.randn(*s, generator=g, dtype=dtype) * scale).to(device) for s in shapes]


def feed(params, step, shapes, **kw) -> None:
    for p, gr in zip(
        params, grads(step, shapes, dtype=params[0].dtype, device=params[0].device, **kw)
    ):
        p.grad = gr.clone()


def flat_state(opt: ScheduledShampoo) -> dict[str, Any]:
    """Every state value of every parameter, tensors cloned, keyed ``<param index>/<key>[/<i>]``."""
    out: dict[str, Any] = {}
    index = {id(p): i for i, p in enumerate(opt.param_groups[0]["params"])}
    for p, st in opt.state.items():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                out[f"{index[id(p)]}/{k}"] = v.detach().clone()
            elif isinstance(v, list):
                for i, t in enumerate(v):
                    out[f"{index[id(p)]}/{k}/{i}"] = t.detach().clone()
            else:
                out[f"{index[id(p)]}/{k}"] = v
    return out


def same(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    return a == b


def diff_keys(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())[:6]
    return [k for k in a if not same(a[k], b[k])]


def run(opt, params, steps, shapes, start=0, **kw):
    for t in range(start, start + steps):
        feed(params, t, shapes, **kw)
        opt.step()
