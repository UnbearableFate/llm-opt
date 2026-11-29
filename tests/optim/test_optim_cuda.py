"""CUDA versions (run whenever a GPU is present; with ``-ra`` a skip would be listed): stock vs
adapter step by step on the GPU, and the composite optimizer inside the Runner on CUDA (autocast
BF16 forward/backward, FP32 parameters and state) with a checkpoint round trip.

Bitwise equality is asserted where it holds; where a kernel is not bit-reproducible the test
accepts a tight tolerance and *warns with the largest difference* so the report shows it.
"""

import math
import warnings

import opt_helpers as H
import pytest
import torch

from physopt.optim import registry
from physopt.runtime.checkpoint import load_checkpoint, save_checkpoint
from physopt.runtime.dist import DistEnv

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")

NAMES = [None, *registry.EO_REGISTRY_NAMES]
CUDA_TOL = 1e-6  # relative, only used if a GPU kernel is not bit-reproducible


@pytest.mark.parametrize("name", NAMES, ids=lambda n: n or "adamw_torch")
def test_stock_equals_adapter_20_steps_cuda(name):
    res = H.stock_vs_adapter(name, device="cuda", steps=20)
    if not res["bitwise"]:
        warnings.warn(f"CUDA stock vs adapter NOT bitwise: {res}", stacklevel=1)
        assert res["max_rel"] <= CUDA_TOL, res
    assert res["tensors_compared"] > 20


def _cuda_runner(name: str, seed: int = 0):
    env = DistEnv(device=torch.device("cuda", torch.cuda.current_device()))
    return H.make_runner(env, name, model_seed=seed)


@pytest.mark.parametrize("name", ["muon_eo_stock", "shampoo_eo_stock", "kl_soap_v3_eo_stock"])
def test_runner_with_composite_trains_and_resumes_on_cuda(name, tmp_path):
    a = _cuda_runner(name)
    losses = [a.train_step().loss for _ in range(3)]
    assert all(math.isfinite(loss) for loss in losses)
    save_checkpoint(a, tmp_path / "ck")
    for _ in range(3):
        a.train_step()

    b = _cuda_runner(name, seed=9)
    report = load_checkpoint(b, tmp_path / "ck")
    assert report["ok"] and not report["mismatches"]  # every state tensor verified at load
    for _ in range(3):
        b.train_step()

    da, db = H.state_digests(a), H.state_digests(b)
    diff = [k for k in da if da[k] != db[k]]
    if diff:  # GPU kernels need not be bit-reproducible: tight tolerance, loudly reported
        worst, where = H.rel_diff(
            {n: p.detach().cpu() for n, p in a.adapter.named_parameters()},
            {n: p.detach().cpu() for n, p in b.adapter.named_parameters()},
        )
        warnings.warn(
            f"CUDA resume of {name} not bitwise ({len(diff)} entries differ, e.g. {diff[:3]}); "
            f"largest relative parameter difference {worst:.2e} at {where}",
            stacklevel=1,
        )
        assert worst <= 1e-4
    assert a.clock.as_dict() == b.clock.as_dict()
    assert a.source.state_dict() == b.source.state_dict()
    assert all(p.is_cuda for g in a.optimizer.param_groups for p in g["params"])


def test_consolidated_nested_state_is_on_the_cpu():
    from opt_helpers import NestedStateSGD

    from physopt.models.dense import build_dense
    from physopt.optim import CompositeOptimizer, SubOptimizer
    from physopt.optim.owners import assign_owners

    env = DistEnv(device=torch.device("cuda", torch.cuda.current_device()))
    adapter = build_dense(H.MICRO, seed=0, device=env.device)
    names = {id(p): n for n, p in adapter.named_parameters()}
    mats = [(n, p) for n, p in adapter.named_parameters() if p.ndim == 2 and "embed" not in n]
    opt = NestedStateSGD([{"params": [p for _, p in mats], "group_name": "matrix"}], lr=0.01)
    comp = CompositeOptimizer(
        [SubOptimizer("nested", "matrix", opt, {})],
        env,
        param_names=names,
        owners=assign_owners([(n, 1) for n, _ in mats], 1),
    )
    for _, p in mats:
        p.grad = torch.randn_like(p)
    comp.step()
    cons = comp.consolidated_state_dict()
    leaves = []

    def walk(v):
        if isinstance(v, torch.Tensor):
            leaves.append(v)
        elif isinstance(v, (list, tuple)):
            [walk(x) for x in v]
        elif isinstance(v, dict):
            [walk(x) for x in v.values()]

    for entry in cons["state"].values():
        walk(entry)
    assert leaves and all(t.device.type == "cpu" for t in leaves)  # top-level AND nested
