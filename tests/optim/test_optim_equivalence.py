"""Stock EO class vs the registry / composite adapter: 20 steps, same gradients, bit for bit
(parameters and every state tensor and scalar), plus the LR / weight-decay bookkeeping."""

import opt_helpers as H
import pytest
import torch

from physopt.models.dense import build_dense
from physopt.optim import build_optimizer, registry
from physopt.runtime.dist import DistEnv

NAMES = [None, *registry.EO_REGISTRY_NAMES]  # None = AdamW everywhere (adamw_torch)


@pytest.mark.parametrize("name", NAMES, ids=lambda n: n or "adamw_torch")
def test_stock_equals_adapter_20_steps_cpu(name):
    res = H.stock_vs_adapter(name, device="cpu", steps=20)
    assert res["bitwise"], res
    assert res["tensors_compared"] > 20  # the comparison covered parameters and state


@pytest.mark.parametrize("name", ["soap_eo_stock", "shampoo_eo_stock", "kl_soap_v3_eo_stock"])
def test_stock_equals_adapter_fp64_model(name):
    # FP64 parameters, FP32 optimizer arithmetic (the classes cast internally): still identical
    res = H.stock_vs_adapter(name, device="cpu", dtype=torch.float64, steps=6)
    assert res["bitwise"], res


def test_every_group_gets_lr_times_its_scale():
    adapter = build_dense(H.MICRO, seed=0)
    comp = build_optimizer(adapter, H.make_plan("muon_eo_stock"), DistEnv())
    comp.set_lr(1e-3)
    for g in comp.param_groups:
        want_scale = (0.02 if g["group_name"] == "matrix" else H.REF_LR) / H.REF_LR
        assert g["lr_scale"] == want_scale
        assert g["lr"] == 1e-3 * want_scale
    # the group dicts are the sub-optimizers' own (live): setting lr reaches the optimizer
    assert comp.parts[0].opt.param_groups[0]["lr"] == 1e-3 * (0.02 / H.REF_LR)


def test_weight_decay_is_applied_once_per_parameter():
    """Zero gradients: the only change is decoupled decay, once, by the optimizer that owns the
    parameter (not additionally by anything else)."""
    adapter = build_dense(H.MICRO, seed=0)
    comp = build_optimizer(adapter, H.make_plan("muon_eo_stock"), DistEnv())
    before = {n: p.detach().clone() for n, p in adapter.named_parameters()}
    for p in adapter.params:
        p.grad = torch.zeros_like(p)
    comp.set_lr(1.0)
    comp.step()
    for g in comp.param_groups:
        factor = 1.0 - g["lr"] * g["weight_decay"]
        assert factor > 0
        for p in g["params"]:
            n = next(n for n, q in adapter.named_parameters() if q is p)
            torch.testing.assert_close(p.detach(), before[n] * factor, rtol=1e-6, atol=0.0)
    # the no-decay group (norm vectors) did not move at all
    norms = [n for n in before if "norm" in n]
    assert norms and all(torch.equal(adapter.parameter(n).detach(), before[n]) for n in norms)


def test_load_state_dict_keeps_state_dtypes_with_fp64_parameters():
    """torch's own ``load_state_dict`` would cast the FP32 EO state to the FP64 parameter dtype and
    change the trajectory; the composite assigns state as it is."""
    import copy

    adapter = build_dense(H.MICRO, seed=0, dtype=torch.float64)
    comp = build_optimizer(adapter, H.make_plan("shampoo_eo_stock"), DistEnv())
    for p in adapter.params:
        p.grad = torch.randn_like(p) * 0.01
    comp.set_lr(1e-3)
    comp.step()
    sd = copy.deepcopy(comp.state_dict())
    shampoo_entries = [e for e in sd["state"].values() if "L" in e]
    assert shampoo_entries and all(e["L"].dtype == torch.float32 for e in shampoo_entries)
    comp.load_state_dict(copy.deepcopy(sd))
    after = comp.state_dict()
    for i, e in sd["state"].items():
        for k, v in e.items():
            w = after["state"][i][k]
            if isinstance(v, torch.Tensor):
                assert w.dtype == v.dtype and torch.equal(w, v), (i, k)
            else:
                assert w == v


def test_the_comparison_is_not_vacuous():
    """Negative control: one ulp in one state element is reported."""
    a = {"exp_avg": torch.ones(4, 4), "step": 3}
    b = {"exp_avg": a["exp_avg"].clone(), "step": 3}
    bad: list = []
    acc = {"n": 0, "max_abs": 0.0, "max_rel": 0.0}
    H.compare_entries(a, b, "x", bad, acc)
    assert bad == [] and acc["n"] == 1
    b["exp_avg"][0, 0] = torch.nextafter(b["exp_avg"][0, 0], torch.tensor(2.0))
    H.compare_entries(a, b, "x", bad, acc)
    assert len(bad) == 1 and acc["max_abs"] > 0
    b["step"] = 4
    H.compare_entries(a, b, "x", bad, acc)
    assert len(bad) == 3
