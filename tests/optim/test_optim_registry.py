"""Registry, configuration whitelist (no hidden defaults), single EO import point, dtype rules."""

import ast
import copy
from pathlib import Path

import opt_helpers as H
import pytest
import torch

from physopt.optim import OptimizerConfigError, eo_adapter, registry
from physopt.optim.composite import NonFiniteUpdateError

SRC = Path(__file__).resolve().parents[2] / "src" / "physopt"


def test_registered_names():
    for name in ("adamw_torch", "muon_eo_stock", "soap_eo_stock", "shampoo_eo_stock"):
        assert name in registry.names()
    assert registry.entry("adamw_torch").kind == "adamw"
    assert all(registry.is_matrix(n) for n in registry.EO_REGISTRY_NAMES)
    # the names listed in registry.py (so that it need not import EO) are exactly the adapter's
    assert registry.EO_REGISTRY_NAMES == tuple(eo_adapter.EO_CLASSES)
    with pytest.raises(OptimizerConfigError, match="unknown optimizer"):
        registry.entry("muon")


def test_only_eo_adapter_imports_emerging_optimizers():
    offenders = []
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            if any(m.split(".")[0] == "emerging_optimizers" for m in mods):
                offenders.append(str(path.relative_to(SRC)))
    assert sorted(set(offenders)) == ["optim/eo_adapter.py"]


@pytest.mark.parametrize("name", registry.EO_REGISTRY_NAMES)
def test_every_constructor_argument_is_required_and_unknown_ones_are_rejected(name):
    full = copy.deepcopy(H.MATRIX_CONFIGS[name])
    # the configuration in the helpers covers exactly the class's configurable arguments
    assert set(full) == set(eo_adapter.config_keys(name))
    assert registry.check_config(name, full) == []
    for key in full:  # drop any one -> refused, naming the key
        partial = {k: v for k, v in full.items() if k != key}
        problems = registry.check_config(name, partial)
        assert problems and key in problems[0], (name, key)
    # an argument the class does not read (e.g. block_size / precondition_frequency, which EO
    # has no constructor argument for) is an error, not silently carried along
    for bogus in ("block_size", "max_precond_dim", "precondition_frequency"):
        problems = registry.check_config(name, {**full, bogus: 1024})
        assert problems and bogus in problems[0]
    # and the constructor itself refuses too (the adapter never forwards unvalidated kwargs)
    p = torch.nn.Parameter(torch.randn(4, 4))
    with pytest.raises(OptimizerConfigError):
        eo_adapter.build_eo(name, [p], {**full, "block_size": 8})


def test_adamw_configuration_is_explicit():
    assert registry.check_config("adamw_torch", H.ADAMW_CONFIG) == []
    for key in H.ADAMW_CONFIG:
        partial = {k: v for k, v in H.ADAMW_CONFIG.items() if k != key}
        assert key in registry.check_config("adamw_torch", partial)[0]
    assert "foreach" in registry.check_config("adamw_torch", {**H.ADAMW_CONFIG, "foreach": True})[0]


def test_excluded_arguments_cannot_be_configured():
    for name in registry.EO_REGISTRY_NAMES:
        for key in ("params", "weight_update_hook", "stream_list"):
            assert key not in eo_adapter.config_keys(name)
            assert registry.check_config(name, {**H.MATRIX_CONFIGS[name], key: None})


def test_no_closure_is_ever_passed_and_none_is_accepted():
    from physopt.models.dense import build_dense
    from physopt.runtime.dist import DistEnv

    adapter = build_dense(H.MICRO, seed=0)
    from physopt.optim import build_optimizer

    comp = build_optimizer(adapter, H.make_plan("muon_eo_stock"), DistEnv())
    for p in adapter.params:
        p.grad = torch.zeros_like(p)
    with pytest.raises(ValueError, match="closure"):
        comp.step(lambda: 1.0)  # type: ignore[arg-type]
    for part in comp.parts:
        if part.kind == "matrix":  # EO refuses a closure itself
            with pytest.raises(ValueError, match="closure"):
                part.opt.step(lambda: 1.0)  # type: ignore[arg-type]
    comp.step()  # None is fine


def test_dtype_rules():
    bf16 = [torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))]
    for name in registry.EO_REGISTRY_NAMES:
        with pytest.raises(OptimizerConfigError, match="needs parameters"):
            eo_adapter.build_eo(name, bf16, H.MATRIX_CONFIGS[name])
    fp64 = [torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float64))]
    # Muon's Newton-Schulz only takes FP32; the second-order classes cast internally
    with pytest.raises(OptimizerConfigError, match="float32"):
        eo_adapter.build_eo("muon_eo_stock", fp64, H.MATRIX_CONFIGS["muon_eo_stock"])
    for name in ("soap_eo_stock", "shampoo_eo_stock", "kl_shampoo_eo_stock", "kl_soap_v3_eo_stock"):
        eo_adapter.build_eo(name, fp64, H.MATRIX_CONFIGS[name])


def test_betas_list_from_yaml_becomes_tuple():
    cfg = {**H.MATRIX_CONFIGS["soap_eo_stock"], "betas": [0.9, 0.95]}
    assert eo_adapter.normalise_config("soap_eo_stock", cfg)["betas"] == (0.9, 0.95)


def test_describe_records_the_upstream_version():
    d = eo_adapter.describe()
    assert d["emerging_optimizers"] == "0.5.0"
    assert set(d["classes"]) == set(registry.EO_REGISTRY_NAMES)


def test_composite_refuses_a_nonfinite_gradient_before_writing_anything():
    from physopt.models.dense import build_dense
    from physopt.optim import build_optimizer
    from physopt.runtime.checkpoint import tensor_digest
    from physopt.runtime.dist import DistEnv

    adapter = build_dense(H.MICRO, seed=0)
    comp = build_optimizer(adapter, H.make_plan("muon_eo_stock"), DistEnv())
    for p in adapter.params:
        p.grad = torch.randn_like(p) * 0.01
    adapter.params[3].grad.view(-1)[0] = float("nan")  # one matrix is poisoned
    before = [tensor_digest(p) for p in adapter.params]
    comp.set_lr(1e-3)
    with pytest.raises(NonFiniteUpdateError):
        comp.step()
    assert [tensor_digest(p) for p in adapter.params] == before  # AdamW and matrix: untouched
    assert comp.state_dict()["state"] == {}  # and no state was created
