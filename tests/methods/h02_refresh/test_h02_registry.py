"""Registry / config / wiring checks of ``shampoo_refresh``: every constructor key explicit, unknown
or missing keys rejected, the composite optimizer builds it, equals the stock class through the
adapter path, and the h02_p1 configs are the recipe of the plan."""

import ast
import copy
from pathlib import Path

import h02_helpers as H
import pytest
import torch

from physopt.experiments.runspec import RunSpecError, load_runspec
from physopt.methods.h02_refresh.shampoo import ScheduledShampoo, config_keys
from physopt.models.dense import DenseSpec, build_dense
from physopt.optim import OptimizerConfigError, OptimizerPlan, build_optimizer, grouping, registry
from physopt.runtime.clock import CosineSchedule
from physopt.runtime.dist import DistEnv

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "src" / "physopt" / "configs" / "h02_p1"
NAME = "shampoo_refresh"
MICRO = DenseSpec("micro", 1, 16, 32, 1, vocab=64, head_dim=16, max_positions=64)
ADAMW = {"lr": 3e-3, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.1}


def plan(matrix=None, **kw):
    return OptimizerPlan(
        adamw=dict(ADAMW),
        reference_lr=3e-3,
        matrix_name=NAME,
        matrix=matrix or H.BASE,
        clip_norm=1.0,
        **kw,
    )


def test_registered_as_a_matrix_optimizer_with_its_origin():
    assert NAME in registry.names()
    e = registry.entry(NAME)
    assert e.kind == "matrix" and registry.is_matrix(NAME)
    assert e.origin == "physopt research, math after EO v0.5.0 Shampoo, Apache-2.0"
    assert config_keys() == (
        "lr",
        "momentum",
        "shampoo_beta",
        "eps",
        "weight_decay",
        "p_root_inv",
        "scale_mode",
        "block_size",
        "arm",
        "K",
        "delta",
        "window",
        "q",
        "schedule_seed",
        "repair",
    )


def test_every_constructor_key_is_required_and_unknown_ones_are_rejected():
    full = copy.deepcopy(H.BASE)
    assert registry.check_config(NAME, full) == []
    for key in full:
        partial = {k: v for k, v in full.items() if k != key}
        problems = registry.check_config(NAME, partial)
        assert problems and key in problems[0], key
    for bogus in ("precondition_frequency", "max_precond_dim", "betas"):
        problems = registry.check_config(NAME, {**full, bogus: 1})
        assert problems and bogus in problems[0]
    with pytest.raises(OptimizerConfigError):
        registry.normalise_config(NAME, {**full, "bogus": 1})
    with pytest.raises(OptimizerConfigError):
        registry.construct(
            NAME, [{"params": [torch.nn.Parameter(torch.randn(4, 4))]}], {**full, "bogus": 1}
        )
    assert list(registry.normalise_config(NAME, dict(reversed(full.items())))) == list(
        config_keys()
    )


@pytest.mark.parametrize(
    "override,fragment",
    [
        ({"arm": "X"}, "unknown schedule arm"),
        ({"repair": "qr"}, "repair must be one of"),
        ({"arm": "S", "K": 8, "repair": "qr_full"}, "does not combine"),
        ({"arm": "P", "K": 10, "window": 1024}, "not an integer"),
        ({"arm": "P", "K": 16, "window": 100}, "multiple of the pattern length"),
        ({"K": 0, "arm": "F"}, "K must be >= 1"),
        ({"block_size": 0}, "block_size"),
        ({"p_root_inv": 0}, "p_root_inv"),
        ({"p_root_inv": 2.5}, "p_root_inv"),
        ({"scale_mode": "bogus"}, "scale_mode"),
        ({"momentum": 1.0}, "momentum"),
        ({"shampoo_beta": -0.1}, "shampoo_beta"),
        ({"eps": 0.0}, "eps"),
        ({"lr": -1.0}, "lr"),
        ({"schedule_seed": -1}, "seed"),
        ({"q": 0}, "q must be"),
    ],
)
def test_invalid_values_are_rejected_with_a_reason(override, fragment):
    problems = registry.check_config(NAME, {**H.BASE, **override})
    assert problems and fragment in problems[0]
    with pytest.raises(OptimizerConfigError):
        registry.normalise_config(NAME, {**H.BASE, **override})


def test_scale_mode_none_and_integral_float_numbers_are_accepted():
    assert registry.check_config(NAME, {**H.BASE, "scale_mode": None}) == []
    assert registry.check_config(NAME, {**H.BASE, "p_root_inv": 4.0, "K": 1, "arm": "every"}) == []


def test_optimizer_plan_problems_and_build_with_roles_and_names():
    assert plan().problems() == []
    assert plan({**H.BASE, "bogus": 1}).problems()
    adapter = build_dense(MICRO, seed=0)
    comp = build_optimizer(adapter, plan(), DistEnv())
    (matrix_part,) = [p for p in comp.parts if p.kind == "matrix"]
    opt = matrix_part.opt
    assert isinstance(opt, ScheduledShampoo) and matrix_part.name == NAME
    assert matrix_part.config == registry.normalise_config(NAME, H.BASE)
    g = opt.param_groups[0]
    assert g["group_name"] == "matrix" and g["arm"] == "every" and g["repair"] == "none"
    assert g["lr_scale"] == pytest.approx(0.01 / 3e-3)
    names = {n for n in grouping.partition(adapter)[0]}
    assert {opt._name(adapter.parameter(n)) for n in names} == names
    assert {opt._role(adapter.parameter(n)) for n in names} == {
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_o",
        "mlp_gate",
        "mlp_up",
        "mlp_down",
    }
    # the composite's surface for the Runner's observability hook
    assert comp.pop_reports() is None
    assert comp.cost_counters() == {NAME: opt.cost_counters()}


def test_through_the_composite_every_arm_equals_shampoo_eo_stock_20_steps():
    """The adapter path (registry, composite, groups, LR scale, clipping inputs) around the stock
    class and around ScheduledShampoo gives the same parameters and the same optimizer state."""
    out = {}
    steps = 20
    base_adapter = build_dense(MICRO, seed=0)
    grads = [
        [
            torch.randn(p.shape, generator=torch.Generator().manual_seed(100 * i + j)) * 0.05
            for j, p in enumerate(base_adapter.params)
        ]
        for i in range(steps)
    ]
    for name, cfg in (("shampoo_eo_stock", dict(H.EO_KW)), (NAME, dict(H.BASE))):
        adapter = build_dense(MICRO, seed=0)
        comp = build_optimizer(
            adapter,
            OptimizerPlan(
                adamw=dict(ADAMW), reference_lr=3e-3, matrix_name=name, matrix=cfg, clip_norm=1.0
            ),
            DistEnv(),
        )
        for i in range(steps):
            for p, g in zip(adapter.params, grads[i]):
                p.grad = g.clone()
            comp.set_lr(3e-3 * (1 - 0.9 * i / steps))
            comp.step()
        out[name] = (adapter, comp)
    (a_ad, a_comp), (b_ad, b_comp) = out["shampoo_eo_stock"], out[NAME]
    for (n, pa), pb in zip(a_ad.named_parameters(), b_ad.params):
        assert torch.equal(pa, pb), n
    sa, sb = a_comp.state_dict()["state"], b_comp.state_dict()["state"]
    assert sa.keys() == sb.keys()
    matrices = 0
    for i in sa:
        ea, eb = sa[i], sb[i]
        if "L" in ea:  # a matrix parameter: momentum and factors
            matrices += 1
            assert torch.equal(ea["exp_avg"], eb["exp_avg"]) and torch.equal(ea["L"], eb["L"][0])
            assert torch.equal(ea["R"], eb["R"][0]) and ea["step"] == eb["step"] == steps
        else:  # AdamW state is untouched by the swap
            assert all(torch.equal(ea[k], eb[k]) for k in ea if isinstance(ea[k], torch.Tensor))
    assert matrices == 7


def test_the_methods_package_does_not_import_emerging_optimizers_directly():
    for path in (ROOT / "src" / "physopt" / "methods").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            assert not any(m.split(".")[0] == "emerging_optimizers" for m in mods), path


# ---- the configs of the plan ------------------------------------------------------------------
@pytest.mark.parametrize("which,microbatch", [("l4", 8), ("gh200", 16)])
def test_h02_p1_prefix_configs_are_the_fixed_recipe(which, microbatch):
    spec = load_runspec(CONFIGS / f"{which}_dense42m_shampoo_refresh.yaml")
    m = spec.model
    assert (m.name, m.precision) == ("dense_42m", "fp32_params_bf16_autocast")
    d = spec.data
    assert (d.kind, d.domain, d.split, d.sequence_length, d.global_batch_sequences) == (
        "fixed_tokens",
        "text",
        "train",
        1024,
        16,
    )
    assert d.manifest.endswith("configs/data/v1.json")
    o = spec.optimizer
    assert o.name == NAME
    assert (tuple(o.betas), o.weight_decay, o.eps, o.clip_policy, o.clip_norm) == (
        (0.9, 0.95),
        0.1,
        1e-8,
        "global",
        1.0,
    )
    assert (o.warmup_fraction, o.min_lr_ratio, o.lr) == (0.02, 1.0, 1e-3)  # placeholder AdamW lr
    mx = dict(o.matrix)
    assert mx == {
        "lr": 0.01,
        "momentum": 0.9,
        "shampoo_beta": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.1,
        "p_root_inv": 4,
        "scale_mode": "spectral",
        "block_size": 1024,
        "arm": "F",
        "K": 10,
        "delta": None,
        "window": 1024,
        "q": 4,
        "schedule_seed": 0,
        "repair": "none",
    }
    assert registry.check_config(NAME, mx) == []
    assert spec.runtime.deterministic and spec.runtime.microbatch_size == microbatch
    assert spec.runtime.device == "cuda"
    assert (spec.protocol.steps, spec.protocol.target_main_tokens) == (6104, 100_000_000)
    assert spec.resources.max_main_tokens == 6104 * 16 * 1024
    # LR: 2 % warmup of the 100M horizon, then constant (also past the horizon: through every fork)
    sched = CosineSchedule(
        o.lr, spec.protocol.target_main_tokens, o.warmup_fraction, o.min_lr_ratio
    )
    assert sched.lr(0) == 0.0 and sched.lr(1_000_000) == pytest.approx(0.5 * o.lr)
    assert all(sched.lr(t) == o.lr for t in (2_000_000, 50_000_000, 100_000_000, 120_000_000))


def test_h02_p1_config_with_a_missing_or_unknown_key_is_refused(tmp_path):
    text = (CONFIGS / "optim_shampoo_refresh.yaml").read_text()
    for extra in ("", "    repair: none\n    precondition_frequency: 5\n"):
        bad = text.replace("    repair: none\n", extra)
        assert bad != text
        (tmp_path / "optim.yaml").write_text(bad)
        top = tmp_path / "top.yaml"  # the layers of the package are found in the configs directory
        top.write_text(
            "extends: [h02_p1/base.yaml, optim.yaml, h02_p1/shape_l4_dense42m.yaml]\n"
            "experiment:\n  tag: bad\n"
        )
        with pytest.raises(RunSpecError, match="repair|precondition_frequency|constructor"):
            load_runspec(top)
    (tmp_path / "optim.yaml").write_text(text)
    assert load_runspec(top).optimizer.name == NAME  # the unmodified layer loads from there


def test_dense42m_blocks_80_and_1376_splits_into_1024_plus_352():
    adapter = build_dense("dense_42m", seed=0)
    matrix, _ = grouping.partition(adapter)
    assert len(matrix) == 56
    from physopt.methods.h02_refresh.shampoo import block_grid

    total = 0
    for n in matrix:
        grid = block_grid(adapter.spec(n).shape, 1024)
        rows = sorted({(r0, r1) for r0, r1, _, _ in grid})
        if 1376 in adapter.spec(n).shape and adapter.spec(n).shape[0] == 1376:
            assert rows == [(0, 1024), (1024, 1376)]
        total += len(grid)
    assert total == 8 * (4 * 1 + 3 * 2)
