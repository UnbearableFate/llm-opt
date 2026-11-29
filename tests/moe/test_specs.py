"""Test 1: unique parameters and roles; exact M67 counts; layer layout."""

import dataclasses

import moe_helpers as h
import pytest
import torch

from physopt.models.moe import (
    MOE_SPECS,
    build_moe,
    count_moe_params,
    describe_moe,
    moe_config,
    moe_spec,
)
from physopt.models.reference_moe import build_reference, tfg
from physopt.models.spec import ModelAdapter


def ref_tiny_tier():
    t = tfg()
    return dataclasses.replace(
        t.tier.LAPTOP,
        name="ref_tiny",
        d_model=64,
        num_blocks=3,
        num_heads=4,
        context_len=16,
        num_experts=8,
        num_active_experts=2,
        d_expert=32,
        d_shared=32,
    )


def meta_adapter(spec_name: str):
    from physopt.models.moe import MoEAdapter, MoEForCausalLM

    with torch.device("meta"):
        return MoEAdapter(MoEForCausalLM(moe_config(spec_name)))


def check_unique(adapter: ModelAdapter):
    names = adapter.names()
    assert len(names) == len(set(names)), "duplicate logical names"
    ids = [id(p) for p in adapter.params]
    assert len(ids) == len(set(ids)), "a Parameter appears twice"
    # every Parameter reachable from the model is listed exactly once
    assert {id(p) for p in adapter.model.parameters()} == set(ids)
    assert adapter.num_parameters() == sum(p.numel() for p in adapter.model.parameters())


@pytest.mark.parametrize("name", ["moe_m67", "tiny"])
def test_common_specs_unique_and_roles(name):
    adapter = meta_adapter(name)
    check_unique(adapter)
    spec = moe_spec(name)
    # tied embedding: one entry, the head is its alias
    emb = [s for s in adapter.specs if s.role == "embedding"]
    assert len(emb) == 1
    assert emb[0].aliases == ("lm_head.weight",)
    assert not [s for s in adapter.specs if s.role == "lm_head"]
    # MoE layers are the 0-based odd layers
    moe_layers = sorted({s.layer for s in adapter.specs if s.role == "router"})
    assert moe_layers == spec.moe_layers() == list(range(1, spec.layers, 2))
    # every expert owns three independent 2-D parameters of the right role and shape
    for layer in moe_layers:
        for e in range(spec.experts):
            mine = {s.role: s for s in adapter.specs if s.layer == layer and s.expert == e}
            assert set(mine) == {"expert_gate", "expert_up", "expert_down"}
            assert mine["expert_gate"].shape == (spec.expert_ffn, spec.hidden)
            assert mine["expert_up"].shape == (spec.expert_ffn, spec.hidden)
            assert mine["expert_down"].shape == (spec.hidden, spec.expert_ffn)
            assert all(
                s.is_matrix and s.name.startswith(f"model.layers.{layer}.mlp.experts.{e}.")
                for s in mine.values()
            )
        router = [s for s in adapter.specs if s.layer == layer and s.role == "router"]
        assert len(router) == 1 and router[0].shape == (spec.experts, spec.hidden)
        assert not [s for s in adapter.specs if s.layer == layer and s.role.startswith("mlp_")]
    # dense layers carry the plain FFN
    for layer in range(spec.layers):
        if layer not in moe_layers:
            roles = {s.role for s in adapter.specs if s.layer == layer}
            assert {"mlp_gate", "mlp_up", "mlp_down"} <= roles
            assert not {"router", "expert_gate"} & roles
    # no expert parameter shares storage with another (nothing packed)
    expert_ptrs = [
        p.data_ptr() for s, p in zip(adapter.specs, adapter.params) if s.expert is not None
    ]
    assert len(expert_ptrs) == len(set(expert_ptrs)) or all(
        p == 0 for p in expert_ptrs
    )  # meta tensors have ptr 0


def test_tiny_real_adapter_unique_and_layout_text():
    adapter = build_moe("tiny", seed=0)
    check_unique(adapter)
    assert adapter.layout() == "0:Dense, 1:MoE, 2:Dense, 3:MoE"
    text = adapter.describe()
    assert "role=expert_gate" in text and "(= lm_head.weight)" in text


@h.requires_vendor
def test_reference_specs_unique_and_roles():
    adapter = build_reference(ref_tiny_tier(), vocab_size=512)
    check_unique(adapter)
    roles = {s.role for s in adapter.specs}
    assert roles == {"router", "experts", "shared", "attention", "dense", "tables", "norms"}
    tables = {s.name for s in adapter.specs if s.role == "tables"}
    assert tables == {"embed_tokens.weight", "lm_head.weight"}  # untied head: both listed, no alias
    assert not adapter.shared_map()
    # role, layer and expert index agree with the module path
    for s in adapter.specs:
        if s.role == "experts":
            assert f".experts.{s.expert}." in s.name and s.layer in (1, 2)
        if s.role == "dense":
            assert s.layer == 0 and ".ffn." in s.name
        if s.role == "router":
            assert s.name.endswith(".router.weight") and s.layer in (1, 2)
    # roles reproduce the vendor group_of (tables and norms are its single "tables_and_norms")
    group_of = tfg().optim.group_of
    for (name, p), s in zip(adapter.model.named_parameters(), adapter.specs):
        vendor = group_of(name, p)
        mine = "tables_and_norms" if s.role in ("tables", "norms") else s.role
        assert vendor == mine, name
    assert sum(p.numel() for p in adapter.model.parameters()) == adapter.num_parameters()


def test_m67_exact_counts():
    c = count_moe_params("moe_m67")
    assert c["total"] == 67_068_416
    assert c["active"] == 41_705_984
    spec = moe_spec("moe_m67")
    assert spec.formula_params() == c["total"] and spec.formula_active_params() == c["active"]
    assert c["expert"] == 4 * 8 * 3 * 512 * 688
    assert c["router"] == 4 * 8 * 512
    assert c["embedding"] == 32000 * 512


@pytest.mark.parametrize("name", sorted(MOE_SPECS))
def test_closed_forms_match_structure(name):
    spec = moe_spec(name)
    c = count_moe_params(spec)
    assert c["total"] == spec.formula_params()
    assert c["active"] == spec.formula_active_params()


def test_describe_prints_counts_and_flops():
    text = describe_moe("tiny", flops_seq=16)
    assert "total unique parameters" in text and "active per token" in text
    assert "measured forward FLOPs" in text and "0,2" not in text.splitlines()[1]
    assert "[1, 3]" in text
