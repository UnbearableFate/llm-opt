"""Unique parameter ownership (each parameter in exactly one optimizer) and the owner table."""

import opt_helpers as H
import pytest
import torch
from transformers import LlamaForCausalLM

from physopt.models.dense import build_dense, count_dense_params, llama_config
from physopt.models.spec import ModelAdapter
from physopt.optim import (
    CompositeOptimizer,
    GroupingError,
    SubOptimizer,
    assign_kinds,
    assign_owners,
    build_optimizer,
    partition,
)
from physopt.optim.build import count_by_kind
from physopt.optim.owners import OwnerTable, build_owner_table
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import check_param_partition


def _meta_adapter(name: str) -> ModelAdapter:
    with torch.device("meta"):
        return ModelAdapter(LlamaForCausalLM(llama_config(name)))


@pytest.mark.parametrize("name", ["tiny", "dense_42m"])
@pytest.mark.parametrize("matrix_name", [None, "muon_eo_stock", "soap_eo_stock"])
def test_groups_are_exactly_the_unique_parameters(name, matrix_name):
    adapter = _meta_adapter(name)  # meta device: names / shapes / identity only
    comp = build_optimizer(adapter, H.make_plan(matrix_name), DistEnv())
    check_param_partition(adapter, [comp])  # type: ignore[list-item]

    in_groups = [id(p) for g in comp.param_groups for p in g["params"]]
    assert len(in_groups) == len(set(in_groups)) == len(adapter.params)  # no duplicates
    assert set(in_groups) == {id(p) for p in adapter.params}  # union = all unique parameters
    assert sum(p.numel() for g in comp.param_groups for p in g["params"]) == count_dense_params(
        name
    )


def test_tied_embedding_appears_once_and_goes_to_adamw():
    adapter = _meta_adapter("dense_42m")
    emb = adapter.spec("model.embed_tokens.weight")
    assert emb.aliases == ("lm_head.weight",)
    matrix, adamw = partition(adapter)
    assert emb.name in adamw and emb.name not in matrix
    assert "lm_head.weight" not in matrix + adamw  # the alias is not a second parameter
    comp = build_optimizer(adapter, H.make_plan("muon_eo_stock"), DistEnv())
    owners_of_emb = [
        part.name
        for part in comp.parts
        if any(p is adapter.parameter(emb.name) for p in part.params)
    ]
    assert owners_of_emb == ["adamw_torch"]


def test_default_roles():
    adapter = _meta_adapter("dense_42m")
    kinds = assign_kinds(adapter)
    for spec in adapter.specs:
        want = (
            "matrix"
            if spec.role
            in {"attn_q", "attn_k", "attn_v", "attn_o", "mlp_gate", "mlp_up", "mlp_down"}
            else "adamw"
        )
        assert kinds[spec.name] == want, spec.name
    assert sum(k == "matrix" for k in kinds.values()) == 8 * 7  # 8 layers x 7 matrices
    # norms (1-D) and the embedding are AdamW's
    assert {s.role for s in adapter.specs if kinds[s.name] == "adamw"} == {"embedding", "norm"}


def test_role_overrides():
    adapter = _meta_adapter("tiny")
    assert assign_kinds(adapter, {"embedding": "matrix"})["model.embed_tokens.weight"] == "matrix"
    assert (
        assign_kinds(adapter, {"mlp_down": "adamw"})["model.layers.0.mlp.down_proj.weight"]
        == "adamw"
    )
    with pytest.raises(GroupingError, match="two-dimensional"):
        assign_kinds(adapter, {"norm": "matrix"})
    with pytest.raises(GroupingError, match="does not have"):
        assign_kinds(adapter, {"router": "adamw"})
    with pytest.raises(GroupingError, match="'matrix' or 'adamw'"):
        assign_kinds(adapter, {"attn_q": "muon"})


def test_count_by_kind_sums_to_the_model():
    adapter = _meta_adapter("dense_42m")
    counts = count_by_kind(adapter, H.make_plan("muon_eo_stock"))
    assert counts["matrix"] + counts["adamw"] == count_dense_params("dense_42m")
    assert counts["adamw"] == 32000 * 512 + 8 * 2 * 512 + 512  # embedding + norms


def test_a_parameter_in_two_sub_optimizers_is_refused():
    adapter = build_dense(H.MICRO, seed=0)
    w = adapter.parameter("model.layers.0.self_attn.q_proj.weight")
    a = torch.optim.AdamW([{"params": [w], "group_name": "a"}], lr=1e-3)
    b = torch.optim.AdamW([{"params": [w], "group_name": "b"}], lr=1e-3)
    names = {id(p): n for n, p in adapter.named_parameters()}
    comp = CompositeOptimizer(
        [SubOptimizer("adamw_torch", "adamw", a, {}), SubOptimizer("adamw_torch", "adamw", b, {})],
        DistEnv(),
        param_names=names,
    )
    with pytest.raises(ValueError, match="ownership violated"):
        check_param_partition(adapter, [comp])  # type: ignore[list-item]


# ---- owner assignment ------------------------------------------------------------------------
ITEMS = [(f"m{i}", n) for i, n in enumerate([512, 256, 256, 256, 256, 512, 512])]


def test_round_robin_is_the_default_rule():
    t = assign_owners(ITEMS, 2)
    assert t.rule == "round_robin" and t.world_size == 2
    assert [t.owner(f"m{i}") for i in range(7)] == [0, 1, 0, 1, 0, 1, 0]
    assert list(t.table) == [n for n, _ in ITEMS]  # spec order
    assert assign_owners(ITEMS, 1).table == {n: 0 for n, _ in ITEMS}


def test_greedy_numel_balances_and_is_deterministic():
    t = assign_owners(ITEMS, 2, "greedy_numel")
    numel = dict(ITEMS)
    loads = t.loads(numel)
    assert max(loads) - min(loads) <= 256
    assert t == assign_owners(ITEMS, 2, "greedy_numel")
    rr = assign_owners(ITEMS, 2).loads(numel)
    assert max(loads) - min(loads) <= max(rr) - min(rr)
    assert sorted(t.table) == sorted(numel)
    with pytest.raises(ValueError):
        assign_owners(ITEMS, 2, "random")


def test_owner_table_serialises_and_digests():
    t = assign_owners(ITEMS, 3, "greedy_numel")
    assert OwnerTable.from_json(t.to_json()) == t
    assert t.digest() == OwnerTable.from_json(t.to_json()).digest()
    assert t.digest() != assign_owners(ITEMS, 3).digest()
    assert build_owner_table(ITEMS, DistEnv(), "round_robin") == assign_owners(ITEMS, 1)


def test_owner_table_is_written_to_the_spec_owner_slot():
    adapter = build_dense(H.MICRO, seed=0)
    comp = build_optimizer(adapter, H.make_plan("muon_eo_stock"), DistEnv())
    matrix = [s for s in adapter.specs if s.is_matrix and s.role != "embedding"]
    assert [s.owner for s in matrix] == [0] * len(matrix)  # W = 1: everything is rank 0's
    assert all(s.owner is None for s in adapter.specs if not s.is_matrix)  # AdamW: replicated
    assert comp.describe()["owners"]["table"] == {s.name: 0 for s in matrix}
