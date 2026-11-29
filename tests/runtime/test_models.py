"""Dense models, ParameterSpec / ModelAdapter and the mode context."""

import pytest
import torch
from torch import nn

from physopt.models import (
    DENSE_SPECS,
    ModelAdapter,
    ModelMode,
    build_dense,
    current_mode,
    decay_groups,
    model_mode,
)
from physopt.models.dense import count_dense_params
from physopt.runtime.runner import check_param_partition

EXPECTED = {
    "dense_42m": 41_689_600,  # H00 table
    "dense_110m": 109_529_856,
    "dense_350m": 341_099_520,
    "dense_1p3b": 1_279_887_360,
}


def test_42m_has_41689600_unique_parameters():
    adapter = build_dense("dense_42m")
    assert adapter.num_parameters() == 41_689_600


@pytest.mark.parametrize("name,expected", EXPECTED.items())
def test_all_dense_sizes_match_the_closed_form(name, expected):
    # counted on the meta device from the real module structure, not from the formula
    assert DENSE_SPECS[name].formula_params() == expected
    assert count_dense_params(name) == expected


def test_architecture_follows_the_spec():
    adapter = build_dense("dense_42m")
    cfg = adapter.model.config
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size) == (8, 512, 1376)
    assert cfg.num_attention_heads == cfg.num_key_value_heads == 8  # MHA
    assert cfg.head_dim == 64 and cfg.vocab_size == 32000
    assert cfg.tie_word_embeddings and cfg.hidden_act == "silu"
    assert not cfg.attention_bias and not cfg.mlp_bias
    assert not any(n.endswith(".bias") for n, _ in adapter.named_parameters())


def test_tied_embedding_appears_once_with_an_alias():
    adapter = build_dense("tiny")
    names = adapter.names()
    assert "lm_head.weight" not in names
    emb = adapter.spec("model.embed_tokens.weight")
    assert emb.aliases == ("lm_head.weight",)
    assert emb.role == "embedding" and emb.layer is None and emb.is_matrix
    assert adapter.shared_map() == {"model.embed_tokens.weight": ["lm_head.weight"]}
    # 1 embedding + 9 tensors per layer (q k v o gate up down + 2 norms) + final norm
    assert len(adapter.specs) == 1 + 9 * 2 + 1
    # every unique Parameter object exactly once
    assert len({id(p) for p in adapter.params}) == len(adapter.params)


def test_spec_roles_layers_and_matrix_flag():
    adapter = build_dense("tiny")
    q = adapter.spec("model.layers.1.self_attn.q_proj.weight")
    assert (q.layer, q.role, q.is_matrix, q.shape) == (1, "attn_q", True, (64, 64))
    n = adapter.spec("model.layers.0.input_layernorm.weight")
    assert (n.role, n.is_matrix) == ("norm", False)
    assert adapter.spec("model.norm.weight").layer is None
    assert all(s.owner is None for s in adapter.specs)
    adapter.set_owners({"model.norm.weight": 0})
    assert adapter.spec("model.norm.weight").owner == 0


def test_initialisation_is_a_pure_function_of_the_seed():
    a, b, c = build_dense("tiny", seed=1), build_dense("tiny", seed=1), build_dense("tiny", seed=2)
    assert all(torch.equal(p, q) for p, q in zip(a.params, b.params, strict=True))
    assert not all(torch.equal(p, q) for p, q in zip(a.params, c.params, strict=True))


def test_model_returns_logits_only():
    adapter = build_dense("tiny")
    ids = torch.randint(0, 512, (2, 8))
    logits = adapter.logits_module()(ids)
    assert logits.shape == (2, 8, 512)


def test_mode_context():
    assert current_mode() is ModelMode.EVAL  # safe default outside any context
    with model_mode("train"):
        assert current_mode() is ModelMode.TRAIN
        with ModelAdapter.mode(ModelMode.PROBE):
            assert current_mode() is ModelMode.PROBE
        assert current_mode() is ModelMode.TRAIN
    assert current_mode() is ModelMode.EVAL
    with pytest.raises(ValueError), model_mode("bogus"):
        pass


def test_decay_groups_partition_exactly():
    adapter = build_dense("tiny")
    groups = decay_groups(adapter, 0.1, "ndim_lt_2")
    flat = [n for g in groups for n in g.params]
    assert sorted(flat) == sorted(adapter.names()) and len(flat) == len(set(flat))
    by = {g.name: g for g in groups}
    assert by["decay"].weight_decay == 0.1 and by["no_decay"].weight_decay == 0.0
    assert all("norm" in n for n in by["no_decay"].params)
    assert "model.embed_tokens.weight" in by["decay"].params
    g2 = decay_groups(adapter, 0.1, "ndim_lt_2_and_embedding")
    assert "model.embed_tokens.weight" in {n for g in g2 if g.name == "no_decay" for n in g.params}
    assert [g.name for g in decay_groups(adapter, 0.1, "none")] == ["decay"]
    with pytest.raises(ValueError):
        decay_groups(adapter, 0.1, "nope")


def test_ownership_partition_check():
    adapter = build_dense("tiny")
    good = torch.optim.AdamW(adapter.params, lr=1e-3)
    check_param_partition(adapter, [good])
    # one parameter missing
    with pytest.raises(ValueError, match="no group"):
        check_param_partition(adapter, [torch.optim.AdamW(adapter.params[1:], lr=1e-3)])
    # one parameter in two optimizers
    extra = torch.optim.AdamW(adapter.params[:1], lr=1e-3)
    with pytest.raises(ValueError, match="several"):
        check_param_partition(adapter, [good, extra])
    # a stranger
    stray = nn.Parameter(torch.zeros(1))
    with pytest.raises(ValueError, match="unknown"):
        check_param_partition(adapter, [torch.optim.AdamW([*adapter.params, stray], lr=1e-3)])
