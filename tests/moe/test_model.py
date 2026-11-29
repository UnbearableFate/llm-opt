"""Test 7 (HF round trip) and the Dense-convention checks of the common MoE."""

import pytest
import torch
from transformers import LlamaForCausalLM

from physopt.models.dense import llama_config
from physopt.models.moe import (
    MoEConfig,
    MoEForCausalLM,
    build_moe,
    closed_form_forward_flops,
    measure_forward_flops,
    moe_config,
    moe_spec,
    routing_keys,
)


def tiny_ids(b=2, length=16, vocab=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (b, length), generator=g)


@pytest.mark.parametrize("policy", ["hash", "learned_top2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_save_pretrained_roundtrip_bitwise(tmp_path, policy, dtype):
    adapter = build_moe(
        "tiny", seed=3, dtype=dtype, routing_policy=policy, hash_weights=[0.7, 0.3], hash_seed=9
    )
    model = adapter.model
    ids = tiny_ids()
    keys = torch.arange(ids.numel()) // 5
    model.save_pretrained(tmp_path / "m")
    loaded = MoEForCausalLM.from_pretrained(tmp_path / "m", dtype=dtype)
    assert isinstance(loaded.config, MoEConfig)
    volatile = {"_name_or_path", "transformers_version"}
    strip = lambda c: {k: v for k, v in c.to_dict().items() if k not in volatile}
    assert strip(loaded.config) == strip(model.config)
    assert loaded.config.moe_layers == [1, 3] and loaded.config.hash_weights == [0.7, 0.3]
    a, b = model.state_dict(), loaded.state_dict()
    assert list(a) == list(b)
    for k in a:
        assert torch.equal(a[k], b[k]), k
    assert loaded.lm_head.weight is loaded.model.embed_tokens.weight  # tying survives
    with routing_keys(keys):
        out_a, out_b = model(ids).logits, loaded(ids).logits
    assert torch.equal(out_a, out_b)


def test_config_validation():
    with pytest.raises(ValueError):
        MoEConfig(routing_policy="nope")
    with pytest.raises(ValueError):
        MoEConfig(hidden_size=100, num_attention_heads=3, head_dim=64)
    with pytest.raises(ValueError):
        MoEConfig(num_experts_per_tok=9)
    assert MoEConfig(num_hidden_layers=8).moe_layers == [1, 3, 5, 7]


# HF Llama computes RMSNorm and RoPE through FP32 even for FP64 models, so FP64 agrees to FP32 rounding only
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float64, 1e-5)])
def test_moe_free_model_is_a_dense_llama(dtype, tol):
    """With no MoE layer the model is Dense Llama: same names, same logits."""
    cfg = moe_config("tiny", moe_layers=[], intermediate_size=128)
    mine = MoEForCausalLM(cfg).to(dtype)
    dense_cfg = llama_config("tiny")
    dense_cfg.num_hidden_layers = (
        cfg.num_hidden_layers
    )  # the tiny dense spec has 2 layers; the MoE tiny has 4
    dense = LlamaForCausalLM(dense_cfg).to(dtype)
    missing = dense.load_state_dict(mine.state_dict(), strict=False)
    assert not missing.missing_keys and not missing.unexpected_keys, missing
    ids = tiny_ids()
    with torch.no_grad():
        a = mine(ids).logits
        b = dense(input_ids=ids, use_cache=False).logits
    assert torch.allclose(a, b, rtol=tol, atol=tol), (a - b).abs().max()


@pytest.mark.parametrize("policy", ["hash", "learned_top2"])
def test_flops_measured_equals_closed_form(policy):
    """Forward FLOPs from torch's counter equal the matmul closed form (top-k, no dropping; router only if evaluated)."""
    spec = moe_spec("tiny")
    adapter = build_moe("tiny", routing_policy=policy)
    for b, s in ((1, 32), (2, 16)):
        assert measure_forward_flops(adapter, b, s) == closed_form_forward_flops(spec, b, s, policy)
    hashed = measure_forward_flops(build_moe("tiny", routing_policy="hash"), 1, 32)
    learned = measure_forward_flops(build_moe("tiny", routing_policy="learned_top2"), 1, 32)
    assert learned - hashed == len(spec.moe_layers()) * 2 * 32 * spec.hidden * spec.experts
