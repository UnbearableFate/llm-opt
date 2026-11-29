"""One GPU smoke per recipe (skipped, visibly, without CUDA)."""

import moe_helpers as h
import pytest
import torch
from test_specs import ref_tiny_tier

from physopt.models.moe import build_moe
from physopt.models.reference_moe import build_reference
from physopt.recipes.common_hypotheses import (
    build_common_runner,
    common_runner_config,
    sequence_group_key_fn,
)
from physopt.recipes.reference_reproduction import build_reference_runner, reference_runner_config
from physopt.runtime.dist import DistEnv

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@pytest.mark.parametrize("policy", ["hash", "learned_top2"])
def test_common_moe_trains_on_gpu_with_bf16_autocast(policy):
    env = DistEnv(device=torch.device("cuda", 0))
    adapter = build_moe("tiny", seed=0, device=env.device, routing_policy=policy)
    cfg = common_runner_config(microbatch_size=2, lr=3e-3, target_tokens=10_000, autocast="bf16")
    runner, module = build_common_runner(
        adapter, h.make_source(G=8), cfg, env, doc_key_fn=sequence_group_key_fn()
    )
    for _ in range(3):
        res = runner.train_step()
        assert res.accepted and torch.isfinite(torch.tensor(res.loss))
    assert module.exposure.sum() > 0
    assert all(float(row.sum()) % 2 == 0 for row in module.exposure)  # k * N per layer, k = 2


@h.requires_vendor
def test_reference_trains_on_gpu_with_bf16_autocast():
    env = DistEnv(device=torch.device("cuda", 0))
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=0, device=env.device)
    cfg = reference_runner_config(microbatch_size=2, lr=3e-3, target_tokens=10_000, autocast="bf16")
    runner, module, _hook = build_reference_runner(a, h.make_source(G=8), cfg, env, adamw_clip=0.5)
    for _ in range(3):
        res = runner.train_step()
        assert res.accepted and torch.isfinite(torch.tensor(res.loss))
    assert module.bias_updates == 3
