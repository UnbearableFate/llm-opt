"""Test 3: only a formal TRAIN forward commits counts / bias; probe, eval and recompute never do."""

import moe_helpers as h
import pytest
import torch
from test_specs import ref_tiny_tier

from physopt.models.reference_moe import build_reference
from physopt.models.spec import model_mode
from physopt.recipes.reference_reproduction import build_reference_runner, reference_runner_config
from physopt.runtime.dist import DistEnv


def a_microbatch(runner):
    from physopt.runtime.data import collate

    ids = runner.source.next_global_batch()[:4]
    return collate([runner.source.get(i) for i in ids], h.SEQ)


def snapshot(runner, module):
    return {
        "stats": {k: v.clone() for k, v in runner.stats.reduce(runner.env).items()},
        "exposure": module.exposure.clone(),
        "buffers": {n: b.clone() for n, b in runner.adapter.named_buffers()},
        "params": h.flat_params(runner).clone(),
    }


@pytest.mark.parametrize("mode", ["probe", "eval", "recompute"])
@pytest.mark.parametrize("policy", ["hash", "learned_top2"])
def test_common_non_train_forwards_do_not_count(mode, policy):
    runner, module = h.make_common_runner(DistEnv(), policy=policy)
    mb = a_microbatch(runner)
    runner.current_microbatch = mb  # even with a microbatch bound, only TRAIN may commit
    runner.adapter.model.train()
    before = snapshot(runner, module)
    with model_mode(mode), torch.no_grad():
        runner._fwd(mb.input_ids)
    assert runner.stats.reduce(runner.env) == {}
    after = snapshot(runner, module)
    assert torch.equal(after["exposure"], before["exposure"])
    assert all(torch.equal(after["buffers"][k], before["buffers"][k]) for k in before["buffers"])
    # and TRAIN does (the Runner adds the step's N to consumed_tokens and sets runner.step_tokens before any
    # forward; do the same: since T-0008 the learned_top2 aux scale reads runner.step_tokens)
    runner.clock.consumed_tokens += mb.n_tokens
    runner._step_tokens = mb.n_tokens
    with model_mode("train"), torch.no_grad():
        runner._fwd(mb.input_ids)
    runner._step_tokens = None
    stats = runner.stats.reduce(runner.env)
    assert set(stats) >= {"moe/L1/n_e", "moe/L3/n_e"}
    assert float(stats["moe/L1/n_e"].sum()) == 2 * mb.n_tokens


def test_common_eval_default_mode_outside_any_context():
    """Outside a mode context the default is EVAL: nothing is counted."""
    runner, _module = h.make_common_runner(DistEnv(), policy="learned_top2")
    mb = a_microbatch(runner)
    runner.current_microbatch = mb
    runner._fwd(mb.input_ids)
    assert runner.stats.reduce(runner.env) == {}


@pytest.mark.parametrize("policy", ["hash", "learned_top2"])
def test_activation_checkpoint_recompute_is_not_counted_twice(policy):
    """A TRAIN step with activation checkpointing counts once and gives the same gradients as without."""
    results = {}
    for ckpt in (False, True):
        runner, module = h.make_common_runner(
            DistEnv(), policy=policy, mb=4, model_overrides={"activation_checkpointing": ckpt}
        )
        res = runner.train_step()
        assert res.accepted
        results[ckpt] = (module.exposure.clone(), res.loss, res.grad_norm, h.flat_params(runner))
    assert torch.equal(results[False][0], results[True][0])
    assert results[False][1] == pytest.approx(results[True][1], abs=1e-12)
    assert results[False][2] == pytest.approx(results[True][2], rel=1e-9)
    assert torch.allclose(results[False][3], results[True][3], atol=1e-12, rtol=0)
    n = int(results[True][0][0].sum())
    assert n == 2 * 74  # k * N of the first batch


def reference_runner(**kw):
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=0, **kw)
    cfg = reference_runner_config(
        microbatch_size=2, lr=3e-3, target_tokens=10_000, nonfinite_policy="reject"
    )
    runner, module, _hook = build_reference_runner(a, h.make_source(G=8), cfg, DistEnv())
    return a, runner, module


@pytest.mark.parametrize("mode", ["probe", "eval", "recompute"])
def test_reference_non_train_forwards_do_not_count_or_touch_vendor_state(mode):
    a, runner, _module = reference_runner()
    mb = a_microbatch(runner)
    runner.current_microbatch = mb
    a.model.train()  # the dangerous state: tfg writes its caches whenever training is set
    bias_before = [m.router_bias.clone() for _, m in a.mixtures()]
    load_before = [m.expert_load.clone() for _, m in a.mixtures()]
    with model_mode(mode), torch.no_grad():
        runner._fwd(mb.input_ids)
    assert runner.stats.reduce(runner.env) == {}
    for (_, m), b, l in zip(a.mixtures(), bias_before, load_before):
        assert torch.equal(m.router_bias, b) and torch.equal(m.expert_load, l)
        assert m.router_logits is None and m.expert_outputs is None and m.router_input_units is None
    assert all(blk.residual is None for blk in a.model.decoder.blocks)
    assert a.model.training  # the flags are restored


def test_reference_train_forward_counts_without_writing_vendor_caches():
    a, runner, _module = reference_runner()
    mb = a_microbatch(runner)
    runner.current_microbatch = mb
    a.model.train()
    with model_mode("train"), torch.no_grad():
        runner._fwd(mb.input_ids)
    stats = runner.stats.reduce(runner.env)
    assert set(stats) >= {"moe/L1/n_e", "moe/L2/n_e"}
    assert float(stats["moe/L1/n_e"].sum()) == a.tier.num_active_experts * mb.n_tokens
    for _, m in a.mixtures():
        assert m.router_logits is None and m.expert_outputs is None
    assert all(blk.residual is None for blk in a.model.decoder.blocks) and a.model.training


def test_reference_vendor_recompute_counts_once_and_writes_no_vendor_state():
    """tfg's own activation recompute (Decoder(recompute=K)) re-runs the mixtures inside backward, where the
    flags used to be back to ``training=True``: nothing may be counted twice and no vendor cache written."""
    exposures = {}
    for recompute in (0, 2):
        a, runner, module = reference_runner(recompute=recompute)
        res = runner.train_step()
        assert res.accepted
        exposures[recompute] = (module.exposure.clone(), res.loss, h.flat_params(runner))
        for i, (_, m) in enumerate(a.mixtures()):
            assert m.router_logits is None and m.expert_outputs is None
            assert m.router_input_units is None and m.balance is None
            # expert_load is the committed global count (written by the module), not a rank-local forward count
            assert torch.equal(m.expert_load, module.exposure[i].to(torch.long))
        assert all(blk.residual is None for blk in a.model.decoder.blocks)
    assert torch.equal(exposures[0][0], exposures[2][0])
    assert exposures[0][1] == exposures[2][1]
    assert torch.equal(
        exposures[0][2], exposures[2][2]
    )  # eager recompute is bit-identical (vendor claim)
