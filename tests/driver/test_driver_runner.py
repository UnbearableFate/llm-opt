"""The two Runner changes of T-0008 (T-0006 section 6, items 1 and 2).

1. ``runner.step_tokens``: the step's global valid-token count, defined inside ``train_step`` only; the
   ``learned_top2`` auxiliary-loss scale reads it (the old derivation from the clock stays as a cross-check).
2. ``Runner.evaluate`` binds ``current_microbatch`` around every microbatch forward, so a hash-routed model
   evaluates with its document keys; ``recipes.common_hypotheses.evaluate`` is a thin wrapper.
   Dense evaluation is bit-for-bit what it was.
"""

from __future__ import annotations

import contextlib

import moe_helpers as h
import pytest
import torch

from physopt.models.dense import build_dense
from physopt.models.moe import routing_keys
from physopt.models.spec import ModelMode, model_mode
from physopt.recipes import common_hypotheses as ch
from physopt.runtime.data import SyntheticSource
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner, RunnerConfig, masked_sum, token_nll

EVAL_IDS = list(range(13))  # ragged on purpose: 13 sequences over W * mb slots


# ---------------------------------------------------------------------------------------------
# step_tokens
# ---------------------------------------------------------------------------------------------
def test_step_tokens_exists_only_inside_a_step_and_is_n():
    runner, module = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2)
    with pytest.raises(RuntimeError, match="only defined inside train_step"):
        _ = runner.step_tokens
    seen = []
    runner.add_post_backward_hook(
        lambda r, ctx: seen.append((r.step_tokens, ctx.n_tokens, module.step_tokens(r)))
    )
    results = [runner.train_step() for _ in range(3)]
    assert len(seen) == 3
    for (via_runner, ctx_n, derived), res in zip(seen, results, strict=True):
        assert (
            via_runner == ctx_n == derived == res.n_tokens
        )  # the old derivation agrees every step
    with pytest.raises(RuntimeError, match="only defined inside train_step"):
        _ = runner.step_tokens


def test_step_tokens_is_cleared_after_a_failing_step_and_a_rejected_one():
    # a batch without any valid token: N = 0, the step is rejected, nothing stays set
    probe = h.make_source(G=8)
    probe.next_global_batch()
    ids = probe.next_global_batch()
    runner, _ = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2, empty_ids=ids)
    assert runner.train_step().accepted
    res = runner.train_step()
    assert not res.accepted and res.reason == "no_valid_tokens"
    with pytest.raises(RuntimeError):
        _ = runner.step_tokens

    # an exception inside the forward: the step ends, nothing stays set
    runner, _ = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2)

    def boom(_ids):
        raise RuntimeError("forward failed")

    runner._fwd = boom  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="forward failed"):
        runner.train_step()
    with pytest.raises(RuntimeError, match="only defined inside train_step"):
        _ = runner.step_tokens
    assert runner.current_microbatch is None


def test_the_aux_scale_reads_the_runner_not_the_derivation():
    """Break the module's own derivation: training still works and gives the same numbers."""
    runner, module = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2)
    ref_runner, _ = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2)

    def broken(_runner):
        raise AssertionError("the aux scale must not derive N from the clock any more")

    module.step_tokens = broken  # type: ignore[method-assign]
    got = [runner.train_step().loss for _ in range(3)]
    want = [ref_runner.train_step().loss for _ in range(3)]
    assert got == want
    assert torch.equal(h.flat_params(runner), h.flat_params(ref_runner))


def job_step_tokens(env, *, mb):
    runner, module = h.make_common_runner(env, policy="learned_top2", mb=mb)
    seen = []
    runner.add_post_backward_hook(
        lambda r, ctx: seen.append((r.step_tokens, ctx.n_tokens, module.step_tokens(r)))
    )
    for _ in range(3):
        runner.train_step()
    return seen


@pytest.mark.parametrize("mb", [2, 3])
def test_step_tokens_is_the_global_count_on_two_ranks(mb):
    outs = h.run_ranks(job_step_tokens, 2, mb=mb)
    assert outs[0] == outs[1]  # the same global N on every rank
    assert all(a == b == c for a, b, c in outs[0])


# ---------------------------------------------------------------------------------------------
# evaluate binds the microbatch
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_before_t0008(runner, sample_ids):
    """``Runner.evaluate`` as it was before T-0008: no microbatch bound around the forward."""
    ids = list(sample_ids)
    _, slots = runner._local_slots(ids)
    was_training = runner.adapter.model.training
    runner.adapter.model.eval()
    s_local, n_local = 0.0, 0
    try:
        with model_mode(ModelMode.EVAL):
            for mb in runner._load_microbatches(slots):
                if mb.n_tokens == 0:
                    continue
                with runner._autocast():
                    logits = runner._raw_fwd(mb.input_ids)
                s_local += float(masked_sum(token_nll(logits, mb.targets), mb.loss_mask))
                n_local += mb.n_tokens
    finally:
        runner.adapter.model.train(was_training)
    s, n = runner.env.sum_floats([s_local, float(n_local)])
    return s / n if n else float("nan"), int(n), s


@torch.no_grad()
def common_helper_before_t0008(runner, sample_ids):
    """``recipes.common_hypotheses.evaluate`` as T-0006 wrote it: its own loop with the keys set by hand."""
    adapter = runner.adapter
    key_fn = getattr(adapter.model._recorder, "doc_key_fn", None)
    needs_keys = adapter.model.config.routing_policy == "hash"
    _, slots = runner._local_slots(list(sample_ids))
    was_training = adapter.model.training
    adapter.model.eval()
    s_local, n_local = 0.0, 0
    try:
        with model_mode(ModelMode.EVAL):
            for mb in runner._load_microbatches(slots):
                if mb.n_tokens == 0:
                    continue
                keys = routing_keys(key_fn(mb)) if needs_keys else contextlib.nullcontext()
                with keys, runner._autocast():
                    logits = runner._raw_fwd(mb.input_ids)
                s_local += float(masked_sum(token_nll(logits, mb.targets), mb.loss_mask))
                n_local += mb.n_tokens
    finally:
        adapter.model.train(was_training)
    s, n = runner.env.sum_floats([s_local, float(n_local)])
    return s / n if n else float("nan"), int(n), s


def dense_runner(env, dtype, mb):
    adapter = build_dense("tiny", seed=0, dtype=dtype, device=env.device)
    src = SyntheticSource(
        vocab_size=512, sequence_length=16, global_batch_sequences=8, num_sequences=96, seed=3
    )
    cfg = RunnerConfig(
        microbatch_size=mb,
        lr=3e-3,
        target_tokens=10_000,
        nonfinite_policy="reject",
        autocast="none",
    )
    return Runner(adapter, src, cfg, env)


def job_dense_eval(env, *, cases):
    out = []
    for dtype_name, mb in cases:
        runner = dense_runner(env, getattr(torch, dtype_name), mb)
        for _ in range(2):
            runner.train_step()  # weights that are not the initial ones
        new = runner.evaluate(EVAL_IDS)
        old = evaluate_before_t0008(runner, EVAL_IDS)
        out.append(((new.mean_nll, new.n_tokens, new.loss_sum), old))
    return out


@pytest.mark.parametrize("world", [1, 2])
def test_dense_evaluate_is_bitwise_what_it_was(world):
    cases = [("float32", 2), ("float64", 2), ("float64", 3), ("float32", 5)]
    for rank_out in h.run_ranks(job_dense_eval, world, cases=cases):
        for new, old in rank_out:
            assert new == old  # exact float equality of mean, token count and sum


def single_batch_eval(policy):
    """W=1, one batch, document keys set by hand: the definition every layout must reproduce."""
    runner, _ = h.make_common_runner(DistEnv(), policy=policy, mb=64)
    src = h.make_source(G=8)
    samples = [src.get(i) for i in EVAL_IDS]
    ids = torch.stack([x.input_ids for x in samples])
    targets = torch.stack([x.targets for x in samples])
    mask = torch.stack([x.loss_mask for x in samples]).to(torch.float64)
    keys = torch.tensor([x.group_id for x in samples]).repeat_interleave(ids.shape[1])
    runner.adapter.model.eval()
    with torch.no_grad(), routing_keys(keys):
        logits = runner.adapter.model(ids).logits
    total = float(masked_sum(token_nll(logits, targets), mask))
    return total / float(mask.sum()), int(mask.sum())


def job_moe_eval(env, *, policy, mb):
    runner, _ = h.make_common_runner(env, policy=policy, mb=mb)
    new = runner.evaluate(EVAL_IDS)
    helper = ch.evaluate(runner, EVAL_IDS)
    old = common_helper_before_t0008(runner, EVAL_IDS)
    return {
        "runner": (new.mean_nll, new.n_tokens, new.loss_sum),
        "helper": (helper.mean_nll, helper.n_tokens, helper.loss_sum),
        "old_helper": old,
    }


@pytest.mark.parametrize("policy", ["hash", "learned_top2"])
def test_runner_evaluate_equals_the_recipe_helper_on_one_and_two_ranks(policy):
    mean, n = single_batch_eval(policy)
    for world, mb in ((1, 2), (1, 5), (2, 2), (2, 3)):
        for r in h.run_ranks(job_moe_eval, world, policy=policy, mb=mb):
            assert r["runner"] == r["helper"] == r["old_helper"], (world, mb)  # bit for bit
            assert r["runner"][1] == n
            assert r["runner"][0] == pytest.approx(mean, abs=1e-12), (world, mb)


def test_runner_evaluate_runs_a_hash_model_directly():
    runner, _ = h.make_common_runner(DistEnv(), policy="hash", mb=2)
    got = runner.evaluate(EVAL_IDS)  # raised "document keys" before T-0008
    mean, n = single_batch_eval("hash")
    assert got.n_tokens == n and got.mean_nll == pytest.approx(mean, abs=1e-12)


def test_evaluate_binds_the_microbatch_like_training_and_releases_it():
    runner, module = h.make_common_runner(DistEnv(), policy="hash", mb=2)
    seen = []

    def spy(_module, _args):
        mb = runner.current_microbatch
        assert mb is not None
        seen.append((mb.is_dummy, int(mb.loss_mask.sum()), list(mb.sample_ids), mb.n_tokens))

    handle = runner.adapter.logits_module().register_forward_pre_hook(spy)
    runner.evaluate(EVAL_IDS)
    handle.remove()
    assert runner.current_microbatch is None
    _, slots = runner._local_slots(EVAL_IDS)
    expect = [
        (mb.is_dummy, int(mb.loss_mask.sum()), list(mb.sample_ids), mb.n_tokens)
        for mb in runner._load_microbatches(slots)
        if mb.n_tokens > 0
    ]
    assert seen == expect and seen
    # evaluation counts nothing and changes no training state
    assert runner.stats.reduce(runner.env) == {} and module.exposure.sum() == 0
    assert runner.clock.successful_steps == 0


def test_evaluate_releases_the_microbatch_when_the_forward_fails():
    runner, _ = h.make_common_runner(DistEnv(), policy="hash", mb=2)

    def boom(_ids):
        raise RuntimeError("forward failed")

    runner._raw_fwd = boom  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="forward failed"):
        runner.evaluate(EVAL_IDS)
    assert runner.current_microbatch is None


def test_the_recipe_helper_still_refuses_a_hash_model_without_document_keys():
    from physopt.models.moe import build_moe

    adapter = build_moe("tiny", routing_policy="hash", dtype=torch.float64)
    src = h.make_source(G=8)
    cfg = ch.common_runner_config(microbatch_size=2, lr=3e-3, target_tokens=1000)
    runner = Runner(adapter, src, cfg, DistEnv())  # no recipe: no recorder, no keys
    with pytest.raises(ValueError, match="doc_key_fn"):
        ch.evaluate(runner, EVAL_IDS)


def test_a_zero_token_step_does_not_read_the_previous_attempts_check():
    """The check of an attempt that never reached it (no valid token) reads ``None``, not the last attempt's."""
    probe = h.make_source(G=8)
    probe.next_global_batch()
    empty = probe.next_global_batch()  # the second global batch has no valid token
    runner, module = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2, empty_ids=empty)
    first = runner.train_step()
    assert first.accepted and module.pop_attempt_check()["n_tokens"] == first.n_tokens
    zero = runner.train_step()
    assert not zero.accepted and zero.reason == "no_valid_tokens"
    assert module.pop_attempt_check() is None
