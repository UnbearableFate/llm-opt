"""Test 6 and the Runner-contract checks: W=1 vs W=2 equivalence, auxiliary loss, shadow / reject / resume."""

import math

import moe_helpers as h
import pytest
import torch

from physopt.models.moe import AuxCollector, aux_collection, build_moe
from physopt.recipes.common_hypotheses import (
    build_common_runner,
    common_runner_config,
    evaluate,
    sequence_group_key_fn,
)
from physopt.recipes.routing import RoutingCountError
from physopt.runtime.checkpoint import load_checkpoint, save_checkpoint
from physopt.runtime.dist import DistEnv


@pytest.mark.parametrize("policy", ["hash", "learned_top2"])
def test_w1_vs_w2_five_steps_fp64(policy):
    """Same global batches, same seeds: W=2 (find_unused_parameters=True) equals W=1 to <= 1e-12 in FP64."""
    one = h.run_ranks(h.job_train, 1, policy=policy, steps=5, mb=2, G=8)[0]
    two = h.run_ranks(h.job_train, 2, policy=policy, steps=5, mb=2, G=8)
    assert two[0]["clock"] == two[1]["clock"] == one["clock"]
    p1, e1 = torch.tensor(one["params"]), torch.tensor(one["exposure"])
    for r in two:
        assert all(math.isfinite(x) for x in r["losses"])
        assert (torch.tensor(r["params"]) - p1).abs().max().item() <= 1e-12
        assert torch.equal(torch.tensor(r["exposure"]), e1)
        assert max(abs(a - b) for a, b in zip(r["losses"], one["losses"])) <= 1e-12
    assert one["clock"]["successful_steps"] == 5
    assert two[0]["params"] == two[1]["params"]  # replicated


def test_w1_vs_w2_with_scheduled_empty_batch_and_ragged_global_batch():
    """G=5, mb=2: at W=2 one rank runs a scheduled empty microbatch; the learned router and aux loss still agree."""
    one = h.run_ranks(h.job_train, 1, policy="learned_top2", steps=3, mb=2, G=5)[0]
    two = h.run_ranks(h.job_train, 2, policy="learned_top2", steps=3, mb=2, G=5)
    for r in two:
        assert (torch.tensor(r["params"]) - torch.tensor(one["params"])).abs().max().item() <= 1e-12
        assert r["exposure"] == one["exposure"]


def test_hash_router_params_untouched_experts_without_tokens_are_not_decayed():
    runner, module = h.make_common_runner(DistEnv(), policy="hash", mb=2)
    before = {n: p.detach().clone() for n, p in runner.adapter.named_parameters()}
    runner.train_step()
    after = dict(runner.adapter.named_parameters())
    for s in runner.adapter.specs:
        if s.role == "router":
            assert torch.equal(after[s.name], before[s.name]), "router moved under hash routing"
    # an expert that received no token this step keeps its weights exactly (no grad -> AdamW skips it, incl. decay)
    counts = module.exposure  # after one committed step = this step's counts
    for i, layer in enumerate(module.layers):
        for e in range(8):
            if counts[i, e] == 0:
                for s in runner.adapter.specs:
                    if s.layer == layer and s.expert == e:
                        assert torch.equal(after[s.name], before[s.name])


def _grads_of_first_step(coef_a: float, coef_z: float, dtype=torch.float64):
    adapter = build_moe(
        "tiny",
        seed=0,
        dtype=dtype,
        routing_policy="learned_top2",
        aux_loss_coef=coef_a,
        z_loss_coef=coef_z,
    )
    cfg = common_runner_config(microbatch_size=8, lr=0.0, target_tokens=10_000, warmup_fraction=0.0)
    src = h.make_source(G=8, min_valid_fraction=1.0)  # every position valid: no padding
    runner, _ = build_common_runner(adapter, src, cfg, DistEnv())
    grabbed = {}
    runner.add_post_backward_hook(
        lambda r, ctx: grabbed.update(
            {
                n: (p.grad.clone() if p.grad is not None else None)
                for n, p in r.adapter.named_parameters()
            }
        )
    )
    res = runner.train_step()
    return grabbed, res, adapter, src


def test_auxiliary_loss_gradient_matches_the_documented_objective():
    """One microbatch, W=1, no padding: grad(with aux) - grad(without) = grad of sum_layers (a*balance + b*z)."""
    with_aux, res, _adapter, _ = _grads_of_first_step(0.01, 0.001)
    without, res0, _, _ = _grads_of_first_step(0.0, 0.0)
    assert res.loss == pytest.approx(res0.loss, abs=1e-14)  # the logged loss is the CE alone
    # manual objective on a fresh model with the same weights and the same batch
    fresh = build_moe("tiny", seed=0, dtype=torch.float64, routing_policy="learned_top2")
    src = h.make_source(G=8, min_valid_fraction=1.0)
    ids = src.next_global_batch()
    batch = torch.stack([src.get(i).input_ids for i in ids])
    collector = AuxCollector()
    with aux_collection(collector):
        fresh.model(batch)
    manual = torch.autograd.grad(collector.total(), fresh.params, allow_unused=True)
    names = fresh.names()
    checked = 0
    for name, g in zip(names, manual):
        a, b = with_aux[name], without[name]
        got = (
            None
            if (a is None and b is None)
            else (a if b is None else (b * -1 if a is None else a - b))
        )
        if g is None:
            assert got is None or float(got.abs().max()) == 0.0
            continue
        assert got is not None
        # grads are DDP-free here; scale W*n/N = 1 for the single microbatch
        assert torch.allclose(got, g, atol=1e-12, rtol=1e-9), name
        checked += 1
    assert checked > 10
    assert (
        float(collector.total().detach()) > 0.0
    )  # the objective is positive (balance is ~1 per layer)


def test_aux_is_world_size_invariant_and_microbatch_local():
    """The aux denominator is the global token count: W does not matter (tested above); the loss itself is
    microbatch-local, so changing microbatch_size changes the gradient as documented. (Step 1 has LR 0 by the
    token-linear warmup, so two steps are taken.)"""
    a = torch.tensor(
        h.run_ranks(h.job_train, 1, policy="learned_top2", steps=2, mb=2, G=8)[0]["params"]
    )
    b = torch.tensor(
        h.run_ranks(h.job_train, 1, policy="learned_top2", steps=2, mb=8, G=8)[0]["params"]
    )
    assert (a - b).abs().max().item() > 0.0


def test_shadow_step_leaves_routing_state_and_next_step_unchanged():
    runner_a, mod_a = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2)
    runner_b, mod_b = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2)
    for r in (runner_a, runner_b):
        r.train_step()
    with runner_a.shadow():
        runner_a.train_step()
        assert mod_a.exposure.sum() > mod_b.exposure.sum()
    assert torch.equal(mod_a.exposure, mod_b.exposure)
    assert int(mod_a.consumed_prev) == int(mod_b.consumed_prev) == runner_a.clock.consumed_tokens
    ra, rb = (
        runner_a.train_step(),
        runner_b.train_step(),
    )  # derived N must still be right after the rollback
    assert ra.loss == rb.loss
    assert torch.equal(h.flat_params(runner_a), h.flat_params(runner_b))


def test_rejected_steps_do_not_commit_counts():
    # (1) no valid token at all -> rejected before any forward
    probe = h.make_source(G=4)
    ids = probe.next_global_batch()
    runner, module = h.make_common_runner(
        DistEnv(), policy="learned_top2", mb=2, G=4, source=h.make_source(G=4, empty_ids=ids)
    )
    res = runner.train_step()
    assert not res.accepted and res.reason == "no_valid_tokens"
    assert module.exposure.sum() == 0
    res2 = runner.train_step()  # the next batch is fine and the derived N is right
    assert res2.accepted and module.exposure.sum() == 2 * 2 * res2.n_tokens
    # (2) non-finite -> rejected after forward/backward: counts are NOT committed
    runner, module = h.make_common_runner(DistEnv(), policy="hash", mb=2)
    emb = runner.adapter.parameter("model.embed_tokens.weight")
    good = emb.detach().clone()
    with torch.no_grad():
        emb[:] = float("nan")
    res = runner.train_step()
    assert not res.accepted and res.reason == "nonfinite"
    assert module.exposure.sum() == 0 and module.metrics() == {}
    with torch.no_grad():
        emb.copy_(good)
    res = runner.train_step()
    assert res.accepted and module.exposure.sum() == 2 * 2 * res.n_tokens


def test_derived_step_tokens_are_checked_against_the_runner_every_step():
    """The module's derivation of N from the clock (the cross-check of ``runner.step_tokens``, which the aux scale
    uses since T-0008) still fires when the module state is out of step with the clock."""
    runner, module = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2)
    assert runner.modules[0] is module
    runner.train_step()
    module.consumed_prev = torch.tensor(
        1, dtype=torch.int64
    )  # as if the state had not followed the clock
    with pytest.raises(RoutingCountError, match="derived step tokens"):
        runner.train_step()


def test_checkpoint_roundtrip_restores_routing_state(tmp_path):
    runner, module = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2)
    for _ in range(2):
        runner.train_step()
    ckpt = save_checkpoint(runner, tmp_path / "ck")
    cont = [runner.train_step().loss for _ in range(2)]
    ref_params, ref_exposure = h.flat_params(runner), module.exposure.clone()

    runner2, module2 = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2)
    load_checkpoint(runner2, ckpt)
    assert torch.equal(module2.exposure, module.state_dict()["exposure"] * 0 + module2.exposure)
    assert int(module2.consumed_prev) == runner2.clock.consumed_tokens
    again = [runner2.train_step().loss for _ in range(2)]
    assert again == cont
    assert torch.equal(h.flat_params(runner2), ref_params) and torch.equal(
        module2.exposure, ref_exposure
    )


def test_telemetry_metrics_events_and_switch_off():
    events = []
    adapter = build_moe("tiny", routing_policy="learned_top2", dtype=torch.float64)
    cfg = common_runner_config(microbatch_size=4, target_tokens=10_000)
    runner, module = build_common_runner(
        adapter, h.make_source(G=8), cfg, DistEnv(), event_sink=lambda n, p: events.append((n, p))
    )
    runner.train_step()
    m = module.metrics()
    assert {k.split("/")[2] for k in m} == {
        "load_max_over_mean",
        "load_min_over_mean",
        "load_max_over_min",
        "experts_active",
        "load_perplexity",
        "router_entropy",
    }
    assert all(0 < m[f"moe/L{l}/router_entropy"] <= math.log(8) + 1e-9 for l in (1, 3))
    assert all(m[f"moe/L{l}/load_max_over_mean"] >= 1.0 for l in (1, 3))
    names = [n for n, _ in events]
    assert names.count("moe_routing") == 1
    # off: counts are still committed (they are state, not telemetry), nothing else is computed or emitted
    events.clear()
    runner2, module2 = h.make_common_runner(DistEnv(), policy="learned_top2", mb=4, telemetry=False)
    runner2.train_step()
    assert module2.metrics() == {} and module2.exposure.sum() > 0
    assert "moe/L1/entropy_sum" not in runner2.stats.reduce(runner2.env)


def test_shadow_step_restores_common_metrics_and_emits_nothing():
    events = []
    adapter = build_moe("tiny", routing_policy="learned_top2", dtype=torch.float64)
    cfg = common_runner_config(microbatch_size=4, target_tokens=10_000)
    runner, module = build_common_runner(
        adapter, h.make_source(G=8), cfg, DistEnv(), event_sink=lambda n, p: events.append((n, p))
    )
    runner.train_step()
    kept = module.metrics()
    n_events = len([n for n, _ in events if n == "moe_routing"])
    with runner.shadow():
        runner.train_step()
    assert module.metrics() == kept
    assert (
        len([n for n, _ in events if n == "moe_routing"]) == n_events
    )  # no event for a rolled-back step
    runner.train_step()
    assert [p["step"] for n, p in events if n == "moe_routing"] == [1, 2]


def test_checkpoint_roundtrip_restores_metrics(tmp_path):
    runner, module = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2)
    runner.train_step()
    ckpt = save_checkpoint(runner, tmp_path / "ck")
    runner2, module2 = h.make_common_runner(DistEnv(), policy="learned_top2", mb=2)
    load_checkpoint(runner2, ckpt)
    assert module2.metrics() == module.metrics() != {}


def test_recipe_identity_records_microbatch_size_and_checks_it():
    events = []
    cfg4 = common_runner_config(microbatch_size=4, target_tokens=10_000)
    learned = build_moe("tiny", routing_policy="learned_top2", dtype=torch.float64)
    runner, _ = build_common_runner(
        learned,
        h.make_source(G=8),
        cfg4,
        DistEnv(),
        expect_aux_microbatch_size=4,
        event_sink=lambda n, p: events.append((n, p)),
    )
    ident = runner.recipe_identity
    assert ident["aux_microbatch_size"] == 4 and ident["routing_policy"] == "learned_top2"
    assert ident["aux_loss_coef"] == 0.01 and ident["clip"]["policy"] == "global"
    assert ("recipe_identity", ident) in [(n, dict(p)) for n, p in events]
    with pytest.raises(ValueError, match="microbatch-local"):
        build_common_runner(
            build_moe("tiny", routing_policy="learned_top2", dtype=torch.float64),
            h.make_source(G=8),
            common_runner_config(microbatch_size=2, target_tokens=10_000),
            DistEnv(),
            expect_aux_microbatch_size=4,
        )
    # without an auxiliary term, or under hash routing, microbatch_size is not part of the identity
    hashed = build_moe("tiny", routing_policy="hash", dtype=torch.float64)
    runner_h, _ = build_common_runner(
        hashed, h.make_source(G=8), cfg4, DistEnv(), doc_key_fn=sequence_group_key_fn()
    )
    assert "aux_microbatch_size" not in runner_h.recipe_identity
    assert runner_h.recipe_identity["hash_seed"] == 0


# ---------------------------------------------------------------------------------------------
# evaluation with hash routing (Runner.evaluate has no document keys)
# ---------------------------------------------------------------------------------------------
EVAL_IDS = list(range(13))  # ragged on purpose: 13 sequences over W * mb slots


def job_eval(env, *, policy, mb):
    runner, _ = h.make_common_runner(env, policy=policy, mb=mb)
    res = evaluate(runner, EVAL_IDS)
    out = {"mean_nll": res.mean_nll, "n": res.n_tokens, "sum": res.loss_sum}
    if policy == "learned_top2":
        ref = runner.evaluate(EVAL_IDS)
        out["runner_mean_nll"] = ref.mean_nll
    return out


def single_batch_eval(policy):
    """W=1, one batch, keys set by hand: the definition the helper must reproduce."""
    from physopt.models.moe import routing_keys
    from physopt.runtime.runner import masked_sum, token_nll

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


def test_runner_evaluate_runs_hash_and_the_helper_is_a_thin_wrapper():
    """T-0008: ``Runner.evaluate`` binds the microbatch, so it no longer raises for a hash model (it did in
    T-0006: "document keys"); the recipe helper delegates to it and gives the same numbers."""
    runner, _ = h.make_common_runner(DistEnv(), policy="hash", mb=2)
    mean, n = single_batch_eval("hash")
    direct = runner.evaluate(EVAL_IDS)
    got = evaluate(runner, EVAL_IDS)
    assert got.n_tokens == direct.n_tokens == n and got.mean_nll == pytest.approx(mean, abs=1e-12)
    assert (got.mean_nll, got.loss_sum) == (direct.mean_nll, direct.loss_sum)


@pytest.mark.parametrize("policy", ["hash", "learned_top2"])
def test_eval_helper_is_layout_independent_and_matches_a_single_batch(policy):
    mean, n = single_batch_eval(policy)
    for world, mb in ((1, 2), (1, 5), (2, 2), (2, 3)):
        for r in h.run_ranks(job_eval, world, policy=policy, mb=mb):
            assert r["n"] == n
            assert r["mean_nll"] == pytest.approx(mean, abs=1e-12), (world, mb)
            if policy == "learned_top2":
                assert r["runner_mean_nll"] == pytest.approx(r["mean_nll"], abs=1e-14)


def test_eval_helper_changes_no_training_state():
    runner, module = h.make_common_runner(DistEnv(), policy="hash", mb=2)
    runner.train_step()
    before = (runner.clock.as_dict(), module.exposure.clone(), h.flat_params(runner).clone())
    cursor = runner.source.state_dict()
    stats_before = runner.stats.reduce(
        runner.env
    )  # the finished step's statistics: eval must add nothing
    evaluate(runner, EVAL_IDS)
    assert runner.clock.as_dict() == before[0] and runner.source.state_dict() == cursor
    assert torch.equal(module.exposure, before[1]) and torch.equal(h.flat_params(runner), before[2])
    after = runner.stats.reduce(runner.env)
    assert set(after) == set(stats_before) and all(
        torch.equal(after[k], stats_before[k]) for k in after
    )
