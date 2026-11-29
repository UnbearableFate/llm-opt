"""Test 4: the adapter around the vendored tfg model is faithful (logits, bias update, clipping, groups)."""

import copy

import moe_helpers as h
import pytest
import torch
from test_specs import ref_tiny_tier

from physopt.models.reference_moe import (
    ReferenceClipHook,
    build_reference,
    clip_units,
    partition_of,
    reference_param_groups,
    tfg,
)
from physopt.models.spec import model_mode
from physopt.recipes.reference_reproduction import (
    build_reference_runner,
    reference_runner_config,
)
from physopt.runtime.dist import DistEnv

pytestmark = h.requires_vendor

PARTITIONS = [
    "adamw",
    "muon",
    "muon_except_router",
    "muon_router",
    "momentum",
    "muon_attention_dense",
]


def vendor_twin(adapter, seed):
    """A pristine vendor ``LanguageModel`` with the adapter's weights: no pre-hooks (a ``deepcopy`` of the adapter's
    model would copy them, and tfg's own ``train_step`` relies on its ``training`` flags)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        twin = tfg().model.LanguageModel(h.VOCAB, adapter.tier, recompute=0, balance_loss=False)
    twin.load_state_dict(adapter.model.state_dict())
    assert not any(m._forward_pre_hooks for m in twin.modules())
    return twin


def batch_from(source, n=8):
    ids = source.next_global_batch()[:n]
    xs = [source.get(i) for i in ids]
    return torch.stack([x.input_ids for x in xs]), torch.stack([x.targets for x in xs])


def ref_runner(partition="adamw", G=8, mb=2, **kw):
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=0)
    cfg = reference_runner_config(
        microbatch_size=mb,
        lr=1e-3,
        target_tokens=10_000,
        nonfinite_policy="reject",
        warmup_fraction=0.0,
        min_lr_ratio=1.0,
    )
    return a, *build_reference_runner(
        a, h.make_source(G=G), cfg, DistEnv(), partition=partition, **kw
    )


def test_adapter_logits_equal_direct_tfg_forward_bitwise():
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=1)
    ids, _ = batch_from(h.make_source(G=4), 4)
    a.model.eval()
    with torch.no_grad():
        direct = a.model(ids)
        via = a.logits_module()(ids)
    assert torch.equal(direct, via)
    # also through the Runner's forward in TRAIN mode with the counting hooks bound
    runner = ref_runner()[1]
    runner.adapter.model.eval()
    with torch.no_grad():
        direct = runner.adapter.model(ids)
    runner.adapter.model.train()
    runner.current_microbatch = None
    with model_mode("train"), torch.no_grad():
        mine = runner._fwd(ids)
    assert torch.equal(direct, mine)


@pytest.mark.parametrize("multiplier", [1.0, 0.5])
def test_bias_update_equals_tfg_update_biases_bitwise(multiplier):
    a, runner, module, _ = ref_runner(balancer_multiplier=multiplier)
    twin = copy.deepcopy(a.model)
    g = torch.Generator().manual_seed(0)
    rate = tfg().model.BIAS_UPDATE_RATE * multiplier
    for _ in range(5):
        counts = torch.stack(
            [torch.randint(0, 40, (a.tier.num_experts,), generator=g) for _ in a.mixtures()]
        ).to(torch.float64)
        counts[0, 3] = counts[0].sum() / a.tier.num_experts  # an exactly-fair expert: sign(0) = 0
        module.on_commit(runner, None, counts)
        for (_, m), c in zip(
            twin.decoder.mixtures() and enumerate(twin.decoder.mixtures()), counts
        ):
            pass
        for i, m in enumerate(twin.decoder.mixtures()):
            m.expert_load.copy_(counts[i].to(torch.long))
            m.update_biases(rate)
        for (_, mine), theirs in zip(a.mixtures(), twin.decoder.mixtures()):
            assert torch.equal(mine.router_bias, theirs.router_bias)
    assert int(module.bias_updates) == 5


def test_bias_follows_global_counts_through_the_runner_and_only_when_committed():
    a, runner, module, _ = ref_runner(mb=1)
    twin = copy.deepcopy(a.model)
    res = runner.train_step()
    assert res.accepted
    # the vendor model run on the whole batch at once gives the same load, hence the same bias
    ids, _ = batch_from(h.make_source(G=8), 8)
    twin.train()
    with torch.no_grad():
        twin(ids)  # tfg's own training forward stores expert_load (all positions counted)
    # all 8 sequences, padding positions included in the vendor count -> compare through our own n_e instead
    for i, (_, m) in enumerate(a.mixtures()):
        load = module.exposure[i].to(torch.long)
        ref = torch.zeros(a.tier.num_experts)
        ref += torch.sign(load.sum() / a.tier.num_experts - load) * tfg().model.BIAS_UPDATE_RATE
        assert torch.equal(m.router_bias, ref.to(m.router_bias.dtype))
    # a rejected step moves nothing
    bias = [m.router_bias.clone() for _, m in a.mixtures()]
    with torch.no_grad():
        a.parameter("embed_tokens.weight")[:] = float("nan")
    assert runner.train_step().reason == "nonfinite"
    assert all(torch.equal(b, m.router_bias) for b, (_, m) in zip(bias, a.mixtures()))
    # a shadow step is rolled back (bias is a model buffer)
    with torch.no_grad():
        a.parameter("embed_tokens.weight")[:] = 0.01
    before = [m.router_bias.clone() for _, m in a.mixtures()]
    with runner.shadow():
        runner.train_step()
    assert all(torch.equal(b, m.router_bias) for b, (_, m) in zip(before, a.mixtures()))


@pytest.mark.parametrize("partition", PARTITIONS)
@pytest.mark.parametrize("router_mult", [1.0, 3.0])
def test_clip_units_equal_tfg_train_step_clipping_bitwise(partition, router_mult):
    """Per-optimizer clipping with active thresholds: the very ``clip_grad_norm_`` calls of tfg's train_step."""
    t = tfg()
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=2)
    ids, targets = batch_from(h.make_source(G=8), 8)
    # tfg side: its own optimizers for the partition, its own loss, its own clip call
    twin = copy.deepcopy(a.model)
    optimizers = t.optim.build(
        twin, partition, adamw_lr=1e-3, muon_lr=2e-3, router_lr_multiplier=router_mult
    )
    loss = torch.nn.functional.cross_entropy(twin(ids).flatten(0, 1), targets.flatten())
    loss.backward()
    # thresholds at half of each optimizer's own norm, so that every unit is really clipped
    clips = {
        kind: 0.5 * float(torch.nn.utils.clip_grad_norm_(t.optim.parameters(opt), 1e9))
        for kind, opt in optimizers.items()
    }
    theirs_norms = {
        kind: torch.nn.utils.clip_grad_norm_(t.optim.parameters(opt), clips[kind])
        for kind, opt in optimizers.items()
    }
    theirs = {n: p.grad.clone() for n, p in twin.named_parameters()}
    # our side: same weights, same loss, the clip hook
    a.model.eval()
    loss = torch.nn.functional.cross_entropy(a.model(ids).flatten(0, 1), targets.flatten())
    loss.backward()
    units = clip_units(
        a,
        partition,
        adamw_clip=clips.get("adamw", 1.0),
        muon_clip=clips.get("muon", clips.get("momentum", 1.0)),
    )
    hook = ReferenceClipHook(a, units)
    hook(None, None)
    assert {u.name for u in units} == set(optimizers)
    for kind, norm in theirs_norms.items():
        assert hook.last_norms[kind] == float(norm)
        assert float(norm) > clips[kind] > 0, (
            "threshold must be active for the test to mean anything"
        )
    for n, p in a.model.named_parameters():
        assert torch.equal(p.grad, theirs[n]), n


@pytest.mark.parametrize("partition", PARTITIONS)
def test_param_groups_equal_tfg_optimizer_groups(partition):
    t = tfg()
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=0)
    kw = {"adamw_lr": 1e-3, "muon_lr": 2e-3, "router_lr_multiplier": 3.0}
    specs = reference_param_groups(a, partition, **kw)
    names = [n for n, _ in a.model.named_parameters()]
    # tfg's optimizers are built on the adapter's own model so that parameter ids line up
    optimizers = t.optim.build(a.model, partition, **kw)
    by_id = {id(p): n for n, p in a.model.named_parameters()}
    theirs = sorted(
        # tfg's Momentum keeps no weight_decay in its groups: it always decays at optim.WEIGHT_DECAY (a constant)
        (
            tuple(sorted(by_id[id(p)] for p in g["params"])),
            g.get("weight_decay", t.optim.WEIGHT_DECAY),
            g["lr"],
            kind,
        )
        for kind, opt in optimizers.items()
        for g in opt.param_groups
    )
    mine = sorted(
        (tuple(sorted(g.params)), g.weight_decay, g.lr_scale * kw["adamw_lr"], g.extra["optimizer"])
        for g in specs
    )
    assert len(theirs) == len(mine)
    for (pa, wa, la, ka), (pb, wb, lb, kb) in zip(theirs, mine):
        assert pa == pb and wa == wb and ka == kb
        assert la == pytest.approx(lb, rel=1e-12)
    # exactly one group per parameter
    flat = [n for g in specs for n in g.params]
    assert sorted(flat) == sorted(names)
    # clip thresholds are the optimizer's; the unit is its optimizer
    assert {g.extra["clip_unit"] for g in specs} == set(optimizers)
    assert partition_of(partition)["router"] == next(
        g.extra["optimizer"] for g in specs if g.name.endswith("router")
    )


def test_end_to_end_one_step_matches_tfg_train_step_for_adamw_partition():
    """The real ``tfg.train.train_step`` against the Runner step: norms, clipped update, bias."""
    train, _ = h.import_tfg_train()
    t = tfg()
    seed = 5
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=seed)
    twin = vendor_twin(a, seed)
    src = h.make_source(G=8)
    ids, targets = batch_from(h.make_source(G=8), 8)
    # padded positions are masked in the Runner; compare on a batch without padding for an exact match
    src = h.make_source(G=8, min_valid_fraction=1.0)
    ids, targets = batch_from(h.make_source(G=8, min_valid_fraction=1.0), 8)
    optimizers = t.optim.build(twin, "adamw", adamw_lr=1e-3, muon_lr=1e-3)
    loss, norms = train.train_step(
        twin, optimizers, (ids, targets), factor=1.0, clip_norms={"adamw": 0.05}, balanced=True
    )

    cfg = reference_runner_config(
        microbatch_size=8,
        lr=1e-3,
        target_tokens=10_000,
        warmup_fraction=0.0,
        min_lr_ratio=1.0,
        nonfinite_policy="reject",
    )
    runner, _module, hook = build_reference_runner(a, src, cfg, DistEnv(), adamw_clip=0.05)
    res = runner.train_step()
    assert res.accepted and res.loss == pytest.approx(loss, rel=1e-6)
    assert hook.last_norms["adamw"] == pytest.approx(norms["adamw"], rel=1e-6)
    assert norms["adamw"] > 0.05  # the clip was active
    for (n, p), (_, q) in zip(a.model.named_parameters(), twin.named_parameters()):
        assert torch.allclose(p, q, atol=2e-7, rtol=0), n
    for (_, mine), theirs in zip(a.mixtures(), twin.decoder.mixtures()):
        assert torch.equal(mine.router_bias, theirs.router_bias)
        assert mine.router_bias.abs().sum() > 0


def test_end_to_end_pre_clip_norms_match_tfg_for_a_muon_partition():
    """Partition ``muon`` (two clip units): the Runner's pre-clip unit norms equal tfg's train_step norms."""
    train, _ = h.import_tfg_train()
    t = tfg()
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=7)
    twin = vendor_twin(a, 7)
    src = h.make_source(G=8, min_valid_fraction=1.0)
    ids, targets = batch_from(h.make_source(G=8, min_valid_fraction=1.0), 8)
    optimizers = t.optim.build(twin, "muon", adamw_lr=1e-3, muon_lr=1e-3)
    _, norms = train.train_step(
        twin,
        optimizers,
        (ids, targets),
        factor=1.0,
        clip_norms={"adamw": 0.05, "muon": 0.02},
        balanced=True,
    )
    cfg = reference_runner_config(
        microbatch_size=4,
        lr=1e-3,
        target_tokens=10_000,
        warmup_fraction=0.0,
        min_lr_ratio=1.0,
        nonfinite_policy="reject",
    )
    groups = reference_param_groups(a, "muon")
    stand_in = torch.optim.AdamW(  # the optimizer layer's optimizer is T-D's; any optimizer over the same groups
        [
            {
                "params": [a.parameter(n) for n in g.params],
                "weight_decay": g.weight_decay,
                "lr_scale": g.lr_scale,
                "group_name": g.name,
            }
            for g in groups
        ]
    )
    runner, module, hook = build_reference_runner(
        a,
        src,
        cfg,
        DistEnv(),
        partition="muon",
        optimizer=stand_in,
        adamw_clip=0.05,
        muon_clip=0.02,
    )
    res = runner.train_step()
    assert res.accepted
    assert set(hook.last_norms) == set(norms) == {"adamw", "muon"}
    for kind in norms:
        assert hook.last_norms[kind] == pytest.approx(norms[kind], rel=1e-5)
    assert module.metrics()["clip/muon/coef"] == pytest.approx(
        min(1.0, 0.02 / (norms["muon"] + 1e-6)), rel=1e-5
    )
    for (_, mine), theirs in zip(module.adapter.mixtures(), twin.decoder.mixtures()):
        assert torch.equal(mine.router_bias, theirs.router_bias)


def test_runner_clipping_is_off_and_config_is_validated():
    with pytest.raises(ValueError):
        reference_runner_config(clip_norm=1.0)
    _a, runner, _module, _hook = ref_runner()
    assert runner.config.clip_norm is None
    with pytest.raises(NotImplementedError):
        ref_runner(partition="muon")


def test_w2_reference_matches_w1():
    one = h.run_ranks(job_reference_train, 1, steps=3, mb=2)[0]
    two = h.run_ranks(job_reference_train, 2, steps=3, mb=2)
    assert two[0]["exposure"] == two[1]["exposure"] == one["exposure"]
    assert two[0]["bias"] == two[1]["bias"] == one["bias"]
    for r in two:
        assert (torch.tensor(r["params"]) - torch.tensor(one["params"])).abs().max().item() <= 5e-6


def job_reference_train(env, *, steps, mb):
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=0, device=env.device)
    cfg = reference_runner_config(
        microbatch_size=mb, lr=3e-3, target_tokens=10_000, nonfinite_policy="reject"
    )
    runner, module, _hook = build_reference_runner(a, h.make_source(G=8), cfg, env, adamw_clip=0.5)
    for _ in range(steps):
        assert runner.train_step().accepted
    return {
        "exposure": module.exposure.tolist(),
        "bias": [m.router_bias.tolist() for _, m in a.mixtures()],
        "params": h.flat_params(runner).tolist(),
    }


def test_telemetry_definitions_equal_tfg_telemetry():
    """Router entropy and load fractions of the low-cost telemetry are tfg ``telemetry.py``'s definitions."""
    import tfg.telemetry as tele

    a, runner, module, _ = ref_runner(mb=8)
    captured = {}
    for idx, (layer, m) in enumerate(a.mixtures()):
        m.router.register_forward_hook(
            lambda _m, _a, out, _l=layer: captured.__setitem__(_l, out.detach().clone())
        )
    res = runner.train_step()  # one microbatch of 8 sequences; padded positions are not counted
    n = res.n_tokens
    ids = h.make_source(G=8).next_global_batch()
    src = h.make_source(G=8)
    mask = torch.stack([src.get(i).loss_mask for i in ids]).reshape(-1) > 0
    assert int(mask.sum()) == n
    metrics = module.metrics()
    for layer, logits in captured.items():
        assert metrics[f"moe/L{layer}/router_entropy"] == pytest.approx(
            tele.router_entropy(logits[mask]), rel=1e-5
        )
        i = module.layers.index(layer)
        fractions = tele.load_fractions(module.exposure[i])
        assert metrics[f"moe/L{layer}/load_max_over_mean"] == pytest.approx(
            float(fractions.max() * a.tier.num_experts), rel=1e-6
        )
        assert metrics[f"moe/L{layer}/load_perplexity"] == pytest.approx(
            tele.usage_perplexity(fractions), rel=1e-5
        )


def test_muon_lr_is_its_own_knob():
    """tfg tunes Muon's rate apart from AdamW's (its RQ3 arms change Muon alone): ``muon_lr`` reaches ``lr_scale``."""
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=0)
    cfg = reference_runner_config(
        microbatch_size=2, lr=1e-3, target_tokens=10_000, nonfinite_policy="reject"
    )
    groups = reference_param_groups(a, "muon")
    stand_in = torch.optim.AdamW(
        [
            {
                "params": [a.parameter(n) for n in g.params],
                "weight_decay": g.weight_decay,
                "lr_scale": g.lr_scale,
                "group_name": g.name,
            }
            for g in groups
        ]
    )
    runner, _, _ = build_reference_runner(
        a,
        h.make_source(G=8),
        cfg,
        DistEnv(),
        partition="muon",
        optimizer=stand_in,
        muon_lr=4e-3,
        router_lr_multiplier=2.0,
    )
    scales = {g.name: g.lr_scale for g in runner.group_specs}
    assert scales["adamw/matrices"] == scales["adamw/vectors"] == 1.0
    assert scales["muon/matrices"] == pytest.approx(4.0)
    assert scales["muon/router"] == pytest.approx(8.0)  # router multiplier on top of Muon's rate


class _SeeGrads:
    """An extra module that records the gradient norm it sees in ``after_backward``."""

    name = "see_grads"

    def __init__(self):
        self.seen = []

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass

    def rank_state_dict(self):
        return {}

    def load_rank_state_dict(self, state):
        pass

    def after_backward(self, runner, ctx):
        grads = [p.grad for p in runner.adapter.params if p.grad is not None]
        self.seen.append(float(torch.nn.utils.get_total_norm(grads, 2.0)))

    def after_commit(self, runner, ctx):
        pass


def test_extra_modules_see_pre_clip_gradients_in_the_reference_recipe():
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=0)
    cfg = reference_runner_config(
        microbatch_size=2, lr=1e-3, target_tokens=10_000, nonfinite_policy="reject"
    )
    spy = _SeeGrads()
    runner, _module, hook = build_reference_runner(
        a, h.make_source(G=8), cfg, DistEnv(), adamw_clip=0.01, extra_modules=[spy]
    )
    assert [m.name for m in runner.modules] == ["moe_routing", "see_grads", "reference_clip"]
    res = runner.train_step()
    assert spy.seen[0] > 0.01 and spy.seen[0] == pytest.approx(hook.last_norms["adamw"], rel=1e-5)
    assert res.grad_norm == pytest.approx(0.01, rel=1e-3)  # what the Runner measures after the clip


def test_shadow_step_restores_reference_metrics_and_emits_nothing():
    events = []
    a = build_reference(ref_tiny_tier(), vocab_size=h.VOCAB, seed=0)
    cfg = reference_runner_config(
        microbatch_size=2, lr=3e-3, target_tokens=10_000, nonfinite_policy="reject"
    )
    runner, module, _ = build_reference_runner(
        a,
        h.make_source(G=8),
        cfg,
        DistEnv(),
        adamw_clip=0.05,
        event_sink=lambda n, p: events.append((n, p)),
    )
    runner.train_step()
    kept = module.metrics()
    n_events = len([n for n, _ in events if n == "moe_routing"])
    assert "moe/L1/bias_span" in kept and "clip/adamw/grad_norm" in kept
    with runner.shadow():
        runner.train_step()
        runner.train_step()
    assert module.metrics() == kept  # the rolled-back steps are not reported
    assert len([n for n, _ in events if n == "moe_routing"]) == n_events
    runner.train_step()
    assert [p["step"] for n, p in events if n == "moe_routing"] == [1, 2]
