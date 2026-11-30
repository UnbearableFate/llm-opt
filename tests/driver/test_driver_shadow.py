"""Shadow steps on a driver-assembled Runner: parameters, buffers, optimizer state (replicated and owner-private),
MoE module state, clocks, data cursor and RNG come back exactly, and the run continues as if the trial never
happened. Built through ``physopt.experiments.assemble``, i.e. the exact objects ``physopt run`` trains."""

from __future__ import annotations

import os

import driver_helpers as dh
import moe_helpers as h
import numpy as np
import pytest
import torch

from physopt.experiments import assemble, driver
from physopt.experiments import models as model_registry
from physopt.experiments.runspec import load_runspec


def assembled(env, config, overrides=()):
    os.chdir(dh.REPO)  # the configs name the data manifest relative to the repository root
    spec = load_runspec(dh.REPO / dh.cfg(config), list(overrides))
    info = model_registry.model_info(spec.model.name)
    adapter = assemble.build_adapter(spec, seed=spec.experiment.seed, device=env.device)
    source = driver.SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    optimizer = assemble.build_optimizer_for(spec, adapter, env)
    return assemble.build_runner(spec, env, adapter, source, optimizer, driver.runner_config(spec))


def same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, np.ndarray):  # the captured numpy RNG state
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(same(x, y) for x, y in zip(a, b, strict=True))
        )
    return a == b


def job_shadow(env, *, config, overrides):
    a = assembled(env, config, overrides).runner
    b = assembled(env, config, overrides).runner
    for _ in range(2):
        a.train_step()
        b.train_step()
    before = a._snapshot()
    with a.shadow():
        for _ in range(2):
            assert a.train_step().accepted
        assert a.clock.shadow_steps == 0  # counted on exit
    after = a._snapshot()
    # every part of the state is back; the clock keeps exactly one thing of the trial: ``shadow_steps``
    differing = [k for k in before if k != "clock" and not same(before[k], after[k])]
    differing += [
        f"clock.{k}"
        for k in before["clock"]
        if k != "shadow_steps" and before["clock"][k] != after["clock"][k]
    ]
    restored = not differing
    shadow_steps = a.clock.shadow_steps
    a.train_step()
    b.train_step()  # the same step without the trial in between
    cont = same(a._snapshot()["params"], b._snapshot()["params"]) and same(
        a._snapshot()["optimizer"], b._snapshot()["optimizer"]
    )
    modules = same(a._snapshot()["modules"], b._snapshot()["modules"])
    return {
        "restored": restored,
        "shadow_steps": shadow_steps,
        "continues": cont,
        "modules": modules,
    }


CASES = [
    ("cpu_moe_tiny32k_hash_muon_eo_stock", ()),
    ("cpu_moe_tiny32k_top2_adamw_torch", ()),
    ("cpu_ref_tiny_muon_eo_stock", ()),
]


@pytest.mark.parametrize(("config", "overrides"), CASES)
def test_shadow_restores_everything_on_one_rank(config, overrides):
    (out,) = h.run_ranks(job_shadow, 1, config=config, overrides=overrides)
    assert out["restored"], f"shadow exit did not restore: {out['differing']}"
    assert out["shadow_steps"] == 2
    assert out["continues"] and out["modules"], (
        "the run after a shadow differs from the run without it"
    )


def test_shadow_restores_owner_private_state_on_two_ranks():
    outs = h.run_ranks(
        job_shadow,
        2,
        config="cpu_moe_tiny32k_hash_muon_eo_stock",
        overrides=("runtime.backend=ddp",),
    )
    assert all(o["restored"] and o["continues"] and o["modules"] for o in outs), [
        o["differing"] for o in outs
    ]
    assert all(o["shadow_steps"] == 2 for o in outs)


SYNTHETIC_TOP2 = (
    "model.name=moe_tiny",
    "data.kind=synthetic",
    "data.manifest=null",
)  # variable loss masks: every step has its own N


def job_shadow_check(env):
    """The step check kept for the evidence rows describes the last *committed* step, never a shadow trial."""
    asm = assembled(env, "cpu_moe_tiny32k_top2_adamw_torch", SYNTHETIC_TOP2)
    runner, routing = asm.runner, asm.routing
    runner.train_step()
    before = dict(routing.last_check)
    with runner.shadow():
        trial = runner.train_step()
        inside = dict(routing.last_check)  # the trial committed inside the shadow: its own check
    after = dict(routing.last_check)
    return {
        "before_n": before["n_tokens"],
        "trial_n": trial.n_tokens,
        "inside_n": inside["n_tokens"],
        "restored": after == before,
        "sums_ok": before["layer_sums"] == [2.0 * before["n_tokens"]] * 2,
    }


def test_the_routing_check_of_a_shadow_step_does_not_leak_out():
    (out,) = h.run_ranks(job_shadow_check, 1)
    assert (
        out["trial_n"] == out["inside_n"] != out["before_n"]
    )  # the trial differs from the real step
    assert out["restored"] and out["sums_ok"]


def job_attempt_scope(env, *, ckpt_dir):
    """``pop_attempt_check``: consume-once, discarded by a shadow exit and by a checkpoint load."""
    from physopt.runtime.checkpoint import load_checkpoint, save_checkpoint

    asm = assembled(env, "cpu_moe_tiny32k_top2_adamw_torch", SYNTHETIC_TOP2)
    runner, routing = asm.runner, asm.routing
    out = {"fresh": routing.pop_attempt_check()}
    real = runner.train_step()
    first = routing.pop_attempt_check()
    out["real"] = (first or {}).get("n_tokens") == real.n_tokens
    out["consumed"] = routing.pop_attempt_check()
    # a real step, left unread, then a shadow trial: the exit restores the state and drops the unread check
    real2 = runner.train_step()
    with runner.shadow():
        trial = runner.train_step()
    out["after_shadow"] = routing.pop_attempt_check()
    out["last_is_real"] = routing.last_check["n_tokens"] == real2.n_tokens != trial.n_tokens
    # a checkpoint load into the used Runner drops an unread attempt as well and restores the committed check
    ckpt = save_checkpoint(runner, ckpt_dir)
    saved = dict(routing.last_check)
    runner.train_step()  # leaves an unread attempt (and moves last_check on)
    load_checkpoint(runner, ckpt)
    out["after_load"] = routing.pop_attempt_check()
    out["load_restores_last_check"] = routing.last_check == saved
    return out


def test_the_attempt_check_is_scoped_to_its_attempt(tmp_path):
    (out,) = h.run_ranks(job_attempt_scope, 1, ckpt_dir=str(tmp_path / "ck"))
    assert out["fresh"] is None and out["real"] and out["consumed"] is None
    assert out["after_shadow"] is None and out["last_is_real"]
    assert out["after_load"] is None and out["load_restores_last_check"]
