"""A finished arm must not keep its Runner (parameters + optimizer state) alive for the rest of the
grid: on an L4 the arms of one fork run in one process and every retained Runner costs ~0.5 GB."""

from __future__ import annotations

import dataclasses
import gc
import warnings
import weakref

import torch

from physopt.experiments.h07_p1.arms import BasisFiles, build_arms
from physopt.experiments.h07_p1.evaluation import DevSource
from physopt.experiments.p1_forks import ForkPair, run_fork_grid


def test_finished_arms_do_not_retain_their_runner(replayed, tmp_path):
    cfg = replayed["cfg"]
    dev = DevSource.open(replayed["manifest"], sequence_length=8, limit=4)
    arms, cleanup = build_arms(
        cfg,
        bases=BasisFiles(replayed["replay"]),
        dev=dev,
        eval_dir=tmp_path / "eval",
        arm_names=("full", "proj2", "comp2", "fresh2"),
        horizon=2,
        eval_steps=(2,),
    )
    refs: list[weakref.ref] = []
    live_at_start: list[int] = []

    def live_bytes() -> int:  # tensors the garbage collector can see, parameters included
        gc.collect()
        seen, total = set(), 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # isinstance probes of deprecated module aliases
            objects = [o for o in gc.get_objects() if isinstance(o, torch.Tensor)]
        for obj in objects:
            if obj.numel() >= 256:
                key = (obj.device, obj.untyped_storage().data_ptr())
                if key not in seen:
                    seen.add(key)
                    total += obj.untyped_storage().nbytes()
        return total

    def watched(arm):
        original = arm.setup

        def setup(ctx):
            refs.append(weakref.ref(ctx.runner))
            # the new arm's runner is built, its own tensors are not yet: what is left is the past
            live_at_start.append(live_bytes())
            return original(ctx)

        return dataclasses.replace(arm, setup=setup)

    report = run_fork_grid(
        [ForkPair(replayed["fork"])],
        [watched(a) for a in arms],
        root=tmp_path / "grid",
        ledger=replayed["ledger"],
        env=replayed["env"],
    )
    assert report["ok"] and len(refs) == 4
    print("live tensor bytes at each arm's start:", live_at_start)
    # arm k+1 starts with the same live tensors as arm k did: nothing accumulates between arms
    assert max(live_at_start) - min(live_at_start) <= 0.01 * min(live_at_start), live_at_start
    gc.collect()
    alive_before_cleanup = sum(r() is not None for r in refs)
    cleanup()
    gc.collect()
    alive_after_cleanup = sum(r() is not None for r in refs)
    assert alive_after_cleanup == 0
    # every arm freed its own tensors when it finished, not only at the grid's end
    assert alive_before_cleanup == 0, f"{alive_before_cleanup} of {len(refs)} runners still alive"


def test_the_previous_arms_runner_is_gone_once_the_next_arm_has_set_up(replayed, tmp_path):
    """No ``gc.collect()`` by the test: a Runner sits in reference cycles, so left to the collector's
    own schedule it would still hold ~0.67 GB of parameters and optimizer state (Dense42M) while the
    next arm runs; arm setup collects it."""
    cfg = replayed["cfg"]
    dev = DevSource.open(replayed["manifest"], sequence_length=8, limit=4)
    arms, cleanup = build_arms(
        cfg,
        bases=BasisFiles(replayed["replay"]),
        dev=dev,
        eval_dir=tmp_path / "eval",
        arm_names=("full", "proj2", "comp2", "fresh2"),
        horizon=2,
        eval_steps=(2,),
    )
    refs: list[weakref.ref] = []
    previous_alive: list[bool] = []

    def watched(arm):
        original = arm.setup

        def setup(ctx):
            result = original(ctx)
            if refs:
                previous_alive.append(refs[-1]() is not None)
            refs.append(weakref.ref(ctx.runner))
            return result

        return dataclasses.replace(arm, setup=setup)

    gc.disable()  # make the collector's own schedule irrelevant: only an explicit collect frees cycles
    try:
        report = run_fork_grid(
            [ForkPair(replayed["fork"])],
            [watched(a) for a in arms],
            root=tmp_path / "grid",
            ledger=replayed["ledger"],
            env=replayed["env"],
        )
    finally:
        gc.enable()
        cleanup()
    assert report["ok"] and len(previous_alive) == 3
    assert not any(previous_alive), previous_alive
