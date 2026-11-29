"""Helpers shared by the runtime tests: tiny-model Runner factories and a multi-rank launcher.

``run_ranks(fn, world, **kwargs)`` runs ``fn(env, **kwargs)`` on ``world`` gloo CPU ranks (spawned
processes, file rendezvous) and returns the list of per-rank results. ``fn`` must be a module-level
function of this module (importable from the spawned child) returning something picklable.
"""

from __future__ import annotations

import queue
import tempfile
import time
import traceback
from typing import Any

import torch
import torch.multiprocessing as mp

from physopt.models.dense import build_dense
from physopt.runtime.checkpoint import tensor_digest
from physopt.runtime.data import SyntheticSource
from physopt.runtime.dist import DistEnv, RankZeroError, decide_on_rank0, init_dist
from physopt.runtime.runner import Runner, RunnerConfig

VOCAB = 512
SEQ = 16


def make_source(*, G=8, num_sequences=96, seed=3, empty_ids=(), min_valid_fraction=0.25):
    return SyntheticSource(
        vocab_size=VOCAB,
        sequence_length=SEQ,
        global_batch_sequences=G,
        num_sequences=num_sequences,
        seed=seed,
        empty_ids=empty_ids,
        min_valid_fraction=min_valid_fraction,
    )


def make_runner(
    env: DistEnv,
    *,
    dtype=torch.float32,
    model_seed=0,
    G=8,
    mb=2,
    source=None,
    num_sequences=96,
    target_tokens=10_000,
    **cfg_kwargs: Any,
) -> Runner:
    adapter = build_dense("tiny", seed=model_seed, dtype=dtype, device=env.device)
    cfg = RunnerConfig(
        microbatch_size=mb,
        lr=3e-3,
        target_tokens=target_tokens,
        nonfinite_policy=cfg_kwargs.pop("nonfinite_policy", "reject"),
        **cfg_kwargs,
    )
    return Runner(adapter, source or make_source(G=G, num_sequences=num_sequences), cfg, env)


def state_digests(runner: Runner) -> dict[str, Any]:
    """Everything that must come back bit-exact: parameters, optimizer state (values + dtypes),
    counters, data cursor."""
    out: dict[str, Any] = {}
    for n, p in runner.adapter.named_parameters():
        out[f"param/{n}"] = (str(p.dtype), tensor_digest(p))
    st = runner.optimizer.state_dict()["state"]
    names = runner.adapter.names()
    for idx, entry in st.items():
        for k, v in entry.items():
            out[f"opt/{names[idx]}/{k}"] = (str(v.dtype), tensor_digest(v))
    out["clock"] = runner.clock.as_dict()
    out["cursor"] = runner.source.state_dict()
    return out


# ---------------------------------------------------------------------------------------------
# multi-rank launcher
# ---------------------------------------------------------------------------------------------
def _entry(fn_name: str, rank: int, world: int, rdzv: str, kwargs: dict, q) -> None:
    try:
        env = (
            init_dist(
                "cpu",
                environ={"RANK": str(rank), "WORLD_SIZE": str(world), "LOCAL_RANK": "0"},
                init_method=f"file://{rdzv}",
                timeout_s=120,
            )
            if world > 1
            else DistEnv()
        )
        try:
            result = globals()[fn_name](env, **kwargs)
        finally:
            env.close()
        q.put((rank, "ok", result))
    except BaseException:  # noqa: BLE001 - report to the parent instead of hanging it
        q.put((rank, "err", traceback.format_exc()))


def run_ranks(
    fn, world: int, *, spawn: bool | None = None, timeout: float = 300, **kwargs
) -> list[Any]:
    """Run ``fn(env, **kwargs)`` on ``world`` ranks; returns results ordered by rank.

    ``world == 1`` runs in this process unless ``spawn=True`` (a fresh process, e.g. to resume).
    """
    name = fn.__name__
    if world == 1 and not spawn:
        return [fn(DistEnv(), **kwargs)]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    results: dict[int, Any] = {}
    with tempfile.TemporaryDirectory() as d:
        procs = [
            ctx.Process(target=_entry, args=(name, r, world, f"{d}/rdzv", kwargs, q))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.time() + timeout
        try:
            while len(results) < world:
                try:
                    rank, status, payload = q.get(timeout=max(0.1, deadline - time.time()))
                except queue.Empty:
                    raise TimeoutError(
                        f"ranks {sorted(set(range(world)) - set(results))} timed out"
                    )
                if status == "err":
                    raise RuntimeError(f"rank {rank} failed:\n{payload}")
                results[rank] = payload
        finally:
            for p in procs:
                p.join(timeout=20)
                if p.is_alive():
                    p.terminate()
                    p.join()
    return [results[r] for r in range(world)]


def job_ddp_probe(env: DistEnv, steps: int = 3) -> dict[str, Any]:
    runner = make_runner(env, mb=2)
    for _ in range(steps):
        res = runner.train_step()
    return {
        "loss": res.loss,
        "ddp": runner.ddp is not None,
        "digest": state_digests(runner)["clock"],
    }


def job_decide(env):
    calls = []

    def compute():
        calls.append(env.rank)
        return {"value": 7, "computed_on": env.rank}

    ok = decide_on_rank0(compute, env)

    def failing():
        raise ValueError("rank 0 says no")

    try:
        decide_on_rank0(failing, env)
        failure = None
    except RankZeroError as exc:
        failure = str(exc)
    # the collective path is still intact afterwards
    total = env.sum_int(env.rank + 1)
    flag = env.any_flag(env.rank == 1)
    all_ = env.all_flag(env.rank == 1)
    return {
        "ok": ok,
        "calls": calls,
        "failure": failure,
        "total": total,
        "any": flag,
        "all": all_,
        "mesh": None if env.mesh is None else tuple(env.mesh.mesh_dim_names),
    }


# ---------------------------------------------------------------------------------------------
# accumulation equivalence
# ---------------------------------------------------------------------------------------------
ACCUM_CONFIGS = [
    # (global batch sequences, microbatch size, slot index forced to have an all-zero loss mask)
    (8, 8, None),
    (8, 4, 1),
    (8, 2, 1),
    (8, 1, 1),
    (5, 2, None),  # ragged: at W=2 the last slot has no sample at all -> scheduled empty batch
    (5, 1, 2),
]


def job_accum_suite(env: DistEnv, dtype_name: str = "float64") -> list[dict[str, Any]]:
    from physopt.runtime.data import collate
    from physopt.runtime.runner import masked_sum, token_nll

    dtype = getattr(torch, dtype_name)
    out = []
    for G, mb, empty_slot in ACCUM_CONFIGS:
        ids = make_source(G=G).next_global_batch()
        empty = () if empty_slot is None else ids[empty_slot * mb : (empty_slot + 1) * mb]
        source = make_source(G=G, empty_ids=empty)
        runner = make_runner(env, dtype=dtype, mb=mb, source=source, clip_norm=None)
        seen: dict[str, Any] = {}

        def hook(r, ctx, seen=seen):
            seen["grads"] = {n: p.grad.detach().clone() for n, p in r.adapter.named_parameters()}
            seen["N"], seen["S"] = ctx.n_tokens, ctx.loss_sum
            seen["local_tokens"] = [m.n_tokens for m in ctx.microbatches]

        runner.add_post_backward_hook(hook)

        # reference: one process, one full batch, mean over every valid token
        ref = build_dense("tiny", seed=0, dtype=dtype)
        ref.model.train()
        batch = collate([source.get(i) for i in ids], SEQ)
        S_ref = masked_sum(
            token_nll(ref.logits_module()(batch.input_ids), batch.targets), batch.loss_mask
        )
        (S_ref / batch.n_tokens).backward()

        result = runner.train_step()
        ref_norm = float(torch.sqrt(sum((q.grad.norm() ** 2) for q in ref.params)))
        rels = {}
        for n, p in ref.named_parameters():
            g = seen["grads"][n]
            rels[n] = float((g - p.grad).norm() / p.grad.norm())
        worst = max(rels, key=rels.get)
        out.append(
            {
                "G": G,
                "mb": mb,
                "M": result.microbatches,
                "max_rel": rels[worst],
                "worst": worst,
                "N": seen["N"],
                "N_ref": batch.n_tokens,
                "S": seen["S"],
                "S_ref": float(S_ref.detach()),
                "local_tokens": seen["local_tokens"],
                "dummy": runner.cost.dummy_microbatches,
                "accepted": result.accepted,
                "norm_rel": abs(result.grad_norm - ref_norm) / ref_norm,
            }
        )
    return out


# ---------------------------------------------------------------------------------------------
# clock invariants
# ---------------------------------------------------------------------------------------------
def _same_ignoring(
    a: dict[str, Any], b: dict[str, Any], skip_clock: tuple[str, ...] = ()
) -> list[str]:
    """Keys whose digest differs between two ``state_digests`` (clock compared field by field)."""
    diff = []
    for k in sorted(set(a) | set(b)):
        if k == "clock":
            for f in a["clock"]:
                if f not in skip_clock and a["clock"][f] != b["clock"][f]:
                    diff.append(f"clock.{f}")
        elif a.get(k) != b.get(k):
            diff.append(k)
    return diff


def job_reject_and_empty(env: DistEnv) -> dict[str, Any]:
    """A non-finite gradient seen by ONE rank only is rejected by all; N == 0 is rejected by all."""
    runner = make_runner(env, mb=2, nonfinite_policy="reject")
    calls = {"n": 0}

    def hook(r, ctx):
        calls["n"] += 1
        if calls["n"] == 3 and env.rank == env.world_size - 1:
            r.adapter.params[0].grad.view(-1)[0] = float("nan")  # only this rank is poisoned

    runner.add_post_backward_hook(hook)
    steps = []
    for _ in range(5):
        before = state_digests(runner)
        res = runner.train_step()
        after = state_digests(runner)
        steps.append(
            {
                "accepted": res.accepted,
                "reason": res.reason,
                "lr": res.lr,
                "n": res.n_tokens,
                "changed": _same_ignoring(before, after),
                "lr_after": runner.lr,
                "clock": runner.clock.as_dict(),
            }
        )
    out = {"steps": steps, "schedule": runner.schedule}

    # N == 0: every sample of the first global batch is fully masked
    probe_ids = make_source(G=8).next_global_batch()
    runner2 = make_runner(env, mb=2, source=make_source(G=8, empty_ids=probe_ids))
    before = state_digests(runner2)
    res = runner2.train_step()
    out["empty"] = {
        "accepted": res.accepted,
        "reason": res.reason,
        "changed": _same_ignoring(before, state_digests(runner2)),
        "clock": runner2.clock.as_dict(),
        "opt_state_entries": len(runner2.optimizer.state_dict()["state"]),
    }
    nxt = runner2.train_step()
    out["empty_then_next"] = {"accepted": nxt.accepted, "lr": nxt.lr}

    # fail_run policy: all ranks raise
    runner3 = make_runner(env, mb=2, nonfinite_policy="fail_run")
    runner3.add_post_backward_hook(
        lambda r, ctx: (
            r.adapter.params[0].grad.view(-1).__setitem__(0, float("nan"))
            if env.rank == 0
            else None
        )
    )
    try:
        runner3.train_step()
        out["fail_run"] = None
    except Exception as exc:  # noqa: BLE001
        out["fail_run"] = type(exc).__name__
    return out


def job_shadow(env: DistEnv) -> dict[str, Any]:
    import random

    import numpy as np

    from physopt.runtime.clock import capture_rng, rng_digests

    a, b = make_runner(env, mb=2), make_runner(env, mb=2)

    def consume_rng(
        r, ctx
    ):  # what a probe would do: draw from every generator, only inside shadow()
        if ctx.shadow:
            torch.rand(3)
            np.random.rand(3)
            random.random()

    a.add_post_backward_hook(consume_rng)
    out: dict[str, Any] = {}
    # (1) before the very first step: nothing in the optimizer yet
    d0, rng0 = state_digests(a), rng_digests(capture_rng(env.device))
    with a.shadow():
        a.train_step()
        out["inside_changed_params"] = _same_ignoring(d0, state_digests(a)) != []
        out["inside_has_opt_state"] = len(a.optimizer.state_dict()["state"]) > 0
    out["first_restored"] = _same_ignoring(d0, state_digests(a), skip_clock=("shadow_steps",))
    out["rng_first_restored"] = rng0 == rng_digests(capture_rng(env.device))
    for _ in range(3):
        a.train_step()
        b.train_step()
    # (2) with warm optimizer state, two trial steps inside one shadow
    d1, rng1 = state_digests(a), rng_digests(capture_rng(env.device))
    with a.shadow():
        a.train_step()
        a.train_step()
        out["inside_clock"] = a.clock.as_dict()
    out["second_restored"] = _same_ignoring(d1, state_digests(a), skip_clock=("shadow_steps",))
    out["rng_second_restored"] = rng1 == rng_digests(capture_rng(env.device))
    out["shadow_steps"] = a.clock.shadow_steps
    out["cost"] = {
        "shadow_tokens": a.cost.shadow_tokens,
        "shadow_microbatches": a.cost.shadow_microbatches,
        "forward_passes": a.cost.forward_passes,
    }
    # (3) the run continues exactly as if the shadow never happened
    for _ in range(3):
        a.train_step()
        b.train_step()
    out["continues_identically"] = _same_ignoring(
        state_digests(a), state_digests(b), skip_clock=("shadow_steps",)
    )
    # nesting is refused
    try:
        with a.shadow(), a.shadow():
            pass
    except RuntimeError:
        out["nested_refused"] = True
    return out


def job_macro(env: DistEnv) -> dict[str, Any]:
    runner = make_runner(env, mb=2)
    for _ in range(3):
        runner.train_step()
    before = state_digests(runner)
    lr_before = runner.lr
    g = torch.Generator().manual_seed(11)
    delta = {
        n: 1e-3 * torch.randn(p.shape, generator=g) for n, p in runner.adapter.named_parameters()
    }
    expected = {n: p.detach().clone() + delta[n] for n, p in runner.adapter.named_parameters()}
    ok = runner.commit_macro_step(delta)
    after = state_digests(runner)
    out: dict[str, Any] = {
        "accepted": ok,
        "changed": _same_ignoring(before, after),
        "params_exact": all(
            torch.equal(p, expected[n]) for n, p in runner.adapter.named_parameters()
        ),
        "clock_before": before["clock"],
        "clock_after": after["clock"],
        "lr_unchanged": runner.lr == lr_before,
        "opt_unchanged": all(before[k] == after[k] for k in before if k.startswith("opt/")),
    }
    # a delta that is non-finite on ONE rank only is refused by every rank
    bad = {n: d.clone() for n, d in delta.items()}
    if env.rank == env.world_size - 1:
        next(iter(bad.values())).view(-1)[0] = float("inf")
    snap = state_digests(runner)
    out["bad_accepted"] = runner.commit_macro_step(bad)
    out["bad_changed"] = _same_ignoring(snap, state_digests(runner))
    # rank-inconsistent displacements would desynchronise the replicas: refused collectively
    if env.is_distributed:
        snap = state_digests(runner)
        scaled = {n: d * (1 + env.rank) for n, d in delta.items()}  # rank-local delta
        out["inconsistent_accepted"] = runner.commit_macro_step(scaled)
        permuted = {n: d.clone() for n, d in delta.items()}
        if env.rank == env.world_size - 1:  # same multiset of values, two elements swapped
            flat = permuted[runner.adapter.names()[0]].view(-1)
            flat[0], flat[1] = flat[1].clone(), flat[0].clone()
        out["permuted_accepted"] = runner.commit_macro_step(permuted)
        subset = dict(list(delta.items())[: 2 if env.rank == 0 else 3])  # key sets differ
        out["keys_differ_accepted"] = runner.commit_macro_step(subset)
        out["refusals_changed"] = _same_ignoring(snap, state_digests(runner))
    out["unknown_name_accepted"] = runner.commit_macro_step({"nope": torch.zeros(1)})
    out["wrong_shape_accepted"] = runner.commit_macro_step(
        {runner.adapter.names()[0]: torch.zeros(1)}
    )
    return out


# ---------------------------------------------------------------------------------------------
# checkpoint / resume
# ---------------------------------------------------------------------------------------------
FAKE_PROVENANCE = {"code": {"commit": "test", "dirty": False}, "upstream": {}, "env": {}}
RESUME_KW = {"mb": 2, "G": 8, "num_sequences": 96, "target_tokens": 8000}


def _seed_private_rngs(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _consume_rng(runner: Runner) -> None:
    """A stand-in for a stochastic method: every real step draws from all generators, so the RNG
    streams only match after a resume if they were restored exactly."""
    import random

    import numpy as np

    def hook(r, ctx):
        torch.rand(2)
        np.random.rand(2)
        random.random()

    runner.add_post_backward_hook(hook)


def job_resume_first(env: DistEnv, root: str, total: int = 100, half: int = 50) -> dict[str, Any]:
    from physopt.runtime.checkpoint import save_checkpoint

    _seed_private_rngs(1000 + env.rank)
    a = make_runner(env, **RESUME_KW)
    _consume_rng(a)
    for _ in range(total):
        a.train_step()
    save_checkpoint(a, f"{root}/A{total}", provenance=FAKE_PROVENANCE)
    a_digests = state_digests(a)
    ids_a = a.source.next_global_batch()

    _seed_private_rngs(1000 + env.rank)
    b = make_runner(env, **RESUME_KW)
    _consume_rng(b)
    for _ in range(half):
        b.train_step()
    save_checkpoint(b, f"{root}/B{half}", provenance=FAKE_PROVENANCE)
    return {"digests": a_digests, "ids101": ids_a}


def job_resume_second(env: DistEnv, root: str, total: int = 100, half: int = 50) -> dict[str, Any]:
    from physopt.runtime.checkpoint import load_checkpoint, save_checkpoint

    _seed_private_rngs(5000 + env.rank)  # different from the first process on purpose
    events: list[tuple[str, dict]] = []
    b = make_runner(
        env, model_seed=99, **RESUME_KW
    )  # different initial weights, must be overwritten
    b.event_sink = lambda name, payload: events.append((name, payload))
    _consume_rng(b)
    report = load_checkpoint(b, f"{root}/B{half}")
    resumed_digests = state_digests(b)
    for _ in range(total - half):
        b.train_step()
    save_checkpoint(b, f"{root}/B{total}", provenance=FAKE_PROVENANCE)
    return {
        "digests": state_digests(b),
        "ids101": b.source.next_global_batch(),
        "report": report,
        "events": [name for name, _ in events],
        "verification_event": next(p for n, p in events if n == "resume_verification"),
        "at_resume": resumed_digests,
    }


# ---------------------------------------------------------------------------------------------
# clipping, optimizer semantics, evaluation, in-step statistics
# ---------------------------------------------------------------------------------------------
def job_clip(env: DistEnv, policy: str, clip_norm: float | None) -> dict[str, Any]:
    """Gradient norms as the optimizer sees them (measured inside ``optimizer.step``)."""
    runner = make_runner(env, dtype=torch.float64, mb=2, clip_policy=policy, clip_norm=clip_norm)
    if policy == "per_group":
        runner.optimizer.param_groups[0]["clip_norm"] = 0.02  # decay group (the big one)
        runner.optimizer.param_groups[1]["clip_norm"] = 100.0  # no-decay group: never reached
    seen: dict[str, Any] = {}
    orig = runner.optimizer.step

    def step(*a, **k):
        norm = torch.nn.utils.get_total_norm
        seen["total"] = float(norm([p.grad for p in runner.adapter.params if p.grad is not None]))
        seen["groups"] = {
            gs.name: float(norm([p.grad for p in g["params"]]))
            for g, gs in zip(runner.optimizer.param_groups, runner.group_specs, strict=True)
        }
        return orig(*a, **k)

    runner.optimizer.step = step
    res = runner.train_step()
    return {
        "at_step": seen,
        "grad_norm": res.grad_norm,
        "clip_coef": res.clip_coef,
        "clipped": res.clipped,
        "group_grad_norms": res.group_grad_norms,
    }


def job_evaluate(env: DistEnv) -> dict[str, Any]:
    from physopt.runtime.data import collate
    from physopt.runtime.runner import masked_sum, token_nll

    source = make_source(G=8)
    runner = make_runner(env, dtype=torch.float64, mb=2, source=source)
    ids = list(range(11))  # ragged on purpose
    before = state_digests(runner)
    res = runner.evaluate(ids)
    after = state_digests(runner)
    ref = build_dense("tiny", seed=0, dtype=torch.float64)
    batch = collate([source.get(i) for i in ids], SEQ)
    with torch.no_grad():
        s = masked_sum(
            token_nll(ref.logits_module()(batch.input_ids), batch.targets), batch.loss_mask
        )
    return {
        "mean_nll": res.mean_nll,
        "ref": float(s) / batch.n_tokens,
        "n": res.n_tokens,
        "n_ref": batch.n_tokens,
        "unchanged": before == after,
        "still_training": runner.adapter.model.training,
    }


def job_stats(env: DistEnv) -> dict[str, Any]:
    """In-step statistics reduced over microbatches and ranks, plus an unused parameter under DDP."""
    from torch import nn

    from physopt.models.spec import ModelAdapter, ModelMode, current_mode

    base = build_dense("tiny", seed=0)
    base.model.unused = nn.Parameter(torch.zeros(3))  # never touched by forward
    adapter = ModelAdapter(base.model)
    cfg = RunnerConfig(
        microbatch_size=2, lr=3e-3, target_tokens=10_000, find_unused_parameters=True
    )
    runner = Runner(adapter, make_source(G=5), cfg, env)  # G=5: at W=2 one rank runs an empty batch
    mlp = adapter.model.model.layers[0].mlp

    def count(module, inputs, output):
        if current_mode() is ModelMode.TRAIN:  # only a formal forward commits statistics
            mb = runner.current_microbatch
            runner.stats.add("valid_tokens", mb.loss_mask.sum())
            runner.stats.add("forwards", 1)
            runner.stats.add("dummy", float(mb.is_dummy))

    mlp.register_forward_hook(count)
    seen: dict[str, Any] = {}
    runner.add_post_backward_hook(lambda r, ctx: seen.update(stats=ctx.stats, N=ctx.n_tokens))
    res = runner.train_step()
    ev = runner.evaluate([0, 1, 2])  # a forward in EVAL mode must not count
    return {
        "stats": {k: float(v) for k, v in seen["stats"].items()},
        "N": seen["N"],
        "M": res.microbatches,
        "accepted": res.accepted,
        "unused_has_grad": adapter.parameter("unused").grad is not None,
        "n_params": len(adapter.specs),
        "eval_tokens": ev.n_tokens,
        "current_after": runner.current_microbatch,
    }
