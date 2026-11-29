"""Helpers for the MoE tests: tiny-model factories and a gloo multi-rank launcher.

``run_ranks(fn, world, **kwargs)`` runs ``fn(env, **kwargs)`` on ``world`` gloo CPU ranks (spawned processes,
file rendezvous) and returns the per-rank results. ``fn`` must be a module-level function of an importable
module (this one or a test module) and return something picklable.
"""

from __future__ import annotations

import importlib
import os
import queue
import sys
import tempfile
import time
import traceback
import types
from typing import Any

import pytest
import torch
import torch.multiprocessing as mp

from physopt.models.moe import build_moe
from physopt.models.reference_moe import VENDOR_CODE
from physopt.recipes.common_hypotheses import (
    build_common_runner,
    common_runner_config,
    sequence_group_key_fn,
)
from physopt.runtime.checkpoint import tensor_digest
from physopt.runtime.data import SyntheticSource
from physopt.runtime.dist import DistEnv, init_dist

VOCAB = 512
SEQ = 16

# rl's clean done-check checkout has no `git submodule update --init`: without the vendored work tree the
# tests that run the original model (reference recipe) cannot run. They are skipped, visibly and with the
# reason (pytest -ra), never silently; tests/env/test_doctor.py checks the pinned commit without the work tree.
VENDOR_PRESENT = (VENDOR_CODE / "tfg" / "model.py").is_file()
requires_vendor = pytest.mark.skipif(
    not VENDOR_PRESENT,
    reason="vendor/muon-moe-routing is not checked out (git submodule update --init vendor/muon-moe-routing)",
)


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


def make_common_runner(
    env: DistEnv,
    *,
    dtype=torch.float64,
    model_seed=0,
    G=8,
    mb=2,
    source=None,
    policy="hash",
    empty_ids=(),
    telemetry=True,
    model_overrides=None,
    **cfg_kwargs: Any,
):
    adapter = build_moe(
        "tiny",
        seed=model_seed,
        dtype=dtype,
        device=env.device,
        routing_policy=policy,
        **(model_overrides or {}),
    )
    cfg = common_runner_config(
        microbatch_size=mb,
        lr=3e-3,
        target_tokens=10_000,
        nonfinite_policy=cfg_kwargs.pop("nonfinite_policy", "reject"),
        **cfg_kwargs,
    )
    src = source or make_source(G=G, empty_ids=empty_ids)
    # synthetic sequences never span documents: sequence-level keys are exact here (explicit, not a default)
    runner, module = build_common_runner(
        adapter, src, cfg, env, telemetry=telemetry, doc_key_fn=sequence_group_key_fn()
    )
    return runner, module


def param_digest(runner) -> dict[str, str]:
    return {n: tensor_digest(p) for n, p in runner.adapter.named_parameters()}


def flat_params(runner) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1).to(torch.float64) for p in runner.adapter.params])


# ---------------------------------------------------------------------------------------------
# multi-rank launcher
# ---------------------------------------------------------------------------------------------
def _entry(fn_ref: tuple[str, str], rank: int, world: int, rdzv: str, kwargs: dict, q) -> None:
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
            result = getattr(importlib.import_module(fn_ref[0]), fn_ref[1])(env, **kwargs)
        finally:
            env.close()
        q.put((rank, "ok", result))
    except BaseException:  # noqa: BLE001 - report to the parent instead of hanging it
        q.put((rank, "err", traceback.format_exc()))


def run_ranks(fn, world: int, *, timeout: float = 300, **kwargs) -> list[Any]:
    ref = (fn.__module__, fn.__name__)
    if world == 1:
        return [fn(DistEnv(), **kwargs)]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    results: dict[int, Any] = {}
    with tempfile.TemporaryDirectory() as d:
        procs = [
            ctx.Process(target=_entry, args=(ref, r, world, f"{d}/rdzv", kwargs, q))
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


# ---------------------------------------------------------------------------------------------
# jobs (run in every rank)
# ---------------------------------------------------------------------------------------------
def job_counts(env: DistEnv, *, mb: int, G: int = 8, empty_ids=(), policy="hash", steps: int = 2):
    """Global n_e of each step plus the per-step N; same data on every rank."""
    runner, module = make_common_runner(env, mb=mb, G=G, empty_ids=empty_ids, policy=policy)
    out = []
    for _ in range(steps):
        res = runner.train_step()
        out.append(
            {
                "accepted": res.accepted,
                "n_tokens": res.n_tokens,
                "counts": module.exposure.clone().tolist(),
                "loss": res.loss,
            }
        )
    return out


def job_counts_many(env: DistEnv, *, cases: list[dict], steps: int = 2):
    """``job_counts`` for several layouts inside one process group (spawning ranks is the expensive part)."""
    return [job_counts(env, steps=steps, **case) for case in cases]


def job_train(env: DistEnv, *, policy: str, steps: int = 5, mb: int = 2, G: int = 8, empty_ids=()):
    runner, module = make_common_runner(env, mb=mb, G=G, policy=policy, empty_ids=empty_ids)
    losses = []
    for _ in range(steps):
        losses.append(runner.train_step().loss)
    return {
        "losses": losses,
        "params": flat_params(
            runner
        ).tolist(),  # plain lists: tensors cannot cross the result queue safely
        "exposure": module.exposure.tolist(),
        "clock": runner.clock.as_dict(),
    }


# ---------------------------------------------------------------------------------------------
# vendored tfg modules that need packages this project does not depend on
# ---------------------------------------------------------------------------------------------
def import_tfg_train():
    """``tfg.train`` (and ``tfg.data``) with ``tyro`` / ``tiktoken`` stubbed for the import only.

    ``tfg.train`` imports ``tyro`` (CLI) and ``tfg.data`` imports ``tiktoken`` (tokenizer); the functions used
    here (``train_step``, ``Batches``) need neither. The stubs are removed again, and the environment
    variables ``tfg.train`` sets at import (allocator / cuBLAS settings) are put back.
    """
    saved_env = dict(os.environ)
    stubs = [n for n in ("tyro", "tiktoken") if n not in sys.modules]
    for n in stubs:
        stub = types.ModuleType(n)
        stub.Encoding = type("Encoding", (), {})  # tfg.data annotates with tiktoken.Encoding
        sys.modules[n] = stub
    try:
        from physopt.models.reference_moe import tfg

        tfg()
        train = importlib.import_module("tfg.train")
        data = importlib.import_module("tfg.data")
    finally:
        for n in stubs:
            sys.modules.pop(n, None)
        for k in set(os.environ) - set(saved_env):
            del os.environ[k]
        os.environ.update(saved_env)
    return train, data
