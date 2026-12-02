"""Helpers of the H08-P1 tests: a tiny two-layer model, complete ``h08_rowcol`` configurations, a
Runner factory, deterministic gradient streams and state digests.

TINY: 2 layers, hidden 32, ffn 64, vocab 64. The selected matrices are the two ``down_proj`` weights
(32 x 64: ``m = 32 <= n = 64``, so the rank can go up to 32).
"""

from __future__ import annotations

from typing import Any

import torch

from physopt.models.dense import DenseSpec, build_dense
from physopt.optim import OptimizerPlan, build_optimizer
from physopt.runtime.checkpoint import tensor_digest
from physopt.runtime.clock import capture_rng, rng_digests
from physopt.runtime.data import SyntheticSource
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner, RunnerConfig

TINY = DenseSpec("h08tiny", 2, 32, 64, 2, vocab=64, head_dim=16, max_positions=64)
SEQ = 16
REF_LR = 3e-3
DOWN0 = "layers.0.mlp.down_proj.weight"
DOWN1 = "layers.1.mlp.down_proj.weight"
FULL0 = "model." + DOWN0
FULL1 = "model." + DOWN1
SPEC_ADAMW = {"lr": REF_LR, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.1}


def observer_config(
    *, enabled: bool = True, ranks=(4, 8, 16, 32), from_zero: bool = False, sketch_dim: int = 16
) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "ranks": list(ranks),
        "sketch_dim": sketch_dim,
        "sketch_seed": 2026,
        "shadow_from_zero": from_zero,
    }


def extras(
    history: dict[str, tuple[str, int]] | None = None,
    *,
    K: int = 4,
    seed: int = 7,
    from_zero: bool = False,
    observer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The ``optimizer.matrix`` section (everything explicit)."""
    history = {DOWN0: ("full", 0), DOWN1: ("full", 0)} if history is None else history
    return {
        "eps1": 1e-30,
        "refresh_interval": K,
        "oversampling": 8,
        "seed": seed,
        "from_zero": from_zero,
        "history": {n: {"mode": m, "rank": r} for n, (m, r) in history.items()},
        "observer": observer or observer_config(enabled=False),
    }


def make_plan(matrix: dict[str, Any], **overrides: Any) -> OptimizerPlan:
    kwargs: dict[str, Any] = {
        "adamw": dict(SPEC_ADAMW),
        "reference_lr": REF_LR,
        "matrix_name": "h08_rowcol",
        "matrix": matrix,
        "clip_norm": 1.0,
    }
    kwargs.update(overrides)
    return OptimizerPlan(**kwargs)


def build(matrix: dict[str, Any], *, dtype=torch.float32, model_seed=0, device="cpu", **plan_kw):
    """``(adapter, composite optimizer, the H08RowCol inside it)``."""
    env = DistEnv()
    adapter = build_dense(TINY, seed=model_seed, dtype=dtype, device=device)
    comp = build_optimizer(adapter, make_plan(matrix, **plan_kw), env)
    return adapter, comp, comp.parts[0].opt


def grad_stream(
    adapter, step: int, *, seed: int = 11, scale: float = 0.1, low_rank: int | None = None
):
    """Deterministic gradients for update ``step`` that do not depend on the parameters (the same
    stream can be fed to different optimizers). ``low_rank``: matrices get a rank-``low_rank`` part
    that drifts slowly plus noise, so that a compressed history has something to track."""
    gen = torch.Generator().manual_seed(seed * 100_003 + step)
    out = {}
    for name, p in adapter.named_parameters():
        noise = torch.randn(p.shape, generator=gen, dtype=torch.float64)
        if low_rank and p.ndim == 2:
            sub = torch.Generator().manual_seed(seed + 5)
            a = torch.randn(p.shape[0], low_rank, generator=sub, dtype=torch.float64)
            b = torch.randn(low_rank, p.shape[1], generator=sub, dtype=torch.float64)
            drift = torch.randn(low_rank, p.shape[1], generator=gen, dtype=torch.float64)
            noise = noise * 0.1 + a @ (b + 0.02 * step * drift)
        out[name] = (scale * noise).to(device=p.device, dtype=p.dtype)
    return out


def feed(adapter, opt, step: int, *, lr: float = REF_LR, **stream_kw) -> None:
    """Set the gradients of update ``step`` and take it."""
    for name, g in grad_stream(adapter, step, **stream_kw).items():
        adapter.parameter(name).grad = g
    opt.set_lr(lr) if hasattr(opt, "set_lr") else None
    opt.step()


def make_runner(
    matrix: dict[str, Any], *, model_seed=0, G=8, mb=2, data_seed=3, device="cpu", **cfg
) -> Runner:
    env = DistEnv(device=torch.device(device))
    adapter = build_dense(TINY, seed=model_seed, dtype=torch.float32, device=env.device)
    opt = build_optimizer(adapter, make_plan(matrix), env)
    config = RunnerConfig(
        microbatch_size=mb, lr=REF_LR, target_tokens=100_000, nonfinite_policy="fail_run", **cfg
    )
    source = SyntheticSource(
        vocab_size=TINY.vocab,
        sequence_length=SEQ,
        global_batch_sequences=G,
        num_sequences=512,
        seed=data_seed,
        min_valid_fraction=0.25,
    )
    return Runner(adapter, source, config, env, optimizer=opt, group_specs=opt.group_specs)


def inner(runner: Runner):
    return runner.optimizer.parts[0].opt


def digests(runner: Runner) -> dict[str, Any]:
    """Everything that must come back bit-exact: parameters, every optimizer state entry (digest and
    dtype, nested containers included), counters, data cursor, RNG."""
    out: dict[str, Any] = {}
    for n, p in runner.adapter.named_parameters():
        out[f"param/{n}"] = (str(p.dtype), tensor_digest(p))
    names = {id(p): n for n, p in runner.adapter.named_parameters()}
    sd = runner.optimizer.state_dict()
    flat = [p for g in runner.optimizer.param_groups for p in g["params"]]
    for idx in sorted(sd["state"]):
        _flatten(f"opt/{names[id(flat[idx])]}", sd["state"][idx], out)
    out["clock"] = runner.clock.as_dict()
    out["cursor"] = runner.source.state_dict()
    out["rng"] = rng_digests(capture_rng(runner.env.device))
    return out


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, torch.Tensor):
        out[prefix] = (str(value.dtype), tuple(value.shape), tensor_digest(value))
    elif isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}/{k}", v, out)
    else:
        out[prefix] = ("scalar", value)


def train(runner: Runner, steps: int, requests: dict[int, tuple] | None = None) -> None:
    """``steps`` real updates; ``requests[i] = (name, mode, rank[, from_zero])`` is made just before
    update ``i`` (0-based index, i.e. while ``successful_steps == i``)."""
    for _ in range(steps):
        i = runner.clock.successful_steps
        if requests and i in requests:
            name, mode, rank, *rest = requests[i]
            runner.optimizer.request_history(
                name, mode, rank, **({"from_zero": rest[0]} if rest else {})
            )
        result = runner.train_step()
        assert result.accepted
