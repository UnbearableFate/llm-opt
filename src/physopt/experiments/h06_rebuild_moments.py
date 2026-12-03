"""Frozen-batch AdamW moment estimates and byte-level intervention checks."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import torch

from physopt.optim.composite import CompositeOptimizer
from physopt.runtime.checkpoint import tensor_digest
from physopt.runtime.clock import capture_rng, restore_rng, rng_digests
from physopt.runtime.runner import Runner

BETAS = (0.9, 0.95)
M, V = "exp_avg", "exp_avg_sq"
SLOTS = {"m": (M,), "mv": (M, V)}


def adam_optimizer(runner: Runner) -> torch.optim.AdamW:
    optimizer = runner.optimizer
    if isinstance(optimizer, CompositeOptimizer):
        if len(optimizer.parts) != 1 or optimizer.parts[0].kind != "adamw":
            raise ValueError("calibration requires one replicated AdamW optimizer")
        optimizer = optimizer.parts[0].opt
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("calibration requires AdamW")
    return optimizer


def describe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "digest": tensor_digest(value),
        }
    if isinstance(value, dict):
        return {k: describe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [describe(v) for v in value]
    return value


def training_state(runner: Runner) -> dict:
    return {
        "clock": runner.clock.as_dict(),
        "cursor": runner.source.state_dict(),
        "rng": rng_digests(capture_rng(runner.env.device)),
    }


def snapshot(runner: Runner) -> dict:
    """Capture bytes for every parameter, buffer and Adam slot, and the resume metadata."""
    optimizer = adam_optimizer(runner)
    by_id = {id(p): name for name, p in runner.adapter.named_parameters()}
    return {
        "parameters": describe(dict(runner.adapter.named_parameters())),
        "buffers": describe(dict(runner.adapter.named_buffers())),
        "adam": {by_id[id(p)]: describe(slots) for p, slots in optimizer.state.items()},
        "optimizer_groups": describe(
            [{**g, "params": [by_id[id(p)] for p in g["params"]]} for g in optimizer.param_groups]
        ),
        "modules": {
            m.name: describe({"common": m.state_dict(), "rank": m.rank_state_dict()})
            for m in runner.modules
        },
        "schedule": {
            "tensors": describe(runner.schedule.to_tensors()),
            "origin_tokens": getattr(runner.schedule, "origin_tokens", 0),
            "next_lr": runner.lr,
        },
        "config": asdict(runner.config),
        "training": runner.adapter.model.training,
        "cost": asdict(runner.cost),
        **training_state(runner),
    }


class MomentWindow:
    """Accumulate only the already normalized, accumulated and clipped batch gradients."""

    def __init__(self, runner: Runner, batches: int) -> None:
        self.parameters = dict(runner.adapter.named_parameters())
        self.step = runner.clock.successful_steps
        if not 0 < batches <= self.step:
            raise ValueError("expected a nonempty window of already seen batches")
        optimizer = adam_optimizer(runner)
        for group in optimizer.param_groups:
            if tuple(group["betas"]) != BETAS or group["maximize"] or group["amsgrad"]:
                raise ValueError("unexpected AdamW options for calibration")
        self.moments = {}
        for name, p in self.parameters.items():
            slots = optimizer.state[p]
            if set(slots) != {"step", M, V} or slots["step"].item() != self.step:
                raise ValueError(f"{name}: AdamW slots or step differ from the restored clock")
            if any(
                (slots[key].shape, slots[key].dtype, slots[key].device)
                != (p.shape, p.dtype, p.device)
                for key in (M, V)
            ):
                raise ValueError(f"{name}: AdamW tensor layout differs from the parameter")
            self.moments[name] = {key: torch.zeros_like(slots[key]) for key in (M, V)}
        self.batches = batches
        self.count = 0

    @torch.no_grad()
    def add(self) -> None:
        if self.count >= self.batches or any(p.grad is None for p in self.parameters.values()):
            raise ValueError("too many calibration batches or a missing AdamW gradient")
        b1, b2 = BETAS
        for name, p in self.parameters.items():
            target = self.moments[name]
            g = p.grad
            target[M].mul_(b1).add_(g, alpha=1 - b1)
            target[V].mul_(b2).addcmul_(g, g, value=1 - b2)
        self.count += 1

    @torch.no_grad()
    def finish(self) -> dict:
        if self.count != self.batches:
            raise ValueError("incomplete calibration window")
        # Match the bias correction the existing counter will apply to each replacement.
        scale = {
            key: (1 - beta**self.step) / (1 - beta**self.batches)
            for key, beta in zip((M, V), BETAS, strict=True)
        }
        return {
            name: {key: slots[key] * factor for key, factor in scale.items()}
            for name, slots in self.moments.items()
        }


def calibrate(runner: Runner, batches: list[tuple[int, list[int]]], consume, charge) -> dict:
    window = MomentWindow(runner, len(batches))
    rng = capture_rng(runner.env.device)
    fixed = (*runner.adapter.params, *(b for _, b in runner.adapter.named_buffers()))
    versions = tuple(t._version for t in fixed)
    try:
        for step, ids in batches:
            charge()
            with runner.clipped_batch_gradients(ids) as result:
                if tuple(t._version for t in fixed) != versions:
                    raise ValueError("a model parameter or buffer changed during calibration")
                consume(step, result)
                window.add()
    finally:
        restore_rng(rng, runner.env.device)
    return window.finish()


@torch.no_grad()
def install(runner: Runner, moments: dict, treatment: str) -> None:
    keys = SLOTS[treatment]
    optimizer = adam_optimizer(runner)
    if set(moments) != set(dict(runner.adapter.named_parameters())):
        raise ValueError("AdamW replacement coverage differs from the restored parameters")
    for name, p in runner.adapter.named_parameters():
        for key in keys:
            optimizer.state[p][key].copy_(moments[name][key])


def check_intervention(before: dict, after: dict, target: dict, treatment: str) -> None:
    keys = SLOTS[treatment]
    if before["adam"].keys() != target.keys():
        raise ValueError("AdamW target coverage differs from the restored state")
    expected_adam = {
        name: {**slots, **{key: target[name][key] for key in keys}}
        for name, slots in before["adam"].items()
    }
    expected = {**before, "adam": expected_adam}
    if after != expected:
        changed = [name for name in expected if after.get(name) != expected[name]]
        raise ValueError(f"{treatment}: intervention changed unexpected state: {changed}")
    for key in keys:
        if all(before["adam"][name][key] == target[name][key] for name in target):
            raise ValueError(f"{treatment}: no {key} changed byte content")
