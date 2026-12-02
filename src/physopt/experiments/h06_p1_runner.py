"""The opt-in H06-P1 path and Runner hooks."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from physopt.experiments.h06_p1_control import (
    BlockDerivatives,
    cosine,
    displacement,
    randomized_response,
    response_for,
    rows,
)
from physopt.experiments.runspec import load_layers
from physopt.runtime.clock import CosineSchedule, Timer, capture_rng, restore_rng
from physopt.runtime.data import MicroBatch, SequenceSource
from physopt.runtime.runner import Runner, RunnerConfig, StepContext

ARMS = ("slow", "fast", "ctrl", "extra", "rand")
MATCH_RULE = "ceil_products_plus_h_tokens_over_probe_tokens"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class ForkSpec:
    arm: str
    width: float
    steps: int
    lr: float
    warmup_fraction: float
    min_lr_ratio: float
    refresh_every: int
    rank: int
    damping: float
    alpha: float
    cap: float | None
    ema_decay: float
    residual_limit: float
    block: str
    probe_rows_per_domain: int
    probe_microbatch_size: int
    eval_every: int
    checkpoint_steps: list[int]
    smoke: bool = False
    extra_rule: str | None = None

    def __post_init__(self):
        if self.arm not in ARMS or self.width != (0.6 if self.arm == "slow" else 0.1):
            raise ValueError("expected slow width 0.6 or a fast arm with width 0.1")
        for name in (
            "steps",
            "refresh_every",
            "rank",
            "probe_rows_per_domain",
            "probe_microbatch_size",
            "eval_every",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "lr",
            "damping",
            "alpha",
            "residual_limit",
            "ema_decay",
            "warmup_fraction",
            "min_lr_ratio",
            "cap",
        ):
            value = getattr(self, name)
            if name == "cap" and value is None:
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not (
            self.lr > 0
            and self.damping > 0
            and self.residual_limit > 0
            and 0 < self.warmup_fraction < 1
            and self.ema_decay < 1
            and self.min_lr_ratio <= 1
        ):
            raise ValueError("invalid schedule, damping, residual limit, or EMA decay")
        if any(type(t) is not int or not 1 <= t <= self.steps for t in self.checkpoint_steps):
            raise ValueError("checkpoint steps must fall within the fork")
        expected_rule = MATCH_RULE if self.arm == "extra" else None
        if self.extra_rule != expected_rule:
            raise ValueError(f"{self.arm} requires extra_rule={expected_rule!r}")

    @classmethod
    def load(cls, path: Path) -> ForkSpec:
        return cls(**load_layers(path)[0])

    def lam(self, step: int) -> float:
        u = (step - 0.5) / self.steps
        return 0.2 + 0.6 * min(max((u - (1 - self.width) / 2) / self.width, 0.0), 1.0)

    def delta(self, step: int) -> float:
        return self.lam(step + 1) - self.lam(step)

    def refresh_steps(self) -> set[int]:
        return {
            1 + ((t - 1) // self.refresh_every) * self.refresh_every
            for t in range(1, self.steps + 1)
            if self.delta(t)
        }

    def ramp_end(self) -> int | None:
        return next((t + 1 for t in range(self.steps - 1, 0, -1) if self.delta(t)), None)


@dataclass(frozen=True)
class ForkSchedule(CosineSchedule):
    origin_tokens: int = 0

    def lr(self, committed_main_tokens: int) -> float:
        return super().lr(committed_main_tokens - self.origin_tokens)


class ForkRunner(Runner):
    """Delegates real updates to Runner with step-local objective weights."""

    fork: ForkSpec | None = None
    origin_steps: int = 0

    @property
    def config(self) -> RunnerConfig:
        if self.fork is None:
            return self.base_config
        lam = self.fork.lam(self.fork_step + 1)
        return replace(self.base_config, domain_loss_weights=(1 - lam, lam))

    @config.setter
    def config(self, value: RunnerConfig) -> None:
        self.base_config = value

    @property
    def fork_step(self) -> int:
        return self.clock.successful_steps - self.origin_steps

    def start_fork(
        self, spec: ForkSpec, origin_steps: int, origin_tokens: int, batch_tokens: int
    ) -> None:
        self.fork = spec
        self.origin_steps = origin_steps
        self.schedule = ForkSchedule(
            spec.lr,
            spec.steps * batch_tokens,
            spec.warmup_fraction,
            spec.min_lr_ratio,
            origin_tokens,
        )


def probe_batches(
    main: list[MicroBatch],
    quota: int,
    microbatch_size: int,
) -> list[MicroBatch]:
    selected = []
    for domain in (0, 1):
        remaining = quota
        for mb in main:
            indices = [i for i, d in enumerate(mb.domain_ids) if d == domain][:remaining]
            for start in range(0, len(indices), microbatch_size):
                selected.append(rows(mb, indices[start : start + microbatch_size]))
            remaining -= len(indices)
            if remaining == 0:
                break
        if remaining:
            raise ValueError("too few main rows for the H06 probe")
    return selected


@dataclass
class RepeatBatch:
    """Read the selected IDs from the main source using a private cursor."""

    source: SequenceSource
    ids: list[int]

    @property
    def sequence_length(self) -> int:
        return self.source.sequence_length

    def get(self, sample_id: int):
        return self.source.get(sample_id)

    def next_global_batch(self) -> list[int]:
        return self.ids.copy()

    def state_dict(self) -> dict:
        return {"sample_ids": self.ids.copy()}


@dataclass(frozen=True)
class FixedLR:
    value: float

    def lr(self, committed_main_tokens: int) -> float:
        return self.value


def repeat_updates(
    runner: ForkRunner,
    probe: list[MicroBatch],
    lam: float,
    lr: float,
    updates: int,
) -> None:
    if not updates:
        return
    source = RepeatBatch(runner.source, [sid for batch in probe for sid in batch.sample_ids])
    repeat = Runner(
        runner.adapter,
        source,
        replace(runner.base_config, domain_loss_weights=(1 - lam, lam), weight_decay=0),
        runner.env,
        optimizer=runner.optimizer,
        group_specs=runner.group_specs,
    )
    repeat.schedule = FixedLR(lr)
    groups = runner.optimizer.param_groups
    decays = [group["weight_decay"] for group in groups]
    rng = capture_rng(runner.env.device)
    try:
        for group in groups:
            group["weight_decay"] = 0.0
        for _ in range(updates):
            step = repeat.train_step()
            if not step.accepted:
                raise RuntimeError(f"extra update rejected: {step.reason}")
    finally:
        for group, decay in zip(groups, decays, strict=True):
            group["weight_decay"] = decay
        restore_rng(rng, runner.env.device)


def match_units(products: int, h_tokens: int, probe_tokens: int) -> int:
    return products + (h_tokens + probe_tokens - 1) // probe_tokens


class ForkMethod:
    """Research module called between backward and clipping, and after the base commit."""

    name = "h06_p1"

    def __init__(
        self,
        runner: ForkRunner,
        spec: ForkSpec,
        seed: int,
        snapshots: Path,
        reference: dict[int, dict] | None = None,
    ):
        self.spec = spec
        self.seed = seed
        self.snapshots = snapshots
        self.reference = reference
        self.block = runner.adapter.parameter(spec.block)
        self.group = next(
            i
            for i, group in enumerate(runner.optimizer.param_groups)
            if any(p is self.block for p in group["params"])
        )
        self.refresh_steps = spec.refresh_steps()
        self.ramp_end = spec.ramp_end()
        self.ema = 0.0
        self.cache_step = None
        self.direction = None
        self.generator = torch.Generator().manual_seed(seed)
        self.record = {}

    def state_dict(self) -> dict:
        return {"direction": self.direction} if self.direction is not None else {}

    def load_state_dict(self, state: dict) -> None:
        self.direction = state.get("direction")

    def rank_state_dict(self) -> dict:
        return {
            "cache_step": self.cache_step,
            "ema": self.ema,
            "generator": self.generator.get_state(),
        }

    def load_rank_state_dict(self, state: dict) -> None:
        self.cache_step = state["cache_step"]
        self.ema = state["ema"]
        self.generator.set_state(state["generator"])

    def _refresh(self, runner: ForkRunner, main: list[MicroBatch], lam: float, step: int) -> None:
        probe = self.probe
        timer = Timer(runner.env.device)
        derivatives = BlockDerivatives(runner.adapter.logits_module(), self.block)
        grad_a, grad_b = derivatives.domain_gradients(main)
        h = grad_b - grad_a
        self.times["h"] = timer.lap()

        operator = derivatives.ggn(probe, lam)

        def timed_product(vector):
            timer.reset()
            product = operator(vector)
            self.times["ggn"] += timer.lap()
            return product

        started = Timer(runner.env.device)
        response = response_for(
            timed_product,
            h,
            self.spec.rank,
            self.spec.damping,
            self.spec.residual_limit,
        )
        # The small projected system, Lanczos basis operations and diagnostics are booked here.
        self.direction = response.direction
        info = response.info
        if self.spec.arm == "rand" and self.direction is not None:
            k = (step - 1) // self.spec.refresh_every
            self.generator.manual_seed(int(digest([self.seed, k])[:16], 16))
            self.direction, random_info = randomized_response(response, self.generator)
            info.update(random_info)
        self.cache_step = step if self.direction is not None else None
        for field, value in {
            "h_norm": float(h.norm()),
            "grad_a_norm": float(grad_a.norm()),
            "grad_b_norm": float(grad_b.norm()),
        }.items():
            info[field] = value if math.isfinite(value) else None
        info["cos_grad_a_grad_b"] = cosine(grad_a, grad_b)
        self.times["solve"] = max(0.0, started.lap() - self.times["ggn"])
        info.update(vars(derivatives.cost))
        info["units"] = match_units(info["products"], info["h_tokens"], self.record["probe_tokens"])
        info["wall_seconds"] = sum(self.times[k] for k in ("h", "ggn", "solve"))
        self.record["refresh"] = info

    def after_backward(self, runner: ForkRunner, ctx: StepContext) -> None:
        spec = self.spec
        step = runner.fork_step + 1
        lam = spec.lam(step)
        delta_lam = spec.delta(step)
        sample_digest = digest(ctx.sample_ids)
        self.times = dict.fromkeys(
            ("h", "ggn", "solve", "displacement", "extra_updates", "snapshot", "block_stats"), 0.0
        )
        self.record = {
            "step": step,
            "seed": self.seed,
            "sample_ids_digest": sample_digest,
            "lambda": lam,
            "delta_lambda": delta_lam,
            "probe_tokens": 0,
            "probe_domain_tokens": [0, 0],
            "extra_tokens": 0,
            "extra_domain_tokens": [0, 0],
            "extra_updates": 0,
            "refresh": None,
            "delta_norm_raw": 0.0,
            "delta_norm": 0.0,
            "cap_active": False,
            "cos_delta_negative_grad": None,
        }
        self.probe = []
        if (
            self.reference is not None
            and self.reference[step]["sample_ids_digest"] != sample_digest
        ):
            raise ValueError(f"control and extra use different samples at fork step {step}")
        if self.cache_step is not None and step - self.cache_step >= spec.refresh_every:
            self.cache_step = self.direction = None
        refresh = spec.width == 0.1 and step in self.refresh_steps
        if refresh or (spec.width == 0.1 and step == self.ramp_end):
            timer = Timer(runner.env.device)
            torch.save(
                self.block.detach().to(device="cpu", dtype=torch.float32),
                self.snapshots / f"step-{step:06d}.pt",
            )
            self.times["snapshot"] = timer.lap()
        if refresh and spec.arm in ("ctrl", "rand", "extra"):
            self.probe = probe_batches(
                ctx.microbatches, spec.probe_rows_per_domain, spec.probe_microbatch_size
            )
            self.record["probe_domain_tokens"] = [
                sum(b.n_tokens for b in self.probe if b.domain_ids[0] == domain)
                for domain in (0, 1)
            ]
            self.record["probe_tokens"] = sum(self.record["probe_domain_tokens"])
            if spec.arm in ("ctrl", "rand"):
                self._refresh(runner, ctx.microbatches, lam, step)
            else:
                reference = self.reference[step]
                if reference["probe_tokens"] != self.record["probe_tokens"]:
                    raise ValueError(f"control and extra have different probe sizes at step {step}")
                cost = reference["refresh"]
                self.record["extra_updates"] = match_units(
                    cost["products"],
                    cost["h_tokens"],
                    self.record["probe_tokens"],
                )
        timer = Timer(runner.env.device)
        self.before = self.block.detach().clone()
        self.gradient = (
            self.block.grad.detach().clone() if self.direction is not None and delta_lam else None
        )
        self.times["block_stats"] = timer.lap()

    @torch.no_grad()
    def after_commit(self, runner: ForkRunner, ctx: StepContext) -> None:
        spec = self.spec
        timer = Timer(runner.env.device)
        group = runner.optimizer.param_groups[self.group]
        decayed_before = self.before * (1 - group["lr"] * group["weight_decay"])
        norm = float((self.block - decayed_before).norm())
        self.before = None
        if spec.width == 0.1:
            self.ema = spec.ema_decay * self.ema + (1 - spec.ema_decay) * norm
        self.times["block_stats"] += timer.lap()

        delta, raw, actual, capped = displacement(
            self.direction,
            self.record["delta_lambda"],
            spec.alpha,
            spec.cap,
            self.ema,
        )
        if delta is not None:
            self.block.add_(delta.reshape_as(self.block))
            self.record["cos_delta_negative_grad"] = cosine(delta, -self.gradient)
        self.gradient = None
        self.record.update(
            base_block_norm=norm,
            ema=self.ema if spec.width == 0.1 else None,
            delta_norm_raw=raw,
            delta_norm=actual,
            cap_active=capped,
            cache_age=None if self.cache_step is None else self.record["step"] - self.cache_step,
            delta_over_base=None if norm == 0 else actual / norm,
        )
        if delta is not None:
            self.times["displacement"] = timer.lap()
        updates = self.record["extra_updates"]
        if updates:
            with torch.enable_grad():
                repeat_updates(runner, self.probe, self.record["lambda"], ctx.lr, updates)
            self.times["extra_updates"] = timer.lap()
            self.record["extra_tokens"] = updates * self.record["probe_tokens"]
            self.record["extra_domain_tokens"] = [
                updates * count for count in self.record["probe_domain_tokens"]
            ]
        self.probe = []
