"""The Runner: one real training step (H00 section 6.1 steps 1, 2, 5, 7; 3/4/6 are extension points).

Order inside :meth:`Runner.train_step`:

1. freeze the step's sample IDs (the data cursor advances now, whatever happens later) and the LR
   (a function of ``committed_main_tokens``);
2. before any backward, count the valid tokens of every microbatch of every rank and all-reduce
   them into the global ``N``; ``N == 0`` rejects the step on all ranks;
3. every microbatch is back-propagated with ``W * S / N`` (``S`` = sum of ``loss_mask * nll``); all
   but the last inside ``ddp.no_sync()``; a rank with nothing to do still runs a scheduled empty
   microbatch so that every rank takes the same collective path. With explicit domain weights,
   use ``W * sum_d(weight[d] * S[d] / N[d])`` instead, counting ``N[d]`` globally before backward;
4. rank-consistent non-finite check, then gradient clipping (``global`` or ``per_group``);
5. one optimizer step (weight decay once; ownership check interface);
7. clear gradients, advance the clocks by the newly *committed* tokens, record metrics. Only after
   this may a checkpoint be written.

The Runner is the only owner of the LR schedule and of the clocks. It does not use Accelerate.
"""

from __future__ import annotations

import contextlib
import copy
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from physopt.models.spec import ModelAdapter, ModelMode, ParamGroupSpec, decay_groups, model_mode
from physopt.runtime.clock import (
    Clock,
    CosineSchedule,
    CostCounters,
    Timer,
    capture_rng,
    restore_rng,
)
from physopt.runtime.data import MicroBatch, SequenceSource, collate
from physopt.runtime.dist import DistEnv


class NonFiniteStepError(RuntimeError):
    """Raised on every rank when ``nonfinite_policy == "fail_run"`` meets a non-finite step."""


# ---------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------
@dataclass
class RunnerConfig:
    microbatch_size: int = 8  # sequences per microbatch per rank
    # schedule (Runner owns it)
    lr: float = 1e-3
    target_tokens: int = 1_000_000  # horizon of warmup + cosine, in committed main tokens
    warmup_fraction: float = 0.02
    min_lr_ratio: float = 0.1
    # AdamW
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    decay_rule: str = "ndim_lt_2"
    no_decay_names: tuple[str, ...] = ()
    # clipping
    clip_policy: str = "global"  # global | per_group
    clip_norm: float | None = 1.0  # None disables clipping
    # robustness
    nonfinite_policy: str = "fail_run"  # fail_run | reject
    # DDP
    find_unused_parameters: bool = False
    broadcast_buffers: bool = False
    # numerics / telemetry
    autocast: str = "auto"  # auto (bf16 on CUDA) | bf16 | none
    track_update_norm: bool = True
    timing: bool = True
    domain_loss_weights: tuple[
        float, ...
    ] = ()  # indexed by Sample.domain_id; empty pools all tokens

    def validate(self) -> None:
        if self.clip_policy not in {"global", "per_group"}:
            raise ValueError(f"clip_policy must be global|per_group, got {self.clip_policy!r}")
        if self.nonfinite_policy not in {"fail_run", "reject"}:
            raise ValueError(
                f"nonfinite_policy must be fail_run|reject, got {self.nonfinite_policy!r}"
            )
        if self.autocast not in {"auto", "bf16", "none"}:
            raise ValueError(f"autocast must be auto|bf16|none, got {self.autocast!r}")
        if self.microbatch_size < 1:
            raise ValueError("microbatch_size must be >= 1")
        if self.domain_loss_weights and (
            not all(
                isinstance(w, (int, float))
                and not isinstance(w, bool)
                and math.isfinite(w)
                and w > 0
                for w in self.domain_loss_weights
            )
            or not math.isclose(sum(self.domain_loss_weights), 1.0)
        ):
            raise ValueError("domain_loss_weights must be positive and sum to one")


# ---------------------------------------------------------------------------------------------
# extension points
# ---------------------------------------------------------------------------------------------
class ResearchModule(Protocol):
    """A research method attached to the Runner. All state is declared through the four state
    methods so that checkpoints and shadow steps cover it."""

    name: str

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Replicated tensors (identical on every rank)."""
        ...

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None: ...

    def rank_state_dict(self) -> dict[str, Any]:
        """Rank-private state (goes to ``rank-xxxx/``)."""
        ...

    def load_rank_state_dict(self, state: dict[str, Any]) -> None: ...

    def after_backward(self, runner: Runner, ctx: StepContext) -> None: ...

    def after_commit(self, runner: Runner, ctx: StepContext) -> None: ...


class NullResearchModule:
    """The ``off`` mode: allocates no state, does nothing."""

    name = "off"

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if state:
            raise ValueError("NullResearchModule has no state to load")

    def rank_state_dict(self) -> dict[str, Any]:
        return {}

    def load_rank_state_dict(self, state: dict[str, Any]) -> None:
        if state:
            raise ValueError("NullResearchModule has no state to load")

    def after_backward(self, runner: Runner, ctx: StepContext) -> None:
        return None

    def after_commit(self, runner: Runner, ctx: StepContext) -> None:
        return None


class StepStats:
    """In-step statistics accumulated over microbatches and summed over ranks.

    Model or module code calls ``runner.stats.add(key, tensor)`` during a formal forward; after the
    last microbatch the Runner all-reduces every key (SUM) and exposes the result as
    ``StepContext.stats``. Every rank must add the same keys with the same shapes in every step
    (a scheduled empty microbatch runs the same code path, so this holds by construction).
    """

    def __init__(self) -> None:
        self._sums: dict[str, torch.Tensor] = {}

    def reset(self) -> None:
        self._sums = {}

    def add(self, key: str, value: torch.Tensor | float) -> None:
        v = torch.as_tensor(value).detach().to(torch.float64)
        self._sums[key] = self._sums[key] + v if key in self._sums else v.clone()

    def reduce(self, env: DistEnv) -> dict[str, torch.Tensor]:
        keys = sorted(self._sums)
        if not keys:
            return {}
        flat = torch.cat([self._sums[k].reshape(-1).to(env.device) for k in keys])
        env.all_reduce(flat)
        out: dict[str, torch.Tensor] = {}
        offset = 0
        for k in keys:
            n = self._sums[k].numel()
            out[k] = flat[offset : offset + n].reshape(self._sums[k].shape).cpu()
            offset += n
        return out


@dataclass
class StepContext:
    """What post-backward hooks and research modules can read about the current step."""

    sample_ids: list[int]
    n_tokens: int  # global N
    lr: float
    microbatches: list[MicroBatch]  # this rank's microbatches
    loss_sum: float = float("nan")  # global S (sum over ranks and microbatches)
    stats: dict[str, torch.Tensor] = field(default_factory=dict)
    grad_norm: float = float("nan")
    shadow: bool = False


@dataclass
class StepResult:
    accepted: bool
    reason: str
    n_tokens: int
    loss: float  # pooled mean NLL (S / N), or weighted sum of global domain means
    lr: float
    sample_ids: list[int]
    grad_norm: float = float("nan")
    clip_coef: float = 1.0
    clipped: bool = False
    update_norm: float = float("nan")
    group_grad_norms: dict[str, float] = field(default_factory=dict)
    times: dict[str, float] = field(default_factory=dict)
    microbatches: int = 0
    shadow: bool = False
    domain_tokens: tuple[int, ...] = ()
    domain_mean_nll: tuple[float, ...] = ()


@dataclass
class EvalResult:
    mean_nll: float
    n_tokens: int
    loss_sum: float


def token_nll(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-position cross-entropy computed in (at least) FP32, shape of ``targets``."""
    dt = torch.promote_types(logits.dtype, torch.float32)
    flat = logits.to(dt).reshape(-1, logits.shape[-1])
    return F.cross_entropy(flat, targets.reshape(-1), reduction="none").reshape(targets.shape)


def masked_sum(nll: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``S = sum(loss_mask * nll)``; masked positions cannot inject NaN/Inf."""
    return torch.where(mask > 0, nll, torch.zeros_like(nll)).sum()


def check_param_partition(
    adapter: ModelAdapter, optimizers: Sequence[torch.optim.Optimizer]
) -> None:
    """Every unique parameter must be updated by exactly one optimizer group (H00 section 6.1/5).

    This is the interface the optimizer layer's owner check plugs into: it raises on a parameter
    that is in no group, in two groups, or on a group parameter the adapter does not know.
    """
    known = {id(p): n for n, p in adapter.named_parameters()}
    seen: dict[int, int] = {}
    for opt in optimizers:
        for g in opt.param_groups:
            for p in g["params"]:
                if id(p) not in known:
                    raise ValueError("optimizer group holds a parameter unknown to the adapter")
                seen[id(p)] = seen.get(id(p), 0) + 1
    missing = [known[i] for i in known if i not in seen]
    dup = [known[i] for i, c in seen.items() if c > 1]
    if missing or dup:
        raise ValueError(
            f"parameter ownership violated: in no group={missing[:5]}, in several={dup[:5]}"
        )


# ---------------------------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------------------------
class Runner:
    def __init__(
        self,
        adapter: ModelAdapter,
        source: SequenceSource,
        config: RunnerConfig,
        env: DistEnv | None = None,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        group_specs: list[ParamGroupSpec] | None = None,
        modules: Sequence[ResearchModule] = (),
        event_sink: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.adapter = adapter
        self.source = source
        self.env = env or DistEnv()
        self.event_sink = event_sink or (lambda name, payload: None)
        self.modules: list[ResearchModule] = list(modules) or [NullResearchModule()]  # type: ignore[list-item]
        for p in adapter.params:
            if p.device.type != self.env.device.type:
                raise ValueError(
                    f"model is on {p.device.type} but the process device is {self.env.device}"
                )

        self.clock = Clock()
        self.cost = CostCounters()
        self.schedule = CosineSchedule(
            config.lr, config.target_tokens, config.warmup_fraction, config.min_lr_ratio
        )
        self.stats = StepStats()
        self._post_backward_hooks: list[Callable[[Runner, StepContext], None]] = []
        self._in_shadow = False
        self._shadow_steps_run = 0
        self.current_microbatch: MicroBatch | None = None  # set during a formal forward
        self._step_tokens: int | None = None  # global N, set inside train_step only

        # ---- optimizer (AdamW; decay / no-decay groups come from the configuration) ----------
        if optimizer is None:
            self.group_specs = group_specs or decay_groups(
                adapter, config.weight_decay, config.decay_rule, config.no_decay_names
            )
            groups = [
                {
                    "params": [adapter.parameter(n) for n in gs.params],
                    "weight_decay": gs.weight_decay,
                    "lr": config.lr,
                    "lr_scale": gs.lr_scale,
                    "clip_norm": gs.clip_norm if gs.clip_norm is not None else config.clip_norm,
                    "group_name": gs.name,
                }
                for gs in self.group_specs
            ]
            optimizer = torch.optim.AdamW(groups, lr=config.lr, betas=config.betas, eps=config.eps)
        else:
            by_id = {id(p): n for n, p in adapter.named_parameters()}
            self.group_specs = group_specs or [
                ParamGroupSpec(
                    g.get("group_name", f"group{i}"),
                    [by_id[id(p)] for p in g["params"]],
                    float(g.get("weight_decay", 0.0)),
                    g.get("clip_norm"),
                    g.get("lr_scale", 1.0),
                )
                for i, g in enumerate(optimizer.param_groups)
            ]
        self.optimizer = optimizer
        self.check_ownership()

        # ---- DDP over the "dp" mesh ---------------------------------------------------------
        self._raw_fwd: nn.Module = adapter.logits_module()
        self.ddp: DDP | None = None
        self._fwd: nn.Module = self._raw_fwd
        if self.env.is_distributed:
            kwargs: dict[str, Any] = {}
            if self.env.device.type == "cuda":
                kwargs["device_ids"] = [self.env.device.index]
            self.ddp = DDP(
                self._raw_fwd,
                device_mesh=self.env.mesh,
                find_unused_parameters=config.find_unused_parameters,
                broadcast_buffers=config.broadcast_buffers,
                **kwargs,
            )
            self._fwd = self.ddp

        # ---- precision ------------------------------------------------------------------------
        dtype = adapter.params[0].dtype
        if config.autocast == "none" or dtype == torch.float64:
            self._autocast_dtype: torch.dtype | None = None
        elif config.autocast == "bf16" or (
            config.autocast == "auto" and self.env.device.type == "cuda"
        ):
            self._autocast_dtype = torch.bfloat16
        else:
            self._autocast_dtype = None
        self._timer = Timer(self.env.device, config.timing)

    # ---- extension points -----------------------------------------------------------------
    def add_post_backward_hook(self, fn: Callable[[Runner, StepContext], None]) -> None:
        """``fn(runner, ctx)`` runs on every rank after backward and the in-step reductions, before
        the non-finite check. It may read ``p.grad`` and ``ctx.stats``; it must not make rank-
        dependent collective calls."""
        self._post_backward_hooks.append(fn)

    def check_ownership(self) -> None:
        check_param_partition(self.adapter, [self.optimizer])

    def emit(self, name: str, **payload: Any) -> None:
        self.event_sink(name, payload)

    @property
    def lr(self) -> float:
        """The LR the *next* real step will use."""
        return self.schedule.lr(self.clock.committed_main_tokens)

    @property
    def step_tokens(self) -> int:
        """The global valid-token count ``N`` of the step in flight (all microbatches, all ranks).

        Valid only inside :meth:`train_step`, from the moment ``N`` is known (before the first
        microbatch) until the step returns or raises; model / module code that scales a term by
        ``1 / N`` (the ``learned_top2`` auxiliary loss) reads it here instead of deriving it.
        """
        if self._step_tokens is None:
            raise RuntimeError("Runner.step_tokens is only defined inside train_step")
        return self._step_tokens

    # ---- helpers --------------------------------------------------------------------------
    def _autocast(self):
        if self._autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.env.device.type, dtype=self._autocast_dtype)

    def _local_slots(self, ids: list[int]) -> tuple[int, list[list[int]]]:
        """Microbatch count ``M`` and this rank's id lists for microbatches ``0..M-1``.

        Slot ``k = j * W + r`` of the global batch (size ``mb``) belongs to rank ``r``, microbatch
        ``j``; slots past the end are empty (the rank then runs a scheduled empty microbatch).
        """
        mb, W, r = self.config.microbatch_size, self.env.world_size, self.env.rank
        m = max(1, math.ceil(len(ids) / (W * mb)))
        out = []
        for j in range(m):
            k = j * W + r
            out.append(ids[k * mb : (k + 1) * mb])
        return m, out

    def _load_microbatches(self, slot_ids: list[list[int]]) -> list[MicroBatch]:
        L = self.source.sequence_length
        return [
            collate([self.source.get(i) for i in ids], L).to(self.env.device) for ids in slot_ids
        ]

    def _zero_grads(self) -> None:
        for p in self.adapter.params:
            p.grad = None

    def _grads(self, params: Sequence[nn.Parameter] | None = None) -> list[torch.Tensor]:
        return [p.grad for p in (params or self.adapter.params) if p.grad is not None]

    @staticmethod
    def _norm(grads: list[torch.Tensor]) -> torch.Tensor:
        if not grads:
            return torch.zeros((), dtype=torch.float32)
        return torch.nn.utils.get_total_norm(grads, 2.0, error_if_nonfinite=False)

    def _set_lr(self, lr: float) -> None:
        for g in self.optimizer.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1.0)

    # ---- one real step --------------------------------------------------------------------
    def train_step(self) -> StepResult:
        try:
            return self._train_step()
        finally:
            self._step_tokens = None

    @contextlib.contextmanager
    def clipped_batch_gradients(self, sample_ids: Sequence[int]) -> Iterator[StepResult]:
        """Expose base training gradients for a supplied batch, through the usual clipping.

        The optimizer, research hooks, clocks and data cursor are bypassed. Use only with a
        forward that does not mutate model state. The caller owns RNG isolation across batches.
        """
        if self._in_shadow or self._step_tokens is not None or self._grads():
            raise RuntimeError(
                "gradient observations require an idle runner with cleared gradients"
            )
        was_training = self.adapter.model.training
        stats, self.stats = self.stats, StepStats()
        try:
            yield self._train_step(gradient_batch=list(sample_ids))
        finally:
            self._zero_grads()
            self._step_tokens = None
            self.stats = stats
            self.adapter.model.train(was_training)

    def _train_step(self, *, gradient_batch: list[int] | None = None) -> StepResult:
        cfg, env = self.config, self.env
        times: dict[str, float] = {}
        timer = self._timer
        timer.reset()
        gradient_only = gradient_batch is not None
        cost = CostCounters() if gradient_only else self.cost

        # (1) freeze sample IDs (cursor advances) and LR
        ids = gradient_batch if gradient_only else self.source.next_global_batch()
        lr = self.schedule.lr(self.clock.committed_main_tokens)
        M, slot_ids = self._local_slots(ids)
        microbatches = self._load_microbatches(slot_ids)
        local_n = sum(mb.n_tokens for mb in microbatches)
        # (2) global valid-token count, before any backward
        N = env.sum_int(local_n)
        weights = cfg.domain_loss_weights
        domain_tokens: tuple[int, ...] = ()
        domain_masks = []
        if weights:
            domains = torch.arange(len(weights), device=env.device)[:, None, None]
            for mb in microbatches:
                row_domains = (
                    torch.full((1,), -1, device=env.device, dtype=torch.int64)
                    if mb.is_dummy
                    else torch.tensor(mb.domain_ids, device=env.device)
                )
                domain_masks.append((domains == row_domains[None, :, None]) & (mb.loss_mask > 0))
            counts = sum(mask.sum(dim=(1, 2)) for mask in domain_masks)
            domain_tokens = tuple(env.all_reduce(counts).tolist())
            if sum(domain_tokens) != N:
                raise ValueError("batch contains valid tokens from an unweighted domain")
        self._step_tokens = N
        if not gradient_only:
            self.clock.consumed_tokens += N
        times["data"] = timer.lap()
        ctx = StepContext(list(ids), N, lr, microbatches, shadow=self._in_shadow)
        if self._in_shadow:
            self._shadow_steps_run += 1

        if N == 0 or 0 in domain_tokens:
            reason = "no_valid_tokens" if N == 0 else "missing_domain_tokens"
            if gradient_only:
                raise ValueError(f"gradient observation rejected: {reason}")
            self.clock.rejected_steps += 1
            self.emit("step_rejected", reason=reason, sample_ids=list(ids), lr=lr)
            return StepResult(
                False,
                reason,
                N,
                float("nan"),
                lr,
                list(ids),
                times=times,
                microbatches=M,
                shadow=self._in_shadow,
                domain_tokens=domain_tokens,
            )

        # (3) microbatches, W * S / N
        self._zero_grads()
        self.stats.reset()
        W = env.world_size
        s_local = torch.zeros(
            (len(weights),) if weights else (), dtype=torch.float64, device=env.device
        )
        scales = (
            torch.tensor(
                [W * w / n for w, n in zip(weights, domain_tokens, strict=True)],
                dtype=torch.float64,
                device=env.device,
            )
            if weights
            else None
        )
        self.adapter.model.train()
        for j, mb in enumerate(microbatches):
            sync = (
                contextlib.nullcontext() if self.ddp is None or j == M - 1 else self.ddp.no_sync()
            )
            self.current_microbatch = mb
            try:
                with sync:
                    with model_mode(ModelMode.TRAIN):
                        with self._autocast():
                            logits = self._fwd(mb.input_ids)
                        nll = token_nll(logits, mb.targets)
                        if scales is None:
                            s = masked_sum(nll, mb.loss_mask)
                            loss = s * (W / N)
                        else:
                            mask = domain_masks[j]
                            s = torch.where(mask, nll, 0.0).sum(dim=(1, 2))
                            loss = torch.dot(s, scales.to(s.dtype))
                    loss.backward()
            finally:
                self.current_microbatch = None
            s_local += s.detach().to(torch.float64)
            cost.forward_passes += 1
            cost.backward_passes += 1
            cost.microbatches += 1
            cost.dummy_microbatches += int(mb.is_dummy)
            cost.forward_tokens += mb.n_tokens
            if self._in_shadow:
                self.cost.shadow_microbatches += 1
                self.cost.shadow_tokens += mb.n_tokens
            del logits, nll, s, loss
        times["forward_backward"] = timer.lap()

        # in-step reductions (S and the registered statistics), then hooks
        sums = env.all_reduce(s_local.reshape(-1)).tolist()
        loss_sum = sum(sums) if weights else sums[0]
        domain_means = (
            tuple(s / n for s, n in zip(sums, domain_tokens, strict=True)) if weights else ()
        )
        loss = (
            sum(w * mean for w, mean in zip(weights, domain_means, strict=True))
            if weights
            else loss_sum / N
        )
        ctx.loss_sum = float(loss_sum)
        if not gradient_only:
            ctx.stats = self.stats.reduce(env)
            for hook in self._post_backward_hooks:
                hook(self, ctx)
            for m in self.modules:
                m.after_backward(self, ctx)

        # (4) rank-consistent non-finite check
        grad_norm_t = self._norm(self._grads())
        local_bad = not (bool(torch.isfinite(grad_norm_t)) and math.isfinite(loss))
        if env.any_flag(local_bad):
            if gradient_only:
                raise NonFiniteStepError("non-finite loss or gradient during observation")
            return self._handle_nonfinite(ctx, N, lr, times, M)
        grad_norm = float(grad_norm_t)
        ctx.grad_norm = grad_norm

        # clipping
        clip_coef, group_norms = 1.0, {}
        if cfg.clip_policy == "global" and cfg.clip_norm is not None:
            clip_coef = min(1.0, cfg.clip_norm / (grad_norm + 1e-6))
            torch.nn.utils.clip_grads_with_norm_(self.adapter.params, cfg.clip_norm, grad_norm_t)
        elif cfg.clip_policy == "per_group":
            coefs = []
            for g, gs in zip(self.optimizer.param_groups, self.group_specs, strict=True):
                gnorm = self._norm(self._grads(g["params"]))
                group_norms[gs.name] = float(gnorm)
                max_norm = g.get("clip_norm")
                if max_norm is not None:
                    coefs.append(min(1.0, max_norm / (float(gnorm) + 1e-6)))
                    torch.nn.utils.clip_grads_with_norm_(g["params"], max_norm, gnorm)
            clip_coef = min(coefs) if coefs else 1.0
        times["clip"] = timer.lap()
        if gradient_only:
            return StepResult(
                True,
                "ok",
                N,
                loss,
                lr,
                list(ids),
                grad_norm=grad_norm,
                clip_coef=clip_coef,
                clipped=clip_coef < 1.0,
                group_grad_norms=group_norms,
                times=times,
                microbatches=M,
                domain_tokens=domain_tokens,
                domain_mean_nll=domain_means,
            )

        # (5) optimizer step: once, weight decay once
        self._set_lr(lr)
        before = None
        if cfg.track_update_norm:
            before = [p.detach().clone() for p in self.adapter.params]
        self.optimizer.step()
        reports = getattr(self.optimizer, "pop_reports", None)  # research optimizers' diagnostics
        if reports is not None:
            report = reports()
            if report and not self._in_shadow:
                self.emit(
                    "optimizer_report",
                    successful_steps=self.clock.successful_steps + 1,
                    reports=report,
                )
        comm = getattr(self.optimizer, "pop_comm_seconds", None)
        comm_s = comm() if comm is not None else 0.0  # owner broadcast + wait (composite optimizer)
        update_norm = float("nan")
        if before is not None:
            diffs = [(p.detach() - b) for p, b in zip(self.adapter.params, before, strict=True)]
            update_norm = float(
                torch.linalg.vector_norm(
                    torch.stack([torch.linalg.vector_norm(d.to(torch.float64)) for d in diffs])
                )
            )
            del before, diffs
        times["optimizer"] = timer.lap()
        if comm_s:
            # booked as its own segment; the optimizer segment keeps the rest, so the segments
            # still add up to the step time
            times["communication"] = min(comm_s, times["optimizer"])
            times["optimizer"] -= times["communication"]

        # (7) clear gradients, advance the clocks by the newly committed tokens
        self._zero_grads()
        self.clock.successful_steps += 1
        self.clock.committed_main_tokens += N
        self.clock.param_version += 1
        self.clock.cumulative_decay += lr * cfg.weight_decay
        for m in self.modules:
            m.after_commit(self, ctx)
        times["other"] = timer.lap()
        for k, v in times.items():
            self.cost.add_time(k, v)
        return StepResult(
            True,
            "ok",
            N,
            loss if weights else ctx.loss_sum / N,
            lr,
            list(ids),
            grad_norm,
            clip_coef,
            clip_coef < 1.0,
            update_norm,
            group_norms,
            times,
            M,
            self._in_shadow,
            domain_tokens,
            domain_means,
        )

    def _handle_nonfinite(
        self, ctx: StepContext, N: int, lr: float, times: dict[str, float], M: int
    ) -> StepResult:
        self._zero_grads()
        self.clock.rejected_steps += 1
        self.emit("step_rejected", reason="nonfinite", sample_ids=ctx.sample_ids, lr=lr, n_tokens=N)
        if self.config.nonfinite_policy == "fail_run":
            raise NonFiniteStepError(
                f"non-finite loss or gradient at data step ending at epoch/pos "
                f"{self.source.state_dict()}; all ranks stop (nonfinite_policy=fail_run)"
            )
        for k, v in times.items():
            self.cost.add_time(k, v)
        return StepResult(
            False,
            "nonfinite",
            N,
            float("nan"),
            lr,
            ctx.sample_ids,
            times=times,
            microbatches=M,
            shadow=self._in_shadow,
        )

    # ---- shadow step ----------------------------------------------------------------------
    def _snapshot(self) -> dict[str, Any]:
        return {
            "params": [p.detach().clone() for p in self.adapter.params],
            "buffers": [b.detach().clone() for _, b in self.adapter.named_buffers()],
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "modules": [
                (copy.deepcopy(m.state_dict()), copy.deepcopy(m.rank_state_dict()))
                for m in self.modules
            ],
            "clock": self.clock.as_dict(),
            "cursor": copy.deepcopy(self.source.state_dict()),
            "rng": capture_rng(self.env.device),
        }

    def _restore(self, snap: dict[str, Any]) -> None:
        with torch.no_grad():
            for p, saved in zip(self.adapter.params, snap["params"], strict=True):
                p.copy_(saved)
            for (_, b), saved in zip(self.adapter.named_buffers(), snap["buffers"], strict=True):
                b.copy_(saved)
        self.optimizer.load_state_dict(copy.deepcopy(snap["optimizer"]))
        for m, (rep, priv) in zip(self.modules, snap["modules"], strict=True):
            m.load_state_dict(copy.deepcopy(rep))
            m.load_rank_state_dict(copy.deepcopy(priv))
        self.clock.load_dict(snap["clock"])
        self.source.load_state_dict(snap["cursor"])
        restore_rng(snap["rng"], self.env.device)
        self._zero_grads()

    @contextlib.contextmanager
    def shadow(self) -> Iterator[Runner]:
        """Trial steps whose effect is rolled back on exit.

        Parameters, buffers, optimizer state, module state, clocks, the data cursor and the RNGs
        are restored. Only ``shadow_steps`` (one per trial step run inside) and the cost counters
        keep what happened. One level only: a shadow copy of the state is held while inside.
        """
        if self._in_shadow:
            raise RuntimeError("shadow() cannot be nested")
        snap = self._snapshot()
        self._in_shadow = True
        self._shadow_steps_run = 0
        try:
            yield self
        finally:
            ran = self._shadow_steps_run
            self._in_shadow = False
            self._restore(snap)
            self.clock.shadow_steps += ran
            self.emit("shadow_exit", steps=ran)
            del snap

    # ---- macro step -----------------------------------------------------------------------
    def commit_macro_step(self, delta: Mapping[str, torch.Tensor]) -> bool:
        """Add a displacement to the parameters. No batch, no backward, no optimizer step; the LR
        clock, ``committed_main_tokens``, ``m``/``v`` and decay are untouched. Increases
        ``macro_steps`` and ``param_version``.

        ``delta`` must be the same on every rank (parameters are replicated). That is checked: the
        key sets are compared, then a checksum of every tensor (sum, position-weighted sum, sum of
        squares in FP64; not a cryptographic hash) is compared across ranks. A non-finite,
        malformed or rank-inconsistent ``delta`` is refused on every rank (returns ``False``) and
        changes nothing.
        """
        names = set(self.adapter.names())
        keys = sorted(delta)
        bad = any(k not in names for k in keys)
        if not bad:
            for k, d in delta.items():
                p = self.adapter.parameter(k)
                if tuple(d.shape) != tuple(p.shape) or not bool(torch.isfinite(d).all()):
                    bad = True
                    break
        reason = "malformed_or_nonfinite"
        if self.env.is_distributed:
            gathered = self.env.all_gather_object(keys)  # same on all ranks afterwards
            if any(g != gathered[0] for g in gathered):
                bad, reason = True, "keys_differ_between_ranks"
        if self.env.any_flag(bad):
            self.emit("macro_rejected", reason=reason)
            return False
        if self.env.is_distributed and not self._delta_consistent(delta, keys):
            self.emit("macro_rejected", reason="delta_differs_between_ranks")
            return False
        with torch.no_grad():
            for k, d in delta.items():
                p = self.adapter.parameter(k)
                p.add_(d.to(device=p.device, dtype=p.dtype))
        self.clock.macro_steps += 1
        self.clock.param_version += 1
        return True

    def _delta_consistent(self, delta: Mapping[str, torch.Tensor], keys: list[str]) -> bool:
        """True on every rank iff every rank holds the same checksum for every tensor."""
        rows = []
        for k in keys:
            flat = delta[k].detach().to(self.env.device, torch.float64).reshape(-1)
            ramp = torch.arange(1, flat.numel() + 1, dtype=torch.float64, device=flat.device)
            rows.append(torch.stack([flat.sum(), (flat * ramp).sum(), (flat * flat).sum()]))
        mine = (
            torch.stack(rows)
            if rows
            else torch.zeros(0, 3, dtype=torch.float64, device=self.env.device)
        )
        lo, hi = mine.clone(), mine.clone()
        self.env.all_reduce(lo, dist.ReduceOp.MIN)
        self.env.all_reduce(hi, dist.ReduceOp.MAX)
        return bool(torch.equal(lo, hi))

    # ---- evaluation -----------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, sample_ids: Sequence[int]) -> EvalResult:
        """Mean token NLL over ``sample_ids`` (split over ranks, summed). Not a training step: no
        clock, cursor or optimizer state changes.

        ``current_microbatch`` is bound around each microbatch forward (as in training: mask,
        ``is_dummy``, sample ids), so a model that reads it (hash routing's document keys) works
        here; in EVAL mode nothing is counted or recorded."""
        ids = list(sample_ids)
        _, slots = self._local_slots(ids)
        was_training = self.adapter.model.training
        self.adapter.model.eval()
        s_local, n_local = 0.0, 0
        try:
            with model_mode(ModelMode.EVAL):
                for mb in self._load_microbatches(slots):
                    if mb.n_tokens == 0:
                        continue
                    self.current_microbatch = mb
                    try:
                        with self._autocast():
                            logits = self._raw_fwd(mb.input_ids)
                    finally:
                        self.current_microbatch = None
                    s_local += float(masked_sum(token_nll(logits, mb.targets), mb.loss_mask))
                    n_local += mb.n_tokens
        finally:
            self.adapter.model.train(was_training)
        s, n = self.env.sum_floats([s_local, float(n_local)])
        return EvalResult(s / n if n else float("nan"), int(n), s)
