"""Routing exposure bookkeeping shared by both recipes: a ``ResearchModule`` that is *not* a research method.

What it does, and only this:

* ``after_backward`` (every executed step, accepted or not): reads the per-layer expert counts that the
  model contributed through ``runner.stats.add`` (summed over all microbatches and ranks by the Runner),
  asserts ``sum_e n_e == k * N`` for every MoE layer (``N`` = the step's global valid-token count), and
  remembers ``consumed_tokens`` (see :meth:`RoutingStatsModule.step_tokens`).
* ``after_commit`` (successful steps only): adds the counts to the committed **exposure** table, computes
  the low-cost telemetry (per-layer load fractions, max/min load ratio, router entropy) and, every
  ``telemetry_every`` committed steps, emits it as a ``moe_routing`` event; ``metrics()`` returns the last
  committed step's values for the metrics writer.
* ``on_commit`` is the hook the reference recipe overrides to move the loss-free biases.

Rejected steps (no valid token, non-finite) never reach ``after_commit``; shadow steps are rolled back
with the module state by the Runner; probe / eval / recompute forwards never add to ``runner.stats``.

Padding rule: positions with ``loss_mask == 0`` (right padding, masked prefixes, the scheduled empty
microbatch) are routed like any token but are **not counted**, so ``N`` is exactly the Runner's
``n_tokens`` and an empty microbatch contributes zeros.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from physopt.runtime.runner import Runner, StepContext


class RoutingCountError(RuntimeError):
    """A routing-count invariant failed (``sum_e n_e != k * N``, wrong keys, or an inconsistent derived ``N``)."""


class RunnerRecorder:
    """Binds a model's :class:`~physopt.models.moe.RoutingRecorder` protocol to a Runner."""

    def __init__(self, runner: Runner, *, telemetry: bool = True, doc_key_fn: Any = None) -> None:
        self.runner = runner
        self.telemetry = telemetry
        self.doc_key_fn = doc_key_fn

    def add(self, key: str, value: torch.Tensor) -> None:
        self.runner.stats.add(key, value)

    def valid_mask(self, shape: tuple[int, int], device: torch.device) -> torch.Tensor | None:
        mb = self.runner.current_microbatch
        if mb is None:
            return None
        if mb.loss_mask.numel() != shape[0] * shape[1]:
            raise RoutingCountError(
                f"formal forward has {shape[0] * shape[1]} tokens but the microbatch mask has {mb.loss_mask.numel()}"
            )
        return (mb.loss_mask.reshape(-1) > 0).to(device)

    def doc_keys(self, shape: tuple[int, int], device: torch.device) -> torch.Tensor | None:
        mb = self.runner.current_microbatch
        if mb is None or self.doc_key_fn is None:
            return None
        keys = self.doc_key_fn(mb)
        if keys.numel() != shape[0] * shape[1]:
            raise RoutingCountError("document keys do not match the forward's token count")
        return keys.reshape(-1).to(device)


class RoutingStatsModule:
    """See the module docstring. ``layers``: decoder-layer indices of the MoE layers (stat prefix ``moe/L{i}``)."""

    name = "moe_routing"

    def __init__(
        self,
        layers: Sequence[int],
        num_experts: int,
        top_k: int,
        *,
        telemetry: bool = True,
        telemetry_every: int = 1,
    ) -> None:
        self.layers = list(layers)
        self.num_experts = num_experts
        self.top_k = top_k
        self.telemetry = telemetry
        self.telemetry_every = max(1, telemetry_every)
        self.exposure = torch.zeros(len(self.layers), num_experts, dtype=torch.float64)
        self.consumed_prev = torch.zeros((), dtype=torch.int64)
        self._pending: tuple[torch.Tensor, dict[str, float], dict[str, Any]] | None = None
        self.last_metrics: dict[str, float | None] = {}
        # the sum_e n_e == k * N check of the last *committed* step: kept with last_metrics (rank-private state
        # that a shadow exit or a resume restores), so it never describes a trial or a rejected step
        self.last_check: dict[str, Any] | None = None
        # the same check for the attempt in flight, set by ``after_backward`` whether or not the attempt ends up
        # committed (a step rejected for a non-finite gradient has been counted and checked). Read it once with
        # :meth:`pop_attempt_check` (a consume-once read: the next call returns ``None`` until another attempt
        # has run its check, so a zero-token step, which never reaches the check, reads ``None``). Not state:
        # restoring module state (shadow exit, checkpoint load) discards an unread one.
        self._attempt_check: dict[str, Any] | None = None

    # ---- ResearchModule state ----------------------------------------------------------------
    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"exposure": self.exposure.clone(), "consumed_prev": self.consumed_prev.clone()}

    def pop_attempt_check(self) -> dict[str, Any] | None:
        """The ``sum_e n_e == k * N`` check of the attempt that ran since the last call (``None`` if none did).

        Consume-once: a reader that calls it after every ``train_step`` (and before the first one) gets exactly the
        attempt it asked about, accepted or rejected for a non-finite gradient; an attempt that never reached the
        check (no valid token) reads ``None``. The committed step's check stays in ``last_check``."""
        check, self._attempt_check = self._attempt_check, None
        return check

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if set(state) != {"exposure", "consumed_prev"}:
            raise ValueError(f"unexpected routing-module state keys {sorted(state)}")
        if tuple(state["exposure"].shape) != tuple(self.exposure.shape):
            raise ValueError("routing exposure shape differs from this model's layers/experts")
        self.exposure = state["exposure"].detach().clone().to(torch.float64).cpu()
        self.consumed_prev = state["consumed_prev"].detach().clone().to(torch.int64).cpu()
        self._pending = None
        self._attempt_check = (
            None  # a restore (shadow exit, checkpoint load) discards an unread attempt
        )

    def rank_state_dict(self) -> dict[str, Any]:
        # the last committed step's telemetry (derived from reduced stats, so identical on every rank): kept
        # with the module so that a shadow exit or a resume brings back the metrics of the step that stands
        return {
            "last_metrics": dict(self.last_metrics),
            "last_check": None if self.last_check is None else dict(self.last_check),
        }

    def load_rank_state_dict(self, state: dict[str, Any]) -> None:
        self.last_metrics = dict(state.get("last_metrics", {}))
        self._attempt_check = None
        check = state.get("last_check")  # absent in checkpoints written before T-0008
        self.last_check = None if check is None else dict(check)

    # ---- the global valid-token count of the step in flight -----------------------------------
    def step_tokens(self, runner: Runner) -> int:
        """Global ``N`` of the step whose forward is running, *derived* from the clock.

        The Runner exposes ``N`` itself (``runner.step_tokens``, which the ``learned_top2`` auxiliary-loss scale
        uses); this derivation is kept as an independent cross-check. The Runner adds ``N`` to
        ``clock.consumed_tokens`` before the first microbatch; this module remembers ``consumed_tokens`` at the
        end of every executed step (and restores it with every checkpoint / shadow exit), so
        ``N = consumed_tokens - remembered``. ``after_backward`` checks both against ``ctx.n_tokens`` every step.
        """
        n = int(runner.clock.consumed_tokens) - int(self.consumed_prev)
        if n <= 0:
            raise RoutingCountError(
                "cannot derive the step's global token count (is RoutingStatsModule registered with the Runner?)"
            )
        return n

    # ---- hooks --------------------------------------------------------------------------------
    def _counts(self, ctx: StepContext) -> torch.Tensor:
        rows = []
        for layer in self.layers:
            key = f"moe/L{layer}/n_e"
            if key not in ctx.stats:
                raise RoutingCountError(
                    f"no routing count for layer {layer} in this step (stats keys: {sorted(ctx.stats)[:6]}...)"
                )
            rows.append(ctx.stats[key].to(torch.float64).reshape(-1))
        return torch.stack(rows) if rows else torch.zeros(0, self.num_experts, dtype=torch.float64)

    def after_backward(self, runner: Runner, ctx: StepContext) -> None:
        derived = int(runner.clock.consumed_tokens) - int(self.consumed_prev)
        if derived != ctx.n_tokens or runner.step_tokens != ctx.n_tokens:
            raise RoutingCountError(
                f"derived step tokens {derived} / runner.step_tokens {runner.step_tokens} != Runner's N "
                f"{ctx.n_tokens}: the module state and the clock are out of step (a Runner that skipped "
                "this module, or a hand-edited clock)"
            )
        self.consumed_prev = torch.tensor(int(runner.clock.consumed_tokens), dtype=torch.int64)
        counts = self._counts(ctx)
        want = float(self.top_k * ctx.n_tokens)
        sums = counts.sum(dim=1)
        ok = bool(torch.all(sums == want))
        check = {
            "ok": ok,
            "k": self.top_k,
            "n_tokens": ctx.n_tokens,
            "k_times_n": want,
            "layer_sums": sums.tolist(),
        }
        if not ok:
            raise RoutingCountError(
                f"sum_e n_e != k*N: layers {self.layers} sums {sums.tolist()} vs k*N = {want} "
                f"(k={self.top_k}, N={ctx.n_tokens})"
            )
        self._attempt_check = check
        self._pending = (counts, self._telemetry(counts, ctx) if self.telemetry else {}, check)

    def after_commit(self, runner: Runner, ctx: StepContext) -> None:
        if self._pending is None:
            raise RoutingCountError("after_commit without a preceding after_backward")
        counts, metrics, check = self._pending
        self._pending = None
        self.exposure += counts
        self.last_metrics = dict(metrics)  # type: ignore[arg-type]
        self.last_check = check
        self.on_commit(runner, ctx, counts)
        if (
            self.telemetry
            and not ctx.shadow  # a shadow step is rolled back: its step number is the next real step's
            and runner.clock.successful_steps % self.telemetry_every == 0
        ):
            runner.emit(
                "moe_routing", step=runner.clock.successful_steps, metrics=self.last_metrics
            )

    def on_commit(self, runner: Runner, ctx: StepContext, counts: torch.Tensor) -> None:
        """Override point (loss-free bias update in the reference recipe). ``counts``: ``[layers, E]``."""

    # ---- telemetry ----------------------------------------------------------------------------
    def _telemetry(self, counts: torch.Tensor, ctx: StepContext) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for i, layer in enumerate(self.layers):
            n_e = counts[i]
            total = float(n_e.sum())
            mean = total / self.num_experts
            hi, lo = float(n_e.max()), float(n_e.min())
            p = f"moe/L{layer}"
            out[f"{p}/load_max_over_mean"] = hi / mean if mean else None
            out[f"{p}/load_min_over_mean"] = lo / mean if mean else None
            out[f"{p}/load_max_over_min"] = hi / lo if lo > 0 else None
            out[f"{p}/experts_active"] = float((n_e > 0).sum())
            frac = n_e / max(total, 1.0)
            out[f"{p}/load_perplexity"] = float(
                torch.exp(-(frac * frac.clamp(min=1e-12).log()).sum())
            )
            ent = ctx.stats.get(f"{p}/entropy_sum")
            out[f"{p}/router_entropy"] = (
                float(ent) / ctx.n_tokens if ent is not None and ctx.n_tokens else None
            )
        return out

    def metrics(self) -> dict[str, float | None]:
        """Telemetry of the last *committed* step (empty before the first one or with telemetry off)."""
        return dict(self.last_metrics)

    def exposure_table(self) -> dict[int, list[float]]:
        return {layer: self.exposure[i].tolist() for i, layer in enumerate(self.layers)}


def is_finite_metrics(metrics: dict[str, float | None]) -> bool:
    return all(v is None or math.isfinite(v) for v in metrics.values())


__all__ = [
    "RoutingCountError",
    "RoutingStatsModule",
    "RunnerRecorder",
    "is_finite_metrics",
]
