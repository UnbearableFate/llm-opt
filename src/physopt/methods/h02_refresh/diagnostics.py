"""Diagnostics of H02-P1 around :class:`ScheduledShampoo` (source section 5).

What is recorded
----------------
* **Every step** (the ``optimizer_report`` event the Runner emits when the optimizer has a report;
  ``reports["shampoo_refresh"]``): event flag, age ``a_t``, schedule step, events so far, S blend
  weight, bytes of the old preconditioner held for blending, and, when switched on, the optimizer time
  split (``factor`` / ``eigh`` / ``qr`` / ``apply`` seconds, CUDA events) and the RMS of the applied
  update per role group.
* **At every event**: ``R_t = ||(P_new - P_old) m||_F / (||P_old m||_F + 1e-12)`` per block, from the
  same momentum, summarised per parameter (layer and role), per role group and globally (median,
  maximum). ``R_t`` is not defined at the very first event of a run (no old preconditioner).
* **Cost counters** (``ScheduledShampoo.cost_counters()``, cumulative for this process): event steps,
  matrices decomposed / QR-repaired, eigh FP64 fallbacks, eigh / QR seconds, bytes of the old
  preconditioners held for blending (current and peak). Seconds need ``timing`` on.
* **Probe loss** (optional, :class:`ProbeBatch`): a fixed batch of the dev split (16 sequences)
  evaluated every ``n`` steps *before* that step's update, i.e. with the parameters the previous
  update produced; the record carries the schedule step and the age of the preconditioner that made
  that update, so it can be folded by phase.

Failures raise :class:`~physopt.methods.h02_refresh.shampoo.RefreshError` from the optimizer step
(the composite wraps it in ``OptimizerStepError``); the Runner's ``fail_run`` policy stops the run.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from physopt.methods.h02_refresh.shampoo import ScheduledShampoo
from physopt.runtime.runner import Runner

REPORT_KEY = "shampoo_refresh"


def find_optimizer(obj: Any) -> ScheduledShampoo:
    """The :class:`ScheduledShampoo` of a Runner, a composite optimizer or the optimizer itself."""
    opt = getattr(obj, "optimizer", obj)
    if isinstance(opt, ScheduledShampoo):
        return opt
    for part in getattr(opt, "parts", ()):
        if isinstance(part.opt, ScheduledShampoo):
            return part.opt
    raise TypeError("no ScheduledShampoo (optimizer 'shampoo_refresh') in this run")


def attach_diagnostics(
    obj: Any,
    *,
    timing: bool = False,
    update_rms: bool = False,
    r_t: bool = True,
    report_every: int = 1,
) -> ScheduledShampoo:
    """Switch the optimizer's diagnostics on or off (``timing`` adds one CUDA synchronisation per
    step; ``update_rms`` one reduction per matrix; ``r_t`` two extra block products per block at
    an event). Events are always reported, other steps every ``report_every``-th."""
    opt = find_optimizer(obj)
    opt.configure_diagnostics(timing=timing, update_rms=update_rms, r_t=r_t, every=report_every)
    return opt


@dataclass(frozen=True)
class ProbeRecord:
    successful_steps: int  # steps completed before the probe
    t_next: int  # schedule step of the update that follows
    age_prev: int | None  # age of the preconditioner behind the last update (None: no update yet)
    loss: float
    n_tokens: int


class ProbeBatch:
    """A fixed evaluation batch (default: the first 16 sequences of the dev split)."""

    def __init__(self, source: Any, sample_ids: Sequence[int]) -> None:
        self.source = source
        self.sample_ids = [int(i) for i in sample_ids]
        if not self.sample_ids:
            raise ValueError("a probe batch needs sample ids")

    @classmethod
    def from_spec(cls, spec: Any, vocab: int, n_sequences: int = 16) -> ProbeBatch:
        """Dev-split source of ``spec``'s data section; the first ``n_sequences`` sequences."""
        from physopt.experiments.driver import SOURCE_FACTORIES

        data = dataclasses.replace(spec.data, split="dev")
        dev = dataclasses.replace(spec, data=data)
        source = SOURCE_FACTORIES[dev.data.kind](dev, vocab)
        return cls(source, range(n_sequences))

    @torch.no_grad()
    def loss(self, runner: Runner) -> tuple[float, int]:
        """Mean token NLL of the probe batch under the runner's current parameters. No clock, cursor
        or optimizer state changes (``Runner.evaluate``)."""
        train_source = runner.source
        runner.source = self.source  # evaluate() reads its samples from the runner's source
        try:
            res = runner.evaluate(self.sample_ids)
        finally:
            runner.source = train_source
        return res.mean_nll, res.n_tokens


def install_probe(runner: Runner, probe: ProbeBatch, every: int) -> list[ProbeRecord]:
    """Evaluate ``probe`` every ``every`` successful steps (``successful_steps % every == 0``, so a
    resumed run continues the same grid) in a post-backward hook; each record is emitted as the
    ``h02_probe`` event and appended to the returned list."""
    if every < 1:
        raise ValueError("probe interval must be >= 1")
    records: list[ProbeRecord] = []
    opt = find_optimizer(runner)

    def hook(r: Runner, ctx: Any) -> None:
        if ctx.shadow or r.clock.successful_steps % every:
            return
        loss, n = probe.loss(r)
        state = next(iter(opt.state.values()), None)
        t_next = int(state["sched_step"]) if state else 0
        # the preconditioner behind the last update was refreshed at ``last_event``
        age_prev = t_next - 1 - int(state["last_event"]) if state and t_next > 0 else None
        rec = ProbeRecord(r.clock.successful_steps, t_next, age_prev, loss, n)
        records.append(rec)
        r.emit("h02_probe", **dataclasses.asdict(rec))

    runner.add_post_backward_hook(hook)
    return records
