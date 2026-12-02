"""Fork helpers of H02-P1 on top of ``physopt.experiments.p1_forks`` (``run_fork_grid``).

A fork restores a parent checkpoint of a ``shampoo_refresh`` run (model, momentum ``m``, Kronecker
factors, stored preconditioners, clock, LR schedule position, data cursor, RNG) and then, in the
arm's ``setup``, installs what the arm changes:

* ``beta1`` (the momentum coefficient) for every matrix group,
* a new event schedule ``arm / K / delta / window / q / schedule_seed`` whose step 0 is the fork's
  first step (an event: the new preconditioner is built from the current factors),
* ``repair`` (``none`` | ``qr_full`` | ``qr_basis``),

while ``m`` and the factors stay as the parent left them. The number of steps is the ``ForkArm``'s.

The *effective* arm configuration is written (a) to ``<evidence dir>/h02_arm.json`` and the
``h02_arm_installed`` event, (b) to the fork's ``cost.json`` / ``manifest.json`` under
``work.extra.h02_arm``, and (c) to the checkpoint the fork saves: the optimizer's parameter groups
(``momentum, arm, K, delta, window, q, schedule_seed, repair``) and per-parameter schedule position
are part of every optimizer checkpoint, and a checkpoint is loaded back with exactly those. A fork
checkpoint therefore resumes as the fork (build the Runner from the checkpoint's RunSpec, load it,
and the optimizer carries the fork's configuration), and can itself be forked again.

Replicate rows
--------------
All arms of a row share the batches of the main stream (same parent checkpoint, same cursor). A
*replicate* row uses another stream: ``cursor_offsets={fork_seed: n}`` advances the data cursor by
``n`` global batches after the checkpoint is loaded (for the pairs whose ``ForkPair.seed`` is
``fork_seed``), identically for every arm of that row. What the existing code supports is exactly
this cursor offset. A different *data seed* is not possible for a resumed run: the source
fingerprint contains the seed and ``load_checkpoint`` refuses a checkpoint whose data fingerprint
differs. (``ForkPair.seed`` itself reseeds only the RNGs; the data order does not depend on them.)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from physopt.experiments.p1_forks import CostMatch, ForkArm, ForkContext, ForkPair, run_fork_grid
from physopt.methods.h02_refresh.diagnostics import (
    ProbeBatch,
    attach_diagnostics,
    find_optimizer,
    install_probe,
)
from physopt.methods.h02_refresh.schedules import DEFAULT_Q, DEFAULT_WINDOW, ScheduleSpec
from physopt.methods.h02_refresh.shampoo import ARM_KEYS, REPAIRS
from physopt.runtime.checkpoint import read_manifest


@dataclass(frozen=True)
class ArmSettings:
    """What one fork arm installs. ``beta1=None`` keeps the parent's momentum coefficient;
    ``delta=None`` is ``K/4`` (read by P, J, Pbal only); ``q`` is read by S only."""

    arm: str
    K: int
    schedule_seed: int = 0
    delta: float | None = None
    window: int = DEFAULT_WINDOW
    q: int = DEFAULT_Q
    repair: str = "none"
    beta1: float | None = None

    def __post_init__(self) -> None:
        ScheduleSpec(self.arm, self.K, self.delta, self.window, self.q, self.schedule_seed)
        if self.repair not in REPAIRS:
            raise ValueError(f"repair must be one of {list(REPAIRS)}, got {self.repair!r}")
        if self.arm == "S" and self.repair != "none":
            raise ValueError("arm S (blend) does not combine with a repair mode")
        if self.beta1 is not None and not 0.0 <= self.beta1 < 1.0:
            raise ValueError(f"beta1 must be in [0, 1), got {self.beta1!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ForkSetup:
    """The ``ForkArm.setup`` callback: installs ``settings``, switches the diagnostics on, registers
    the cost counters and records the effective arm. One instance serves every pair of a grid."""

    def __init__(
        self,
        settings: ArmSettings,
        *,
        timing: bool = False,
        update_rms: bool = False,
        r_t: bool = True,
        report_every: int = 1,
        probe: ProbeBatch | None = None,
        probe_every: int = 0,
        cursor_offsets: Mapping[int, int] | None = None,
    ) -> None:
        if probe_every and probe is None:
            raise ValueError("probe_every needs a ProbeBatch")
        self.settings = settings
        self.timing, self.update_rms, self.r_t = timing, update_rms, r_t
        self.report_every = report_every
        self.probe, self.probe_every = probe, probe_every
        self.cursor_offsets = dict(cursor_offsets or {})

    def __call__(self, context: ForkContext) -> None:
        runner = context.runner
        opt = find_optimizer(runner)
        s = self.settings
        parent = opt.arm_config()
        offset = int(self.cursor_offsets.get(context.seed, 0))
        for _ in range(offset):  # a replicate row: another stretch of the same stream
            runner.source.next_global_batch()
        effective = opt.install_arm(
            arm=s.arm,
            K=s.K,
            delta=s.delta,
            window=s.window,
            q=s.q,
            schedule_seed=s.schedule_seed,
            repair=s.repair,
            momentum=s.beta1,
        )
        attach_diagnostics(
            runner,
            timing=self.timing,
            update_rms=self.update_rms,
            r_t=self.r_t,
            report_every=self.report_every,
        )
        record = {
            "effective": effective,
            "parent": parent,
            "cursor_offset_batches": offset,
            "fork_seed": context.seed,
            "probe_every": self.probe_every,
        }
        context.track_work("h02_refresh", opt.cost_counters)
        context.track_work("h02_arm", lambda: record)  # lands in cost.json / manifest.json
        context.evidence.write_json("h02_arm.json", record)
        context.evidence.event("h02_arm_installed", record)
        if self.probe_every:
            assert self.probe is not None
            install_probe(runner, self.probe, self.probe_every)


def fork_arm(
    name: str,
    settings: ArmSettings,
    steps: int,
    *,
    match: CostMatch | None = None,
    **setup_options: Any,
) -> ForkArm:
    """One ``ForkArm`` (``steps`` main steps after the fork) that installs ``settings``.
    ``setup_options`` go to :class:`ForkSetup` (``timing``, ``update_rms``, ``r_t``, ``report_every``,
    ``probe``, ``probe_every``, ``cursor_offsets``)."""
    return ForkArm(name, steps, match, setup=ForkSetup(settings, **setup_options))


def grid_arms(
    betas: Sequence[float],
    ks: Sequence[int],
    steps: int,
    *,
    arm: str = "F",
    schedule_seed: int = 0,
    repair: str = "none",
    reference: bool = True,
    **setup_options: Any,
) -> list[ForkArm]:
    """The beta1 x K grid of the plan: for every ``beta1`` the ``every`` reference (K = 1, an event
    every step; named ``ref_b<beta1>``) first, then one arm per ``K`` (``<arm>_b<beta1>_K<K>``)."""
    arms = []
    for b in betas:
        if reference:
            arms.append(
                fork_arm(f"ref_b{b:g}", ArmSettings("every", 1, beta1=b), steps, **setup_options)
            )
        for k in ks:
            settings = ArmSettings(arm, k, schedule_seed=schedule_seed, repair=repair, beta1=b)
            arms.append(fork_arm(f"{arm}_b{b:g}_K{k}", settings, steps, **setup_options))
    return arms


def run_h02_forks(
    checkpoints: Sequence[str | Path],
    arms: Sequence[ForkArm],
    *,
    root: str | Path,
    fork_seeds: Sequence[int | None] | None = None,
    **grid_kwargs: Any,
) -> dict[str, Any]:
    """``run_fork_grid`` over ``checkpoints`` (one ``ForkPair`` each; ``fork_seeds[i]`` is the
    pair's ``ForkPair.seed``, ``None`` continues the checkpoint RNG). A replicate row is the same
    checkpoint again with another fork seed that the arms' ``cursor_offsets`` name."""
    seeds = list(fork_seeds) if fork_seeds is not None else [None] * len(checkpoints)
    if len(seeds) != len(checkpoints):
        raise ValueError("one fork seed per checkpoint")
    pairs = [ForkPair(Path(c), seed=s) for c, s in zip(checkpoints, seeds, strict=True)]
    return run_fork_grid(pairs, arms, root=root, **grid_kwargs)


def checkpoint_arm(checkpoint: str | Path) -> dict[str, Any]:
    """The arm configuration a checkpoint carries (what it resumes with): the first matrix group's
    ``momentum, arm, K, delta, window, q, schedule_seed, repair`` from the manifest."""
    manifest = read_manifest(Path(checkpoint))
    for g in manifest["optimizer"]["param_groups"]:
        hyper = g["hyper"]
        if "arm" in hyper:
            return {k: hyper[k] for k in (*ARM_KEYS, "momentum")}
    raise ValueError(f"{checkpoint}: not a shampoo_refresh checkpoint (no arm in the groups)")

