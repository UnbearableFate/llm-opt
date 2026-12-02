"""Rank-consistent decisions (docs/constraints.md; H00 section 6.3).

A decision that changes *what collectives a step runs* (refresh the preconditioner now? accept or
reject this basis? how many solver iterations?) must be made once and then taken by every rank. The
pattern is: rank 0 decides, the result is broadcast, everybody acts on the broadcast value. Every
rank then executes the same collectives in the same order with the same shapes, whatever the
decision was (and whatever rank 0's decision procedure did, including failing).

:func:`decide_on_rank0` (``physopt.runtime.dist``) is the general form for picklable results.
:func:`decide_int_on_rank0` / :func:`decide_flag_on_rank0` are the cheap form for the common case of
one integer or boolean per step: one broadcast of a fixed ``int64[2]`` tensor, always the same
shape, so a failing decision procedure on rank 0 cannot desynchronise the collective sequence (all
ranks raise :class:`~physopt.runtime.dist.RankZeroError` instead).

:class:`RefreshGate` is the worked example: "does this step refresh the second-order factors?" is
decided on rank 0 by a policy that may depend on rank-0-only information (here: a private RNG), and
the owners then refresh or skip together.
"""

from __future__ import annotations

import random
from collections.abc import Callable

import torch
import torch.distributed as dist

from physopt.runtime.dist import DistEnv, RankZeroError


def decide_int_on_rank0(env: DistEnv, fn: Callable[[], int]) -> int:
    """``fn()`` is evaluated on rank 0 only; every rank returns its (integer) result. If ``fn``
    raises on rank 0, every rank raises :class:`RankZeroError`."""
    box = torch.zeros(2, dtype=torch.int64, device=env.device)  # [ok, value]
    original: BaseException | None = None
    if env.rank == 0:
        try:
            box[1] = int(fn())
            box[0] = 1
        except Exception as exc:  # noqa: BLE001 - the failure is the broadcast payload
            original = exc
    if env.is_distributed:
        dist.broadcast(box, src=0)
    ok, value = (int(x) for x in box.tolist())
    if not ok:
        raise RankZeroError("decision procedure failed on rank 0") from original
    return value


def decide_flag_on_rank0(env: DistEnv, fn: Callable[[], bool]) -> bool:
    return bool(decide_int_on_rank0(env, lambda: 1 if fn() else 0))


class RefreshGate:
    """Example: refresh the preconditioner on a rank-0-decided schedule.

    Rank 0 draws from its own RNG (information the other ranks do not have), so the decision cannot
    be recomputed locally; ``should_refresh(step)`` broadcasts it. ``state_dict`` is what a
    research module would put into its (replicated) checkpoint state.
    """

    def __init__(self, env: DistEnv, probability: float, seed: int = 0) -> None:
        self.env = env
        self.probability = probability
        self._rng = random.Random(seed)  # only rank 0's generator is ever consulted
        self.decisions: list[int] = []

    def should_refresh(self, step: int) -> bool:
        flag = decide_flag_on_rank0(
            self.env, lambda: step == 0 or self._rng.random() < self.probability
        )
        self.decisions.append(int(flag))
        return flag

    def state_dict(self) -> dict[str, list[int]]:
        return {"decisions": list(self.decisions)}
