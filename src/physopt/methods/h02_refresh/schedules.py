"""Refresh-event schedules of H02-P1 (docs/start/H02_preconditioner_resonance.md section 2).

A schedule is the list of *event steps*, counted from the schedule start (step 0 is always an
event: every arm builds its preconditioner at step 0, so the first update is the same in every
arm). Between events the stored preconditioner is not replaced.

=======  =====================================================================================
arm      gaps inside each window of ``W`` steps
=======  =====================================================================================
``F``    all gaps ``K`` (events at multiples of ``K``; ``W`` plays no role)
``P``    ``[K-d, K+d]`` repeated ``W / (2K)`` times
``J``    an independent random permutation of P's gap multiset in every window
``S``    F's event positions (the new preconditioner is blended in over ``q`` steps: optimizer)
``Pbal`` ``[K-d, K+d, K+d, K-d]`` repeated ``W / (4K)`` times
``every`` ``K = 1``, an event every step
=======  =====================================================================================

``d`` (``delta``) is ``K/4`` unless given; it must come out as an integer for P, J and Pbal. For the
windowed arms (P, J, Pbal) the pattern length (2K, 2K, 4K) must divide ``W`` so that every window
starts with an event and the gaps of a window add up to exactly ``W``. F, S and ``every`` need no
such condition (their events are the multiples of ``K``: the prefix uses K = 10, which does not
divide 1024).

The schedule seed is separate from the model / data seed. Window ``w`` of J is permuted with
``np.random.default_rng(SeedSequence([seed, w]))``: a pure function of ``(seed, w)``, so a resumed
run (or a test) can ask for any window without replaying a random stream, and nothing about the
schedule needs to be saved except its configuration and the step counter.

The age of step ``t`` is ``a_t = t - (last event <= t)``; at an event ``a = 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

ARMS = ("F", "P", "J", "S", "Pbal", "every")
WINDOWED = ("P", "J", "Pbal")
DEFAULT_WINDOW = 1024
DEFAULT_Q = 4


class ScheduleError(ValueError):
    """The schedule configuration is not a valid one."""


@dataclass(frozen=True)
class ScheduleSpec:
    """The configuration of one schedule (the optimizer's ``arm, K, delta, window, q, schedule_seed``).

    ``delta=None`` means ``K/4``. ``delta`` is read by P, J, Pbal only, ``window`` by P, J, Pbal (and
    as the reporting window of the age statistics), ``q`` by S only.
    """

    arm: str
    K: int
    delta: float | None = None
    window: int = DEFAULT_WINDOW
    q: int = DEFAULT_Q
    seed: int = 0

    def __post_init__(self) -> None:
        def is_int(v: Any) -> bool:
            return isinstance(v, int) and not isinstance(v, bool)

        if self.arm not in ARMS:
            raise ScheduleError(f"unknown schedule arm {self.arm!r}; arms: {list(ARMS)}")
        for name in ("K", "window", "q", "seed"):
            if not is_int(getattr(self, name)):
                raise ScheduleError(
                    f"schedule {name} must be an integer, got {getattr(self, name)!r}"
                )
        if self.K < 1:
            raise ScheduleError(f"schedule K must be >= 1, got {self.K}")
        if self.window < 1:
            raise ScheduleError(f"schedule window must be >= 1, got {self.window}")
        if self.q < 1:
            raise ScheduleError(f"schedule q must be >= 1, got {self.q}")
        if self.seed < 0:
            raise ScheduleError(f"schedule seed must be >= 0, got {self.seed}")
        if self.arm == "every" and self.K != 1:
            raise ScheduleError(f"arm 'every' is K = 1 (an event every step), got K = {self.K}")
        if self.arm == "S" and self.K < self.q:
            raise ScheduleError(
                f"arm S blends over q = {self.q} steps and needs K >= q so that blends do not "
                f"overlap, got K = {self.K}"
            )
        if self.arm in WINDOWED:
            d = self.resolved_delta()  # raises unless an integer in [1, K-1]
            del d
            if self.window % self.pattern_length() != 0:
                raise ScheduleError(
                    f"arm {self.arm}: the window ({self.window}) must be a multiple of the "
                    f"pattern length ({self.pattern_length()} = "
                    f"{self.pattern_length() // self.K}K, K = {self.K})"
                )

    # ---- derived values ----------------------------------------------------------------------
    def resolved_delta(self) -> int:
        """``delta`` as an integer (``K/4`` when not given). Only P, J and Pbal have one."""
        raw = self.K / 4 if self.delta is None else self.delta
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw != int(raw):
            raise ScheduleError(
                f"arm {self.arm}: delta = {raw!r} (K = {self.K}) is not an integer number of steps"
            )
        d = int(raw)
        if not 1 <= d < self.K:
            raise ScheduleError(
                f"arm {self.arm}: need 1 <= delta < K, got delta = {d}, K = {self.K}"
            )
        return d

    def pattern_length(self) -> int:
        """Steps covered by one repeat of the gap pattern (P, J: 2K; Pbal: 4K)."""
        return {"P": 2, "J": 2, "Pbal": 4}[self.arm] * self.K

    def pattern(self) -> tuple[int, ...]:
        """The gap pattern of P / J (J permutes it) and Pbal."""
        d = self.resolved_delta()
        k = self.K
        if self.arm in ("P", "J"):
            return (k - d, k + d)
        if self.arm == "Pbal":
            return (k - d, k + d, k + d, k - d)
        raise ScheduleError(f"arm {self.arm} has no gap pattern")

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "K": self.K,
            "delta": self.delta,
            "window": self.window,
            "q": self.q,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class WindowStats:
    """Age statistics of one complete window (steps ``[start, start + window)``)."""

    index: int
    start: int
    events: int
    age_hist: tuple[int, ...]  # age_hist[a] = number of steps of the window with age a
    mean_age: float
    max_age: int
    # gaps between consecutive events inside the window, the last one up to the window end (for the
    # windowed arms the next window starts with an event, so it is a full gap)
    gaps: tuple[int, ...]


class EventSchedule:
    """Event steps of one :class:`ScheduleSpec` (relative to the schedule start)."""

    def __init__(self, spec: ScheduleSpec) -> None:
        self.spec = spec
        self._windows: dict[int, np.ndarray] = {}  # window index -> absolute event steps

    # ---- windows of the windowed arms --------------------------------------------------------
    def window_gaps(self, w: int) -> np.ndarray:
        """Gaps of window ``w`` in order (only P, J, Pbal): they add up to ``window``."""
        s = self.spec
        if s.arm not in WINDOWED:
            raise ScheduleError(f"arm {s.arm} has no windows")
        reps = s.window // s.pattern_length()
        gaps = np.tile(np.asarray(s.pattern(), dtype=np.int64), reps)
        if s.arm == "J":
            rng = np.random.default_rng(np.random.SeedSequence([s.seed, int(w)]))
            gaps = rng.permutation(gaps)
        return gaps

    def _window_events(self, w: int) -> np.ndarray:
        ev = self._windows.get(w)
        if ev is None:
            gaps = self.window_gaps(w)
            offsets = np.concatenate([[0], np.cumsum(gaps)[:-1]])  # last gap ends at the window end
            ev = w * self.spec.window + offsets
            self._windows[w] = ev
            if len(self._windows) > 4096:  # bounded cache; a window is cheap to rebuild
                self._windows.pop(next(iter(self._windows)))
        return ev

    # ---- queries -----------------------------------------------------------------------------
    def is_event(self, t: int) -> bool:
        if t < 0:
            raise ValueError("step must be >= 0")
        s = self.spec
        if s.arm not in WINDOWED:
            return t % s.K == 0
        ev = self._window_events(t // s.window)
        i = int(np.searchsorted(ev, t))
        return i < len(ev) and int(ev[i]) == t

    def last_event(self, t: int) -> int:
        """The latest event step ``<= t`` (every window starts with an event, so it exists)."""
        if t < 0:
            raise ValueError("step must be >= 0")
        s = self.spec
        if s.arm not in WINDOWED:
            return t - t % s.K
        ev = self._window_events(t // s.window)
        return int(ev[int(np.searchsorted(ev, t, side="right")) - 1])

    def age(self, t: int) -> int:
        return t - self.last_event(t)

    def events(self, n_steps: int) -> np.ndarray:
        """All event steps ``< n_steps`` (ascending ``int64``)."""
        if n_steps < 0:
            raise ValueError("n_steps must be >= 0")
        s = self.spec
        if s.arm not in WINDOWED:
            return np.arange(0, n_steps, s.K, dtype=np.int64)
        n_windows = -(-n_steps // s.window)
        if n_windows == 0:
            return np.zeros(0, dtype=np.int64)
        ev = np.concatenate([self._window_events(w) for w in range(n_windows)])
        return ev[ev < n_steps]

    def ages(self, n_steps: int) -> np.ndarray:
        """``a_t`` for ``t = 0 .. n_steps - 1`` reconstructed from the event list."""
        ev = self.events(n_steps)
        t = np.arange(n_steps, dtype=np.int64)
        if n_steps == 0:
            return t
        return t - ev[np.searchsorted(ev, t, side="right") - 1]

    def window_stats(self, w: int) -> WindowStats:
        """Age histogram, mean, maximum and event count of the complete window ``w``."""
        s = self.spec
        start, stop = w * s.window, (w + 1) * s.window
        ages = self.ages(stop)[start:stop]
        ev = self.events(stop)
        inside = ev[ev >= start]
        gaps = np.diff(np.concatenate([inside, [stop]])) if len(inside) else np.zeros(0, np.int64)
        hist = np.bincount(ages, minlength=int(ages.max()) + 1)
        return WindowStats(
            index=w,
            start=start,
            events=len(inside),
            age_hist=tuple(int(c) for c in hist),
            mean_age=float(ages.mean()),
            max_age=int(ages.max()),
            gaps=tuple(int(g) for g in gaps),
        )

    def complete_windows(self, n_steps: int) -> list[WindowStats]:
        """Stats of every complete window inside ``n_steps`` steps (the tail is not reported)."""
        return [self.window_stats(w) for w in range(n_steps // self.spec.window)]
