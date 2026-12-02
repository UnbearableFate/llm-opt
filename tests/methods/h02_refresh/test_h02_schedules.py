"""Event schedules F / P / J / S / Pbal / every: gap multisets, age statistics per complete window,
determinism of J, S positions, ages reconstructed from events, validation."""

from collections import Counter

import numpy as np
import pytest

from physopt.methods.h02_refresh.schedules import (
    ARMS,
    EventSchedule,
    ScheduleError,
    ScheduleSpec,
)

W = 1024
KS = [8, 16, 32, 64]


def sched(arm, K, **kw):
    return EventSchedule(ScheduleSpec(arm, K, **kw))


def gaps_of(s, w):
    ev = s.events((w + 1) * s.spec.window)
    inside = ev[(ev >= w * s.spec.window)]
    return np.diff(np.concatenate([inside, [(w + 1) * s.spec.window]]))


@pytest.mark.parametrize("K", KS)
def test_f_events_are_multiples_of_k_and_step_zero_is_an_event(K):
    s = sched("F", K)
    ev = s.events(5 * W)
    assert ev[0] == 0 and (np.diff(ev) == K).all() and len(ev) == 5 * W // K
    assert all(s.is_event(int(t)) for t in ev[:10]) and not s.is_event(1)


def test_every_arm_is_an_event_every_step_and_needs_k_one():
    s = sched("every", 1)
    assert s.events(50).tolist() == list(range(50))
    assert all(s.age(t) == 0 for t in range(50))
    with pytest.raises(ScheduleError, match="K = 1"):
        ScheduleSpec("every", 4)


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_starts_with_an_event_at_step_zero(arm):
    K = 1 if arm == "every" else 16
    s = sched(arm, K)
    assert s.is_event(0) and s.last_event(0) == 0 and s.age(0) == 0


@pytest.mark.parametrize("K", KS)
def test_p_gap_pattern_and_window_arithmetic(K):
    d = K // 4
    s = sched("P", K)
    for w in range(3):
        g = gaps_of(s, w)
        assert g.sum() == W
        assert g.tolist() == [K - d, K + d] * (W // (2 * K))
        assert len(g) == W // K  # the same number of events as F
    assert s.window_stats(0).events == W // K


@pytest.mark.parametrize("K", KS)
def test_pbal_pattern(K):
    d = K // 4
    g = gaps_of(sched("Pbal", K), 0)
    assert g.tolist() == [K - d, K + d, K + d, K - d] * (W // (4 * K))


@pytest.mark.parametrize("K", KS)
def test_p_and_j_share_gap_multiset_age_histogram_mean_max_and_event_count(K):
    p, j, f = sched("P", K), sched("J", K, seed=7), sched("F", K)
    for w in range(6):  # complete windows
        sp, sj, sf = p.window_stats(w), j.window_stats(w), f.window_stats(w)
        assert Counter(sp.gaps) == Counter(sj.gaps)
        assert sp.age_hist == sj.age_hist
        assert sp.mean_age == sj.mean_age and sp.max_age == sj.max_age
        assert sp.events == sj.events == sf.events == W // K
    # the control is not vacuous: the orders differ, and so do F's statistics (mean age, max age)
    assert p.events(W).tolist() != j.events(W).tolist()
    assert p.window_stats(0).mean_age != f.window_stats(0).mean_age
    assert p.window_stats(0).max_age > f.window_stats(0).max_age


def test_j_is_deterministic_for_a_seed_and_differs_across_seeds_and_windows():
    a, a2, b = sched("J", 16, seed=3), sched("J", 16, seed=3), sched("J", 16, seed=4)
    assert a.events(4 * W).tolist() == a2.events(4 * W).tolist()
    assert a.events(4 * W).tolist() != b.events(4 * W).tolist()
    assert gaps_of(a, 0).tolist() != gaps_of(a, 1).tolist()  # an independent permutation per window
    # asking for a window out of order gives the same answer (a pure function of seed and window)
    late = sched("J", 16, seed=3)
    assert late.window_stats(5).gaps == a.window_stats(5).gaps


def test_s_positions_equal_f():
    for K in KS:
        assert sched("S", K).events(3 * W).tolist() == sched("F", K).events(3 * W).tolist()


@pytest.mark.parametrize(
    "arm,K", [("F", 8), ("P", 16), ("J", 16), ("S", 32), ("Pbal", 16), ("every", 1)]
)
def test_ages_are_reconstructed_from_events(arm, K):
    s = sched(arm, K, seed=2)
    n = 2 * W + 77
    ev = set(s.events(n).tolist())
    brute, last = [], None
    for t in range(n):
        if t in ev:
            last = t
        brute.append(t - last)
    assert s.ages(n).tolist() == brute
    assert [s.age(t) for t in range(0, n, 13)] == brute[::13]
    assert [s.is_event(t) for t in range(300)] == [t in ev for t in range(300)]
    assert all(s.last_event(t) == t - brute[t] for t in range(0, n, 17))


def test_window_stats_cover_complete_windows_only_and_age_histogram_is_consistent():
    s = sched("P", 16)
    stats = s.complete_windows(2 * W + 500)
    assert len(stats) == 2
    for st in stats:
        assert sum(st.age_hist) == W and st.max_age == len(st.age_hist) - 1
        assert st.mean_age == pytest.approx(sum(a * c for a, c in enumerate(st.age_hist)) / W)


def test_f_with_k_10_does_not_need_k_to_divide_the_window():
    s = sched("F", 10)  # the prefix: a value outside the grid, 1024 % 10 != 0
    assert s.events(35).tolist() == [0, 10, 20, 30]
    assert s.window_stats(0).events == 103


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"arm": "Q", "K": 8}, "unknown schedule arm"),
        ({"arm": "P", "K": 10}, "not an integer"),  # delta = 2.5
        ({"arm": "P", "K": 16, "window": 1000}, "multiple of the pattern length"),
        ({"arm": "Pbal", "K": 16, "window": 96}, "multiple of the pattern length"),
        ({"arm": "J", "K": 16, "delta": 16}, "1 <= delta < K"),
        ({"arm": "J", "K": 16, "delta": 0}, "1 <= delta < K"),
        ({"arm": "S", "K": 3, "q": 4}, "K >= q"),
        ({"arm": "F", "K": 0}, "K must be >= 1"),
        ({"arm": "F", "K": 8, "seed": -1}, "seed must be >= 0"),
        ({"arm": "F", "K": 8, "window": 0}, "window must be >= 1"),
        ({"arm": "F", "K": 8.0}, "integer"),
        ({"arm": "P", "K": 16, "delta": 2.5}, "not an integer"),
    ],
)
def test_invalid_schedules_are_refused(kwargs, match):
    with pytest.raises(ScheduleError, match=match):
        ScheduleSpec(**kwargs)


def test_delta_default_is_k_over_four_and_explicit_delta_is_used():
    assert ScheduleSpec("P", 32).resolved_delta() == 8
    s = sched("P", 16, delta=2)
    assert gaps_of(s, 0).tolist() == [14, 18] * 32
