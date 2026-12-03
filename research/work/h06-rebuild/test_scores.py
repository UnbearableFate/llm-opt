import json

import numpy as np
import pytest

from physopt.experiments.h06_rebuild_scores import (
    contrasts,
    effect,
    joint,
    read_scores,
    verdict,
)


def synthetic_tables():
    weights = {"text": [3, 1, 2], "code": [2, 5, 1, 3]}
    counts = {d: {str(i): n for i, n in enumerate(ns)} for d, ns in weights.items()}
    inherited, rebuilt = {}, {}
    for t, factor in ((33, 1), (35, 2)):
        for d, ns in weights.items():
            i = np.arange(len(ns), dtype=float) * 0.25 + 0.5
            i *= factor * (1.5 if d == "code" else 1.0)
            for label, divisor in (("inherited", 1), ("m", 2), ("mv", -2)):
                for arm in ("slow", "fast"):
                    totals = np.array(ns) * (4 + (i / divisor if arm == "fast" else 0))
                    score = {
                        "input_digest": d,
                        "groups": {str(k): (nll, ns[k]) for k, nll in enumerate(totals)},
                        "mean_nll": totals.sum() / sum(ns),
                    }
                    if label == "inherited":
                        inherited[t, arm, d] = score
                    else:
                        rebuilt[t, f"{arm}-{label}", d] = score
    return inherited, rebuilt, counts


def test_one_pcg64_draw_shared_by_treatments_and_times():
    inherited, rebuilt, counts = synthetic_tables()
    report = joint(inherited, rebuilt, counts, (33, 35), 32)
    rng = np.random.Generator(np.random.PCG64(91))
    q = np.zeros(10000)
    for domain, weight, multiplier in (("text", 0.2, 1), ("code", 0.8, 1.5)):
        sizes = np.array(list(counts[domain].values()))
        gaps = (np.arange(len(sizes)) * 0.25 + 0.5) * multiplier
        ids = rng.integers(0, len(sizes), (10000, len(sizes)))
        q += weight * np.average(gaps[ids], weights=sizes[ids], axis=1)
    for key, factor in (("1", 1), ("3", 2)):
        view = report["steps"][key]["q08"]
        assert view["m"]["I"]["interval"] == pytest.approx(np.percentile(q * factor, [2.5, 97.5]))
        assert view["m"]["G_minus_I_over_2"]["interval"] == [0, 0]
        assert view["mv"]["G_plus_I_over_2"]["interval"] == [0, 0]
        assert view["m"]["G_over_I"]["interval"] == [0.5, 0.5]
        assert view["mv"]["G_over_I"]["interval"] == [-0.5, -0.5]
        assert view["m"]["half_difference"] == view["mv"]["half_difference"] == "undetermined"

    row = rebuilt[33, "slow-m", "text"]
    row["input_digest"] = "different"
    with pytest.raises(ValueError, match="differ from the inherited input"):
        joint(inherited, rebuilt, counts, (33, 35), 32)


@pytest.mark.parametrize(
    ("minus", "plus", "label"),
    [
        ([0.01, 1], [1, 2], "retains_more_than_half"),
        ([-1, -0.01], [0.01, 1], "shrinks_by_more_than_half"),
        ([-3, -1], [-2, -0.01], "reverses_beyond_half"),
        ([0, 1], [1, 2], "undetermined"),
        ([-1, 0], [0.2, 1], "undetermined"),
        ([-1, -0.01], [0, 1], "undetermined"),
        ([-3, -1], [-2, 0], "undetermined"),
    ],
)
def test_strict_half_difference_boundaries(minus, plus, label):
    assert effect(minus, plus) == label


@pytest.mark.parametrize(
    ("early", "late_m", "late_mv", "label"),
    [
        ("?", "retain", "retain", "supports_parameters_as_primary_at_this_development_point"),
        ("shrink", "shrink", "?", "contradicts_parameters_as_primary_at_this_development_point"),
        ("?", "retain", "shrink", "investigate_second_moment_or_interaction"),
        ("?", "shrink", "shrink", "undetermined"),
    ],
)
def test_main_point_decisions(early, late_m, late_mv, label):
    names = {
        "retain": "retains_more_than_half",
        "shrink": "shrinks_by_more_than_half",
        "?": "undetermined",
    }
    states = {"32": (early, "?"), "256": (late_m, late_mv)}
    assert (
        verdict(
            {
                t: {
                    "q08": {
                        "m": {"half_difference": names[m]},
                        "mv": {"half_difference": names[mv]},
                    }
                }
                for t, (m, mv) in states.items()
            }
        )
        == label
    )


def test_guard_small_or_unstable_ratio_denominators():
    i = np.array([-0.01, 0.001, 0.015])
    row = contrasts(0.000004, 0.00001, i / 4, i)
    assert row["G_over_I"] is None
    assert row["G_minus_I_over_2"]["interval"] == pytest.approx(np.percentile(-i / 4, [2.5, 97.5]))


def test_group_acceptance_checks_names_counts_and_unique_rows(tmp_path):
    path = tmp_path / "scores.jsonl"
    groups = {"A": [960, 480], "B": [1088, 544]}
    row = {
        "step": 32,
        "arm": "fast",
        "domain": "code",
        "groups": groups,
        "tokens": 1024,
        "rows": 1,
        "input_digest": "fixture",
        "nll_sum": 2048,
        "mean_nll": 2.0,
        "group_nll_sum": 2048,
    }

    def read(*rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return read_scores(path, ("fast",), (32,), {"code": {"A": 480, "B": 544}})

    assert read(row)[32, "fast", "code"] == row
    with pytest.raises(ValueError, match="v2 score coverage"):
        read({**row, "groups": {"X": groups["A"], "B": groups["B"]}})
    with pytest.raises(ValueError, match="v2 score coverage"):
        read({**row, "groups": {"A": [960, 479], "B": [1088, 545]}})
    with pytest.raises(ValueError, match="duplicate"):
        read(row, row)
