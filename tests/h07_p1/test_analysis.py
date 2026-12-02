"""Gate analysis on synthetic per-sequence arrays with known retention and gate outcomes."""

import numpy as np
import pytest

from physopt.experiments.h07_p1.analysis import (
    analyze_checkpoint,
    boot_values,
    bootstrap_counts,
    gate1,
    render_markdown,
    value,
)

N = 400
TOK = 100


def _evals(v0, deltas, *, noise=0.0, seed=0, base=None):
    """Per-sequence arrays whose token-weighted V equals ``v0 - delta`` (noise averages out).

    ``deltas`` maps arm -> {step: improvement below V_0}. With ``noise == 0`` every sequence
    improves by exactly the arm's delta, so the paired difference has no spread."""
    g = np.random.default_rng(seed)
    tokens = np.full(N, TOK, dtype=np.int64)
    base = g.normal(v0, 0.6, N) if base is None else base
    out = {"full": {0: (base * tokens, tokens)}}
    for arm, by_step in deltas.items():
        out.setdefault(arm, {})
        for step, delta in by_step.items():
            eps = g.normal(0.0, noise, N)
            eps -= eps.mean()  # keep the mean improvement exactly `delta`
            out[arm][step] = ((base - delta + eps) * tokens, tokens)
    return out


def _check(v0, full, p8, p16, *, steps=(128,), noise=0.0, seed=0, extra=None):
    deltas = {
        "full": {s: full for s in steps},
        "proj8": {s: p8 for s in steps},
        "proj16": {s: p16 for s in steps},
    }
    if extra:
        deltas.update(extra)
    return _evals(v0, deltas, noise=noise, seed=seed)


@pytest.fixture(scope="module")
def counts():
    return bootstrap_counts(N, 2000, 0)


def test_bootstrap_counts_are_reproducible_and_resample_sequences(counts):
    again = bootstrap_counts(N, 2000, 0)
    assert np.array_equal(counts, again)
    assert counts.shape == (2000, N) and np.all(counts.sum(axis=1) == N)
    assert not np.array_equal(counts, bootstrap_counts(N, 2000, 1))


def test_known_retention_and_identifiability(counts):
    evals = _check(3.0, 0.060, 0.057, 0.0582)  # R_8 = 0.95, R_16 = 0.97
    res = analyze_checkpoint(evals, None, counts=counts)
    assert res["v0"] == pytest.approx(value(*evals["full"][0]))
    assert res["status"] == "identifiable" and res["judged_horizon"] == 128
    assert res["primary"]["delta_base"] == pytest.approx(0.060, abs=1e-12)
    assert res["primary"]["identifiable"] and res["primary"]["delta_base_interval"][0] > 0
    row8, row16 = res["gate_retention"]["proj8"], res["gate_retention"]["proj16"]
    assert row8["retention"] == pytest.approx(0.95, abs=1e-9)
    assert row16["retention"] == pytest.approx(0.97, abs=1e-9)
    assert row8["interval"][0] == pytest.approx(0.95, abs=1e-9)  # no spread without noise
    assert row8["resamples_undefined"] == 0


def test_noise_widens_the_interval_but_keeps_the_point_estimate(counts):
    quiet = analyze_checkpoint(_check(3.0, 0.060, 0.057, 0.058), None, counts=counts)
    noisy = analyze_checkpoint(_check(3.0, 0.060, 0.057, 0.058, noise=0.05), None, counts=counts)
    q, n = quiet["gate_retention"]["proj8"], noisy["gate_retention"]["proj8"]
    assert n["retention"] == pytest.approx(q["retention"], abs=1e-9)
    assert (n["interval"][1] - n["interval"][0]) > (q["interval"][1] - q["interval"][0])
    assert n["interval"][0] < n["retention"] < n["interval"][1]


def test_identifiable_iff_the_2p5_percent_quantile_is_positive(counts):
    # paired noise makes a small improvement indistinguishable from zero
    flat = _check(3.0, 0.002, 0.0019, 0.0019, noise=0.12, seed=3)
    res = analyze_checkpoint(flat, None, counts=counts)
    lo, hi = res["primary"]["delta_base_interval"]
    assert lo < 0 < hi and not res["primary"]["identifiable"]
    assert res["status"] == "needs_extension" and res["gate_retention"] == {}
    assert res["judged_horizon"] is None


def _three(counts, specs):
    return {name: analyze_checkpoint(ev, ext, counts=counts) for name, (ev, ext) in specs.items()}


def test_gate_passes_when_one_rank_holds_at_every_identifiable_checkpoint(counts):
    good = _check(3.0, 0.06, 0.057, 0.050)  # R_8 = 0.95, R_16 = 0.833
    ok16 = _check(3.1, 0.06, 0.050, 0.057)  # R_8 = 0.833, R_16 = 0.95
    results = _three(counts, {"A": (good, None), "B": (good, None), "C": (good, None)})
    g = gate1(results)
    assert g["outcome"] == "pass" and g["final"]
    assert g["by_rank"]["8"]["holds"] and not g["by_rank"]["16"]["holds"]
    assert g["by_rank"]["16"]["failing"] == ["A", "B", "C"]
    mixed = gate1(_three(counts, {"A": (good, None), "B": (ok16, None), "C": (good, None)}))
    assert mixed["outcome"] == "fail"  # rank 8 fails at B, rank 16 at A and C
    assert not mixed["by_rank"]["8"]["holds"] and not mixed["by_rank"]["16"]["holds"]
    assert mixed["by_rank"]["8"]["failing"] == ["B"] and mixed["final"]


def test_threshold_is_inclusive_and_uses_the_point_estimate(counts):
    exactly = _check(3.0, 0.06, 0.054, 0.054)  # R = 0.9 exactly
    below = _check(3.0, 0.06, 0.0539, 0.0539)
    assert gate1(_three(counts, {"A": (exactly, None), "B": (exactly, None)}))["outcome"] == "pass"
    out = gate1(_three(counts, {"A": (exactly, None), "B": (below, None)}))
    assert out["outcome"] == "fail"


def test_fewer_than_two_identifiable_checkpoints_is_undetermined(counts):
    good = _check(3.0, 0.06, 0.057, 0.057)
    flat = _check(3.0, 0.002, 0.0019, 0.0019, noise=0.12, seed=3)
    only_one = gate1(_three(counts, {"A": (good, None), "B": (flat, None), "C": (flat, None)}))
    assert only_one["outcome"] == "undetermined"
    assert only_one["awaiting_extension"] == ["B", "C"] and not only_one["final"]
    assert only_one["identifiable_checkpoints"] == ["A"]
    none = gate1(_three(counts, {"A": (flat, None), "B": (flat, None)}))
    assert none["outcome"] == "undetermined" and none["identifiable_checkpoints"] == []


def test_a_provisional_fail_with_two_identifiable_checkpoints_is_already_final(counts):
    bad = _check(3.0, 0.06, 0.03, 0.03)  # R = 0.5 at both ranks
    flat = _check(3.0, 0.002, 0.0019, 0.0019, noise=0.12, seed=3)
    g = gate1(_three(counts, {"A": (bad, None), "B": (bad, None), "C": (flat, None)}))
    assert g["outcome"] == "fail" and g["final"] and g["awaiting_extension"] == ["C"]


def test_extension_to_512_decides_a_checkpoint_the_128_step_horizon_could_not(counts):
    flat128 = _check(3.0, 0.002, 0.0019, 0.0019, noise=0.12, seed=3)
    long = _evals(
        3.0,
        {
            "full": {512: 0.20},
            "proj8": {512: 0.19},  # R = 0.95 at 512
            "proj16": {512: 0.196},
        },
        noise=0.01,
        seed=4,
        base=flat128["full"][0][0] / TOK,
    )
    res = analyze_checkpoint(flat128, long, counts=counts)
    assert not res["primary"]["identifiable"] and res["extension"]["identifiable"]
    assert res["status"] == "identifiable" and res["judged_horizon"] == 512
    assert res["gate_retention"]["proj8"]["horizon"] == 512
    assert res["gate_retention"]["proj8"]["retention"] == pytest.approx(0.95, abs=1e-6)
    good = _check(3.0, 0.06, 0.057, 0.057)
    g = gate1(_three(counts, {"A": (good, None), "B": (flat128, long)}))
    assert g["outcome"] == "pass" and g["final"] and g["identifiable_checkpoints"] == ["A", "B"]
    # still not identifiable at 512: excluded; then one identifiable checkpoint is undetermined
    weak = _evals(
        3.0,
        {"full": {512: 0.003}, "proj8": {512: 0.003}, "proj16": {512: 0.003}},
        noise=0.2,
        seed=5,
        base=flat128["full"][0][0] / TOK,
    )
    res = analyze_checkpoint(flat128, weak, counts=counts)
    assert res["status"] == "excluded" and res["extension"]["identifiable"] is False
    g = gate1(_three(counts, {"A": (good, None), "B": (flat128, weak)}))
    assert g["outcome"] == "undetermined" and g["final"] and g["excluded_checkpoints"] == ["B"]


def test_descriptive_arms_and_intermediate_steps(counts):
    extra = {
        "comp8": {32: 0.001, 64: 0.002, 128: 0.004},
        "fresh8": {32: 0.012, 64: 0.025, 128: 0.058},
        "fresh16": {128: 0.059},
    }
    steps = (32, 64, 128)
    evals = _check(3.0, 0.06, 0.057, 0.058, steps=steps, extra=extra)
    res = analyze_checkpoint(evals, None, counts=counts)
    assert set(res["retention_by_step"]) == {"proj8", "proj16", "comp8", "fresh8", "fresh16"}
    assert res["retention_by_step"]["comp8"]["128"]["retention"] == pytest.approx(0.004 / 0.06)
    assert res["retention_by_step"]["fresh8"]["128"]["retention"] == pytest.approx(0.058 / 0.06)
    assert set(res["retention_by_step"]["fresh16"]) == {"128"}
    assert set(res["v_curves"]["proj8"]) == {"32", "64", "128"}
    assert res["v_curves"]["full"]["0"] == pytest.approx(res["v0"])


def test_mismatched_sequence_sets_are_refused(counts):
    evals = _check(3.0, 0.06, 0.057, 0.057)
    evals["proj8"][128] = (evals["proj8"][128][0][:-1], evals["proj8"][128][1][:-1])
    with pytest.raises(ValueError, match="different numbers"):
        analyze_checkpoint(evals, None, counts=counts)
    other = _check(3.0, 0.06, 0.057, 0.057)
    other["proj8"][128] = (other["proj8"][128][0], other["proj8"][128][1] + 1)
    with pytest.raises(ValueError, match="token counts"):
        analyze_checkpoint(other, None, counts=counts)


def test_boot_values_are_token_weighted_means(counts):
    g = np.random.default_rng(1)
    tokens = g.integers(50, 150, N)
    nll = g.normal(3, 0.5, N) * tokens
    boot = boot_values(nll, tokens, counts)
    manual = (counts[7] @ nll) / (counts[7] @ tokens)
    assert boot[7] == pytest.approx(manual)
    assert abs(boot.mean() - value(nll, tokens)) < 0.02


def test_markdown_report_lists_the_gate_and_the_tables(counts):
    good = _check(3.0, 0.06, 0.057, 0.057)
    results = _three(counts, {"A": (good, None), "B": (good, None)})
    summary = {
        "gate1": gate1(results),
        "checkpoints": results,
        "validity": {},
        "missing_checkpoints": [],
    }
    text = render_markdown(summary)
    assert "**Gate 1: pass**" in text and "| A |" in text and "proj8" in text


# ---- completeness: configured horizons and forks (review RV-0049 F2) ----------------------------
def _flat():
    return _check(3.0, 0.002, 0.0019, 0.0019, noise=0.12, seed=3)


def test_matching_horizon_changes_nothing(counts):
    evals = _check(3.0, 0.06, 0.057, 0.058)
    plain = analyze_checkpoint(evals, None, counts=counts)
    checked = analyze_checkpoint(evals, None, counts=counts, horizon=128, extension_horizon=512)
    assert checked["status"] == "identifiable" and checked["problems"] == []
    assert checked["gate_retention"] == plain["gate_retention"]


def test_a_truncated_full_arm_is_incomplete_not_judged_at_the_step_it_reached(counts):
    truncated = _check(3.0, 0.06, 0.057, 0.057, steps=(64,))
    res = analyze_checkpoint(truncated, None, counts=counts, horizon=128)
    assert res["status"] == "incomplete" and res["judged_horizon"] is None
    assert "end at step 64" in res["problems"][0] and "128" in res["problems"][0]
    only_v0 = {"full": {0: truncated["full"][0]}}  # the arm died before its first evaluation
    assert analyze_checkpoint(only_v0, None, counts=counts, horizon=128)["status"] == "incomplete"


def test_a_missing_projection_arm_at_the_judged_step_is_incomplete(counts):
    evals = _check(3.0, 0.06, 0.057, 0.057)
    del evals["proj16"]
    res = analyze_checkpoint(evals, None, counts=counts, horizon=128)
    assert res["status"] == "incomplete" and "proj16 has no evaluation" in res["problems"][0]


def test_a_truncated_extension_is_incomplete(counts):
    flat = _flat()
    ext = _evals(
        3.0,
        {"full": {256: 0.1}, "proj8": {256: 0.095}, "proj16": {256: 0.098}},
        base=flat["full"][0][0] / TOK,
    )
    res = analyze_checkpoint(flat, ext, counts=counts, horizon=128, extension_horizon=512)
    assert res["status"] == "incomplete" and "end at step 256" in res["problems"][0]
    # without the configured horizon it would have been judged at 256 (the old behaviour)
    assert analyze_checkpoint(flat, ext, counts=counts)["judged_horizon"] == 256


def test_a_pass_is_not_final_while_a_fork_or_a_checkpoint_is_incomplete(counts):
    good = _check(3.0, 0.06, 0.057, 0.057)
    truncated = _check(3.0, 0.06, 0.057, 0.057, steps=(64,))
    two = _three(counts, {"A": (good, None), "B": (good, None)})
    missing_fork = gate1(two, expected=("A", "B", "C"))
    assert missing_fork["outcome"] == "pass" and not missing_fork["final"]
    assert missing_fork["missing_checkpoints"] == ["C"]
    assert gate1(two, expected=("A", "B"))["final"]  # nothing missing: final
    assert gate1(two)["final"]  # default: the checkpoints given
    three = {
        **two,
        "C": analyze_checkpoint(truncated, None, counts=counts, horizon=128),
    }
    incomplete = gate1(three, expected=("A", "B", "C"))
    assert incomplete["outcome"] == "pass" and not incomplete["final"]
    assert incomplete["incomplete_checkpoints"] == ["C"]
    assert incomplete["identifiable_checkpoints"] == ["A", "B"]  # C does not count either way


def test_a_fail_and_an_undetermined_outcome_with_missing_forks(counts):
    bad = _check(3.0, 0.06, 0.03, 0.03)
    two_bad = _three(counts, {"A": (bad, None), "B": (bad, None)})
    g = gate1(two_bad, expected=("A", "B", "C"))
    assert g["outcome"] == "fail" and g["final"]  # more checkpoints cannot undo a failing rank
    one = _three(counts, {"A": (_check(3.0, 0.06, 0.057, 0.057), None)})
    g = gate1(one, expected=("A", "B", "C"))
    assert g["outcome"] == "undetermined" and not g["final"]
    assert g["missing_checkpoints"] == ["B", "C"]


def test_markdown_lists_incomplete_checkpoints_and_missing_forks(counts):
    good = _check(3.0, 0.06, 0.057, 0.057)
    results = _three(counts, {"A": (good, None), "B": (good, None)})
    results["C"] = analyze_checkpoint(
        _check(3.0, 0.06, 0.057, 0.057, steps=(64,)), None, counts=counts, horizon=128
    )
    summary = {
        "gate1": gate1(results, expected=("A", "B", "C", "D")),
        "checkpoints": results,
        "validity": {},
        "missing_checkpoints": ["D"],
    }
    text = render_markdown(summary)
    assert "incomplete: C" in text and "forks without results: D" in text
    assert "## Incomplete checkpoints" in text and "- C: the primary full-arm" in text
    assert "Missing evaluations: D" in text
