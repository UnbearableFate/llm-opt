import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from physopt.data.dataset import SequenceDataset
from physopt.experiments.h06_p1 import indexed_steps
from physopt.experiments.h06_persistence import (
    ARMS,
    BATCH_TOKENS,
    PLANS,
    Usage,
    check_checkpoint,
    check_step,
    run_pair,
)
from physopt.experiments.h06_persistence_score import paired_interval, target_group_indices


def test_refuses_wrong_arm_step_or_sample_order():
    with pytest.raises(ValueError, match="arm/topology"):
        check_checkpoint(
            {"world_size": 1, "extra": {"h06_p1": {"arm": "fast"}}}, "slow", PLANS["formal"], 1344
        )
    with pytest.raises(ValueError, match="out-of-order"):
        indexed_steps([{"step": 2}, {"step": 1}])

    row = {
        "step": 1345,
        "seed": 0,
        "sample_ids_digest": "ordered-A",
        "main_domain_tokens": [8192, 8192],
        "probe_tokens": 0,
        "extra_updates": 0,
        "extra_tokens": 0,
        "delta_norm": 0.0,
        "delta_norm_raw": 0.0,
        "refresh": None,
        "lr": 0.0004,
        "lambda": 0.44,
    }
    check_step(row, row, 1345, 0.44)
    with pytest.raises(ValueError, match="step expected"):
        check_step(row, row, 1346, 0.44)
    with pytest.raises(ValueError, match="sample_ids_digest"):
        check_step({**row, "sample_ids_digest": "ordered-B"}, row, 1345, 0.44)
    with pytest.raises(ValueError, match="lambda"):
        check_step(row, row, 1345, 0.5)


@pytest.mark.parametrize("failed", ARMS)
def test_replay_failure_prevents_all_continuation(tmp_path, failed):
    plan = PLANS["formal"]
    donors = {arm: SimpleNamespace(arm=arm) for arm in ARMS}
    stages = []

    def stage(donor, *, replay):
        stages.append((donor.arm, replay))
        if donor.arm == failed:
            raise ValueError("historical NLL mismatch")
        return {"steps": {plan.replay_end: {}}, "endpoint": {}}

    with pytest.raises(ValueError, match="historical NLL"):
        run_pair(donors, tmp_path, plan, "formal", stage)
    accepted = list(ARMS[: ARMS.index(failed)])
    gate = json.loads((tmp_path / "gate.json").read_text())
    assert stages == [(arm, True) for arm in (*accepted, failed)]
    assert gate["accepted_arms"] == accepted
    assert gate["continuation_allowed"] is False


def test_envelopes_and_runtime_token_caps():
    formal = PLANS["formal"]
    assert (formal.start, formal.replay_end, formal.continuation_scores) == (
        1344,
        1525,
        (1557, 1781),
    )
    for plan in PLANS.values():
        plan.validate_budget()
        with pytest.raises(ValueError, match="training token budget"):
            replace(plan, train_cap=plan.train_cap - 1).validate_budget()
    with pytest.raises(ValueError, match="scoring token budget"):
        replace(formal, score_cap=formal.score_cap - 1).validate_budget()

    smoke = PLANS["smoke-l4"]
    usage = Usage(smoke)
    for _ in range(4):
        usage.train()
    assert usage.train_tokens == 4 * BATCH_TOKENS == 65_536
    with pytest.raises(ValueError, match="training token budget"):
        usage.train()
    for _ in range(12):
        usage.score(8192)
    assert usage.score_tokens == 98_304
    with pytest.raises(ValueError, match="scoring token budget"):
        usage.score(1)


def test_group_of_every_shifted_target():
    dataset = SequenceDataset(
        np.arange(9, dtype=np.uint16),
        np.array([0, 1, 3, 5, 8, 9]),
        np.array([0, 1, 1, 0, 2]),
        ["first", "middle", "last"],
        split="dev",
        domain_id=0,
        seq_len=4,
        fingerprint="fixture",
    )
    indices = np.array([0, 1])
    # The input at index 0 is in group 0, while its target is in group 1.
    np.testing.assert_array_equal(dataset.read(indices)["targets"], [[1, 2, 3, 4], [5, 6, 7, 8]])
    np.testing.assert_array_equal(
        target_group_indices(dataset, indices), [[1, 1, 1, 1], [0, 0, 0, 2]]
    )


def test_paired_interval_with_unequal_group_sizes():
    counts = {"text": [2, 7, 31], "code": [13, 41, 3, 53]}
    a = {"text": [8, 21, 62], "code": [13, 82, 21, 159]}
    b = {"text": [12, 14, 69], "code": [10, 100, 17, 152]}

    def score(sums):
        return {
            domain: {
                "tokens": sum(ns),
                "input_digest": domain,
                "mean_nll": sum(sums[domain]) / sum(ns),
                "groups": {str(i): [v, n] for i, (v, n) in enumerate(zip(sums[domain], ns))},
            }
            for domain, ns in counts.items()
        }

    slow, fast = score(a), score(b)
    got = paired_interval(slow, fast)
    rng = np.random.default_rng(91)
    reference = np.zeros(10_000)
    for domain, weight in (("text", 0.2), ("code", 0.8)):
        ns = counts[domain]
        picks = rng.integers(len(ns), size=(10_000, len(ns)))
        for i, draw in enumerate(picks):
            denominator = sum(ns[j] for j in draw)
            left = sum(a[domain][j] for j in draw) / denominator
            right = sum(b[domain][j] for j in draw) / denominator
            reference[i] += weight * (right - left)
        assert got["domains"][domain] == {
            "groups": len(ns),
            "max_group_token_share": max(ns) / sum(ns),
        }
    assert got["interval"] == pytest.approx(np.quantile(reference, (0.025, 0.975)))
    assert got["fast_minus_slow"] == pytest.approx(0.2 * 4 / 40 + 0.8 * 4 / 110)
    assert "interval" not in paired_interval(slow, fast, bootstrap=False)
    fast["text"]["groups"]["1"][1] += 1
    with pytest.raises(ValueError, match="group token counts"):
        paired_interval(slow, fast)
