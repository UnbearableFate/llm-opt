"""Recompute the fixed-parent gate from transferred raw development group scores."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from physopt.experiments.h06_dev_groups import development_group_counts

DOMAINS = {"text": (0.2, 980), "code": (0.8, 978)}
HISTORY = {
    "slow": {"text": 4.006462564273757, "code": 2.1204915241717317},
    "fast": {"text": 3.995847190156275, "code": 2.1687625800173707},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(raw, commit):
    result = json.loads((raw / "result.json").read_text())
    gate = json.loads((raw / "gate.json").read_text())
    require((result["mode"], result["status"]) == ("formal", "complete"), "incomplete run")
    require(result["provenance"]["code"] == {"commit": commit, "dirty": False}, "code identity")
    require(
        gate["continuation_allowed"] and gate["accepted_arms"] == ["slow", "fast"], "replay gate"
    )
    require(
        (result["train_tokens"], result["score_tokens"]) == (14319616, 12029952), "resource counts"
    )
    rows = [json.loads(line) for line in (raw / "scores.jsonl").read_text().splitlines()]
    scores = {(r["step"], r["arm"], r["domain"]): r for r in rows}
    require(len(rows) == len(scores) == 12, "missing or duplicate scores")
    expected_groups = development_group_counts()
    report = {}
    rng = np.random.Generator(np.random.PCG64(91))
    draws = np.zeros(10000)
    for step in (1525, 1557, 1781):
        domains = {}
        gap = 0.0
        for domain, (weight, sequences) in DOMAINS.items():
            slow, fast = (scores[step, arm, domain] for arm in HISTORY)
            require(slow["input_digest"] == fast["input_digest"], "unpaired dev rows")
            expected = expected_groups[domain]
            groups = sorted(expected)
            counts = np.array([expected[k] for k in groups])
            means, sums = {}, {}
            for arm, row in (("slow", slow), ("fast", fast)):
                require(
                    (row["rows"], row["tokens"]) == (sequences, sequences * 1024), "dev coverage"
                )
                observed = {name: pair[1] for name, pair in row["groups"].items()}
                require(
                    observed == expected and all(type(value) is int for value in observed.values()),
                    f"{arm} step {step}: {domain} differs from sealed v2 dev groups",
                )
                sums[arm] = np.array([row["groups"][k][0] for k in groups])
                mean = row["nll_sum"] / row["tokens"]
                require(abs(mean - row["mean_nll"]) <= 1e-12, "domain mean")
                require(abs(sums[arm].sum() / counts.sum() - mean) <= 1e-6, "grouped domain mean")
                if step == 1525:
                    require(abs(mean - HISTORY[arm][domain]) <= 1e-5, "historical NLL")
                means[arm] = mean
            delta = means["fast"] - means["slow"]
            gap += weight * delta
            domains[domain] = {
                **means,
                "fast_minus_slow": delta,
                "groups": len(groups),
                "max_group_token_share": float(counts.max() / counts.sum()),
            }
            if step == 1781:
                for start in range(0, len(draws), 100):
                    idx = rng.integers(len(groups), size=(100, len(groups)))
                    denom = counts[idx].sum(1)
                    draws[start : start + 100] += weight * (
                        sums["fast"][idx].sum(1) / denom - sums["slow"][idx].sum(1) / denom
                    )
        report[step] = {"domains": domains, "fast_minus_slow": gap}
        if step > 1525:
            saved = result["scores_by_continuation_step"][str(step - 1525)]
            require(
                math.isclose(gap, saved["fast_minus_slow"], abs_tol=1e-12, rel_tol=0), "paired gap"
            )
    interval = np.quantile(draws, [0.025, 0.975])
    saved = result["scores_by_continuation_step"]["256"]
    require(np.allclose(interval, saved["interval"], atol=1e-12, rtol=0), "paired interval")
    require(result["lower_bound_required"] == 0.00002, "primary threshold")
    quote = bool(interval[0] > 0.00002)
    require(quote == result["quote_rebuilds"], "primary gate")
    return {"steps": report, "interval": interval.tolist(), "quote_rebuilds": quote}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.raw, args.commit), indent=2, allow_nan=False))
