"""Joint, group-paired development contrasts for the fixed H06-C parent trajectories."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from physopt.experiments.evidence import read_jsonl

DOMAINS = {"text": 0.2, "code": 0.8}
ARMS = ("slow", "fast")
TREATMENTS = ("m", "mv")
INHERITED_SCORES = {
    "formal": "fe38c0a982042d03f6753541f796dd280cb2e6448c635558326791c5eb07b348",
    "smoke-l4": "f992894072cbb3bf5887416f7cfc535222895489bd1b3207824f1538e3083a0a",
}
OLD_GAPS = {1557: 0.042142014988057856, 1781: 0.03211167118076812}
OLD_INTERVAL = [0.028894226386142387, 0.03624815351684026]
DRAWS, SEED = 10_000, 91
RATIO_FLOOR = 2e-5


def read_scores(path: Path, arms: tuple, steps: tuple, counts: dict) -> dict:
    rows = read_jsonl(path)
    table = {(r["step"], r["arm"], r["domain"]): r for r in rows}
    if len(rows) != len(table) or table.keys() != {
        (s, a, d) for s in steps for a in arms for d in counts
    }:
        raise ValueError(f"{path}: missing, unexpected or duplicate score rows")
    digests = {}
    for (step, arm, domain), row in table.items():
        expected = counts[domain]
        tokens = sum(expected.values())
        group_counts = {k: n for k, (_, n) in row["groups"].items()}
        grouped = math.fsum(value for value, _ in row["groups"].values())
        mean = row["nll_sum"] / tokens
        if (
            (row["rows"], row["tokens"]) != (tokens // 1024, tokens)
            or group_counts != expected
            or any(type(n) is not int for n in group_counts.values())
            or any(not math.isfinite(v) or v < 0 for v, _ in row["groups"].values())
            or not math.isclose(grouped, row["group_nll_sum"], abs_tol=1e-10, rel_tol=1e-14)
            or not math.isclose(mean, row["mean_nll"], abs_tol=1e-12, rel_tol=0)
            or not math.isclose(grouped / tokens, mean, abs_tol=1e-6, rel_tol=0)
            or not row["input_digest"]
            or digests.setdefault(domain, row["input_digest"]) != row["input_digest"]
        ):
            raise ValueError(f"{path}: invalid v2 score coverage for {step}/{arm}/{domain}")
    return table


def estimate(point: float, samples: np.ndarray) -> dict:
    return {"point": float(point), "interval": np.percentile(samples, [2.5, 97.5]).tolist()}


def effect(minus: list, plus: list) -> str:
    if minus[0] > 0:
        return "retains_more_than_half"
    if minus[1] < 0 and plus[0] > 0:
        return "shrinks_by_more_than_half"
    if plus[1] < 0:
        return "reverses_beyond_half"
    return "undetermined"


def verdict(by_step: dict) -> str:
    early, late = (by_step[str(s)]["q08"] for s in (32, 256))
    retained = "retains_more_than_half"
    shrunk = "shrinks_by_more_than_half"
    m, mv = (late[k]["half_difference"] for k in TREATMENTS)
    if m == mv == retained:
        return "supports_parameters_as_primary_at_this_development_point"
    if m == early["m"]["half_difference"] == shrunk:
        return "contradicts_parameters_as_primary_at_this_development_point"
    if m == retained and mv == shrunk:
        return "investigate_second_moment_or_interaction"
    return "undetermined"


def linear_contrasts(g: float, i: float, g_draws: np.ndarray, i_draws: np.ndarray) -> dict:
    return {
        "G": estimate(g, g_draws),
        "I": estimate(i, i_draws),
        "G_minus_I_over_2": estimate(g - i / 2, g_draws - i_draws / 2),
        "G_plus_I_over_2": estimate(g + i / 2, g_draws + i_draws / 2),
    }


def contrasts(g: float, i: float, g_draws: np.ndarray, i_draws: np.ndarray) -> dict:
    report = linear_contrasts(g, i, g_draws, i_draws)
    low, high = report["G"]["interval"]
    # Ratios are descriptive. Require the point and all sampled denominators to have
    # the same sign and be away from zero before dividing.
    ratio = None
    if abs(i) > RATIO_FLOOR and np.all(np.sign(i) * i_draws > RATIO_FLOOR):
        ratio = estimate(g / i, g_draws / i_draws)
    return {
        **report,
        "G_over_I": ratio,
        "G_sign": "positive" if low > 0 else "negative" if high < 0 else "undetermined",
        "half_difference": effect(
            report["G_minus_I_over_2"]["interval"], report["G_plus_I_over_2"]["interval"]
        )
        if report["I"]["interval"][0] > 0
        else "undetermined",
    }


def joint(inherited: dict, rebuilt: dict, counts: dict, steps: tuple, endpoint: int) -> dict:
    labels = [(step, key) for step in steps for key in ("inherited", *TREATMENTS)]
    rng = np.random.Generator(np.random.PCG64(SEED))
    estimates = {}
    for domain in DOMAINS:
        names = sorted(counts[domain])
        sizes = np.array([counts[domain][name] for name in names], dtype=np.int64)
        points, deltas = [], []
        for step, key in labels:
            table = inherited if key == "inherited" else rebuilt
            arms = ARMS if key == "inherited" else tuple(f"{arm}-{key}" for arm in ARMS)
            slow, fast = (table[step, arm, domain] for arm in arms)
            if slow["input_digest"] != inherited[step, "slow", domain]["input_digest"]:
                raise ValueError(f"{domain}: score rows differ from the inherited input")
            points.append(fast["mean_nll"] - slow["mean_nll"])
            deltas.append([fast["groups"][n][0] - slow["groups"][n][0] for n in names])
        deltas = np.asarray(deltas)
        draws = np.empty((len(labels), DRAWS))
        for start in range(0, DRAWS, 256):
            stop = min(start + 256, DRAWS)
            idx = rng.integers(len(names), size=(stop - start, len(names)))
            draws[:, start:stop] = deltas[:, idx].sum(axis=2) / sizes[idx].sum(axis=1)
        estimates[domain] = (np.asarray(points), draws)
    estimates["q08"] = tuple(
        sum(weight * estimates[d][k] for d, weight in DOMAINS.items()) for k in (0, 1)
    )

    by_step = {}
    for offset, step in enumerate(steps):
        i = 3 * offset
        by_step[str(step - endpoint)] = {
            view: {
                key: contrasts(points[i + k], points[i], draws[i + k], draws[i])
                for k, key in enumerate(TREATMENTS, 1)
            }
            for view, (points, draws) in estimates.items()
        }
    report = {"steps": by_step, "draws": DRAWS, "pcg64_seed": SEED, "ratio_floor": RATIO_FLOOR}
    if steps == tuple(OLD_GAPS):
        for step, old_point in OLD_GAPS.items():
            observed = by_step[str(step - endpoint)]["q08"]["m"]["I"]
            if not math.isclose(observed["point"], old_point, abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"step {step}: inherited point estimate differs from RES-0433")
        if not np.allclose(observed["interval"], OLD_INTERVAL, atol=1e-12, rtol=0):
            raise ValueError("primary inherited interval differs from RES-0433")
        report["inherited_reproduced"] = True
        report["verdict"] = verdict(by_step)
        report["change_256_minus_32"] = {
            view: {
                key: linear_contrasts(
                    points[k + 3] - points[k],
                    points[3] - points[0],
                    draws[k + 3] - draws[k],
                    draws[3] - draws[0],
                )
                for k, key in enumerate(TREATMENTS, 1)
            }
            for view, (points, draws) in estimates.items()
        }
    return report
