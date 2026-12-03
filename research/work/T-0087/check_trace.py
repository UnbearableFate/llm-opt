"""Check a completed CPU calibration against the accepted scalar reference."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests/h06_momentum"))
from test_calibration import FIXTURES, check_scalar_pair, read_trace


def summarize(path, seed):
    if not __debug__:
        raise RuntimeError("The scalar reference requires Python assertions.")
    body = read_trace(path, seed)
    cases = {}
    for case in FIXTURES:
        check_scalar_pair(body, case, seed)
        rows = [row for row in body if row["pair"] == f"{case}/{seed}"]
        means = rows[-1]["means"]
        contrasts = rows[-1]["retain_minus_reset"]
        if case in ("aligned", "constant"):
            sign_ok = all(abs(x) <= 1e-10 for x in contrasts["equal_length"].values())
        else:
            old, new = ("q0.1", "q0.9") if case == "text_to_code" else ("q0.9", "q0.1")
            sign_ok = all(diff[old] < -1e-10 and diff[new] > 1e-10 for diff in contrasts.values())
        cases[case] = {
            "means": means,
            "retain_minus_reset": contrasts,
            "probe_choices": {q: v["chosen"] for q, v in rows[1]["targets"].items()},
            "expected_sign_or_null": sign_ok,
        }
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "seed": seed,
        "independent_random_streams": 1,
        "scalar_reference_passed": True,
        "pass": all(row["expected_sign_or_null"] for row in cases.values()),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(summarize(args.raw, args.seed), indent=2, allow_nan=False))
