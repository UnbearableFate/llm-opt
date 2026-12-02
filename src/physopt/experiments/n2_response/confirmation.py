"""Sealed E-0024 population, artifact writer, and instance-cluster analysis."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .design import AMPLITUDES, Cell
from .models import MEMORYLESS, MODELS, PRIMARY
from .runner import run_cell
from .systems import FAMILIES, POSITIVE_FAMILIES

SEEDS = tuple(range(5078100, 5078120))
DIMENSIONS = (16, 128)
WAVES = tuple(
    f"{shape}_{sign}_{amplitude:g}"
    for shape in ("bipolar", "step_recovery")
    for sign in ("neg", "pos")
    for amplitude in AMPLITUDES
)
TOL = 1e-6  # practical numerical equivalence on the exact instantaneous fixture


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def collect(root, dimension):
    out = root / f"d{dimension}"
    out.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        for family in FAMILIES:
            prefix = out / f"{family}-{seed}"
            cell = Cell(family, dimension, seed)
            try:
                result = run_cell(cell)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                save(prefix.with_suffix(".json"), {"cell": vars(cell), "failure": str(exc)})
                continue
            np.savez_compressed(prefix.with_suffix(".npz"), **result.arrays)
            save(prefix.with_suffix(".json"), {**result.report, "split": "confirmation",
                                               "raw": prefix.with_suffix(".npz").name})


def interval(values, indices):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "ci95": np.quantile(values[indices].mean(axis=1), [0.025, 0.975]).tolist(),
    }


def summarize_waveforms(cases, indices):
    """One row per independent system; columns are paired intervention waveforms."""
    errors = {}
    directions = []
    for name in MODELS:
        values = [[c["scores"][name]["nrmse"] for c in row] for row in cases]
        if any(x is None or not np.isfinite(x) for row in values for x in row):
            errors[name] = None
        else:
            errors[name] = np.mean(values, axis=1)
    for row in cases:
        resolved = [c["scores"][PRIMARY]["direction_correct"] for c in row
                    if c["gold_direction"]["resolvable"]]
        directions.append(all(resolved) if resolved else None)
    memory = [errors[name] for name in MEMORYLESS if errors[name] is not None]
    result = {"model_nrmse": {k: interval(v, indices) if v is not None else None
                               for k, v in errors.items()},
              "n_instances": len(cases), "resolvable_instances": sum(v is not None for v in directions),
              "correct_instances": sum(v is True for v in directions),
              "resolvable_waveforms": sum(c["gold_direction"]["resolvable"] for row in cases for c in row),
              "invalid_direction_waveforms": sum(c["gold_direction"]["status"] not in
                                                 ("resolved", "below_threshold") for row in cases for c in row),
              "below_threshold_waveforms": sum(c["gold_direction"]["status"] == "below_threshold"
                                               for row in cases for c in row),
              "n_waveforms": sum(map(len, cases))}
    # The baseline may win separately for each instance. The primary gets one frozen fit.
    result["relative_reduction"] = None
    if errors[PRIMARY] is not None and len(memory) == len(MEMORYLESS):
        strongest = np.min(memory, axis=0)
        if np.all(strongest > TOL):
            # Paired ratio of mean NRMSE, using the per-instance best memoryless score for every draw.
            kernel = errors[PRIMARY]
            gains = 1 - kernel[indices].mean(axis=1) / strongest[indices].mean(axis=1)
            result["relative_reduction"] = {
                "mean": float(1 - kernel.mean() / strongest.mean()),
                "ci95": np.quantile(gains, [0.025, 0.975]).tolist()}
    result["direction"] = None
    if result["resolvable_instances"] and not result["invalid_direction_waveforms"]:
        numerator = np.array([v is True for v in directions], dtype=int)
        denominator = np.array([v is not None for v in directions], dtype=int)
        den = denominator[indices].sum(axis=1)
        keep = den > 0
        rates = numerator[indices].sum(axis=1)[keep] / den[keep]
        # Also cover binomial uncertainty for all-correct/all-incorrect samples,
        # where the nonparametric cluster interval alone degenerates.
        n = denominator.sum()
        p = numerator.sum() / n
        z = 1.959963984540054
        center = (p + z**2 / (2*n)) / (1 + z**2 / n)
        radius = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / (1 + z**2 / n)
        low, high = np.quantile(rates, [0.025, 0.975])
        result["direction"] = {"mean": float(p),
                               "ci95": [min(float(low), center-radius), max(float(high), center+radius)],
                               "undefined_bootstraps": int((~keep).sum())}
    return result


def classify(metrics):
    """Challenge only resolved misses. A point pass requires every metric to clear its gate."""
    uncertain = False
    for key, threshold, higher in (("error", .20, False), ("gain", .20, True), ("sign", .90, True)):
        stat = metrics[key]
        if stat is None:
            uncertain = True
            continue
        low, high = stat["ci95"]
        if (higher and high < threshold) or (not higher and low > threshold):
            return "challenged"
        if (higher and stat["mean"] < threshold) or (not higher and stat["mean"] > threshold):
            uncertain = True
    return "inconclusive" if uncertain else "passes_points"


def finite(value):
    return value is not None and np.isfinite(value)


def scored_oracle(oracle):
    return oracle["status"] == "scored" and finite(oracle["fraction_improvement"])


def negative_status(family, reports):
    incomplete = False
    for report in reports:
        cases = report["held_out"]
        if family == "memoryless":
            for case in cases:
                affine = case["scores"]["affine"]["nrmse"]
                primary = case["scores"][PRIMARY]["nrmse"]
                if finite(affine) and affine > TOL:
                    return "challenged"
                if not finite(affine) or not finite(primary):
                    incomplete = True
                elif affine - primary > TOL:
                    return "challenged"
        elif family == "null":
            for case in cases:
                status = case["scores"][PRIMARY]["status"]
                gold = case["gold_direction"]["status"]
                if status in ("scored", "false_nonzero") or gold == "resolved":
                    return "challenged"
                if status != "zero_response" or gold != "below_threshold":
                    incomplete = True
        elif family == "no_benefit":
            oracle = report["terminal_oracle"]
            if not scored_oracle(oracle):
                incomplete = True
            elif oracle["fraction_improvement"] > 1e-12 or oracle["best_action"] != "baseline":
                return "challenged"
            transients = [case["scores"][PRIMARY]["response_rms"] for case in cases]
            if not all(finite(value) for value in transients):
                incomplete = True
            elif max(transients) <= TOL:
                return "challenged"
        else:
            raise ValueError(f"unknown negative control {family}")
    return "inconclusive" if incomplete else "passes_negative"


def analyze_group(group, family, indices):
    failed = [row for row in group if "failure" in row]
    if failed:
        # A witnessed exact-control violation survives a missing independent system.
        # Population means and bootstrap intervals still require every instance.
        violations = []
        if family not in (*POSITIVE_FAMILIES, "switch"):
            violations = [row["cell"] for row in group if "failure" not in row
                          and negative_status(family, [row]) == "challenged"]
        return {"status": "challenged" if violations else "inconclusive",
                "failed_cells": failed, "violating_cells": violations,
                "n_instances": len(group)}
    waves = [{case["waveform"]: case for case in r["held_out"]} for r in group]
    if any(len(r["held_out"]) != len(WAVES) or set(w) != set(WAVES) for r, w in zip(group, waves)):
        raise ValueError("incomplete waveform set")
    summaries = {}
    for stratum, names in [("pooled", WAVES)] + [(w, [w]) for w in WAVES]:
        stats = summarize_waveforms([[w[name] for name in names] for w in waves], indices)
        if family in POSITIVE_FAMILIES:
            stats["gate"] = classify({"error": stats["model_nrmse"][PRIMARY],
                                      "gain": stats["relative_reduction"], "sign": stats["direction"]})
        summaries[stratum] = stats
    oracles = [r["terminal_oracle"] for r in group]
    valid_count = sum(bool(scored_oracle(o)) for o in oracles)
    valid = valid_count == len(oracles)
    headroom = interval([o["fraction_improvement"] for o in oracles], indices) if valid else None
    if family in POSITIVE_FAMILIES:
        gates = {s["gate"] for s in summaries.values()}
        status = next(s for s in ("challenged", "inconclusive", "passes_points") if s in gates)
    elif family == "switch":
        status = "drift_boundary"
    else:
        status = negative_status(family, group)
    return {"status": status, "prediction": summaries, "oracle_fraction_improvement": headroom,
            "oracle_status": "scored" if valid else "inconclusive",
            "oracle_valid_instances": valid_count,
            "oracle_instances_below_5pct": sum(scored_oracle(o) and
                                               o["fraction_improvement"] < .05 for o in oracles),
            "n_instances": len(group)}


def analyze(root):
    indices = np.random.default_rng(240050).integers(len(SEEDS), size=(5000, len(SEEDS)))
    groups = {}
    for dim in DIMENSIONS:
        for family in FAMILIES:
            rows = []
            for seed in SEEDS:
                path = root / f"d{dim}" / f"{family}-{seed}.json"
                identity = vars(Cell(family, dim, seed))
                if path.exists():
                    row = json.loads(path.read_text())
                    if row["cell"] != identity or ("failure" not in row and
                       (row.get("split") != "confirmation" or not (path.parent / row["raw"]).is_file())):
                        raise ValueError(f"identity or raw artifact mismatch at {path}")
                else:
                    row = {"cell": identity, "failure": "missing cell"}
                rows.append(row)
            groups[f"{family}/d{dim}"] = analyze_group(rows, family, indices)
    status = {g["status"] for g in groups.values()}
    overall = ("challenged" if "challenged" in status else
               "inconclusive" if "inconclusive" in status else "passes_cpu_points")
    save(root / "analysis.json", {"experiment": "E-0024", "cpu_measurement": overall, "groups": groups})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "analyze"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dimension", type=int, choices=DIMENSIONS)
    args = parser.parse_args()
    if args.action == "collect":
        if args.dimension is None:
            parser.error("collect requires --dimension")
        collect(args.root, args.dimension)
    else:
        analyze(args.root)
