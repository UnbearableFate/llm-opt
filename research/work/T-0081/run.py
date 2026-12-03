"""Run the sealed deterministic grid and retain every input, trace and endpoint."""
import argparse
import gzip
import json
from math import isclose, isfinite
from pathlib import Path

import yaml

from physopt.experiments.n9_harmonic.study import run_cell, summarize

MANIFEST = Path(__file__).resolve().parents[3] / "src/physopt/configs/n9_harmonic/arms.yaml"


def settings(config):
    for population in config["populations"]:
        for power in config["powers"]:
            for steps in config["steps"]:
                yield dict(
                    **population, power=power, steps=steps,
                    early_hold=steps if steps == config["early_fork_at"] else 0,
                    windows=tuple(config["windows"]), probe_stride=config["probe_stride"],
                )


def calibration_audit(responses, *, cadence_only):
    """Check each fitted integral time against the stationary response at that rate."""
    legs = []
    for row in responses:
        fit = row["cadence_only_fit"] if cadence_only else next(
            item for item in row["fits"] if item["components"] == 3
        )
        fitted = fit["tau_integral"]
        exact = row["exact_audit"]["stationary_tau_integral"]
        valid = all(isfinite(t) and t > 0 for t in (fitted, exact))
        ratio = fitted / exact if valid else None
        resolved = valid and 0.9 <= ratio <= 1.1 and fit["solver_status"] > 0
        legs.append(dict(leg=row["name"], fitted_tau=fitted, exact_stationary_tau=exact,
                         fitted_over_exact=ratio, solver_status=fit["solver_status"],
                         resolved=resolved))
    if [leg["leg"] for leg in legs] != ["small", "half", "quarter"]:
        raise ValueError("expected all three staircase legs in source order")
    return {"resolved": all(leg["resolved"] for leg in legs), "legs": legs}


def slope_assessment(slope, beta, audit):
    defined = beta is not None and isfinite(beta) and isfinite(slope)
    within = abs(slope - beta) <= 0.05 if defined else None
    eligible = defined and audit["resolved"]
    return {"within_0_05": within, "eligible": eligible,
            "positive_slope_evidence": eligible and within}


def evaluate(cells):
    summary = summarize(cells)
    calibrations = {}
    for cell in cells:
        spec = cell["input"]
        key = spec["spectrum"], spec["kappa"]
        calibration = dict(
            gamma=cell["cadence_only_response_model"]["gamma"],
            dense=calibration_audit(cell["staircase"], cadence_only=False),
            regular=calibration_audit(cell["staircase"], cadence_only=True),
        )
        if key in calibrations and calibration != calibrations[key]:
            raise ValueError("staircase calibration changed across endpoints")
        calibrations[key] = calibration

    for row in summary["slopes"]:
        if row["primary"] is None:
            raise ValueError("missing primary endpoints")
        calibration = calibrations[row["spectrum"], row["kappa"]]
        gamma = calibration["gamma"]
        p = row["power"]
        row["cadence_only_gamma"] = gamma
        row["cadence_only_beta"] = p / (1 + p * gamma) if 1 + p * gamma > 0 else None
        row["integral_audit"] = calibration["dense"]
        row["cadence_only_integral_audit"] = calibration["regular"]
        for name, result in row["primary"]["observables"].items():
            measured = result["measured"]
            slope = measured["negative_log_log_slope"]
            measured.update(slope_assessment(slope, row["response_only_beta"], calibration["dense"]))
            measured["cadence_only_assessment"] = slope_assessment(
                slope, row["cadence_only_beta"], calibration["regular"]
            )
            if row["spectrum"] == "single" and name == "total_loss":
                measured["analytic_slope_error"] = abs(measured["negative_log_log_slope"] - p/(1+p))
    return summary


def run(config, output):
    output.mkdir(exist_ok=False)
    cells = []
    for kwargs in settings(config):
        cell = run_cell(**kwargs)
        filename = f"{kwargs['spectrum']}-{kwargs['kappa']}-p{kwargs['power']}-d{kwargs['steps']}.json.gz"
        with gzip.open(output / filename, "xt", compresslevel=1) as stream:
            json.dump(cell, stream, allow_nan=False)
        for which in ("late", "early"):
            fork = cell["cooling"][which]
            if fork is None:
                continue
            observed = fork["measured"]
            if not isclose(observed["midpoint_replica_loss"], observed["replica_loss"],
                           rel_tol=1e-9, abs_tol=1e-15):
                raise ValueError(f"midpoint identity failed for {filename} {which}")
            for name in ("replica_loss", "total_loss"):
                if not isclose(observed[name], fork["product_sum_audit"][name],
                               rel_tol=1e-9, abs_tol=1e-15):
                    raise ValueError(f"independent product check failed for {filename} {which}")
        cells.append(cell)

    summary = evaluate(cells)
    with (output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(yaml.safe_load(MANIFEST.read_text())["arms"][0]["config"], args.output)
