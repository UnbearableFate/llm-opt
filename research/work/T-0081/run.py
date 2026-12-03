"""Run the sealed deterministic grid and retain every input, trace and endpoint."""
import argparse
import gzip
import json
from math import isclose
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


def evaluate(cells):
    summary = summarize(cells)
    calibrations = {}
    for cell in cells:
        spec = cell["input"]
        key = spec["spectrum"], spec["kappa"]
        gamma = cell["cadence_only_response_model"]["gamma"]
        if key in calibrations and gamma != calibrations[key]:
            raise ValueError("regular-cadence calibration changed across endpoints")
        calibrations[key] = gamma

    for row in summary["slopes"]:
        if row["primary"] is None:
            raise ValueError("missing primary endpoints")
        gamma = calibrations[row["spectrum"], row["kappa"]]
        p = row["power"]
        row["cadence_only_gamma"] = gamma
        row["cadence_only_beta"] = p / (1 + p * gamma) if 1 + p * gamma > 0 else None
        if row["response_only_beta"] is None:
            continue
        for name, result in row["primary"]["observables"].items():
            measured = result["measured"]
            error = abs(measured["slope_minus_response_only_beta"])
            measured["within_0_05"] = error <= 0.05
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
