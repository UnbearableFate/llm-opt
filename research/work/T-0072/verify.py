"""Audit one E-0029 arm from persisted calibration and antithetic blocks."""

import argparse
import csv
import gzip
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import yaml

from physopt.experiments.n1_valley import batch, batch_report, heldout_curve, mechanism
from physopt.experiments.n1_valley.batch_diagnostics import curve
from physopt.experiments.n1_valley.model import Valley
from physopt.experiments.n1_valley.simulation import seed_entropy

POINTS = mechanism.POINTS
MODES = batch_report.MODES
EXPECTED = heldout_curve.EXPECTED
INVALID_RECORD = (OSError, EOFError, KeyError, TypeError, ValueError, BadZipFile)


def require(condition, description):
    if not condition:
        raise ValueError(description)


def read_json(path):
    def reject_nonfinite(value):
        raise ValueError(f"nonfinite JSON constant {value}")

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        value = json.load(stream, parse_constant=reject_nonfinite)
    json.dumps(value, allow_nan=False)  # Also rejects overflowing numeric literals.
    return value


def ratio(numerator, cold, critical):
    trace = cold["trace"]
    if trace <= critical * cold["trace_se"]:
        return None
    value = numerator["trace"] / trace
    se = float(np.hypot(numerator["trace_se"], value * cold["trace_se"]) / trace)
    return {"value": value, "se": se, "interval": [value - critical * se, value + critical * se]}


def audit_calibration(path, instance, valley, arm):
    header = read_json(path)
    description = json.loads(json.dumps(batch_report.describe(instance)))
    require(header["instance"] == description and header["arm"] == arm, "structure or arm")
    sizes = batch.batch_sizes(instance.cell)
    cfg = arm["config"]
    (root,) = arm["seeds"]
    draws = cfg["calibration_draws"]
    critical = cfg["critical"]
    require(header["calibration_update_draws"] == 3 * draws, "calibration updates")
    require(header["calibration_gradient_samples"] == draws * sum(sizes), "calibration samples")
    require(header["noiseless_reference_updates"] == instance.cell.steps, "noiseless updates")
    reference = np.asarray(header["noiseless_tail"])
    require(np.array_equal(reference, mechanism.noiseless_tail(valley)), "noiseless tail")

    calibration, validation = header["calibration"], header["validation_temperature"]
    for record, domain in ((calibration, "calibration"), (validation, "third_calibration")):
        require(record["seed"] == {"root": root, "domain": domain, "index": 0}, domain)
    cold, hot, third = calibration["cold"], calibration["hot"], validation["third"]
    shape = (instance.cell.fast_dim,) * 2
    for name, point, size in zip(POINTS, (cold, hot, third), sizes, strict=True):
        covariance = np.asarray(point["covariance"])
        require(point["batch"] == size and point["n_draws"] == draws, f"{name} draws")
        require(covariance.shape == shape, f"{name} covariance shape")
        require(np.allclose(covariance, covariance.T, rtol=0, atol=1e-15), f"{name} symmetry")
        require(len(point["mean_update"]) == shape[0] + 1, f"{name} mean update")
        require(point["trace_se"] >= 0, f"{name} trace SE")
        require(
            np.isclose(np.trace(covariance), point["trace"], rtol=1e-12, atol=0),
            f"{name} covariance trace",
        )

    c_ratio, q_ratio = ratio(hot, cold, critical), ratio(third, cold, critical)
    require(
        calibration["ratio"] == c_ratio and validation["ratio_to_cold"] == q_ratio,
        "temperature ratios with measured cold denominator",
    )
    c = residual = None
    status = "unidentifiable_ratio"
    if c_ratio is not None and c_ratio["interval"][0] > 1:
        scaled = c_ratio["value"] * np.asarray(cold["covariance"])
        residual = float(
            np.linalg.norm(np.asarray(hot["covariance"]) - scaled) / np.linalg.norm(scaled)
        )
        status = "covariance_shape" if residual > cfg["shape_limit"] else "calibrated"
        if status == "calibrated":
            c = c_ratio["value"]
    require(calibration["relative_covariance_residual"] == residual, "covariance residual")
    require(calibration["status"] == status and calibration["c"] == c, "calibration decision")
    return header


def audit_mode(path, instance, valley, header, mode, arm):
    record = read_json(path)
    cfg = arm["config"]
    (root,) = arm["seeds"]
    cell = instance.cell
    sampling = mechanism.CurveSampling(cfg["blocks"], True, root, root, cfg["max_paths"])
    measured = header["calibration"]
    validation = header["validation_temperature"]
    npz = path.parent / f"{cell.id}-{mode}.npz"
    require(record["id"] == cell.id and record["shared_noise"] is MODES[mode], "mode identity")
    require(record["sampling"] == asdict(sampling), "sampling specification")
    require(record["critical_value"] == cfg["critical"], "critical value")
    require(np.array_equal(record["local_reference"], valley.reference()), "local reference")
    require(record["elapsed_seconds"] >= 0, "mode elapsed time")
    if measured["c"] is None:
        require("block_file" not in record and not npz.exists(), "no trajectory on refusal")
        restored = {"status": "insufficient", "reason": measured["status"]}
    else:
        require(record["block_file"] == npz.name, "block file identity")
        first = {
            name: seed_entropy(cell, sampling.seed(0, third))
            for name, third in (("fit", False), ("third", True))
        }
        require([first[x][1] for x in ("fit", "third")] == [110, 111], "curve seed domains")
        require(record["first_block_seed_entropy"] == first, "curve seed entropies")
        require(record["path_cost"] == sampling.path_cost(instance), "per-point trajectory costs")
        require(record["peak_paths_per_batch"] == cfg["max_paths"], "maximum path batch")
        require(
            0 <= record["fit_seconds"]
            and 0 <= record["third_seconds"]
            and record["fit_seconds"] + record["third_seconds"] <= record["elapsed_seconds"],
            "curve timings",
        )
        with np.load(npz, allow_pickle=False) as archive:
            require(sorted(archive.files) == sorted(POINTS), "NPZ point names")
            values = tuple(archive[point] for point in POINTS)
        for point, array in zip(POINTS, values, strict=True):
            require(
                array.shape == (cfg["blocks"], cell.fast_dim + 1)
                and array.dtype == np.float64
                and np.isfinite(array).all(),
                f"{point} block shape, dtype or finiteness",
            )
        reference = np.asarray(header["noiseless_tail"])
        restored = curve(
            valley,
            reference,
            *values,
            measured,
            validation,
            instance.reversed,
            cfg["critical"],
            cfg["bias_tolerance"],
        )
        cold, hot, third = values
        split = cfg["blocks"] // 2
        errors = mechanism._mean_errors(
            valley, reference, (cold[split:], hot[split:], third), cfg["critical"]
        )
        require(errors == record["curve_mean_errors"], "raw-block mean errors")
    require(restored == record["curve"], "raw-block curve classification or diagnostics")
    return record


def audit(directory, arm):
    family = arm["name"]
    cfg = arm["config"]
    instances = [item for item in batch.instances(arm["split"]) if item.family == family]
    require(len({item.cell.id for item in instances}) == cfg["instances"], "frozen structure IDs")
    require(len({item.structure_seed for item in instances}) == cfg["instances"], "structure seeds")
    n = len(instances)
    errors = {}
    calibrated = completed = 0
    rows = {mode: [] for mode in MODES}
    timing = {mode: Counter() for mode in MODES}
    costs = Counter()
    files = set()
    columns = []
    for item in instances:
        cell_id = item.cell.id
        valley = Valley(item.cell, item.structure_seed)
        path = directory / f"{cell_id}.json.gz"
        files.add(path.name)
        header = None
        try:
            header = audit_calibration(path, item, valley, arm)
            calibrated += int(header["calibration"]["c"] is not None)
            for key in (
                "calibration_update_draws",
                "calibration_gradient_samples",
                "noiseless_reference_updates",
            ):
                costs[key] += header[key]
        except INVALID_RECORD as error:
            errors[path.name] = str(error)
        accepted = 0
        for mode in MODES:
            path = directory / f"{cell_id}-{mode}.json.gz"
            files.add(path.name)
            try:
                if header is None:
                    raise ValueError("instance calibration/reference could not be verified")
                record = audit_mode(path, item, valley, header, mode, arm)
                fit = record["curve"]
                accepted += 1
                if "block_file" in record:
                    files.add(record["block_file"])
                    for key in ("paths", "updates", "gradient_samples"):
                        costs["curve_" + key] += record["path_cost"][key]
                for key in ("fit_seconds", "third_seconds", "elapsed_seconds"):
                    timing[mode][key] += record.get(key, 0)
            except INVALID_RECORD as error:
                errors[path.name] = str(error)
                fit = {"status": "missing", "reason": "unverified_record"}
            rows[mode].append({"id": cell_id, **fit})
            columns.append(instance_row(item, mode, header, fit))
        completed += int(accepted == len(MODES))

    summary_path = directory / "summary.json"
    files.add(summary_path.name)
    if directory.is_dir():
        for extra in sorted(path.name for path in directory.iterdir() if path.name not in files):
            errors[extra] = "unexpected file or incomplete record"
    metrics = {"completed_instances": completed, "calibrated_instances": calibrated}
    (root,) = arm["seeds"]
    rng = np.random.default_rng(np.random.SeedSequence([root, 107, list(EXPECTED).index(family)]))
    draws = rng.integers(n, size=(cfg["bootstrap_draws"], n))
    summaries = {}
    for mode, mode_rows in rows.items():
        expected = np.array(
            [(row["status"], row["reason"]) == EXPECTED[family] for row in mode_rows]
        )
        metrics[f"{mode}_expected"] = int(expected.sum())
        metrics[f"{mode}_insufficient"] = sum(row["status"] == "insufficient" for row in mode_rows)
        summaries[mode] = {
            "expected_status_reason": list(EXPECTED[family]),
            "reason_counts": dict(Counter(row["reason"] for row in mode_rows)),
            "instance_bootstrap_95_interval": np.quantile(
                expected[draws].mean(axis=1), [0.025, 0.975]
            ).tolist(),
            "rows": mode_rows,
        }
    rebuilt = {"arm": arm, "metrics": metrics, "modes": summaries}
    try:
        require(read_json(summary_path) == rebuilt, "saved summary differs from raw records")
    except INVALID_RECORD as error:
        errors[summary_path.name] = str(error)
    return {
        **rebuilt,
        "status": "partial" if errors else "complete",
        "fixed_instance_denominator": n,
        "status_counts": {
            mode: dict(Counter(row["status"] for row in mode_rows))
            for mode, mode_rows in rows.items()
        },
        "observed_costs": dict(costs),
        "per_mode_seconds": {mode: dict(value) for mode, value in timing.items()},
        "verification_errors": errors,
    }, columns


def instance_row(item, mode, header, fit):
    measured = {} if header is None else header["calibration"]
    validation = {} if header is None else header["validation_temperature"]
    cell = item.cell
    result = {
        "id": cell.id,
        "family": item.family,
        "mode": mode,
        "structure_seed": item.structure_seed,
        "updates_per_path": cell.steps,
        "sigma": cell.sigma,
        "cubic": cell.cubic,
        "anisotropic": item.anisotropic,
        "calibration_status": measured.get("status"),
        "cold_trace": measured.get("cold", {}).get("trace"),
        "covariance_shape_residual": measured.get("relative_covariance_residual"),
        "c": measured.get("c"),
        "third_to_cold": (validation.get("ratio_to_cold") or {}).get("value"),
        "status": fit["status"],
        "reason": fit["reason"],
        "slope": fit.get("slope"),
        "relative_third_residual": fit.get("third_relative_residual"),
        "residual_denominator": fit.get("residual_denominator"),
    }
    intervals = {
        "c": (measured.get("ratio") or {}).get("interval"),
        "third_to_cold": (validation.get("ratio_to_cold") or {}).get("interval"),
        "cold_bias_norm": fit.get("bias_norm_intervals", {}).get("cold"),
        "hot_bias_norm": fit.get("bias_norm_intervals", {}).get("hot"),
        "cold_projected": fit.get("cold_projected", {}).get("interval"),
        "hot_projected": fit.get("hot_projected", {}).get("interval"),
        "third_projected": fit.get("third_projected", {}).get("interval"),
        "alignment": fit.get("alignment_toward_noiseless", {}).get("interval"),
        "slope": fit.get("slope_interval"),
        "relative_third_residual": fit.get("third_relative_residual_interval"),
        "residual_denominator": fit.get("residual_denominator_interval"),
    }
    for key, interval in intervals.items():
        result[f"{key}_lo"], result[f"{key}_hi"] = interval or (None, None)
    return result


def main():
    manifest = yaml.safe_load(heldout_curve.MANIFEST.read_text())
    arms = {arm["name"]: arm for arm in manifest["arms"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=arms)
    parser.add_argument("attempt_directory", type=Path)
    args = parser.parse_args()
    directory = args.attempt_directory
    verified, rows = audit(directory / "raw", arms[args.family])
    require(verified["metrics"].keys() == set(manifest["metrics"]), "registered metrics")
    (directory / "verification.json").write_text(
        json.dumps(verified, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    with (directory / "instances.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {
                key: verified[key]
                for key in ("status", "metrics", "status_counts", "verification_errors")
            },
            ensure_ascii=False,
        )
    )
    return int(verified["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
