"""E-0029 independent scientific measurement of the three-temperature mean curve."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from . import batch, batch_report, mechanism
from .batch_diagnostics import calibrate, third_temperature
from .model import Valley

MANIFEST = Path(__file__).resolve().parents[2] / "configs/n1_valley/heldout_curve.yaml"
EXPECTED = {
    "weak": ("passed", "linear_response"),
    "strong": ("passed", "linear_response"),
    "harmonic": ("rejected", "zero_bias"),
    "reversed": ("rejected", "wrong_direction"),
    "no_noise": ("insufficient", "unidentifiable_ratio"),
}


def write_json(path: Path, value: dict) -> None:
    staging = path.with_suffix(".partial")
    with gzip.open(staging, "wt", encoding="utf-8", compresslevel=1) as stream:
        json.dump(value, stream, allow_nan=False)
    staging.replace(path)


def run(arm: dict, directory: Path) -> dict:
    cfg = arm["config"]
    family = cfg["family"]
    (root,) = arm["seeds"]
    instances = [i for i in batch.instances(arm["split"]) if i.family == family]
    if arm["name"] != family or len(instances) != cfg["instances"]:
        raise ValueError("arm and planned family disagree")
    directory.mkdir(exist_ok=False)
    sampling = mechanism.CurveSampling(cfg["blocks"], True, root, root, cfg["max_paths"])
    calibrated = 0
    curves = {mode: [] for mode in batch_report.MODES}
    for item in instances:
        cell_id = item.cell.id
        valley = Valley(item.cell, item.structure_seed)
        measured = calibrate(
            item, valley, root, cfg["calibration_draws"], cfg["critical"], cfg["shape_limit"]
        )
        validation = third_temperature(
            item, valley, root, cfg["calibration_draws"], cfg["critical"], measured
        )
        calibrated += measured["c"] is not None
        reference = mechanism.noiseless_tail(valley)
        write_json(
            directory / f"{cell_id}.json.gz",
            {
                "instance": batch_report.describe(item),
                "arm": arm,
                "calibration": measured,
                "validation_temperature": validation,
                "noiseless_tail": reference.tolist(),
                "noiseless_reference_updates": item.cell.steps,
                "calibration_update_draws": cfg["calibration_draws"] * 3,
                "calibration_gradient_samples": cfg["calibration_draws"]
                * sum(batch.batch_sizes(item.cell)),
            },
        )
        for mode, shared in batch_report.MODES.items():
            record = mechanism.measure_curve(
                item,
                valley,
                reference,
                measured,
                validation,
                sampling,
                shared=shared,
                critical=cfg["critical"],
                bias_tolerance=cfg["bias_tolerance"],
            )
            # The instance file holds the common calibration and reference.
            for key in ("calibration", "third_temperature", "noiseless_tail"):
                del record[key]
            values = record.pop("block_tail_means", None)
            if values is not None:
                path = directory / f"{cell_id}-{mode}.npz"
                staging = path.with_suffix(".partial")
                with staging.open("wb") as out:
                    np.savez(
                        out,
                        **{
                            name: np.asarray(array, dtype=np.float64)
                            for name, array in values.items()
                        },
                    )
                staging.replace(path)
                record["block_file"] = path.name
                del values
            record["id"] = cell_id
            write_json(directory / f"{cell_id}-{mode}.json.gz", record)
            curves[mode].append(record["curve"])
    metrics = {"completed_instances": len(instances), "calibrated_instances": calibrated}
    rng = np.random.default_rng(np.random.SeedSequence([root, 107, list(EXPECTED).index(family)]))
    draws = rng.integers(len(instances), size=(cfg["bootstrap_draws"], len(instances)))
    summaries = {}
    for mode, rows in curves.items():
        expected = np.array([(x["status"], x["reason"]) == EXPECTED[family] for x in rows])
        metrics[f"{mode}_expected"] = int(expected.sum())
        metrics[f"{mode}_insufficient"] = sum(x["status"] == "insufficient" for x in rows)
        summaries[mode] = {
            "expected_status_reason": list(EXPECTED[family]),
            "reason_counts": dict(Counter(x["reason"] for x in rows)),
            "instance_bootstrap_95_interval": np.quantile(
                expected[draws].mean(axis=1), [0.025, 0.975]
            ).tolist(),
            "rows": [{"id": x.cell.id, **row} for x, row in zip(instances, rows, strict=True)],
        }
    summary = {"arm": arm, "metrics": metrics, "modes": summaries}
    (directory / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    arms = {arm["name"]: arm for arm in yaml.safe_load(MANIFEST.read_text())["arms"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=arms)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    run(arms[args.family], args.directory)
