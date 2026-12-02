"""Measure development-only resolution for the pre-registered river-valley gate."""

import argparse
import gzip
import json
from pathlib import Path

import yaml

from . import batch, batch_report
from .diagnostics import LabelPolicy

MANIFEST = Path(__file__).resolve().parents[2] / "configs/n1_valley/dev_resolution.yaml"
REJECTION = {
    "harmonic": ("rejected", "zero_bias"),
    "reversed": ("rejected", "wrong_direction"),
    "no_noise": ("insufficient", "unidentifiable_ratio"),
}


def run(arm: dict, directory: Path) -> dict:
    if arm["split"] != "development":
        raise ValueError("E-0026 is restricted to development instances")
    (seed,) = arm["seeds"]
    cfg = arm["config"]
    instances = batch.instances("development")
    if [i.family for i in instances] != cfg["families"]:
        raise ValueError("development families do not match the sealed arm")
    directory.mkdir(exist_ok=False)
    metrics = dict.fromkeys(
        (
            "completed_structures",
            "calibrated_structures",
            "resolved_positive_labels",
            "positive_curves_passed",
            "positive_curves_rejected",
            "positive_curves_insufficient",
            "negative_controls_correct",
        ),
        0,
    )
    for item in instances:
        instance = batch.resize(item, cfg["fast_dim"], cfg["steps"])
        # SeedSequence uses distinct stream domains even when their root is shared.
        result = batch_report.run_instance(
            instance,
            prediction_seed=seed,
            label_seed=seed,
            calibration_seed=seed,
            mechanism_seed=seed,
            third_seed=seed,
            label_n=cfg["label_repeats"],
            mechanism_n=cfg["mechanism_repeats"],
            calibration_draws=cfg["calibration_draws"],
            shape_limit=cfg["shape_limit"],
            bias_tolerance=cfg["bias_tolerance"],
            label_policy=LabelPolicy(
                cfg["label_repeats"], cfg["critical_value"], cfg["zero_tolerance"]
            ),
        )
        filename = directory / f"{instance.cell.id}.json.gz"
        staging = filename.with_suffix(".partial")
        with gzip.open(staging, "wt", encoding="utf-8", compresslevel=1) as raw:
            json.dump(result, raw, allow_nan=False)
        staging.replace(filename)
        metrics["completed_structures"] += 1
        metrics["calibrated_structures"] += result["calibration"]["c"] is not None
        for row in result["modes"].values():
            mechanism = row["mechanism"]
            if item.family in REJECTION:
                actual = (mechanism["status"], mechanism["reason"])
                metrics["negative_controls_correct"] += actual == REJECTION[item.family]
            else:
                label = row["label"]["primary"]["status"]
                metrics["resolved_positive_labels"] += label in ("positive", "negative")
                metrics[f"positive_curves_{mechanism['status']}"] += 1
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory under the current attempt")
    (registered_arm,) = yaml.safe_load(MANIFEST.read_text())["arms"]
    run(registered_arm, parser.parse_args().directory)
