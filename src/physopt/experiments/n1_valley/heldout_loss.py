"""E-0028 finite-window prediction and matched-compute loss evaluation."""

import argparse
import gzip
import json
from pathlib import Path

import yaml

from . import batch, batch_report
from .diagnostics import LabelPolicy

MANIFEST = Path(__file__).resolve().parents[2] / "configs/n1_valley/heldout_loss.yaml"


def run(arm: dict, directory: Path) -> dict:
    cfg = arm["config"]
    (root,) = arm["seeds"]
    planned = tuple(x for x in batch.instances(arm["split"]) if x.family in cfg["families"])
    for family in cfg["families"]:
        if sum(x.family == family for x in planned) != cfg["instances_per_family"]:
            raise ValueError(f"unexpected instance count for {family}")
    directory.mkdir(exist_ok=False)
    policy = LabelPolicy(cfg["label_repeats"], cfg["label_critical"], 0.0)
    compact = {}
    calibrated = 0
    for instance in planned:
        row = batch_report.run_instance(
            instance,
            prediction_seed=root,
            label_seed=root,
            calibration_seed=root,
            mechanism_seed=root,
            third_seed=root,
            label_n=cfg["label_repeats"],
            mechanism_n=0,
            calibration_draws=cfg["calibration_draws"],
            shape_limit=cfg["shape_limit"],
            calibration_critical=cfg["calibration_critical"],
            bias_tolerance=0,
            label_policy=policy,
        )
        cell_id = instance.cell.id
        raw = directory / f"{cell_id}.json.gz"
        staging = raw.with_suffix(".partial")
        with gzip.open(staging, "wt", encoding="utf-8", compresslevel=1) as stream:
            json.dump(row, stream, allow_nan=False)
        staging.replace(raw)
        calibrated += row["calibration"]["c"] is not None
        compact[cell_id] = {
            "modes": {
                name: {
                    "mechanism": result["mechanism"],
                    "prediction": {"primary": result["prediction"]["primary"]},
                    "label": {k: result["label"][k] for k in ("primary", "excess_loss")},
                }
                for name, result in row["modes"].items()
            }
        }
    summaries = batch_report.summarize_instances(
        planned,
        compact,
        root,
        cfg["bootstrap_draws"],
        cfg["bootstrap_confidence"],
        policy,
    )
    metrics = {"completed_structures": len(compact), "calibrated_structures": calibrated}
    for mode, summary in summaries.items():
        # This stage evaluates losses. Curve fields are meaningful only in the mechanism experiment.
        for family in summary["families"].values():
            del family["mechanism_passes"], family["mechanism_reason_counts"]
        metrics[f"{mode}_correct"] = summary["positive_sign"]["correct"]
        metrics[f"{mode}_strengths_at_5pct"] = len(summary["strengths_supporting_5_percent"])
    output = {"arm": arm, "metrics": metrics, "by_noise_mode": summaries}
    (directory / "summary.json").write_text(json.dumps(output, allow_nan=False, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    (registered,) = yaml.safe_load(MANIFEST.read_text())["arms"]
    run(registered, parser.parse_args().directory)
