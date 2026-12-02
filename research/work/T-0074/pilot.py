"""Run the sealed timing invocations and summarize complete cells, including partial-job outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import yaml

MANIFEST = Path("src/physopt/configs/n3_r1/throughput.yaml")


def invocations(arm):
    cfg = arm["config"]
    # Both checkpoints see the narrow, lower-memory cases before the wider probes.
    for item in cfg["invocations_per_checkpoint"]:
        for step in cfg["steps"]:
            yield f"step-{step}-{item['mode']}-{item['grid']}", step, item


def run(arm, root, first_checkpoint, second_checkpoint):
    configs = {6104: first_checkpoint, 12207: second_checkpoint}
    success = True
    for tag, step, item in invocations(arm):
        cmd = [sys.executable, "-B", "-m", "physopt.experiments.n3_r1",
               "--checkpoint", str(configs[step]), "--step", str(step), "--device", "cuda",
               "--output", str(root / tag), "--grid", item["grid"], "--direction-mode", item["mode"],
               "--sequences", str(arm["config"]["sequences_per_cell"]),
               "--directions", str(item["directions"]), "--direction-seed", str(arm["seeds"][0])]
        if item["fp32_reference"]:
            cmd.append("--fp32-reference")
        start = perf_counter()
        with (root / f"{tag}.log").open("x") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        with (root / "statuses.jsonl").open("a") as log:
            print(json.dumps(dict(tag=tag, exit_code=code, wall_seconds=perf_counter()-start)), file=log)
        success = success and code == 0
    return success


def summarize(arm, root):
    cfg = arm["config"]
    peaks = {s: {"tile": 0.0, "kernel": 0.0} for s in cfg["steps"]}
    results = {}
    for tag, step, item in invocations(arm):
        path = root / tag / "report.json"
        if not path.is_file():
            results[tag] = {"status": "missing"}
            continue
        report = json.loads(path.read_text())
        resolved = report["resolved_config"]
        if (resolved["step"], resolved["direction_mode"], resolved["grid"], resolved["sequences"],
            resolved["directions"], resolved["direction_seed"], resolved["direction_origin"]) != (
                step, item["mode"], item["grid"], cfg["sequences_per_cell"],
                item["directions"], arm["seeds"][0], "generated_timing_only"):
            raise ValueError(f"wrong configuration in {tag}")
        rows = []
        for cell in report["grid"]:
            if "measured_directional_tokens_per_second" not in cell:
                continue
            pairs = cfg["sequences_per_cell"] * item["directions"]
            if (cell["measured_sequence_direction_pairs"] != pairs or
                cell["measured_directional_tokens"] != pairs * cfg["tokens_per_sequence"]):
                raise ValueError(f"incomplete workload in reported rate: {tag}")
            for key, metric in (("tile", "measured_directional_tokens_per_second"),
                                ("kernel", "jvp_only_directional_tokens_per_second")):
                peaks[step][key] = max(peaks[step][key], cell[metric])
            rows.append(cell)
        results[tag] = {"status": report["status"], "complete_cells": rows,
                        "error": report.get("error"), "precision": report.get("derivative_reference")}
    work = cfg["full_sequences_per_checkpoint"] * cfg["full_directions_per_checkpoint"] * cfg["tokens_per_sequence"]
    hours = {}
    for metric in ("tile", "kernel"):
        rates = [rate[metric] for rate in peaks.values()]
        hours[metric] = sum(work / r for r in rates) / 3600 if all(r > 0 for r in rates) else None
    return {"work_per_checkpoint": work, "peak_rates": peaks, "optimistic_jvp_hours": hours,
            "invocations": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "analyze"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--ckpt6104", type=Path)
    parser.add_argument("--ckpt12207", type=Path)
    args = parser.parse_args()
    arm, = yaml.safe_load(MANIFEST.read_text())["arms"]
    if args.action == "run":
        if not args.ckpt6104 or not args.ckpt12207:
            parser.error("run requires both checkpoint paths")
        sys.exit(0 if run(arm, args.root, args.ckpt6104, args.ckpt12207) else 1)
    print(json.dumps(summarize(arm, args.root), indent=2, allow_nan=False))
