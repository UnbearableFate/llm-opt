"""Cross-platform diagnostics against the saved R1 fork and L4 fixed bases."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from physopt.experiments.h07_p1.integrity import read_r1_log
from physopt.experiments.h07_p1.sketch import principal_angles
from physopt.experiments.h07_p1.store import load_basis
from physopt.runtime.checkpoint import load_tensors, read_manifest

METRICS = ("loss", "grad_norm", "update_norm")


def _step_drift(r1_run: Path, rows: list[dict[str, Any]], start_step: int) -> dict[str, Any]:
    reference = read_r1_log(r1_run)
    steps = []
    for index, row in enumerate(rows, 1):
        step = row["step"]
        if step != start_step + index or step not in reference:
            raise ValueError(f"missing or misaligned R1/replay step {start_step + index}")
        relative = {}
        for metric in METRICS:
            expected, actual = float(reference[step][metric]), float(row[metric])
            if not math.isfinite(expected) or not math.isfinite(actual) or expected == 0.0:
                raise ValueError(f"invalid {metric} at step {step} for relative drift")
            relative[metric] = abs(actual - expected) / abs(expected)
        steps.append({"index": index, "step": step, "relative": relative})
    return {
        "steps": steps,
        "max_relative": {key: max(row["relative"][key] for row in steps) for key in METRICS},
    }


def _state_drift(reference: Path, replayed: Path) -> dict[str, dict[str, float]]:
    """Compute norms over the concatenated unique parameters and each AdamW moment."""
    ref_manifest = read_manifest(reference)
    replay_manifest = read_manifest(replayed)
    if ref_manifest["params"] != replay_manifest["params"]:
        raise ValueError("R1 and replay parameter schemas differ")
    names = [param["name"] for param in ref_manifest["params"]]
    groups = {
        "parameters": [f"model/{name}" for name in names],
        "exp_avg": [f"opt/{name}/exp_avg" for name in names],
        "exp_avg_sq": [f"opt/{name}/exp_avg_sq" for name in names],
    }
    keys = [key for group in groups.values() for key in group]
    expected = load_tensors(reference, keys)
    actual = load_tensors(replayed, keys)
    report = {}
    for group, group_keys in groups.items():
        error_sq = ref_sq = max_abs = 0.0
        for key in group_keys:
            ref = expected[key].double()
            value = actual[key]
            if value.shape != ref.shape:
                raise ValueError(f"R1 and replay shape differ for {key}")
            diff = value.double() - ref
            error_sq += float(diff.square().sum())
            ref_sq += float(ref.square().sum())
            max_abs = max(max_abs, float(diff.abs().max()))
        if ref_sq == 0.0 or not (math.isfinite(error_sq) and math.isfinite(ref_sq)):
            raise ValueError(f"invalid {group} for relative state drift")
        report[group] = {"rel_l2": math.sqrt(error_sq / ref_sq), "max_abs": max_abs}
    return report


def measure_drift(
    *,
    fork_path: Path,
    state_path: Path,
    rows: list[dict[str, Any]],
    start_step: int,
    fixed_files: dict[str, str],
    l4_fixed_bases: Path,
    device: torch.device,
) -> dict[str, Any]:
    step_drift = _step_drift(fork_path.parent.parent, rows, start_step)
    state_drift = _state_drift(fork_path, state_path)
    angles = {}
    for rank, path in fixed_files.items():
        reference = load_basis(l4_fixed_bases / f"fixed_r{rank}.npy", device)
        replayed = load_basis(Path(path), device)
        if reference.shape != replayed.shape or replayed.shape[1] != int(rank):
            raise ValueError(f"the fixed r{rank} bases have incompatible shapes")
        angles[rank] = principal_angles(reference, replayed)
        del reference, replayed
    return {
        "reference_fixed_bases": str(l4_fixed_bases),
        "step_drift": step_drift,
        "fork_state": state_drift,
        "fixed_basis_angles": angles,
    }
