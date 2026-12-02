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
    l4_fixed_bases: Path | None,
    device: torch.device,
) -> dict[str, Any]:
    """Step and fork-state drift against R1; principal angles only when L4 bases are given."""
    step_drift = _step_drift(fork_path.parent.parent, rows, start_step)
    state_drift = _state_drift(fork_path, state_path)
    angles = {}
    for rank, path in fixed_files.items() if l4_fixed_bases is not None else ():
        reference = load_basis(l4_fixed_bases / f"fixed_r{rank}.npy", device)
        replayed = load_basis(Path(path), device)
        if reference.shape != replayed.shape or replayed.shape[1] != int(rank):
            raise ValueError(f"the fixed r{rank} bases have incompatible shapes")
        angles[rank] = principal_angles(reference, replayed)
        del reference, replayed
    return {
        "reference_fixed_bases": None if l4_fixed_bases is None else str(l4_fixed_bases),
        "step_drift": step_drift,
        "fork_state": state_drift,
        "fixed_basis_angles": angles,
    }


def check_drift(drift: dict[str, Any], limits: dict[str, Any], fork_name: str) -> dict[str, Any]:
    """Pre-registered cross-platform drift limits (E-0016 rev 3, T-0041 plan section 5).

    ``loss_rel``: max per-step relative loss difference against R1's log; ``param_rel_l2``:
    relative L2 of the replayed fork parameters against R1's fork checkpoint (the AdamW moments
    are reported, not limited: branches start from R1's saved fork state); ``angle_max_deg``:
    max principal angle of every fixed basis against the L4 bases, required at ``angle_forks``.
    """
    checks = {
        "loss_rel": {
            "value": drift["step_drift"]["max_relative"]["loss"],
            "limit": float(limits["loss_rel"]),
        },
        "param_rel_l2": {
            "value": drift["fork_state"]["parameters"]["rel_l2"],
            "limit": float(limits["param_rel_l2"]),
        },
    }
    angles = drift.get("fixed_basis_angles") or {}
    if fork_name in limits.get("angle_forks", ()):
        if not angles:
            checks["angle_max_deg"] = {"value": None, "limit": float(limits["angle_max_deg"])}
        for rank, a in sorted(angles.items()):
            checks[f"angle_max_deg_r{rank}"] = {
                "value": a["max_angle_deg"],
                "limit": float(limits["angle_max_deg"]),
            }
    for c in checks.values():
        c["ok"] = c["value"] is not None and c["value"] <= c["limit"]
    # The plan's original wording ("fork-state relative L2 <= 0.01") read over the AdamW moments
    # too. Kept as a reported, non-stopping record (amendment D-0052 after RES-0359; RV-0069 F1).
    original = {
        group: {
            "value": drift["fork_state"][group]["rel_l2"],
            "limit": float(limits["param_rel_l2"]),
        }
        for group in ("parameters", "exp_avg", "exp_avg_sq")
    }
    for c in original.values():
        c["ok"] = c["value"] <= c["limit"]
    return {
        "ok": all(c["ok"] for c in checks.values()),
        "fork": fork_name,
        "checks": checks,
        "original_state_rule": {"ok": all(c["ok"] for c in original.values()), "checks": original},
    }
