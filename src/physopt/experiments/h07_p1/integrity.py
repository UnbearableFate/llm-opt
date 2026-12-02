"""Run-validity checks against R1's own training log (not gates)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

KEYS = ("loss", "lr", "grad_norm")


def read_r1_log(run_dir: Path) -> dict[int, dict[str, Any]]:
    """Accepted-step rows of ``<run_dir>/metrics.jsonl`` by the step count after the step.

    The stock driver logs every ``protocol.log_every``-th attempt; a row carries ``step``,
    ``loss``, ``lr`` and ``grad_norm`` (sample ids only if R1 logged them)."""
    path = Path(run_dir) / "metrics.jsonl"
    rows: dict[int, dict[str, Any]] = {}
    if not path.is_file():
        return rows
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("accepted") and "loss" in row and "step" in row:
            rows[int(row["step"])] = row
    return rows


def compare_with_r1_log(
    r1_run: Path | None, rows: Iterable[Mapping[str, Any]], keys: tuple[str, ...] = KEYS
) -> dict[str, Any]:
    """Compare replayed / branched steps with R1's rows at the same step numbers.

    ``rows`` are mappings with ``step`` and the compared keys. Reports how many steps R1 logged
    in the range, how many agree bitwise, and the largest absolute difference per key."""
    reference = read_r1_log(r1_run) if r1_run is not None else {}
    compared = equal = 0
    max_abs = {k: 0.0 for k in keys}
    max_rel = {k: 0.0 for k in keys}
    first_mismatch: int | None = None
    for row in rows:
        ref = reference.get(int(row["step"]))
        if ref is None:
            continue
        compared += 1
        same = True
        for k in keys:
            if k in ref and k in row:
                diff = abs(float(ref[k]) - float(row[k]))
                max_abs[k] = max(max_abs[k], diff)
                scale = abs(float(ref[k]))
                rel = diff / scale if scale > 0 else (0.0 if diff == 0 else float("inf"))
                max_rel[k] = max(max_rel[k], rel)
                same = same and diff == 0.0
        equal += same
        if not same and first_mismatch is None:
            first_mismatch = int(row["step"])
    return {
        "r1_run": None if r1_run is None else str(r1_run),
        "r1_rows_available": len(reference),
        "steps_compared": compared,
        "steps_bitwise_equal": equal,
        "all_equal": (equal == compared) if compared else None,
        "max_abs_difference": max_abs,
        "max_rel_difference": max_rel,
        "first_mismatch_step": first_mismatch,
    }


def check_full_arm(full_vs_r1: Mapping[str, Any] | None, steps: int, loss_rel: float) -> dict:
    """E-0016 rev 3 cross-platform rule for the ``full`` arm against R1's log (T-0041 plan § 5).

    The full arm is R1's own continuation (same fork state, batches and LR clock) on another
    platform: every branch step must be in R1's log, the LR must agree to 1e-12 relative and
    the per-step loss to ``loss_rel`` relative (the replay's loss limit)."""
    c = full_vs_r1 or {}
    rel = c.get("max_rel_difference") or {}
    checks = {
        "steps_compared": {"value": c.get("steps_compared"), "limit": steps},
        "lr_rel": {"value": rel.get("lr"), "limit": 1e-12},
        "loss_rel": {"value": rel.get("loss"), "limit": float(loss_rel)},
    }
    checks["steps_compared"]["ok"] = checks["steps_compared"]["value"] == steps
    for key in ("lr_rel", "loss_rel"):
        v = checks[key]["value"]
        checks[key]["ok"] = v is not None and v <= checks[key]["limit"]
    return {"ok": all(x["ok"] for x in checks.values()), "checks": checks}
