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
        "first_mismatch_step": first_mismatch,
    }
