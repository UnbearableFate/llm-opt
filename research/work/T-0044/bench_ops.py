"""Isolated cost of the gate-1 engine's linear-algebra operations at D = 41,689,600 (Dense42M).

Measures, per rank r, on the current device: one sketch append (columns that partly lie in the
span, so the second projection pass runs as it does on real displacements), the per-step projection
(FP64 coefficients U^T d, apply U c), the span residual check, and the peak device memory of each.
No model, no data. Use it where the integrated smoke cannot fit (shared GPU): every operation is
memory-bound and linear in D, so ``--rows`` takes fractions of D and the result extrapolates (the
output lists seconds per million rows, and the linearity between the sizes)::

    CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 uv run --frozen python research/work/T-0044/bench_ops.py \
        --ranks 8,16 --rows 5211200,10422400 --out $OUT/bench_ops.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from physopt.experiments.h07_p1.linalg import basis_apply, basis_coefficients, residual_fraction
from physopt.experiments.h07_p1.sketch import RHO, WeightedSketch

D = 41_689_600


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device, fn, repeat):
    fn()  # warm-up
    sync(device)
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    sync(device)
    return (time.perf_counter() - t0) / repeat


def bench(rows: int, rank: int, device: torch.device, appends: int, seed: int) -> dict:
    g = torch.Generator(device=device).manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    sketch = WeightedSketch(rows, rank, rho=RHO, device=device)
    # a slowly drifting low-rank signal plus noise: about half of each column lies in the span
    signal = torch.randn(rows, 4, device=device, generator=g)
    times = []
    for _ in range(appends):
        col = signal @ torch.randn(4, device=device, generator=g) * 0.7 + torch.randn(
            rows, device=device, generator=g
        )
        sync(device)
        t0 = time.perf_counter()
        sketch.append(col)
        sync(device)
        times.append(time.perf_counter() - t0)
    steady = times[appends // 2 :]
    peak_sketch = torch.cuda.max_memory_allocated(device) - base if device.type == "cuda" else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    basis, _ = sketch.basis(rank)
    sync(device)
    peak_basis = torch.cuda.max_memory_allocated(device) - base if device.type == "cuda" else None
    d = torch.randn(rows, device=device, generator=g)
    scratch = torch.empty(rows, device=device)
    c = basis_coefficients(basis, d)
    out = {
        "rows": rows,
        "rank": rank,
        "appends": appends,
        "append_seconds_mean_steady": sum(steady) / len(steady),
        "append_seconds_first": times[0],
        "sketch_stats": {k: v for k, v in sketch.stats.items() if not isinstance(v, (list, dict))},
        "sketch_persistent_bytes": sketch.persistent_bytes,
        "coefficients_seconds": timed(device, lambda: basis_coefficients(basis, d), 5),
        "apply_seconds": timed(device, lambda: basis_apply(basis, c, out=scratch), 5),
        "apply_comp_seconds": timed(
            device, lambda: basis_apply(basis, c, out=scratch, minus_from=d), 5
        ),
        "residual_check_seconds": timed(device, lambda: residual_fraction(basis, d), 3),
        "peak_extra_bytes_sketch_and_appends": peak_sketch,
        "peak_extra_bytes_basis_cleanup": peak_basis,
        "basis_bytes": basis.numel() * basis.element_size(),
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ranks", default="8,16")
    p.add_argument("--rows", default=str(D), help="comma-separated row counts (default: D)")
    p.add_argument("--appends", type=int, default=12)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out")
    a = p.parse_args()
    device = torch.device(a.device)
    rows = []
    for n in a.rows.split(","):
        for r in a.ranks.split(","):
            rows.append(bench(int(n), int(r), device, a.appends, 0))
            if device.type == "cuda":
                torch.cuda.empty_cache()  # the previous case's tensors are out of scope
    for row in rows:  # seconds per million rows, for extrapolating to D
        for key in (
            "append_seconds_mean_steady",
            "coefficients_seconds",
            "apply_seconds",
            "residual_check_seconds",
        ):
            row[f"{key}_per_Mrow"] = row[key] / (row["rows"] / 1e6)
    result = {
        "device": str(device),
        "D": D,
        "torch": torch.__version__,
        "free_bytes_at_start": torch.cuda.mem_get_info(device)[0]
        if device.type == "cuda"
        else None,
        "rows": rows,
    }
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
