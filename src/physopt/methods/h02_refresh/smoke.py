"""Smoke and timing of ``shampoo_refresh`` on Dense42M from scratch (one schedule mode per process).

    python -m physopt.methods.h02_refresh.smoke --mode F_K8 --out DIR [--untimed 20] [--timed 200]

The model, data, LR schedule and optimizer are the H02-P1 recipe (``configs/h02_p1/l4_dense42m_
shampoo_refresh.yaml``); the mode only sets the schedule (``arm``, ``K``, ``repair``). The Runner is
built like the driver builds it and stepped by hand: ``untimed`` steps (compilation, allocator and
autotuner warm-up; their events and losses are recorded but not timed), then ``timed`` steps whose
wall time, tokens and optimizer sections (``factor``, ``eigh``, ``qr``, ``apply``: CUDA events inside
the optimizer) are the numbers of the report.

It writes ``DIR/<mode>/steps.jsonl`` (one line per step), ``DIR/<mode>/result.json`` (everything) and
``DIR/<mode>/manifest.json`` (what ``rl run import-result`` reads).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from physopt.methods.h02_refresh.diagnostics import attach_diagnostics, find_optimizer

REPO = Path(__file__).resolve().parents[4]
CONFIG = REPO / "src" / "physopt" / "configs" / "h02_p1" / "l4_dense42m_shampoo_refresh.yaml"

# mode -> the schedule it installs (the rest of the optimizer is the recipe's)
MODES: dict[str, dict[str, Any]] = {
    "F_K8": {"arm": "F", "K": 8, "repair": "none"},
    "F_K64": {"arm": "F", "K": 64, "repair": "none"},
    "P_K16": {"arm": "P", "K": 16, "repair": "none"},
    "J_K16": {"arm": "J", "K": 16, "repair": "none"},
    "S_K16": {"arm": "S", "K": 16, "repair": "none"},
    "qr_full_K16": {"arm": "F", "K": 16, "repair": "qr_full"},
    "qr_basis_K16": {"arm": "F", "K": 16, "repair": "qr_basis"},
    "every": {"arm": "every", "K": 1, "repair": "none"},
}


def mode_config(
    mode: str, *, untimed: int = 20, timed: int = 200, seed: int = 0, batched: bool = True
) -> dict[str, Any]:
    """The configuration a run of ``mode`` has (registered with the attempt, and written by the run)."""
    if mode not in MODES:
        raise SystemExit(f"unknown mode {mode!r}; one of {', '.join(MODES)}")
    return {
        "mode": mode,
        "schedule": MODES[mode],
        "runspec": "src/physopt/configs/h02_p1/l4_dense42m_shampoo_refresh.yaml",
        "untimed_steps": untimed,
        "timed_steps": timed,
        "seed": seed,
        "batched_linalg": batched,
        "diagnostics": {"timing": True, "r_t": True, "update_rms": False},
    }


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    ).stdout.strip()


def _environment() -> dict[str, Any]:
    env: dict[str, Any] = {"torch": torch.__version__, "cuda": torch.version.cuda}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        env.update(gpu=props.name)
        free, total = torch.cuda.mem_get_info()
        env.update(gpu_free_mb=free // 2**20, gpu_total_mb=total // 2**20)
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    env["loadavg"] = list(os.getloadavg())  # other sessions share the host too
    env["nvidia_smi"] = query  # other sessions share the card: utilisation % and MiB used
    return env


def _range(values: list[float]) -> dict[str, float] | None:
    return (
        {"min": min(values), "median": statistics.median(values), "max": max(values)}
        if values
        else None
    )


def run_mode(
    mode: str,
    out: Path,
    *,
    untimed: int = 20,
    timed: int = 200,
    seed: int = 0,
    batched: bool = True,
    config: str | Path = CONFIG,
) -> dict[str, Any]:
    from physopt.experiments import assemble, driver
    from physopt.experiments import models as model_registry
    from physopt.experiments.runspec import load_runspec
    from physopt.runtime.dist import apply_determinism, init_dist

    cfg = mode_config(mode, untimed=untimed, timed=timed, seed=seed, batched=batched)
    sched = MODES[mode]
    sets = [f"optimizer.matrix.{k}={v}" for k, v in sched.items()] + [f"experiment.seed={seed}"]
    spec = load_runspec(config, sets)
    env = init_dist(spec.runtime.device)  # NOT DistEnv(): that is a CPU environment
    if spec.runtime.device != "auto" and env.device.type != spec.runtime.device.split(":")[0]:
        raise RuntimeError(
            f"the RunSpec asks for {spec.runtime.device}, the environment is {env.device}"
        )
    environment_start = _environment()  # before this process allocates anything on the card
    determinism = apply_determinism(spec.runtime.deterministic)
    driver.seed_rank(spec.experiment.seed, env.rank)
    info = model_registry.model_info(spec.model.name)
    adapter = assemble.build_adapter(spec, seed=spec.experiment.seed, device=env.device)
    source = driver.SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    optimizer = assemble.build_optimizer_for(spec, adapter, env)
    reports: list[dict[str, Any]] = []

    def sink(name: str, payload: dict[str, Any]) -> None:
        if name == "optimizer_report":
            reports.append(payload["reports"]["shampoo_refresh"])

    runner = assemble.build_runner(
        spec, env, adapter, source, optimizer, driver.runner_config(spec), event_sink=sink
    ).runner
    opt = find_optimizer(runner)
    opt.batched_linalg = batched
    attach_diagnostics(runner, timing=True, update_rms=False, r_t=True, report_every=1)
    cuda = env.device.type == "cuda"

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize(env.device)

    out_dir = out / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    steps: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    marks: dict[str, Any] = {}
    for i in range(untimed + timed):
        if i == untimed:  # the timed window opens: a clean slate for counters and peaks
            sync()
            marks = {
                "t": time.perf_counter(),
                "counters": opt.cost_counters(),
                "cost": asdict(runner.cost),
                "n_reports": len(reports),
            }
            if cuda:
                torch.cuda.reset_peak_memory_stats(env.device)
        t0 = time.perf_counter()
        result = runner.train_step()
        sync()
        wall = time.perf_counter() - t0
        steps.append(
            {
                "i": i,
                "timed": i >= untimed,
                "accepted": result.accepted,
                "loss": result.loss,
                "lr": result.lr,
                "n_tokens": result.n_tokens,
                "wall_s": wall,
                "times": result.times,
                "grad_norm": result.grad_norm,
            }
        )
    sync()
    t_end = time.perf_counter()
    peak_alloc = torch.cuda.max_memory_allocated(env.device) if cuda else 0
    peak_reserved = torch.cuda.max_memory_reserved(env.device) if cuda else 0
    before, after = marks["counters"], opt.cost_counters()
    cost_after = asdict(runner.cost)
    delta = {
        k: after[k] - before[k] for k in before if k not in ("old_p_bytes", "old_p_bytes_peak")
    }
    timed_steps = [s for s in steps if s["timed"]]
    wall_timed = t_end - marks["t"]
    tokens = sum(s["n_tokens"] for s in timed_steps)
    rep_timed = reports[marks["n_reports"] :]
    event_reports = [r for r in rep_timed if r["event"]]
    r_med = [r["r_t"]["median"] for r in event_reports if "r_t" in r]
    r_max = [r["r_t"]["max"] for r in event_reports if "r_t" in r]
    losses = [s["loss"] for s in steps]
    opt_seconds = (
        delta["factor_seconds"]
        + delta["eigh_seconds"]
        + delta["qr_seconds"]
        + delta["apply_seconds"]
    )
    result_json: dict[str, Any] = {
        "mode": mode,
        "config": cfg,
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "environment": {**environment_start, "determinism": determinism, "device": str(env.device)},
        "environment_end": _environment(),  # after the timed window (this process included)
        "steps": {
            "untimed": untimed,
            "timed": timed,
            "accepted": sum(s["accepted"] for s in steps),
        },
        "tokens_per_step": tokens // max(1, len(timed_steps)),
        "wall_seconds_timed": wall_timed,
        "tokens_per_second": tokens / wall_timed,
        "step_seconds_mean": wall_timed / len(timed_steps),
        "step_seconds_median": statistics.median(s["wall_s"] for s in timed_steps),
        "optimizer_seconds": {
            "factor": delta["factor_seconds"],
            "eigh": delta["eigh_seconds"],
            "qr": delta["qr_seconds"],
            "apply": delta["apply_seconds"],
            "total": opt_seconds,
            "per_step": opt_seconds / len(timed_steps),
            "share_of_wall": opt_seconds / wall_timed,
        },
        "events": {
            "event_steps": delta["event_steps"],
            "repair_steps": delta["repair_steps"],
            "eigh_matrices": delta["eigh_matrices"],
            "qr_matrices": delta["qr_matrices"],
            "eigh_fallbacks": delta["eigh_fallbacks"],
            "seconds_per_event": delta["eigh_seconds"] / delta["event_steps"]
            if delta["event_steps"]
            else None,
            "seconds_per_repair_step": delta["qr_seconds"] / delta["repair_steps"]
            if delta["repair_steps"]
            else None,
            "event_sched_steps": [r["sched_step"] for r in rep_timed if r["event"]],
        },
        "runner_cost_timed": {
            k: cost_after[k] - v for k, v in marks["cost"].items() if isinstance(v, (int, float))
        },
        "cuda_peak_allocated_mb": peak_alloc / 2**20,
        "cuda_peak_reserved_mb": peak_reserved / 2**20,
        "old_p_bytes_peak": after["old_p_bytes_peak"],
        "optimizer_state_mb": opt.state_bytes() / 2**20,
        "losses": {
            "first": losses[0],
            "last": losses[-1],
            "all_finite": all(math.isfinite(x) for x in losses),
            "n": len(losses),
        },
        "r_t": {
            "events_with_r_t": len(r_med),
            "median_over_blocks": _range(r_med),
            "max_over_blocks": _range(r_max),
        },
        "total_seconds": t_end - t_start,
    }
    with (out_dir / "steps.jsonl").open("w") as f:
        for s in steps:
            f.write(json.dumps(s, sort_keys=True) + "\n")
    with (out_dir / "reports.jsonl").open("w") as f:
        for r in reports:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    (out_dir / "result.json").write_text(json.dumps(result_json, indent=1, sort_keys=True) + "\n")
    metrics = {
        "tokens_per_second": result_json["tokens_per_second"],
        "step_seconds_mean": result_json["step_seconds_mean"],
        "optimizer_seconds_per_step": result_json["optimizer_seconds"]["per_step"],
        "optimizer_share_of_wall": result_json["optimizer_seconds"]["share_of_wall"],
        "seconds_per_event": result_json["events"]["seconds_per_event"] or 0.0,
        "event_steps": result_json["events"]["event_steps"],
        "repair_steps": result_json["events"]["repair_steps"],
        "cuda_peak_allocated_mb": result_json["cuda_peak_allocated_mb"],
        "loss_last": losses[-1],
        "all_finite": float(result_json["losses"]["all_finite"]),
    }
    manifest = {
        "status": "complete",
        "arm": mode,
        "seed": seed,
        "commit": result_json["commit"],
        "config": cfg,
        "metrics": metrics,
        "artifacts": [
            {"path": str(out_dir / name)}
            for name in ("result.json", "steps.jsonl", "reports.jsonl")
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return result_json


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", required=True, choices=list(MODES))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--untimed", type=int, default=20)
    ap.add_argument("--timed", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-block-linalg", action="store_true", help="batched_linalg = False")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument(
        "--print-config",
        action="store_true",
        help="print the mode's configuration as JSON and exit",
    )
    a = ap.parse_args(argv)
    cfg = mode_config(
        a.mode, untimed=a.untimed, timed=a.timed, seed=a.seed, batched=not a.per_block_linalg
    )
    if a.print_config:
        print(json.dumps(cfg, sort_keys=True))
        return 0
    if a.out is None:
        ap.error("--out is required")
    res = run_mode(
        a.mode,
        a.out,
        untimed=a.untimed,
        timed=a.timed,
        seed=a.seed,
        batched=not a.per_block_linalg,
        config=a.config,
    )
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "mode",
                    "tokens_per_second",
                    "optimizer_seconds",
                    "events",
                    "cuda_peak_allocated_mb",
                    "losses",
                )
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
