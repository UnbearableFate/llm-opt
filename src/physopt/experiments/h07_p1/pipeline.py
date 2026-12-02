"""One fork end to end: replay -> branch arms (fork grid) -> per-sequence evaluations.

Output layout under ``<out>/<fork>/``::

    replay/            replay.json, window_series.npz, bases/{fixed,fresh}_r{r}.npy, compare_fork.json,
                       layout.json, run/ (the replay's evidence pack)
    <tag>/grid/        the fork grid's report (summary.json / summary.md) and one run directory per arm
    <tag>/eval/<arm>/  step-NNNN.npz (per-sequence NLL sums and token counts), arm.json, fork_check.json
    <tag>/run.json     what ran: arms, horizon, evaluation steps, digests, grid verdict, R1-log check

``tag`` is ``primary`` (all arms, horizon 128) or ``ext`` (the 512-step extension of full / proj8 /
proj16). The analysis (``analysis.analyze``) reads these files only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from physopt.experiments.evidence import read_jsonl
from physopt.experiments.h07_p1.arms import BasisFiles, build_arms
from physopt.experiments.h07_p1.config import Gate1Config
from physopt.experiments.h07_p1.evaluation import DevSource
from physopt.experiments.h07_p1.integrity import check_full_arm, compare_with_r1_log
from physopt.experiments.h07_p1.replay import run_replay
from physopt.experiments.ledger import RunLedger, utc_now
from physopt.experiments.p1_forks import ForkPair, run_fork_grid
from physopt.experiments.runspec import RunSpec
from physopt.runtime.checkpoint import collect_provenance, read_manifest
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner


class DriftLimitError(RuntimeError):
    """The replay drifted from R1 beyond the pre-registered limits; no arm was run."""


def tag_defaults(cfg: Gate1Config, tag: str) -> tuple[tuple[str, ...], int, tuple[int, ...]]:
    if tag == "primary":
        return tuple(a.name for a in cfg.arms), cfg.horizon, cfg.eval_steps
    if tag == "ext":
        e = cfg.extension
        return e.arms, e.horizon, e.eval_steps
    raise ValueError(f"tag {tag!r} has no defaults: pass arms, horizon and eval steps")


def run_replay_for(
    cfg: Gate1Config,
    fork_name: str,
    out_root: Path,
    *,
    env: DistEnv,
    ledger: RunLedger | None = None,
    on_runner: Any = None,
    l4_fixed_bases: Path | None = None,
) -> dict[str, Any]:
    fork = cfg.fork_named(fork_name)
    return run_replay(
        cfg,
        fork,
        Path(out_root) / fork.name / "replay",
        env=env,
        ledger=ledger,
        on_runner=on_runner,
        l4_fixed_bases=l4_fixed_bases,
    )


def run_fork(
    cfg: Gate1Config,
    fork_name: str,
    out_root: Path,
    *,
    env: DistEnv,
    ledger: RunLedger | None = None,
    tag: str = "primary",
    arm_names: tuple[str, ...] | None = None,
    horizon: int | None = None,
    eval_steps: tuple[int, ...] | None = None,
    skip_replay: bool = False,
    on_runner: Any = None,
    l4_fixed_bases: Path | None = None,
) -> dict[str, Any]:
    """Replay (unless its record exists), run the arms, write ``<tag>/run.json``; returns it.

    With ``cfg.drift_limits`` the replay's cross-platform drift must be within the limits, or
    this raises ``DriftLimitError`` before any arm runs; after the arms, the ``full`` arm must
    match R1's log within the limits (``check_full_arm``), or this raises after writing
    ``run.json`` (the arms' records stay; the fork is stopped)."""
    fork = cfg.fork_named(fork_name)
    root = Path(out_root) / fork.name
    replay_json = root / "replay" / "replay.json"
    fork_ckpt = cfg.checkpoint(fork, fork.fork_step).resolve()
    ledger = ledger or RunLedger()
    if replay_json.is_file():
        replay = json.loads(replay_json.read_text())
    elif skip_replay:
        raise FileNotFoundError(f"{replay_json} is missing and --skip-replay was given")
    else:
        replay = run_replay_for(
            cfg,
            fork_name,
            out_root,
            env=env,
            ledger=ledger,
            on_runner=on_runner,
            l4_fixed_bases=l4_fixed_bases,
        )
    if cfg.drift_limits:
        check = (replay.get("platform_drift") or {}).get("limits_check")
        if not check or not check["ok"]:
            raise DriftLimitError(f"{fork.name}: replay drift outside the limits: {check}")
    if (root / tag / "run.json").exists():
        raise FileExistsError(f"{root / tag / 'run.json'} exists: tag {tag!r} already ran")
    defaults = tag_defaults(cfg, tag) if tag in ("primary", "ext") else (None, None, None)
    arm_names = arm_names or defaults[0]
    horizon = horizon or defaults[1]
    eval_steps = eval_steps or defaults[2]
    if not arm_names or not horizon or not eval_steps:
        raise ValueError("arms, horizon and evaluation steps are required")
    if max(eval_steps) > horizon:
        raise ValueError("evaluation steps beyond the horizon")

    manifest = read_manifest(fork_ckpt)
    spec = RunSpec.from_dict(manifest["runspec"])
    bases = BasisFiles(replay)
    bases.verify()
    dev = DevSource.open(
        spec.data.manifest,
        domain=cfg.eval_domain,
        split=cfg.eval_split,
        sequence_length=spec.data.sequence_length,
        limit=cfg.eval_limit,
    )
    eval_dir = root / tag / "eval"
    arms, cleanup = build_arms(
        cfg,
        bases=bases,
        dev=dev,
        eval_dir=eval_dir,
        arm_names=tuple(arm_names),
        horizon=int(horizon),
        eval_steps=tuple(eval_steps),
    )
    try:
        report = run_fork_grid(
            [ForkPair(fork_ckpt)], arms, root=root / tag / "grid", ledger=ledger, env=env
        )
    finally:
        cleanup()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    attempts = [r for r in report["attempts"] if r["grid_trial"] == report["grid_trial"]]
    full = next((r for r in attempts if r["arm"] == "full"), None)
    full_vs_r1 = None
    if full is not None:
        rows = [
            {
                "step": m["clock"]["successful_steps"],
                "loss": m["loss"],
                "lr": m["lr"],
                "grad_norm": m["grad_norm"],
            }
            for m in read_jsonl(Path(full["evidence_dir"]) / "metrics.jsonl")
            if m.get("metric") == "main_step" and m.get("accepted")
        ]
        full_vs_r1 = compare_with_r1_log(Path(cfg.r1_run) if cfg.r1_run else None, rows)
    full_check = None
    if cfg.drift_limits and "full" in arm_names:
        full_check = check_full_arm(full_vs_r1, int(horizon), cfg.drift_limits["loss_rel"])
    run = {
        "fork": fork.name,
        "tag": tag,
        "arms": list(arm_names),
        "horizon": int(horizon),
        "eval_steps": list(eval_steps),
        "fork_checkpoint": str(fork_ckpt),
        "grid_ok": bool(report["ok"]),
        "grid_trial": report["grid_trial"],
        "grid_summary": str(root / tag / "grid" / "summary.json"),
        "attempts": [
            {
                k: r.get(k)
                for k in (
                    "arm",
                    "run_id",
                    "status",
                    "exit_reason",
                    "wall_seconds",
                    "gpu_seconds",
                    "committed_main_tokens",
                    "gradient_calls",
                    "persistent_bytes",
                )
            }
            for r in attempts
        ],
        "full_vs_r1_log": full_vs_r1,
        "full_vs_r1_limits": full_check,
        "dev": {"fingerprint": dev.fingerprint(), "sequences": len(dev.ids())},
        "basis_digests": replay["bases"]["digests"],
        "commit": collect_provenance()["code"],
        "finished_utc": utc_now(),
    }
    (root / tag / "run.json").write_text(json.dumps(run, indent=1, sort_keys=True) + "\n")
    if full_check is not None and not full_check["ok"]:
        raise DriftLimitError(
            f"{fork.name}/{tag}: full arm outside the R1-log limits: {full_check}"
        )
    return run


__all__ = ["Runner", "run_fork", "run_replay_for", "tag_defaults"]
