"""Replay of R1 from an early checkpoint to its fork: causal basis, window series, integrity check.

From R1's early checkpoint (step ``e``) the real steps ``e+1 .. e+64`` (the basis window) feed
one weighted sketch per rank; at the end of that window ``U_r`` is fixed (taken from the sketch,
saved to disk with a digest) together with ``U_r^T theta_ref`` (``theta_ref`` = the state after the
window; no full anchor is kept). The replay continues through the 256-step window and one more
step to the fork checkpoint ``f = e + 64 + 256 + 1``. The sketches are fed throughout, so after
the last step they hold the fresh basis ``U_r^fresh`` (still causal: updates up to ``f`` only).

Per window step the series records ``||U_r^T d_n|| / ||d_n||``, ``x_n = U_r^T (theta_n - theta_ref)``,
``u_n = U_r^T d_n / eta_n`` (``theta_n`` is the state before step ``n``; FP64 accumulation), the
log-RMS of the last real gradient before and after clipping, of ``exp_avg`` and ``exp_avg_sq``
(and of ``sqrt(exp_avg_sq)``), and ``log eta_n``. The exact top-``r`` subspace of the basis window
is built from the host-resident weighted columns and compared with the sketch's by principal
angles. Finally the replayed fork state is saved and compared with R1's saved fork checkpoint
(``physopt.experiments.compare.compare_states``).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from physopt.experiments import assemble, models
from physopt.experiments.compare import compare_states
from physopt.experiments.driver import SOURCE_FACTORIES, gpu_cards, runner_config, seed_rank
from physopt.experiments.evidence import RunDir, new_run_id
from physopt.experiments.h07_p1.config import ForkPoint, Gate1Config
from physopt.experiments.h07_p1.drift import check_drift, measure_drift
from physopt.experiments.h07_p1.integrity import compare_with_r1_log
from physopt.experiments.h07_p1.layout import Displacement, DisplacementTap, ParamLayout
from physopt.experiments.h07_p1.linalg import basis_coefficients, norm64
from physopt.experiments.h07_p1.sketch import WeightedSketch, WindowColumns, principal_angles
from physopt.experiments.h07_p1.store import save_basis
from physopt.experiments.ledger import RunLedger, platform_name, utc_now
from physopt.experiments.runspec import RunSpec
from physopt.runtime.checkpoint import (
    collect_provenance,
    file_digest,
    load_checkpoint,
    read_manifest,
    save_checkpoint,
)
from physopt.runtime.clock import cpu_peak_rss_bytes, cuda_peaks
from physopt.runtime.dist import DistEnv, apply_determinism
from physopt.runtime.runner import Runner


def build_runner(spec: RunSpec, env: DistEnv, evidence: RunDir) -> Runner:
    """The fork grid's own assembly of a stock recipe (``p1_forks._build_runner``)."""
    info = models.model_info(spec.model.name)
    assert info is not None
    adapter = assemble.build_adapter(spec, seed=spec.experiment.seed, device=env.device)
    source = SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    optimizer = assemble.build_optimizer_for(spec, adapter, env)
    return assemble.build_runner(
        spec, env, adapter, source, optimizer, runner_config(spec), event_sink=evidence.event
    ).runner


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _log_rms(sum_squares: float, count: int) -> float:
    return 0.5 * math.log(sum_squares / count) if sum_squares > 0 else float("-inf")


@torch.no_grad()
def optimizer_scale_stats(layout: ParamLayout, runner: Runner) -> dict[str, float]:
    """Log-RMS of the first moment, second moment and ``sqrt(second moment)`` over all parameters."""
    out = {}
    for key, label, power in (
        ("exp_avg", "log_rms_exp_avg", 1.0),
        ("exp_avg_sq", "log_rms_exp_avg_sq", 1.0),
        ("exp_avg_sq", "log_rms_sqrt_exp_avg_sq", 0.5),
    ):
        total = torch.zeros((), dtype=torch.float64, device=layout.device)
        for tensor in layout.adam_state(runner, key):
            x = tensor.detach().to(torch.float64)
            x = x if power == 1.0 else x.sqrt()
            total += (x * x).sum()
        out[label] = _log_rms(float(total), layout.size)
    return out


class _Timers:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.total: dict[str, float] = {}
        self.count: dict[str, int] = {}

    def add(self, name: str, seconds: float) -> None:
        self.total[name] = self.total.get(name, 0.0) + seconds
        self.count[name] = self.count.get(name, 0) + 1

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            k: {"total_s": v, "count": self.count[k], "mean_s": v / self.count[k]}
            for k, v in self.total.items()
        }


def run_replay(
    cfg: Gate1Config,
    fork: ForkPoint,
    out_dir: Path,
    *,
    env: DistEnv,
    ledger: RunLedger | None = None,
    on_runner: Callable[[Runner], None] | None = None,
    l4_fixed_bases: Path | None = None,
) -> dict[str, Any]:
    """Replay one fork's prefix and write everything under ``out_dir``; returns ``replay.json``."""
    early_path = cfg.checkpoint(fork, fork.early_step).resolve()
    fork_path = cfg.checkpoint(fork, fork.fork_step).resolve()
    early_manifest, fork_manifest = read_manifest(early_path), read_manifest(fork_path)
    spec = RunSpec.from_dict(early_manifest["runspec"])
    if (l4_fixed_bases is not None or cfg.drift_limits) and not spec.runtime.track_update_norm:
        raise ValueError("cross-platform drift requires R1 to have tracked update norms")
    digest = spec.digest()
    if digest != early_manifest["runspec_digest"] or digest != fork_manifest["runspec_digest"]:
        raise ValueError("the early and fork checkpoints do not share one RunSpec digest")
    if early_manifest["clock"]["successful_steps"] != fork.early_step:
        raise ValueError(f"{early_path} is not at step {fork.early_step}")
    if fork_manifest["clock"]["successful_steps"] != fork.fork_step:
        raise ValueError(f"{fork_path} is not at step {fork.fork_step}")
    out_dir = Path(out_dir)
    if (out_dir / "replay.json").exists():
        raise FileExistsError(f"{out_dir / 'replay.json'} exists; replays are not overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_determinism(spec.runtime.deterministic)
    seed_rank(spec.experiment.seed, env.rank)
    provenance = collect_provenance()
    run_id = new_run_id(f"h07p1-replay-{fork.name}", digest)
    evidence = RunDir(out_dir / "run", writer=True)
    ledger = ledger or RunLedger()
    n_gpus = gpu_cards(env)
    started = time.perf_counter()
    ledger.start(
        run_id=run_id,
        kind="h07p1_replay",
        fork=fork.name,
        commit=provenance["code"]["commit"],
        dirty=provenance["code"]["dirty"],
        spec_digest=digest,
        platform=platform_name(env.device.type),
        world_size=env.world_size,
        n_gpus=n_gpus,
        evidence_dir=str(out_dir),
        resumed_from=str(early_path),
    )
    status, reason, info = "failed", "error", {}
    try:
        info = _replay(
            cfg,
            fork,
            spec,
            env,
            evidence,
            early_path,
            fork_path,
            out_dir,
            provenance,
            on_runner,
            l4_fixed_bases,
        )
        status, reason = "finished", "fork_reached"
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        wall = time.perf_counter() - started
        evidence.close()
        ledger.end(
            run_id,
            status=status,
            exit_reason=reason,
            wall_seconds=wall,
            gpu_seconds=n_gpus * wall,
            peaks={**cuda_peaks(env.device), "cpu_peak_rss": cpu_peak_rss_bytes()},
        )
    info["run_id"] = run_id
    info["wall_seconds"] = wall
    (out_dir / "replay.json").write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")
    return info


def _replay(
    cfg: Gate1Config,
    fork: ForkPoint,
    spec: RunSpec,
    env: DistEnv,
    evidence: RunDir,
    early_path: Path,
    fork_path: Path,
    out_dir: Path,
    provenance: dict[str, Any],
    on_runner: Callable[[Runner], None] | None,
    l4_fixed_bases: Path | None,
) -> dict[str, Any]:
    device = env.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    runner = build_runner(spec, env, evidence)
    evidence.step_getter = lambda: runner.clock.successful_steps
    load_checkpoint(runner, early_path, mode="resume", expected_runspec_digest=spec.digest())
    if on_runner is not None:
        on_runner(runner)
    layout = ParamLayout(runner)
    tap = DisplacementTap(runner, layout)
    sketch_device = device if cfg.sketch_device == "auto" else torch.device(cfg.sketch_device)
    ranks = tuple(cfg.ranks)
    sketches = {r: WeightedSketch(layout.size, r, rho=cfg.rho, device=sketch_device) for r in ranks}
    window = WindowColumns(layout.size, cfg.basis_steps, rho=cfg.rho)
    timers = _Timers(device)
    total_steps = cfg.basis_steps + cfg.window_steps + 1
    start_step = runner.clock.successful_steps
    fixed: dict[int, torch.Tensor] = {}
    fixed_info: dict[int, dict[str, Any]] = {}
    a_ref: dict[int, torch.Tensor] = {}
    series: dict[str, list[Any]] = {}
    per_rank: dict[int, dict[str, list[Any]]] = {
        r: {"captured": [], "x": [], "u": []} for r in ranks
    }
    exact_report: dict[str, Any] = {}
    files: dict[str, dict[str, str]] = {"fixed": {}, "fresh": {}}
    digests: dict[str, dict[str, str]] = {"fixed": {}, "fresh": {}}
    basis_dir = out_dir / "bases"
    sqrt_d = math.sqrt(layout.size)
    log_rows: list[dict[str, Any]] = []

    index = 0
    while index < total_steps:
        _synchronize(device)
        t_step = time.perf_counter()
        out = tap.step()
        _synchronize(device)
        wall_step = time.perf_counter() - t_step
        if not isinstance(out, Displacement):
            evidence.event("replay_step_rejected", {"reason": out.reason})
            continue
        index += 1
        result, eta = out.result, out.lr
        timers.add("step_wall", wall_step)
        timers.add("train_step", sum(result.times.values()))
        d_norm = norm64(out.d)
        column = out.d / eta
        in_basis = index <= cfg.basis_steps
        in_window = cfg.basis_steps < index <= cfg.basis_steps + cfg.window_steps

        t0 = time.perf_counter()
        if in_window:
            rhs = torch.stack([out.theta_before, out.d], dim=1)
            for r in ranks:
                coeff = basis_coefficients(fixed[r], rhs)
                x = coeff[:, 0] - a_ref[r]
                u_raw = coeff[:, 1]
                per_rank[r]["captured"].append(float(torch.linalg.vector_norm(u_raw)) / d_norm)
                per_rank[r]["x"].append(x.cpu().numpy())
                per_rank[r]["u"].append((u_raw / eta).cpu().numpy())
            stats = optimizer_scale_stats(layout, runner)
            row = {
                "step": runner.clock.successful_steps,
                "lr": eta,
                "log_lr": math.log(eta),
                "loss": result.loss,
                "grad_norm": result.grad_norm,
                "clip_coef": result.clip_coef,
                "d_norm": d_norm,
                "log_rms_grad_pre_clip": math.log(result.grad_norm / sqrt_d),
                "log_rms_grad_post_clip": math.log(result.grad_norm * result.clip_coef / sqrt_d),
                **stats,
            }
            for key, value in row.items():
                series.setdefault(key, []).append(value)
            del rhs
        _synchronize(device)
        timers.add("window_record", time.perf_counter() - t0)

        if in_basis:
            t0 = time.perf_counter()
            window.append(column)
            timers.add("exact_window_store", time.perf_counter() - t0)
        for r in ranks:
            t0 = time.perf_counter()
            sketches[r].append(column)
            _synchronize(device)
            timers.add(f"sketch_r{r}", time.perf_counter() - t0)
        del column

        log_rows.append(
            {
                "step": runner.clock.successful_steps,
                "loss": result.loss,
                "lr": eta,
                "grad_norm": result.grad_norm,
                "update_norm": result.update_norm,
            }
        )
        evidence.metric(
            {
                "metric": "replay_step",
                "step": runner.clock.successful_steps,
                "index": index,
                "phase": "basis" if in_basis else "window" if in_window else "last",
                "loss": result.loss,
                "lr": eta,
                "grad_norm": result.grad_norm,
                "clip_coef": result.clip_coef,
                **({"update_norm": result.update_norm} if spec.runtime.track_update_norm else {}),
                "d_norm": d_norm,
                "wall_s": wall_step,
            }
        )

        if index == cfg.basis_steps:
            theta_ref = layout.read()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            for r in ranks:
                basis, binfo = sketches[r].basis(r)
                path = basis_dir / f"fixed_r{r}.npy"
                digests["fixed"][str(r)] = save_basis(path, basis)
                files["fixed"][str(r)] = str(path)
                fixed[r] = basis.to(device)
                fixed_info[r] = binfo
                a_ref[r] = basis_coefficients(fixed[r], theta_ref)
            del theta_ref
            top = max(ranks)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            t0 = time.perf_counter()
            exact, exact_values = window.exact_basis(top, device)
            for r in ranks:
                angles = principal_angles(fixed[r], exact[:, :r].contiguous())
                angles["exact_singular_values"] = [float(v) for v in exact_values[:r]]
                angles["sketch_singular_values"] = fixed_info[r]["singular_values"]
                exact_report[str(r)] = angles
            del exact
            window.release()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            timers.add("exact_window_diagnostic", time.perf_counter() - t0)

    if runner.clock.successful_steps != fork.fork_step:
        raise RuntimeError(
            f"replay ended at step {runner.clock.successful_steps}, expected {fork.fork_step}"
        )
    fresh_info: dict[str, Any] = {}
    for r in ranks:
        basis, finfo = sketches[r].basis(r)
        path = basis_dir / f"fresh_r{r}.npy"
        digests["fresh"][str(r)] = save_basis(path, basis)
        files["fresh"][str(r)] = str(path)
        fresh_info[str(r)] = finfo
        del basis
    sketch_stats = {str(r): {**sketches[r].stats, "k": sketches[r].k} for r in ranks}
    sketch_bytes = {str(r): sketches[r].persistent_bytes for r in ranks}
    peaks_replay = {**cuda_peaks(device), "cpu_peak_rss": cpu_peak_rss_bytes()}
    del sketches, fixed, tap

    # ---- window series ----------------------------------------------------------------------
    arrays: dict[str, np.ndarray] = {k: np.asarray(v, dtype=np.float64) for k, v in series.items()}
    arrays["step"] = np.asarray(series["step"], dtype=np.int64)
    for r in ranks:
        arrays[f"captured_r{r}"] = np.asarray(per_rank[r]["captured"], dtype=np.float64)
        arrays[f"x_r{r}"] = np.stack(per_rank[r]["x"])
        arrays[f"u_r{r}"] = np.stack(per_rank[r]["u"])
        arrays[f"a_ref_r{r}"] = a_ref[r].cpu().numpy()
    series_path = out_dir / "window_series.npz"
    np.savez(series_path, **arrays)

    # ---- integrity: replayed fork state vs R1's saved fork checkpoint -----------------------
    state_path = evidence.checkpoints / "fork-state"
    save_checkpoint(
        runner,
        state_path,
        runspec=spec.to_dict(),
        runspec_digest=spec.digest(),
        provenance=provenance,
        extra={"tag": "h07p1_replay_fork_state", "fork": fork.name},
    )
    report = compare_states(fork_path, state_path)
    (out_dir / "compare_fork.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    compare = {
        key: report[key]
        for key in (
            "identical",
            "n_tensors",
            "n_differing",
            "only_in_a",
            "only_in_b",
            "max_abs",
            "max_rel",
            "dtype_all_equal",
            "by_part",
        )
    }
    compare["scalars"] = {
        k: v for k, v in report["scalars"].items() if k not in ("clock_a", "clock_b")
    }
    compare["ranks"] = report["ranks"]
    compare["reference"] = str(fork_path)
    compare["replayed"] = str(state_path)
    platform_drift = {}
    if l4_fixed_bases is not None or cfg.drift_limits:
        started = time.perf_counter()
        platform_drift = measure_drift(
            fork_path=fork_path,
            state_path=state_path,
            rows=log_rows,
            start_step=start_step,
            fixed_files=files["fixed"],
            l4_fixed_bases=l4_fixed_bases,
            device=device,
        )
        timers.add("platform_drift", time.perf_counter() - started)
        if cfg.drift_limits:
            platform_drift["limits_check"] = check_drift(
                platform_drift, cfg.drift_limits, fork.name
            )
    if not cfg.keep_replay_checkpoint:
        shutil.rmtree(state_path)
        compare["replayed"] = None

    (out_dir / "layout.json").write_text(json.dumps(layout.describe(), indent=1) + "\n")
    return {
        "fork": asdict(fork),
        "early_checkpoint": str(early_path),
        "fork_checkpoint": str(fork_path),
        "spec_digest": spec.digest(),
        "commit": provenance["code"],
        "ranks": list(ranks),
        "basis_steps": cfg.basis_steps,
        "window_steps": cfg.window_steps,
        "replayed_steps": total_steps,
        "start_step": start_step,
        "rho": cfg.rho,
        "tau": cfg.tau,
        "layout": {"size": layout.size, "dtype": str(layout.dtype), "file": "layout.json"},
        "sketch_device": str(sketch_device),
        "bases": {
            "files": files,
            "digests": digests,
            "fixed_info": {str(r): fixed_info[r] for r in ranks},
            "fresh_info": fresh_info,
            "a_ref_files": {"window_series": str(series_path)},
        },
        "exact_vs_sketch": exact_report,
        "window_series": {"path": str(series_path), "digest": file_digest(series_path)},
        "compare_fork": compare,
        "r1_log_check": compare_with_r1_log(early_path.parent.parent, log_rows),
        **({"platform_drift": platform_drift} if platform_drift else {}),
        "sketch_stats": sketch_stats,
        "sketch_bytes": sketch_bytes,
        "timing": timers.summary(),
        "peaks_replay": peaks_replay,
        "finished_utc": utc_now(),
    }
