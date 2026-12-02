"""Branch arms of the gate-1 fork grid: ``full``, ``proj{r}``, ``comp{r}``, ``fresh{r}``.

Every arm is a ``ForkArm`` of ``physopt.experiments.p1_forks.run_fork_grid``: the grid restores
R1's saved fork checkpoint (model, optimizer, schedule, RNG, data cursor), so all arms see the
same data order and learning-rate schedule. An arm's step is one real ``Runner.train_step`` (real
gradient, clipping, ``m``, ``v``, bias-correction step, clocks, cursor, decay) followed by the
only intervention: the parameters are set to ::

    theta_{n+1} = (1 - eta_n wd_g) theta_n + D_n,    D_n = U U^T d_n   (proj, fresh)
                                                      D_n = d_n - U U^T d_n  (comp)

where ``d_n`` is the real step's de-decayed displacement (``layout.py``). ``full`` keeps the
real displacement; it only observes ``||U^T d_n|| / ||d_n||`` for the fixed bases. Work the
projection adds (basis matrix-vector products, seconds, basis bytes) is registered in the grid's
work and state meters; evaluation is a separate meter (forward passes and tokens, no backward).
"""

from __future__ import annotations

import gc
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from physopt.experiments.h07_p1.config import ArmDef, Gate1Config
from physopt.experiments.h07_p1.evaluation import (
    DevSource,
    evaluate_per_sequence,
    load_eval,
    runner_evaluate,
)
from physopt.experiments.h07_p1.layout import Displacement, DisplacementTap, ParamLayout
from physopt.experiments.h07_p1.linalg import (
    basis_apply,
    basis_coefficients,
    norm64,
    residual_fraction,
)
from physopt.experiments.h07_p1.store import load_basis
from physopt.experiments.p1_forks import ForkArm, ForkContext
from physopt.runtime.checkpoint import file_digest
from physopt.runtime.runner import StepResult


class BasisFiles:
    """The fixed and fresh bases a replay wrote, addressed by (kind, rank)."""

    def __init__(self, replay_info: dict[str, Any]) -> None:
        self.files = replay_info["bases"]["files"]
        self.digests = replay_info["bases"]["digests"]
        self.verified = False

    def verify(self) -> None:
        """Hash every file once; raises if one differs from the digest recorded at replay."""
        for kind, by_rank in self.files.items():
            for rank, path in by_rank.items():
                if file_digest(Path(path)) != self.digests[kind][rank]:
                    raise ValueError(f"{path}: digest differs from the replay record")
        self.verified = True

    def load(self, kind: str, rank: int, device: torch.device) -> torch.Tensor:
        return load_basis(Path(self.files[kind][str(rank)]), device)


class _Sw:
    """Synchronised wall clock for CUDA work."""

    def __init__(self, device: torch.device) -> None:
        self.device = device

    def now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()


class BranchArm:
    """Setup and step callbacks of one arm (state lives here; one instance per arm and grid)."""

    def __init__(
        self,
        arm: ArmDef,
        *,
        cfg: Gate1Config,
        steps: int,
        eval_steps: tuple[int, ...],
        bases: BasisFiles,
        dev: DevSource,
        eval_dir: Path,
        evaluate_at_fork: bool,
    ) -> None:
        self.arm, self.cfg, self.steps = arm, cfg, steps
        self.eval_steps = tuple(eval_steps)
        self.bases, self.dev = bases, dev
        self.eval_dir = Path(eval_dir) / arm.name
        self.evaluate_at_fork = evaluate_at_fork
        self.layout: ParamLayout | None = None
        self.tap: DisplacementTap | None = None
        self.basis: torch.Tensor | None = None  # the projection basis (proj, comp, fresh)
        self.observers: dict[int, torch.Tensor] = {}  # fixed bases observed by `full`
        self.scratch: torch.Tensor | None = None
        self.start_step = 0
        self.released = False
        self.projection = {
            "projected_steps": 0,
            "matvecs": 0,  # the intervention's D x r products (U^T d, then U c): 2 per projected step
            "matvec_columns": 0,  # sum of r over those products
            "diagnostic_matvecs": 0,  # span checks, and `full`'s observation of the fixed bases
            "diagnostic_matvec_columns": 0,
            "residual_checks": 0,
            "projection_seconds": 0.0,  # U^T d, U c, write-back
            "diagnostic_seconds": 0.0,  # residual checks (and `full`'s observation)
            "tap_seconds": 0.0,  # parameter copies and the displacement subtraction
            "gradient_passes": 0,  # no extra reverse sweep
            "hvp_passes": 0,
        }
        self.evaluation = {
            "evaluations": 0,
            "forward_passes": 0,
            "forward_tokens": 0,
            "seconds": 0.0,
            "gradient_passes": 0,
            "hvp_passes": 0,
        }
        self.captured_by_rank: dict[int, list[float]] = {}  # the full arm's observations
        self.agg: dict[str, Any] = {
            "captured": [],
            "outside_span_projected_max": 0.0,
            "outside_span_realized_max": 0.0,
            "inside_span_projected_max": 0.0,
            "inside_span_realized_max": 0.0,
        }
        self.fork_check: dict[str, Any] | None = None

    # ---- grid callbacks ----------------------------------------------------------------------
    def as_fork_arm(self) -> ForkArm:
        return ForkArm(self.arm.name, self.steps, setup=self.setup, step=self.step)

    def setup(self, ctx: ForkContext) -> None:
        runner = ctx.runner
        device = runner.env.device
        # The previous arm's Runner (parameters, optimizer state: ~0.67 GB on Dense42M) sits in
        # reference cycles and would live until the collector happens to run; free it before this
        # arm allocates its basis, so that every arm's peak is its own.
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        self._sw = _Sw(device)
        self.layout = ParamLayout(runner)
        self.tap = DisplacementTap(runner, self.layout)
        self.start_step = runner.clock.successful_steps
        if self.arm.kind == "full":
            if self.cfg.observe_full:
                for r in self.cfg.ranks:
                    self.observers[r] = self.bases.load("fixed", r, device)
        else:
            assert self.arm.rank is not None
            kind = "fresh" if self.arm.kind == "fresh" else "fixed"
            self.basis = self.bases.load(kind, self.arm.rank, device)
            self.scratch = self.layout.empty()
        ctx.track_work("projection", lambda: dict(self.projection))
        ctx.track_work("evaluation", lambda: dict(self.evaluation))
        ctx.track_state("basis", self._basis_tensors)
        ctx.track_state("projection_scratch", self._scratch_tensors)
        if self.evaluate_at_fork:
            self._evaluate_fork(runner)

    def _basis_tensors(self) -> tuple[torch.Tensor, ...]:
        held = [self.basis] if self.basis is not None else []
        return tuple(held + list(self.observers.values()))

    def _scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        if self.tap is None:
            return ()
        return (*self.tap.buffers, *([self.scratch] if self.scratch is not None else []))

    def release(self) -> None:
        """Free the arm's GPU tensors (the grid keeps the ForkArm objects alive to its end)."""
        if self.released:
            return
        self.released = True
        self.basis = None
        self.observers = {}
        self.scratch = None
        self.tap = None
        self.layout = (
            None  # its slots hold the arm's Parameters: a finished arm would keep them alive
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- evaluation --------------------------------------------------------------------------
    def _evaluate(self, runner, step: int, suffix: str = "") -> Any:
        ev = evaluate_per_sequence(runner, self.dev)
        self.evaluation["evaluations"] += 1
        self.evaluation["forward_passes"] += ev.forward_passes
        self.evaluation["forward_tokens"] += ev.total_tokens
        self.evaluation["seconds"] += ev.seconds
        ev.save(
            self.eval_dir / f"step-{step:04d}{suffix}.npz",
            step=step,
            fork_step=self.start_step,
            fingerprint=self.dev.fingerprint(),
        )
        return ev

    def _evaluate_fork(self, runner) -> None:
        """V_0 twice at the fork (repeatability) and once through ``Runner.evaluate`` itself."""
        first = self._evaluate(runner, 0)
        second = self._evaluate(runner, 0, "-repeat")
        check: dict[str, Any] = {
            "repeat_bitwise_identical": bool(
                np.array_equal(first.nll_sum, second.nll_sum)
                and np.array_equal(first.n_tokens, second.n_tokens)
                and first.runner_style_sum == second.runner_style_sum
            ),
            "sequences": int(first.sample_ids.size),
            "tokens": first.total_tokens,
            "mean_nll": first.mean_nll,
        }
        if self.cfg.check_runner_evaluate:
            ref = runner_evaluate(runner, self.dev)
            check.update(
                runner_evaluate_loss_sum=ref.loss_sum,
                runner_evaluate_tokens=ref.n_tokens,
                runner_style_sum_equal=bool(ref.loss_sum == first.runner_style_sum),
                tokens_equal=bool(ref.n_tokens == first.total_tokens),
                per_sequence_total_relative_difference=abs(first.total_nll - ref.loss_sum)
                / abs(ref.loss_sum),
            )
        self.fork_check = check
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        (self.eval_dir / "fork_check.json").write_text(json.dumps(check, indent=1) + "\n")

    # ---- one branch step ---------------------------------------------------------------------
    def step(self, ctx: ForkContext) -> StepResult:
        runner = ctx.runner
        assert self.tap is not None and self.layout is not None
        now = self._sw.now
        t0 = now()
        out = self.tap.step()
        wall = now() - t0
        if not isinstance(out, Displacement):
            return out
        result = out.result
        runner_seconds = sum(result.times.values())
        self.projection["tap_seconds"] += max(0.0, wall - runner_seconds)
        k = runner.clock.successful_steps - self.start_step
        row: dict[str, Any] = {
            "metric": "h07p1_step",
            "arm": self.arm.name,
            "branch_step": k,
            "step": runner.clock.successful_steps,
            "lr": out.lr,
        }
        d_norm = norm64(out.d)
        row["d_norm"] = d_norm
        if self.arm.kind == "full":
            t0 = now()
            for r, basis in self.observers.items():
                c = basis_coefficients(basis, out.d)
                captured = float(torch.linalg.vector_norm(c)) / d_norm
                row[f"captured_r{r}"] = captured
                self.captured_by_rank.setdefault(r, []).append(captured)
                self.projection["diagnostic_matvecs"] += 1
                self.projection["diagnostic_matvec_columns"] += r
            self.projection["diagnostic_seconds"] += now() - t0
        else:
            self._intervene(out, d_norm, k, row)
        ctx.evidence.metric(row)
        if k in self.eval_steps:
            self._evaluate(runner, k)
        if k >= self.steps:
            self._finish()
        return result

    def _intervene(self, out: Displacement, d_norm: float, k: int, row: dict[str, Any]) -> None:
        assert self.basis is not None and self.scratch is not None and self.layout is not None
        now = self._sw.now
        basis, r, comp = self.basis, self.basis.shape[1], self.arm.kind == "comp"
        t0 = now()
        c = basis_coefficients(basis, out.d)
        captured = float(torch.linalg.vector_norm(c)) / d_norm
        disp = basis_apply(basis, c, out=self.scratch, minus_from=out.d if comp else None)
        check = k == 1 or k % max(1, self.cfg.residual_every) == 0
        if check:
            before = out.decayed.clone()
        out.decayed.add_(disp)
        self.layout.write(out.decayed)
        self.projection["projected_steps"] += 1
        self.projection["matvecs"] += 2
        self.projection["matvec_columns"] += 2 * r
        self.projection["projection_seconds"] += now() - t0
        row["captured"] = captured
        self.agg["captured"].append(captured)
        if check:
            t0 = now()
            realized = out.decayed - before
            del before
            if comp:  # the removed span must hold none of the applied displacement
                inside_p = float(torch.linalg.vector_norm(basis_coefficients(basis, disp))) / max(
                    norm64(disp), 1e-300
                )
                inside_r = float(
                    torch.linalg.vector_norm(basis_coefficients(basis, realized))
                ) / max(norm64(realized), 1e-300)
                row.update(inside_span_projected=inside_p, inside_span_realized=inside_r)
                self.agg["inside_span_projected_max"] = max(
                    self.agg["inside_span_projected_max"], inside_p
                )
                self.agg["inside_span_realized_max"] = max(
                    self.agg["inside_span_realized_max"], inside_r
                )
                self.projection["diagnostic_matvecs"] += 2
                self.projection["diagnostic_matvec_columns"] += 2 * r
            else:
                outside_p = residual_fraction(basis, disp)
                outside_r = residual_fraction(basis, realized)
                row.update(outside_span_projected=outside_p, outside_span_realized=outside_r)
                self.agg["outside_span_projected_max"] = max(
                    self.agg["outside_span_projected_max"], outside_p
                )
                self.agg["outside_span_realized_max"] = max(
                    self.agg["outside_span_realized_max"], outside_r
                )
                self.projection["diagnostic_matvecs"] += 4
                self.projection["diagnostic_matvec_columns"] += 4 * r
            del realized
            self.projection["residual_checks"] += 1
            self.projection["diagnostic_seconds"] += now() - t0

    def _finish(self) -> None:
        captured = self.agg.pop("captured")
        summary = {
            "arm": self.arm.name,
            "kind": self.arm.kind,
            "rank": self.arm.rank,
            "steps": self.steps,
            "eval_steps": list(self.eval_steps),
            "mean_captured": float(np.mean(captured)) if captured else None,
            "mean_captured_by_rank": {
                str(r): float(np.mean(v)) for r, v in sorted(self.captured_by_rank.items())
            }
            or None,
            **self.agg,
            "projection": dict(self.projection),
            "evaluation": dict(self.evaluation),
            "fork_check": self.fork_check,
            "basis_bytes": sum(t.numel() * t.element_size() for t in self._basis_tensors()),
        }
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        (self.eval_dir / "arm.json").write_text(
            json.dumps(summary, indent=1, sort_keys=True) + "\n"
        )
        self.release()


def build_arms(
    cfg: Gate1Config,
    *,
    bases: BasisFiles,
    dev: DevSource,
    eval_dir: Path,
    arm_names: tuple[str, ...],
    horizon: int,
    eval_steps: tuple[int, ...],
) -> tuple[list[ForkArm], Callable[[], None]]:
    """Arms of one grid (in the config's order) and a cleanup that frees every arm's tensors."""
    by_name = {a.name: a for a in cfg.arms}
    missing = [n for n in arm_names if n not in by_name]
    if missing:
        raise KeyError(f"unknown arms {missing}")
    chosen = [by_name[a.name] for a in cfg.arms if a.name in arm_names]
    branches = [
        BranchArm(
            arm,
            cfg=cfg,
            steps=horizon,
            eval_steps=eval_steps,
            bases=bases,
            dev=dev,
            eval_dir=eval_dir,
            evaluate_at_fork=arm.name in cfg.eval_at_fork_arms,
        )
        for arm in chosen
    ]

    def cleanup() -> None:
        for branch in branches:
            branch.release()

    return [b.as_fork_arm() for b in branches], cleanup


def read_arm_evals(eval_dir: Path, arm: str) -> dict[int, dict[str, np.ndarray]]:
    """``{branch step: arrays}`` of every ``step-NNNN.npz`` an arm wrote (repeat files excluded)."""
    out = {}
    for path in sorted((Path(eval_dir) / arm).glob("step-*.npz")):
        stem = path.stem
        if "-" in stem[len("step-") :]:
            continue
        out[int(stem[len("step-") :])] = load_eval(path)
    return out
