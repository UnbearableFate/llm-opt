"""Run configuration of the H07-P1 gate-1 engine (``configs/h07_p1/gate1.yaml``).

One file describes the three forks of R1, the basis / window lengths, the branch arms, the
evaluation steps and the analysis constants of research/work/T-0041/plan.md section 2. The R1
run directory is a parameter (``r1_run``; the CLI's ``--r1-run`` overrides the file).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from physopt.experiments.runspec import CONFIGS_DIR

ArmKind = Literal["full", "proj", "comp", "fresh"]
CONFIG_PATH = CONFIGS_DIR / "h07_p1" / "gate1.yaml"


@dataclass(frozen=True)
class ForkPoint:
    name: str
    early_step: int  # R1 checkpoint where the replay starts
    fork_step: int  # R1 checkpoint the branches start from


@dataclass(frozen=True)
class ArmDef:
    name: str
    kind: ArmKind
    rank: int | None = None  # basis rank for proj / comp / fresh; None for full


def default_arms() -> tuple[ArmDef, ...]:
    return (
        ArmDef("full", "full"),
        ArmDef("proj8", "proj", 8),
        ArmDef("proj16", "proj", 16),
        ArmDef("comp8", "comp", 8),
        ArmDef("fresh8", "fresh", 8),
        ArmDef("fresh16", "fresh", 16),
    )


@dataclass(frozen=True)
class Extension:
    arms: tuple[str, ...] = ("full", "proj8", "proj16")
    horizon: int = 512
    eval_steps: tuple[int, ...] = (32, 64, 128, 256, 512)


@dataclass(frozen=True)
class Gate1Config:
    forks: tuple[ForkPoint, ...]
    r1_run: str | None = None
    ranks: tuple[int, ...] = (8, 16)
    basis_steps: int = 64  # real steps whose updates build the fixed basis
    window_steps: int = 256  # continuing steps (recorded series); one more step reaches the fork
    tau: float = 256.0  # rho = exp(-1 / tau)
    sketch_device: str = "auto"  # "auto": the model's device; "cpu" to spare GPU memory
    arms: tuple[ArmDef, ...] = field(default_factory=default_arms)
    horizon: int = 128
    eval_steps: tuple[int, ...] = (32, 64, 128)
    extension: Extension = field(default_factory=Extension)
    eval_domain: str = "text"
    eval_split: str = "dev"
    eval_limit: int | None = None  # first N dev sequences only (smoke tests); None = all
    eval_at_fork_arms: tuple[str, ...] = ("full",)  # evaluated twice at the fork state
    check_runner_evaluate: bool = True  # also run Runner.evaluate once and compare totals
    observe_full: bool = True  # the full branch records the captured fractions too
    residual_every: int = 4  # projection residual check every k-th branch step (and step 1)
    keep_replay_checkpoint: bool = False
    bootstrap_resamples: int = 10_000
    bootstrap_seed: int = 0
    retention_threshold: float = 0.9
    alpha: float = 0.05  # two-sided: identifiable iff the alpha/2 quantile is above 0
    # Cross-platform replay drift limits (None: not checked). Keys: loss_rel, param_rel_l2,
    # angle_max_deg, angle_forks. A fork over a limit stops before any branch arm runs.
    drift_limits: dict[str, Any] | None = None

    def checkpoint(self, fork: ForkPoint, step: int) -> Path:
        if self.r1_run is None:
            raise ValueError("r1_run is not set (config file or --r1-run)")
        return Path(self.r1_run) / "checkpoints" / f"step-{step:06d}"

    def fork_named(self, name: str) -> ForkPoint:
        for fork in self.forks:
            if fork.name == name:
                return fork
        raise KeyError(f"no fork named {name!r}; known: {[f.name for f in self.forks]}")

    @property
    def rho(self) -> float:
        import math

        return math.exp(-1.0 / self.tau)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        names = [a.name for a in self.arms]
        if len(set(names)) != len(names) or "full" not in names:
            raise ValueError("arm names must be unique and include 'full'")
        for arm in self.arms:
            if arm.kind != "full" and arm.rank not in self.ranks:
                raise ValueError(f"arm {arm.name}: rank {arm.rank} is not in ranks {self.ranks}")
        if max(self.eval_steps) > self.horizon:
            raise ValueError("eval_steps beyond the horizon")
        if max(self.extension.eval_steps) > self.extension.horizon:
            raise ValueError("extension eval_steps beyond the extension horizon")
        if set(self.extension.arms) - set(names):
            raise ValueError("extension arms must be arms of the config")
        if self.drift_limits is not None:
            need = {"loss_rel", "param_rel_l2", "angle_max_deg", "angle_forks"}
            if set(self.drift_limits) != need:
                raise ValueError(f"drift_limits needs exactly the keys {sorted(need)}")
            unknown = set(self.drift_limits["angle_forks"]) - {f.name for f in self.forks}
            if unknown:
                raise ValueError(f"drift_limits.angle_forks names unknown forks {sorted(unknown)}")
        if self.basis_steps < 1 or self.window_steps < 1:
            raise ValueError("basis_steps and window_steps must be positive")
        for fork in self.forks:
            if fork.fork_step != fork.early_step + self.basis_steps + self.window_steps + 1:
                raise ValueError(
                    f"{fork.name}: fork step {fork.fork_step} is not early step + "
                    f"{self.basis_steps} + {self.window_steps} + 1"
                )


def config_from_dict(raw: dict[str, Any]) -> Gate1Config:
    raw = dict(raw)
    forks = tuple(ForkPoint(**f) for f in raw.pop("forks"))
    arms = tuple(ArmDef(**a) for a in raw.pop("arms")) if "arms" in raw else default_arms()
    ext = raw.pop("extension", None)
    extension = (
        Extension()
        if ext is None
        else Extension(
            arms=tuple(ext.get("arms", Extension.arms)),
            horizon=int(ext.get("horizon", Extension.horizon)),
            eval_steps=tuple(ext.get("eval_steps", Extension.eval_steps)),
        )
    )
    for key in ("ranks", "eval_steps", "eval_at_fork_arms"):
        if key in raw:
            raw[key] = tuple(raw[key])
    cfg = Gate1Config(forks=forks, arms=arms, extension=extension, **raw)
    cfg.validate()
    return cfg


def load_config(path: str | Path | None = None, **overrides: Any) -> Gate1Config:
    raw = yaml.safe_load(Path(path or CONFIG_PATH).read_text())
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return config_from_dict(raw)
