"""Layered YAML -> immutable :class:`RunSpec` (H00 section 8).

A config file may ``extends:`` other files (resolved next to the file, then in the package's
``configs`` directory); layers are deep-merged in order and the file's own content wins. The
merged document has the sections ``experiment, model, data, optimizer, methods, runtime, protocol,
resources``. Unknown keys are errors, and so is anything the budget needs but does not have:

* every ``resources`` limit (``max_gpus, max_wall_hours, max_gpu_hours, max_main_tokens,
  max_trials``) must be a positive number; a missing value or the string ``REQUIRED`` fails
  validation (no unlimited default);
* ``experiment.matched_baseline`` is mandatory;
* methods that are not listed are ``off``; an active method must exist in this runtime.

``RunSpec.digest()`` identifies the expanded spec (checkpoints record it; a full resume under a
different digest is refused).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import yaml

from physopt.models.dense import DENSE_SPECS

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"
REQUIRED = "REQUIRED"
SECTIONS = (
    "experiment",
    "model",
    "data",
    "optimizer",
    "methods",
    "runtime",
    "protocol",
    "resources",
)
RESOURCE_LIMITS = ("max_gpus", "max_wall_hours", "max_gpu_hours", "max_main_tokens", "max_trials")
# Methods this runtime can run actively. The method tasks (H01..H08) register here.
AVAILABLE_METHODS: frozenset[str] = frozenset()
DATA_KINDS = ("synthetic", "fixed_tokens")
PRECISIONS = ("fp32_params_bf16_autocast", "fp32", "fp64")


class RunSpecError(ValueError):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("invalid RunSpec:\n  - " + "\n  - ".join(errors))


# ---------------------------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExperimentSpec:
    matched_baseline: str  # mandatory
    seed: int = 0
    tag: str = "run"
    hypothesis: str | None = None
    stage: str | None = None
    recipe: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    name: str = "tiny"
    precision: str = "fp32_params_bf16_autocast"


@dataclass(frozen=True)
class DataSpec:
    kind: str = "synthetic"
    sequence_length: int = 64
    global_batch_sequences: int = 8
    num_sequences: int = 4096
    seed: int | None = None  # None: experiment.seed
    min_valid_fraction: float = 0.25
    manifest: str | None = None  # data manifest for fixed_tokens (None: the default v1 manifest)
    domain: str = "text"  # fixed_tokens: text | code
    split: str = "train"  # fixed_tokens: train | dev | probe (test stays closed)
    global_target_tokens: int | None = None  # informational


@dataclass(frozen=True)
class OptimizerSpec:
    name: str = "adamw"
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    decay_rule: str = "ndim_lt_2"
    no_decay_names: tuple[str, ...] = ()
    warmup_fraction: float = 0.02
    min_lr_ratio: float = 0.1
    clip_policy: str = "global"
    clip_norm: float | None = 1.0
    # --- matrix optimizers (``name`` = a registered matrix optimizer, e.g. muon_eo_stock) -------
    # ``matrix`` is the class's complete constructor configuration (nothing is defaulted: see
    # ``physopt.optim.eo_adapter.config_keys``); the rest of the parameters use AdamW configured by
    # the fields above. ``roles`` overrides role -> matrix|adamw; ``owner_rule`` assigns matrices
    # to ranks. Left at their defaults they are omitted from the digest (AdamW-only specs keep
    # their digests).
    matrix: Mapping[str, Any] | None = None
    roles: Mapping[str, str] | None = None
    owner_rule: str = "round_robin"

    OMIT_WHEN_DEFAULT: ClassVar[tuple[str, ...]] = ("matrix", "roles", "owner_rule")

    def __post_init__(self) -> None:
        if self.matrix is not None:  # PyYAML reads 1e-8 (no dot) as a string: numbers stay numbers
            object.__setattr__(self, "matrix", _freeze(_coerce_numbers(dict(self.matrix))))
        if self.roles is not None:
            object.__setattr__(self, "roles", _freeze(dict(self.roles)))


@dataclass(frozen=True)
class RuntimeSpec:
    device: str = "auto"  # auto | cpu | cuda
    backend: str = "single"  # single | ddp (H00 example name single_gpu is accepted as single)
    microbatch_size: int = 8
    find_unused_parameters: bool = False
    deterministic: bool = False
    nonfinite_policy: str = "fail_run"
    accumulation_owner: str = "runner"
    schedule_clock: str = "committed_main_tokens"
    resume_mode: str = "resume"
    parent_run: str | None = None
    autocast: str = "auto"
    track_update_norm: bool = True
    timing: bool = True


@dataclass(frozen=True)
class ProtocolSpec:
    steps: int | None = None  # stop after this many successful steps
    target_main_tokens: int | None = None  # LR horizon and end point; REQUIRED (never derived)
    checkpoint_every: int | None = None
    final_checkpoint: bool = True
    log_every: int = 1
    max_consecutive_rejections: int = 100
    stop_rule: str = "steps_or_tokens"
    primary_endpoint: str | None = None
    performance_profile: str = "minimal_required_telemetry"


@dataclass(frozen=True)
class ResourcesSpec:
    max_gpus: int
    max_wall_hours: float
    max_gpu_hours: float
    max_main_tokens: int
    max_trials: int


_SECTION_CLASSES: dict[str, type] = {
    "experiment": ExperimentSpec,
    "model": ModelSpec,
    "data": DataSpec,
    "optimizer": OptimizerSpec,
    "runtime": RuntimeSpec,
    "protocol": ProtocolSpec,
    "resources": ResourcesSpec,
}


# Written out in the (merged) optimizer section of every run that names a registered optimizer:
# the dataclass defaults must not stand in for a missing value (the legacy ``adamw`` keeps them).
EXPLICIT_OPTIMIZER_KEYS = (
    "lr",
    "betas",
    "eps",
    "weight_decay",
    "decay_rule",
    "warmup_fraction",
    "min_lr_ratio",
    "clip_policy",
    "clip_norm",
)


def _explicit_optimizer_problems(raw: Any) -> list[str]:
    if not isinstance(raw, Mapping):
        return []
    from physopt.optim import registry

    name = raw.get("name")
    if name is None or name == registry.LEGACY_ADAMW or name not in registry.names():
        return []  # legacy AdamW keeps its defaults; an unknown name is reported by validate()
    return [
        f"optimizer.{key}: must be written explicitly for optimizer {name!r} "
        "(no silent defaults; set it in the config or an extended layer)"
        for key in EXPLICIT_OPTIMIZER_KEYS
        if key not in raw
    ]


def _coerce_numbers(obj: Any) -> Any:
    """Strings that are finite numbers (``'1e-8'``: a PyYAML quirk) become floats, recursively."""
    if isinstance(obj, str):
        return _numeric_string(obj)
    if isinstance(obj, Mapping):
        return {k: _coerce_numbers(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_coerce_numbers(v) for v in obj]
    return obj


def _freeze(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


def _thaw(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _thaw(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_thaw(v) for v in obj]
    return obj


@dataclass(frozen=True)
class RunSpec:
    experiment: ExperimentSpec
    model: ModelSpec
    data: DataSpec
    optimizer: OptimizerSpec
    methods: Mapping[str, Any]
    runtime: RuntimeSpec
    protocol: ProtocolSpec
    resources: ResourcesSpec
    source_files: tuple[str, ...] = field(default=(), compare=False)

    # ---- serialisation ----------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in SECTIONS:
            v = getattr(self, name)
            out[name] = _thaw(v) if name == "methods" else _thaw(_section_dict(v))
        return out

    def digest(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.blake2b(blob.encode(), digest_size=16).hexdigest()

    # ---- derived ----------------------------------------------------------------------
    def method_mode(self, name: str) -> str:
        """Methods that are not listed are off."""
        cfg = self.methods.get(name)
        return "off" if cfg is None else (_mode_name(cfg.get("mode", "off")) or "invalid")

    @property
    def target_main_tokens(self) -> int:
        """The LR-schedule horizon (and the ``target_reached`` end point), always explicit."""
        assert self.protocol.target_main_tokens is not None  # enforced by validate()
        return self.protocol.target_main_tokens

    @property
    def data_seed(self) -> int:
        return self.experiment.seed if self.data.seed is None else self.data.seed

    # ---- construction -----------------------------------------------------------------
    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], source_files: tuple[str, ...] = ()) -> RunSpec:
        errors: list[str] = []
        raw = dict(raw)
        for key in raw:
            if key not in SECTIONS and key != "extends":
                errors.append(f"unknown top-level section {key!r}")
        errors += _explicit_optimizer_problems(raw.get("optimizer"))
        built: dict[str, Any] = {}
        for name, klass in _SECTION_CLASSES.items():
            built[name] = _build_section(klass, name, raw.get(name) or {}, errors)
        methods = raw.get("methods") or {}
        if not isinstance(methods, Mapping):
            errors.append("methods must be a mapping of method name -> config")
            methods = {}
        built["methods"] = _freeze(copy.deepcopy(dict(methods)))
        if errors or any(v is None for v in built.values()):
            raise RunSpecError(errors or ["section could not be built"])
        spec = cls(**built, source_files=tuple(source_files))
        errors = spec.validate()
        if errors:
            raise RunSpecError(errors)
        return spec

    def _optimizer_problems(self) -> list[str]:
        """``optimizer.name`` and the matrix-optimizer configuration (no hidden defaults)."""
        from physopt.optim import registry
        from physopt.optim.owners import RULES

        o = self.optimizer
        e: list[str] = []
        known = [registry.LEGACY_ADAMW, *registry.names()]
        if o.name not in known:
            return [f"optimizer.name {o.name!r} is not available in this runtime (known: {known})"]
        if o.owner_rule not in RULES:
            e.append(f"optimizer.owner_rule must be one of {list(RULES)}")
        if (
            o.name == registry.LEGACY_ADAMW
        ):  # the Runner's own AdamW: no matrix optimizer to configure
            if o.matrix or o.roles:
                e.append(
                    "optimizer.matrix / optimizer.roles need a matrix optimizer as optimizer.name"
                )
            return e
        from physopt.optim.build import plan_from_spec

        e += [f"optimizer: {p}" for p in plan_from_spec(o, clip_norm=o.clip_norm).problems()]
        return e

    # ---- semantic validation ------------------------------------------------------------
    def validate(self) -> list[str]:
        e: list[str] = []
        ex, m, d, o, rt, p, _r = (
            self.experiment,
            self.model,
            self.data,
            self.optimizer,
            self.runtime,
            self.protocol,
            self.resources,
        )
        if not ex.matched_baseline or ex.matched_baseline == REQUIRED:
            e.append("experiment.matched_baseline is required")
        if m.name not in DENSE_SPECS:
            e.append(f"model.name {m.name!r} unknown; known: {sorted(DENSE_SPECS)}")
        if m.precision not in PRECISIONS:
            e.append(f"model.precision must be one of {PRECISIONS}")
        if d.kind not in DATA_KINDS:
            e.append(f"data.kind must be one of {DATA_KINDS}")
        if d.kind == "fixed_tokens" and not d.manifest:
            e.append("data.manifest is required for data.kind == fixed_tokens")
        if m.name in DENSE_SPECS and d.sequence_length > DENSE_SPECS[m.name].max_positions:
            e.append(
                f"data.sequence_length {d.sequence_length} exceeds the model's "
                f"{DENSE_SPECS[m.name].max_positions} positions"
            )
        for key in ("sequence_length", "global_batch_sequences", "num_sequences"):
            if getattr(d, key) < 1:
                e.append(f"data.{key} must be >= 1")
        e += self._optimizer_problems()
        if o.clip_policy not in ("global", "per_group"):
            e.append("optimizer.clip_policy must be global|per_group")
        if o.lr <= 0:
            e.append("optimizer.lr must be > 0")
        if not (0 <= o.warmup_fraction < 1) or not (0 <= o.min_lr_ratio <= 1):
            e.append("optimizer.warmup_fraction in [0,1) and min_lr_ratio in [0,1] required")
        if rt.backend == "single_gpu":
            pass  # alias used in the H00 example
        elif rt.backend not in ("single", "ddp"):
            e.append("runtime.backend must be single|ddp")
        if rt.device not in ("auto", "cpu", "cuda"):
            e.append("runtime.device must be auto|cpu|cuda")
        if rt.nonfinite_policy not in ("fail_run", "reject"):
            e.append("runtime.nonfinite_policy must be fail_run|reject")
        if rt.accumulation_owner != "runner":
            e.append("runtime.accumulation_owner must be 'runner' (no framework-side accumulation)")
        if rt.schedule_clock != "committed_main_tokens":
            e.append("runtime.schedule_clock must be 'committed_main_tokens'")
        if rt.resume_mode not in ("resume", "branch", "weights_only"):
            e.append("runtime.resume_mode must be resume|branch|weights_only")
        if rt.microbatch_size < 1:
            e.append("runtime.microbatch_size must be >= 1")
        if p.target_main_tokens is None:
            e.append(
                "protocol.target_main_tokens is required: it is the LR-schedule horizon and is "
                "never derived from the budget cap resources.max_main_tokens"
            )
        elif p.target_main_tokens < 1:
            e.append("protocol.target_main_tokens must be >= 1")
        if p.steps is not None and p.steps < 1:
            e.append("protocol.steps must be >= 1")
        for name, cfg in self.methods.items():
            if not isinstance(cfg, Mapping):
                e.append(f"methods.{name} must be a mapping")
                continue
            mode = _mode_name(cfg.get("mode", "off"))
            if mode is None:
                e.append(
                    f"methods.{name}.mode must be a string (YAML reads a bare `on` as true: "
                    "quote it); `off` may be written bare"
                )
            elif mode != "off" and name not in AVAILABLE_METHODS:
                e.append(
                    f"methods.{name}.mode is {mode!r} but this runtime has no method module "
                    f"{name!r} (available: {sorted(AVAILABLE_METHODS) or 'none'}); unlisted = off"
                )
        return e


def _mode_name(value: Any) -> str | None:
    """YAML 1.1 turns a bare ``off`` into ``False``: that and ``None`` mean the string ``off``."""
    if value is False or value is None:
        return "off"
    return value if isinstance(value, str) else None


def _section_dict(section: Any) -> dict[str, Any]:
    out = {}
    omit = getattr(section, "OMIT_WHEN_DEFAULT", ())
    for f in fields(section):
        value = getattr(section, f.name)
        if f.name in omit and f.default is not MISSING and value == f.default:
            continue  # keeps the digest of specs that predate the field
        out[f.name] = value
    return out


_SCALAR_TYPES = {"int": int, "float": (int, float), "str": str, "bool": bool}


def _numeric_string(value: str) -> Any:
    try:
        x = float(value)
    except ValueError:
        return value
    return x if math.isfinite(x) else value


def _check_type(value: Any, hint: str) -> bool:
    hint = hint.replace(" ", "")
    if hint.endswith("|None"):
        if value is None:
            return True
        hint = hint[: -len("|None")]
    if hint in _SCALAR_TYPES:
        if hint in ("int", "float") and isinstance(value, bool):
            return False
        return isinstance(value, _SCALAR_TYPES[hint])
    if hint.startswith("tuple"):
        return isinstance(value, (list, tuple))
    return True


def _build_section(klass: type, name: str, raw: Any, errors: list[str]) -> Any:
    if not isinstance(raw, Mapping):
        errors.append(f"section {name} must be a mapping")
        return None
    hints = {f.name: f.type for f in fields(klass)}
    known = {f.name for f in fields(klass)}
    for key in raw:
        if key not in known:
            errors.append(f"{name}.{key}: unknown key (known: {sorted(known)})")
    kwargs: dict[str, Any] = {}
    ok = True
    for f in fields(klass):
        has_default = f.default is not MISSING or f.default_factory is not MISSING  # type: ignore[misc]
        if f.name not in raw:
            if name == "resources" or not has_default:
                reason = "missing"
                if name == "resources":
                    reason = f"missing (set it explicitly; {REQUIRED} is not a value)"
                errors.append(f"{name}.{f.name}: {reason}")
                ok = False
            continue
        value = raw[f.name]
        if value == REQUIRED:
            errors.append(f"{name}.{f.name} is {REQUIRED}: fill it in before launching")
            ok = False
            continue
        if name == "resources" and (value is None or isinstance(value, bool)):
            errors.append(f"{name}.{f.name}: must be a positive number")
            ok = False
            continue
        if isinstance(value, str) and hints[f.name].replace(" ", "").startswith("float"):
            value = _numeric_string(value)  # PyYAML reads 1e-3 / 1.0e30 as strings
        if not _check_type(value, hints[f.name]):
            errors.append(f"{name}.{f.name}: expected {hints[f.name]}, got {value!r}")
            ok = False
            continue
        if isinstance(value, list):
            value = tuple(value)
        if name == "resources" and not value > 0:
            errors.append(f"{name}.{f.name}: must be > 0, got {value!r}")
            ok = False
            continue
        kwargs[f.name] = value
    if not ok:
        return None
    return klass(**kwargs)


# ---------------------------------------------------------------------------------------------
# YAML layers
# ---------------------------------------------------------------------------------------------
def deep_merge(base: dict[str, Any], top: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in top.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(ref: str, parent: Path) -> Path:
    for cand in (parent / ref, CONFIGS_DIR / ref):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"config layer {ref!r} not found next to {parent} or in {CONFIGS_DIR}")


def load_layers(path: str | Path, _seen: tuple[Path, ...] = ()) -> tuple[dict[str, Any], list[str]]:
    p = Path(path).resolve()
    if p in _seen:
        raise RunSpecError([f"config layers form a cycle through {p}"])
    doc = yaml.safe_load(p.read_text()) or {}
    if not isinstance(doc, dict):
        raise RunSpecError([f"{p}: top level must be a mapping"])
    merged: dict[str, Any] = {}
    files: list[str] = []
    ext = doc.pop("extends", [])
    for ref in [ext] if isinstance(ext, str) else ext:
        sub, sub_files = load_layers(_resolve(ref, p.parent), (*_seen, p))
        merged = deep_merge(merged, sub)
        files += sub_files
    merged = deep_merge(merged, doc)
    return merged, [*files, str(p)]


def apply_overrides(doc: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """``a.b.c=value`` (value parsed as YAML) applied on top of the merged document."""
    doc = copy.deepcopy(doc)
    for item in overrides:
        if "=" not in item:
            raise RunSpecError([f"override {item!r} must look like section.key=value"])
        key, _, raw = item.partition("=")
        node = doc
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise RunSpecError([f"override {key!r}: {part!r} is not a mapping"])
        node[parts[-1]] = yaml.safe_load(raw)
    return doc


def load_runspec(path: str | Path, overrides: list[str] | None = None) -> RunSpec:
    doc, files = load_layers(path)
    if overrides:
        doc = apply_overrides(doc, overrides)
    return RunSpec.from_dict(doc, tuple(files))
