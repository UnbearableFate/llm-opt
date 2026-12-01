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

from physopt.experiments import models as model_registry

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
DATA_KINDS = ("synthetic", "fixed_tokens", "mixed_fixed_tokens", "tfg_shards")
# the one dataset revision whose pre-tokenised shards the reference recipe reads (bb-muon's download)
TFG_SHARD_REVISION = "62fe597243365627a3b944216454926a86022833"
ROUTING_POLICIES = ("hash", "learned_top2")
TFG_SPLITS = ("train", "validation")  # the shard files are train_*.npy and validation_*.npy
FIXED_TOKENS_VOCAB = (
    32000  # the pinned tokenizer: a model reading fixed_tokens needs at least this many rows
)


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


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
    # --- common MoE models only (``moe_*``): written out explicitly, part of the digest. Absent for
    # Dense and reference models (a value there would be silently ignored, so it is an error).
    # hash: needs ``hash_seed``; learned_top2: needs the two coefficients and ``aux_microbatch_size``
    # (the auxiliary loss is microbatch-local, so the microbatch size is part of the objective).
    routing_policy: str | None = None  # hash | learned_top2
    hash_seed: int | None = None
    hash_weights: tuple[float, ...] | None = None  # None: 1/k each (the model's definition)
    aux_loss_coef: float | None = None
    z_loss_coef: float | None = None
    aux_microbatch_size: int | None = None

    OMIT_WHEN_DEFAULT: ClassVar[tuple[str, ...]] = (
        "routing_policy",
        "hash_seed",
        "hash_weights",
        "aux_loss_coef",
        "z_loss_coef",
        "aux_microbatch_size",
    )

    def __post_init__(self) -> None:
        if (
            self.hash_weights is not None
        ):  # PyYAML reads 5e-1 (no dot) as a string: numbers stay numbers
            object.__setattr__(
                self, "hash_weights", tuple(_coerce_numbers(list(self.hash_weights)))
            )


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
    split: str = "train"  # fixed_tokens: train | dev | probe (test stays closed); tfg_shards: train | validation
    global_target_tokens: int | None = None  # informational
    # tfg_shards (reference recipe only): the read-only shard directory and the dataset revision it holds;
    # both are part of the digest and of the source fingerprint
    shard_dir: str | None = None
    revision: str | None = None
    domain_loss_weights: tuple[float, ...] = ()  # for mixed_fixed_tokens, ordered text A / code B

    OMIT_WHEN_DEFAULT: ClassVar[tuple[str, ...]] = ("shard_dir", "revision", "domain_loss_weights")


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
    # MoE recipes: per-step routing telemetry (``moe_routing`` events and the ``routing`` metrics block); the
    # counts and the sum_e n_e == k*N check stay on when it is off
    routing_telemetry: bool = True
    telemetry_every: int = 1

    OMIT_WHEN_DEFAULT: ClassVar[tuple[str, ...]] = ("routing_telemetry", "telemetry_every")


@dataclass(frozen=True)
class ReferenceSpec:
    """Options of the ``reference_reproduction`` recipe (empty for every other model). All explicit.

    ``partition`` is a tfg partition name (``tfg.optim.PARTITIONS``): which tfg group trains with the matrix
    optimizer. ``optimizer.name`` says which one: ``adamw`` (partition ``adamw``, the Runner's AdamW over tfg's
    own groups, router LR multiplier honoured) or a registered name (``adamw_torch``, or an EO matrix optimizer
    for the groups the partition gives to ``muon``). tfg's own Muon / momentum optimizers are not registered
    here. ``adamw_clip`` / ``muon_clip`` are the per-optimizer clip thresholds of tfg's ``train.py``
    (``muon_clip`` only where the partition has a matrix optimizer).
    """

    partition: str | None = None
    adamw_clip: float | None = None
    muon_clip: float | None = None
    router_lr_multiplier: float | None = None
    balanced: bool | None = None  # loss-free bias on
    balancer_multiplier: float | None = None

    OMIT_WHEN_DEFAULT: ClassVar[tuple[str, ...]] = (
        "partition",
        "adamw_clip",
        "muon_clip",
        "router_lr_multiplier",
        "balanced",
        "balancer_multiplier",
    )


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
    checkpoint_steps: tuple[int, ...] = ()  # additional checkpoints at these committed steps
    track_domain_exposure: bool = False

    OMIT_WHEN_DEFAULT: ClassVar[tuple[str, ...]] = ("checkpoint_steps", "track_domain_exposure")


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
    "reference": ReferenceSpec,
}
# sections that may be left out; they are left out of the digest while they hold their defaults
OPTIONAL_SECTIONS = ("reference",)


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
    reference: ReferenceSpec = field(default_factory=ReferenceSpec)
    source_files: tuple[str, ...] = field(default=(), compare=False)

    # ---- serialisation ----------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in SECTIONS:
            v = getattr(self, name)
            out[name] = _thaw(v) if name == "methods" else _thaw(_section_dict(v))
        for name in OPTIONAL_SECTIONS:
            section = _thaw(_section_dict(getattr(self, name)))
            if section:
                out[name] = section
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
            if key not in SECTIONS and key not in OPTIONAL_SECTIONS and key != "extends":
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

    # ---- recipe-dependent checks (model kind, routing, reference options, data) -------------------
    def _recipe_problems(self, info: model_registry.ModelInfo) -> list[str]:
        """Consistency of ``experiment.recipe`` with the model, and everything the recipe needs explicitly."""
        ex, m, d = self.experiment, self.model, self.data
        e: list[str] = []
        if ex.recipe not in info.recipes:
            e.append(
                f"experiment.recipe is {ex.recipe!r} but model {m.name!r} is a {info.kind} model: it needs "
                f"recipe {[r for r in info.recipes if r is not None]}"
            )
        moe_fields = {f: getattr(m, f) for f in ModelSpec.OMIT_WHEN_DEFAULT}
        ref_fields = {f: getattr(self.reference, f) for f in ReferenceSpec.OMIT_WHEN_DEFAULT}
        if d.kind == "tfg_shards" and info.kind != model_registry.REFERENCE:
            e.append("data.kind tfg_shards (16,384-token vocabulary) only serves reference models")
        if info.kind == model_registry.REFERENCE and d.kind == "fixed_tokens":
            e.append("reference models read tfg_shards or synthetic data, not the 32k fixed_tokens")
        if info.kind != model_registry.MOE:
            e += [
                f"model.{k} only applies to common MoE models (moe_*), not to {m.name!r}"
                for k, v in moe_fields.items()
                if v is not None
            ]
        if info.kind != model_registry.REFERENCE:
            e += [
                f"reference.{k} only applies to reference models, not to {m.name!r}"
                for k, v in ref_fields.items()
                if v is not None
            ]
        if (d.shard_dir is not None or d.revision is not None) and d.kind != "tfg_shards":
            e.append("data.shard_dir / data.revision only apply to data.kind tfg_shards")
        if d.kind == "tfg_shards":
            if d.split not in TFG_SPLITS:
                e.append(f"data.split must be one of {TFG_SPLITS} for tfg_shards, got {d.split!r}")
            if not d.shard_dir:
                e.append("data.shard_dir is required for data.kind == tfg_shards")
            if d.revision != TFG_SHARD_REVISION:
                e.append(
                    f"data.revision must be the shards' dataset revision {TFG_SHARD_REVISION}, got "
                    f"{d.revision!r}"
                )
        # the model's embedding must cover the data's token ids (checked here, not at the first batch). Dense
        # models keep their T-0004 behaviour: ``open_fixed_tokens`` compares the data's largest id with the
        # vocabulary when the source is opened (a T-0004 test pins that path, with a Dense ``tiny``).
        if (
            d.kind == "fixed_tokens"
            and info.kind != model_registry.DENSE
            and info.vocab < FIXED_TOKENS_VOCAB
        ):
            e.append(
                f"model {m.name!r} has {info.vocab} vocabulary rows but data.kind fixed_tokens holds "
                f"ids of the {FIXED_TOKENS_VOCAB}-token tokenizer (use a *32k model, e.g. tiny32k / moe_tiny32k)"
            )
        if (
            d.kind == "tfg_shards"
            and info.kind == model_registry.REFERENCE
            and info.vocab != model_registry.TFG_VOCAB
        ):
            e.append(
                f"model {m.name!r} has {info.vocab} vocabulary rows but the tfg shards hold "
                f"{model_registry.TFG_VOCAB}-token ids (use e.g. ref_tiny16k)"
            )
        if info.kind == model_registry.MOE:
            e += self._moe_problems()
        elif info.kind == model_registry.REFERENCE:
            e += self._reference_problems(info)
        return e

    def _moe_problems(self) -> list[str]:
        m, d, o, rt = self.model, self.data, self.optimizer, self.runtime
        e: list[str] = []
        if m.routing_policy not in ROUTING_POLICIES:
            e.append(f"model.routing_policy must be one of {ROUTING_POLICIES} for a MoE model")
        elif m.routing_policy == "hash":
            if m.hash_seed is None:
                e.append("model.hash_seed must be written explicitly for routing_policy hash")
            for k in ("aux_loss_coef", "z_loss_coef", "aux_microbatch_size"):
                if getattr(m, k) is not None:
                    e.append(
                        f"model.{k} belongs to learned_top2 (hash routing has no auxiliary loss)"
                    )
            if d.kind != "fixed_tokens":
                e.append(
                    "routing_policy hash keys tokens by document: it needs data.kind fixed_tokens "
                    "(documents with known boundaries); there is no fallback to sequence-level keys"
                )
        else:  # learned_top2
            for k in ("aux_loss_coef", "z_loss_coef", "aux_microbatch_size"):
                if getattr(m, k) is None:
                    e.append(
                        f"model.{k} must be written explicitly for routing_policy learned_top2"
                    )
            for k in ("hash_seed", "hash_weights"):
                if getattr(m, k) is not None:
                    e.append(f"model.{k} belongs to hash routing")
            for k in ("aux_loss_coef", "z_loss_coef"):
                v = getattr(m, k)
                if v is not None and not (_is_finite_number(v) and v >= 0):
                    e.append(f"model.{k} must be a finite number >= 0, got {v!r}")
            if m.aux_microbatch_size is not None and m.aux_microbatch_size != rt.microbatch_size:
                e.append(
                    f"model.aux_microbatch_size {m.aux_microbatch_size} != runtime.microbatch_size "
                    f"{rt.microbatch_size}: the auxiliary loss is microbatch-local, arms must share it"
                )
        top_k = (
            model_registry.MOE_MODELS[m.name].top_k if m.name in model_registry.MOE_MODELS else None
        )
        if m.hash_weights is not None:
            if top_k is not None and len(m.hash_weights) != top_k:
                e.append(f"model.hash_weights needs one weight per active expert ({top_k})")
            if not all(_is_finite_number(w) and w >= 0 for w in m.hash_weights):
                e.append(
                    f"model.hash_weights must be finite numbers >= 0, got {list(m.hash_weights)!r}"
                )
        if isinstance(m.hash_seed, bool):
            e.append("model.hash_seed must be an integer")
        if not rt.find_unused_parameters:
            e.append(
                "runtime.find_unused_parameters must be true for MoE recipes (routing is not static)"
            )
        if o.clip_policy != "global" or o.clip_norm != 1.0:
            e.append(
                "common_hypotheses clips once over all unique parameters at 1.0: optimizer.clip_policy "
                f"global and optimizer.clip_norm 1.0 (got {o.clip_policy}, {o.clip_norm})"
            )
        if d.kind == "tfg_shards":
            e.append("tfg_shards data serves the reference recipe only")
        return e

    def _reference_problems(self, info: model_registry.ModelInfo) -> list[str]:
        m, o, rt, r = self.model, self.optimizer, self.runtime, self.reference
        e: list[str] = []
        if m.precision == "fp64":
            e.append(
                "reference models support FP32 parameters only (model.precision fp32 / bf16 autocast)"
            )
        if not rt.find_unused_parameters:
            e.append("runtime.find_unused_parameters must be true for the reference recipe")
        if o.clip_policy != "global" or o.clip_norm is not None:
            e.append(
                "reference_reproduction clips per optimizer through reference.adamw_clip / muon_clip: "
                "write optimizer.clip_norm: null (and clip_policy global) so the Runner does not clip"
            )
        for k in (
            "partition",
            "adamw_clip",
            "router_lr_multiplier",
            "balanced",
            "balancer_multiplier",
        ):
            if getattr(r, k) is None:
                e.append(f"reference.{k} must be written explicitly for a reference model")
        for k in ("adamw_clip", "muon_clip", "router_lr_multiplier", "balancer_multiplier"):
            v = getattr(r, k)
            if v is not None and not (_is_finite_number(v) and v > 0):
                e.append(f"reference.{k} must be a finite number > 0, got {v!r}")
        if r.partition is None:
            return e
        from physopt.models.reference_moe import partition_of

        try:
            kinds = partition_of(r.partition)
        except KeyError as exc:
            return [*e, f"reference.partition: {exc.args[0]}"]
        if "momentum" in kinds.values():
            e.append(
                f"reference.partition {r.partition!r} trains with tfg's momentum control, which is not "
                "registered in the optimizer layer (only AdamW and the EO matrix optimizers are)"
            )
        has_matrix = "muon" in kinds.values()
        if has_matrix and r.muon_clip is None:
            e.append(
                f"reference.muon_clip must be written explicitly for partition {r.partition!r}"
            )
        if not has_matrix and r.muon_clip is not None:
            e.append(
                f"reference.muon_clip is not read: partition {r.partition!r} has no matrix optimizer"
            )
        from physopt.optim import registry

        name = o.name
        if name in (registry.LEGACY_ADAMW, registry.ADAMW):
            if has_matrix:
                e.append(
                    f"partition {r.partition!r} gives groups to a matrix optimizer but optimizer.name is "
                    f"{name!r} (AdamW only): use a matrix optimizer name or partition 'adamw'"
                )
        elif name in registry.names():
            if not has_matrix:
                e.append(
                    f"optimizer.name {name!r} needs groups: partition {r.partition!r} gives it none"
                )
            if o.roles:
                e.append(
                    "optimizer.roles: the reference recipe derives roles from reference.partition"
                )
        if name != registry.LEGACY_ADAMW and r.router_lr_multiplier not in (None, 1.0):
            e.append(
                "reference.router_lr_multiplier != 1 needs optimizer.name 'adamw' (the Runner's AdamW over "
                "tfg's groups); the composite optimizer has one learning rate per optimizer"
            )
        if name == registry.LEGACY_ADAMW and r.partition != "adamw":
            e.append(
                "optimizer.name 'adamw' with a reference model needs reference.partition 'adamw'"
            )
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
        info = model_registry.model_info(m.name)
        if info is None:
            e.append(f"model.name {m.name!r} unknown; known: {model_registry.known_models()}")
        if m.precision not in PRECISIONS:
            e.append(f"model.precision must be one of {PRECISIONS}")
        if d.kind not in DATA_KINDS:
            e.append(f"data.kind must be one of {DATA_KINDS}")
        fixed_data = d.kind in ("fixed_tokens", "mixed_fixed_tokens")
        if fixed_data and not d.manifest:
            e.append(f"data.manifest is required for data.kind == {d.kind}")
        if d.kind == "mixed_fixed_tokens":
            if d.global_batch_sequences < 2 or d.global_batch_sequences % 2:
                e.append("mixed_fixed_tokens needs an even data.global_batch_sequences >= 2")
            if d.domain != "text":
                e.append("mixed_fixed_tokens always uses text A and code B")
            weights = d.domain_loss_weights
            if (
                len(weights) != 2
                or not all(_is_finite_number(w) and w > 0 for w in weights)
                or not math.isclose(sum(weights), 1.0)
            ):
                e.append("data.domain_loss_weights must give two positive weights summing to one")
            if info is not None and info.kind != model_registry.DENSE:
                e.append("mixed_fixed_tokens currently supports Dense models only")
        elif d.domain_loss_weights:
            e.append("data.domain_loss_weights requires data.kind mixed_fixed_tokens")
        if p.track_domain_exposure and not fixed_data:
            e.append("protocol.track_domain_exposure requires a fixed-token source")
        if info is not None:
            if d.sequence_length > info.max_positions:
                e.append(
                    f"data.sequence_length {d.sequence_length} exceeds the model's "
                    f"{info.max_positions} positions"
                )
            e += self._recipe_problems(info)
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
        if not all(type(step) is int and step > 0 for step in p.checkpoint_steps):
            e.append("protocol.checkpoint_steps must contain positive integers")
        elif len(set(p.checkpoint_steps)) != len(p.checkpoint_steps) or (
            p.steps is not None and any(step > p.steps for step in p.checkpoint_steps)
        ):
            e.append("protocol.checkpoint_steps must be unique and within protocol.steps")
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
