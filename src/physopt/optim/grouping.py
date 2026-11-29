"""Which optimizer owns which parameter (H00 section 5.2 / 6.1 step 5).

Every unique parameter (by ``Parameter`` identity: a tied embedding / lm_head is one parameter)
belongs to exactly one optimizer. The decision is made from the :class:`ParameterSpec` role and
shape only:

* **matrix optimizer** (Muon / SOAP / Shampoo ...): the two-dimensional hidden matrices
  (attention q/k/v/o, MLP gate/up/down, expert matrices);
* **AdamW** (``torch.optim.AdamW``): embeddings (with the tied head), norms, every one-dimensional
  parameter, routers, and anything not recognised.

``overrides`` (role -> ``"matrix"`` | ``"adamw"``) changes the mapping per role from the
configuration; a matrix assignment is only legal for two-dimensional parameters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from physopt.models.spec import ModelAdapter, ParameterSpec, decay_groups
from physopt.models.spec import ParamGroupSpec as _ParamGroupSpec

MATRIX = "matrix"
ADAMW = "adamw"

DEFAULT_MATRIX_ROLES = frozenset(
    {"attn_q", "attn_k", "attn_v", "attn_o", "mlp_gate", "mlp_up", "mlp_down"}
)
# MoE adapters name expert roles themselves; every two-dimensional parameter with an expert index
# or an ``expert*`` / ``shared_expert*`` role is a hidden matrix. ``router`` is never one.
_EXPERT_PREFIXES = ("expert", "shared_expert")


class GroupingError(ValueError):
    pass


def default_target(spec: ParameterSpec) -> str:
    """The default owner kind of one parameter."""
    if not spec.is_matrix:
        return ADAMW
    if spec.role in DEFAULT_MATRIX_ROLES:
        return MATRIX
    if spec.expert is not None or spec.role.startswith(_EXPERT_PREFIXES):
        return MATRIX
    return ADAMW


def assign_kinds(
    adapter: ModelAdapter, overrides: Mapping[str, str] | None = None
) -> dict[str, str]:
    """``{parameter name: "matrix" | "adamw"}`` in adapter (ParameterSpec) order."""
    overrides = dict(overrides or {})
    bad = {r: k for r, k in overrides.items() if k not in (MATRIX, ADAMW)}
    if bad:
        raise GroupingError(f"role overrides must be 'matrix' or 'adamw', got {bad}")
    known_roles = {s.role for s in adapter.specs}
    unknown = sorted(set(overrides) - known_roles)
    if unknown:
        raise GroupingError(
            f"role overrides name roles the model does not have: {unknown} "
            f"(roles present: {sorted(known_roles)})"
        )
    out: dict[str, str] = {}
    for spec in adapter.specs:
        kind = overrides.get(spec.role, default_target(spec))
        if kind == MATRIX and not spec.is_matrix:
            raise GroupingError(
                f"{spec.name} (role {spec.role}) has shape {spec.shape}: only two-dimensional "
                "parameters can go to a matrix optimizer"
            )
        out[spec.name] = kind
    return out


def partition(
    adapter: ModelAdapter, overrides: Mapping[str, str] | None = None
) -> tuple[list[str], list[str]]:
    """``(matrix names, adamw names)``, each in adapter order; together they are the unique
    parameters, disjoint."""
    kinds = assign_kinds(adapter, overrides)
    return (
        [n for n, k in kinds.items() if k == MATRIX],
        [n for n, k in kinds.items() if k == ADAMW],
    )


def adamw_decay_groups(
    adapter: ModelAdapter,
    names: Sequence[str],
    weight_decay: float,
    rule: str,
    no_decay_names: Sequence[str],
) -> list[_ParamGroupSpec]:
    """The Runner's decay / no-decay split (``decay_groups``) restricted to ``names``; empty
    groups are dropped. Group names stay ``decay`` / ``no_decay``."""
    keep = set(names)
    out = []
    for gs in decay_groups(adapter, weight_decay, rule, no_decay_names):
        sub = [n for n in gs.params if n in keep]
        if sub:
            out.append(
                _ParamGroupSpec(gs.name, sub, gs.weight_decay, gs.clip_norm, gs.lr_scale, gs.extra)
            )
    return out
