"""Optimizer registry (H00 section 5.2): original upstream implementations keep their own names.

``adamw_torch``       ``torch.optim.AdamW`` (formal baseline; EO has no AdamW)
``muon_eo_stock``     ``emerging_optimizers`` ``Muon``                       (matrix optimizer)
``soap_eo_stock``     ``emerging_optimizers.legacy_soap.SOAP``               (matrix optimizer)
``shampoo_eo_stock``  ``emerging_optimizers.shampoo.Shampoo``                (matrix optimizer)
``kl_shampoo_eo_stock``, ``kl_soap_v3_eo_stock``  the KL variants of the above (matrix optimizers)

``shampoo_refresh``   ``physopt.methods.h02_refresh`` ``ScheduledShampoo``     (matrix optimizer; H02-P1)

Research implementations (``expert_dual_clock``, ``soap_research``, ...) register here later under
their own names. ``h08_rowcol`` (H08-P1: row/column second moment, full / low-rank / MLorc / no history
on selected matrices, offline shadow observer) is one: kind ``all``, it updates every parameter of the
run itself and takes the place of AdamW. The registered name goes into the RunSpec (``optimizer.name``) and the checkpoint
and is checked on load.

Importing this module does not import ``emerging_optimizers`` (only the adapter does, lazily).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

ADAMW = "adamw_torch"
SHAMPOO_REFRESH = "shampoo_refresh"
H08_ROWCOL = "h08_rowcol"
# the pre-registry RunSpec name for "AdamW built by the Runner itself" (T-0004); kept as is
LEGACY_ADAMW = "adamw"

ADAMW_KEYS = ("lr", "betas", "eps", "weight_decay")

# Names served by ``eo_adapter.EO_CLASSES`` (a test keeps the two lists equal; listing the names
# here keeps this module free of the ``emerging_optimizers`` import).
EO_REGISTRY_NAMES = (
    "muon_eo_stock",
    "soap_eo_stock",
    "shampoo_eo_stock",
    "kl_shampoo_eo_stock",
    "kl_soap_v3_eo_stock",
)


class OptimizerConfigError(ValueError):
    """The optimizer configuration is incomplete or contains something the class does not read."""


@dataclass(frozen=True)
class OptimizerEntry:
    name: str
    # "adamw" (replicated update) | "matrix" (owner update + broadcast) | "all" (a research
    # optimizer that updates every parameter, replicated, in place of AdamW)
    kind: str
    origin: str  # where the implementation comes from


REGISTRY: dict[str, OptimizerEntry] = {
    ADAMW: OptimizerEntry(ADAMW, "adamw", "torch.optim.AdamW"),
    **{n: OptimizerEntry(n, "matrix", "emerging_optimizers") for n in EO_REGISTRY_NAMES},
    SHAMPOO_REFRESH: OptimizerEntry(
        SHAMPOO_REFRESH,
        "matrix",
        "physopt research, math after EO v0.5.0 Shampoo, Apache-2.0",
    ),
    H08_ROWCOL: OptimizerEntry(H08_ROWCOL, "all", "physopt.optim.h08_rowcol (research)"),
}


def names() -> list[str]:
    return list(REGISTRY)


def entry(name: str) -> OptimizerEntry:
    try:
        return REGISTRY[name]
    except KeyError:
        raise OptimizerConfigError(
            f"unknown optimizer {name!r}; registered: {sorted(REGISTRY)}"
        ) from None


def is_matrix(name: str) -> bool:
    return entry(name).kind == "matrix"


def is_all_params(name: str) -> bool:
    """A research optimizer that replaces AdamW for every parameter (no composite with EO)."""
    return entry(name).kind == "all"


# ---------------------------------------------------------------------------------------------
# configuration checks (no hidden defaults)
# ---------------------------------------------------------------------------------------------
def adamw_check(config: Mapping[str, Any]) -> list[str]:
    problems = []
    unknown = sorted(set(config) - set(ADAMW_KEYS))
    if unknown:
        problems.append(
            f"{ADAMW}: unknown argument(s) {unknown} (it reads: {list(ADAMW_KEYS)}); "
            "an argument it does not read would be ignored"
        )
    missing = [k for k in ADAMW_KEYS if k not in config]
    if missing:
        problems.append(f"{ADAMW}: missing argument(s) {missing}: no silent defaults")
    return problems


def check_config(name: str, config: Mapping[str, Any]) -> list[str]:
    """Problems with the constructor configuration of the registered optimizer ``name``."""
    e = entry(name)
    if e.name == ADAMW:
        return adamw_check(config)
    if e.name == SHAMPOO_REFRESH:
        from physopt.methods.h02_refresh import shampoo  # lazy (it reaches EO through eo_adapter)

        return shampoo.check_config(config)
    if e.name == H08_ROWCOL:
        from physopt.optim import h08_rowcol

        return h08_rowcol.check_config(config)
    from physopt.optim import eo_adapter  # lazy: the only importer of emerging_optimizers

    return eo_adapter.check_config(name, config)


def normalise_config(name: str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Validated copy of ``config`` in a canonical key order (JSON-friendly: tuples stay tuples)."""
    problems = check_config(name, config)
    if problems:
        raise OptimizerConfigError("; ".join(problems))
    if name == ADAMW:
        out = {k: config[k] for k in ADAMW_KEYS}
        out["betas"] = tuple(out["betas"])
        return out
    if name == SHAMPOO_REFRESH:
        from physopt.methods.h02_refresh import shampoo

        return shampoo.normalise_config(config)
    if name == H08_ROWCOL:  # the research section only: lr, betas, eps, wd come from the spec
        from physopt.optim import h08_rowcol

        return h08_rowcol.normalise_config(config)
    from physopt.optim import eo_adapter

    return eo_adapter.normalise_config(name, config)


def construct(
    name: str, param_groups: list[dict[str, Any]], config: Mapping[str, Any]
) -> torch.optim.Optimizer:
    """Build the registered optimizer over ``param_groups`` with exactly ``config``."""
    if name == H08_ROWCOL:
        raise OptimizerConfigError(
            f"{name} needs the model's parameter names: it is built by physopt.optim.build"
        )
    cfg = normalise_config(name, config)
    if name == ADAMW:
        return torch.optim.AdamW(param_groups, **cfg)
    if name == SHAMPOO_REFRESH:
        from physopt.methods.h02_refresh import shampoo

        return shampoo.ScheduledShampoo(param_groups, **cfg)
    from physopt.optim import eo_adapter

    return eo_adapter.build_eo(name, param_groups, cfg)
