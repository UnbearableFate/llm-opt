"""The one module that imports ``emerging_optimizers`` (H00 section 2.2).

Everything else in ``physopt`` reaches Emerging-Optimizers through this file. It follows the five
points of H00 2.2:

1. ``AdamW`` is *not* taken from EO: the formal baseline is ``torch.optim.AdamW`` (see ``registry``).
2. FP32 parameters and state (BF16 only as autocast around forward/backward): :func:`check_dtypes`
   refuses anything else for the matrix optimizers.
3. No configuration item is passed that the class does not read. Constructor arguments are
   validated against the *signature of the target class*: an unknown key is an error, and so is a
   missing one (no silent defaults: every hyper-parameter that changes the mathematics must be
   written in the configuration and is archived in the RunSpec).
4. EO matrix optimizers reject a non-``None`` closure; nothing here ever passes one.
5. Nothing is monkey-patched: the classes are used exactly as the upstream pin
   (``v0.5.0``, ``78d0548``) defines them.

Constructor arguments that are *not* configuration are excluded on purpose and cannot be given:
``params`` (the groups come from the parameter layer), ``weight_update_hook`` (a research
extension point, not part of a "stock" optimizer) and ``stream_list`` (CUDA stream objects).
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

import torch
from emerging_optimizers import __version__ as EO_VERSION
from emerging_optimizers.legacy_soap import SOAP
from emerging_optimizers.orthogonalized_optimizers import Muon
from emerging_optimizers.shampoo import KlShampoo, KlSoapV3, Shampoo
from emerging_optimizers.shampoo.shampoo import get_shampoo_scale_factor
from emerging_optimizers.utils.eig import orthogonal_iteration  # noqa: F401  (re-exported)

from physopt.optim.registry import OptimizerConfigError

# registry name -> EO class. Names are written into checkpoints and RunSpecs.
EO_CLASSES: dict[str, type[torch.optim.Optimizer]] = {
    "muon_eo_stock": Muon,
    "soap_eo_stock": SOAP,
    "shampoo_eo_stock": Shampoo,
    "kl_shampoo_eo_stock": KlShampoo,
    "kl_soap_v3_eo_stock": KlSoapV3,
}

# Constructor parameters that are never configuration.
_NOT_CONFIG = frozenset({"params", "weight_update_hook", "stream_list"})

# Parameters that are tuples in the signature; YAML/JSON hand them over as lists.
_TUPLE_KEYS = frozenset({"betas"})

EO_NAMES: tuple[str, ...] = tuple(EO_CLASSES)


def eo_class(name: str) -> type[torch.optim.Optimizer]:
    try:
        return EO_CLASSES[name]
    except KeyError:
        raise OptimizerConfigError(
            f"{name!r} is not an Emerging-Optimizers entry (known: {sorted(EO_CLASSES)})"
        ) from None


def config_keys(name: str) -> tuple[str, ...]:
    """Every constructor argument of ``name`` that is configuration, in signature order. All of
    them are required: the configuration states each value explicitly."""
    sig = inspect.signature(eo_class(name).__init__)
    return tuple(p for p in sig.parameters if p != "self" and p not in _NOT_CONFIG)


def check_config(name: str, config: Mapping[str, Any]) -> list[str]:
    """Problems with ``config`` for the EO class ``name`` (empty list = acceptable)."""
    keys = config_keys(name)
    problems = []
    unknown = sorted(set(config) - set(keys))
    if unknown:
        problems.append(
            f"{name}: unknown constructor argument(s) {unknown} "
            f"(the class reads: {list(keys)}); an argument it does not read would be ignored"
        )
    missing = [k for k in keys if k not in config]
    if missing:
        problems.append(
            f"{name}: missing constructor argument(s) {missing}: every hyper-parameter must be "
            "given explicitly, there are no silent defaults"
        )
    return problems


def normalise_config(name: str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Validated, signature-ordered copy of ``config`` (lists turned into the tuples the class
    expects). Raises :class:`OptimizerConfigError` on any problem."""
    problems = check_config(name, config)
    if problems:
        raise OptimizerConfigError("; ".join(problems))
    out: dict[str, Any] = {}
    for k in config_keys(name):
        v = config[k]
        if k in _TUPLE_KEYS and isinstance(v, list):
            v = tuple(v)
        out[k] = v
    return out


# Parameter dtypes each class can run with. Muon's Newton-Schulz refuses anything but FP32
# (``muon_utils.newton_schulz`` raises ``TypeError`` for FP64), so FP64 mathematical references
# exist for the second-order classes only: SOAP / Shampoo cast the gradient to FP32 themselves and
# keep FP32 state, i.e. their FP64 runs are "FP64 model, FP32 optimizer arithmetic".
_FP32_ONLY = frozenset({"muon_eo_stock"})


def check_dtypes(name: str, params: list[torch.nn.Parameter]) -> None:
    """FP32 parameters (FP64 where the class supports it) only (H00 2.2 point 2): a BF16 parameter
    is not the mixed-precision recipe and the Newton-Schulz / eigen paths need FP32."""
    allowed = (torch.float32,) if name in _FP32_ONLY else (torch.float32, torch.float64)
    bad = sorted({str(p.dtype) for p in params if p.dtype not in allowed})
    if bad:
        raise OptimizerConfigError(
            f"{name} needs parameters in {[str(a) for a in allowed]}, got {bad}; BF16 is "
            "autocast around forward/backward only"
        )


def build_eo(
    name: str,
    param_groups: list[dict[str, Any]] | list[torch.nn.Parameter],
    config: Mapping[str, Any],
) -> torch.optim.Optimizer:
    """Construct the EO class ``name`` over ``param_groups`` with exactly ``config``.

    ``config`` must hold every constructor argument of the class (see :func:`config_keys`) and
    nothing else. No closure, hook or stream is ever supplied.
    """
    cls = eo_class(name)
    kwargs = normalise_config(name, config)
    flat = [
        p
        for g in param_groups
        for p in (g["params"] if isinstance(g, dict) else [g])  # type: ignore[index]
    ]
    check_dtypes(name, flat)
    return cls(param_groups, **kwargs)


# ---------------------------------------------------------------------------------------------
# EO math pieces used by the research optimizers (physopt.methods): re-exported here because this
# is the only module that may import ``emerging_optimizers``. They are EO's functions, unchanged.
# ---------------------------------------------------------------------------------------------
def shampoo_scale_factor(
    L: torch.Tensor, R: torch.Tensor, p_root_inv: float, mode: str, *, eps: float
) -> float | torch.Tensor:
    """EO's ``get_shampoo_scale_factor`` for the (not KL-corrected) Shampoo factors ``L``, ``R``."""
    return get_shampoo_scale_factor(L, R, p_root_inv, mode, kl_corrected=False, eps=eps)  # type: ignore[arg-type]


# ``orthogonal_iteration`` (imported above) is EO's ``utils.eig.orthogonal_iteration``: ``Q <- QR(L Q).Q``
# ``power_iter_steps`` times, eigenvalue estimates ``diag(Q^T L Q)``, both sorted descending (the
# update behind ``soap_utils.get_eigenbasis_qr``). Re-exported, unchanged.


def describe() -> dict[str, Any]:
    """What this build of the adapter wraps (written to manifests)."""
    return {
        "emerging_optimizers": EO_VERSION,
        "classes": {
            name: {
                "class": f"{cls.__module__}.{cls.__qualname__}",
                "config_keys": list(config_keys(name)),
            }
            for name, cls in EO_CLASSES.items()
        },
        "not_config": sorted(_NOT_CONFIG),
    }
