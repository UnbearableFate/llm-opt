"""Explicit, reversible flattening of optimizer state for checkpoints.

An optimizer's per-parameter state is a mapping ``key -> value``. The stock EO optimizers only keep
tensors and Python scalars, but research variants (and other EO classes) keep lists of tensors or
nested dicts. A checkpoint stores tensors as flat ``DCP`` / per-rank tensors and everything else as
a JSON *structure*, so nothing is silently dropped or pickled opaquely:

* top-level tensor           -> tensor ``<prefix>/<key>``
* top-level scalar           -> ``scalars[key]`` (int, float, bool, None, str)
* list / tuple / dict value  -> tensors ``<prefix>/<key>/<path>`` and ``structure[key]`` that records
  the container types, the dict keys (str or int) and the scalars inside

:func:`unflatten_entry` is the exact inverse (container types, dict/list order, dtypes and values),
including empty containers; only the order of an entry's top-level keys is normalised. Any other value type raises :class:`StateTypeError`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import quote, unquote

import torch

Scalar = (int, float, bool, str, type(None))

# Spelling of state keys in the flat layout. The marker is stored in the manifest; a checkpoint
# without it (written before keys were escaped) holds literal names and is read literally.
KEY_ENCODING = "percent-v1"


class StateTypeError(TypeError):
    pass


def _q(component: Any) -> str:
    """One path component. ``/`` and ``%`` are escaped, so a state key can never be read as a path
    (top-level key ``"history/0"`` and element 0 of the list ``"history"`` stay apart)."""
    return quote(str(component), safe="")


def _flatten_value(path: str, value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    """Schema of ``value``; its tensors go to ``tensors`` under ``path``."""
    if isinstance(value, torch.Tensor):
        tensors[path] = value.detach()
        return {"tensor": path}
    if isinstance(value, Scalar):
        return {"v": value}
    if isinstance(value, (list, tuple)):
        kind = "list" if isinstance(value, list) else "tuple"
        return {kind: [_flatten_value(f"{path}/{i}", v, tensors) for i, v in enumerate(value)]}
    if isinstance(value, Mapping):
        items = []
        for k, v in value.items():
            if isinstance(k, bool) or not isinstance(k, (str, int)):
                raise StateTypeError(f"state key {k!r} at {path} is neither str nor int")
            tag = "s" if isinstance(k, str) else "i"
            items.append([tag, k, _flatten_value(f"{path}/{tag}{_q(k)}", v, tensors)])
        return {"dict": items}
    raise StateTypeError(
        f"optimizer state value at {path} has unsupported type {type(value).__name__}"
    )


def _unflatten_value(schema: Any, tensors: Mapping[str, torch.Tensor]) -> Any:
    if "tensor" in schema:
        return tensors[schema["tensor"]]
    if "v" in schema:
        return schema["v"]
    if "list" in schema:
        return [_unflatten_value(s, tensors) for s in schema["list"]]
    if "tuple" in schema:
        return tuple(_unflatten_value(s, tensors) for s in schema["tuple"])
    if "dict" in schema:
        return {k: _unflatten_value(s, tensors) for _tag, k, s in schema["dict"]}
    raise StateTypeError(f"malformed state schema {schema!r}")


def flatten_entry(
    prefix: str, entry: Mapping[str, Any]
) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """One parameter's state -> ``(tensors, scalars, structure)``; ``prefix`` is ``opt/<name>``."""
    tensors: dict[str, torch.Tensor] = {}
    scalars: dict[str, Any] = {}
    structure: dict[str, Any] = {}
    for k, v in entry.items():
        if not isinstance(k, str):
            raise StateTypeError(f"state key {k!r} of {prefix} is not a string")
        if isinstance(v, torch.Tensor):
            tensors[f"{prefix}/{_q(k)}"] = v.detach()
        elif isinstance(v, Scalar):
            scalars[k] = v
        else:
            structure[k] = _flatten_value(f"{prefix}/{_q(k)}", v, tensors)
    return tensors, scalars, structure


def unflatten_entry(
    prefix: str,
    scalars: Mapping[str, Any],
    structure: Mapping[str, Any],
    tensors: Mapping[str, torch.Tensor],
    encoded: bool = True,
) -> dict[str, Any]:
    """Inverse of :func:`flatten_entry` (``tensors`` may hold more keys than this entry's: only
    the entry's own are read). Key order is tensors, scalars, containers.

    ``encoded=False`` reads an older checkpoint: every key under ``prefix`` is a literal top-level
    state key (no escaping, no containers existed), whatever characters it contains."""
    out: dict[str, Any] = {}
    lead = f"{prefix}/"
    if not encoded:
        for key, t in tensors.items():
            if key.startswith(lead):
                out[key[len(lead) :]] = t
        out.update(scalars)
        return out
    for key, t in tensors.items():
        if key.startswith(lead) and "/" not in key[len(lead) :]:
            out[unquote(key[len(lead) :])] = t
    out.update(scalars)
    for k, schema in structure.items():
        out[k] = _unflatten_value(schema, tensors)
    return out
