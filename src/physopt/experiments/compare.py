"""``physopt compare-states A B``: item-by-item comparison of two checkpoints.

Per replicated tensor: dtype, shape, whether the bytes are identical, max absolute difference, max
relative difference (element-wise ``|a-b| / max(|a|,|b|)`` where that denominator is non-zero) and
the relative L2 difference. Also compares clocks, the optimizer scalars and each rank's RNG digests and
data cursor. Tensors whose recorded digest, dtype and shape agree are identical by construction and
are not read back.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from physopt.runtime.checkpoint import load_tensors, read_manifest


def _private(rank_entry: dict[str, Any]) -> dict[str, Any] | None:
    """The owner-private optimizer record of a rank, or ``None`` when it holds nothing. T-0004
    manifests have no such entry; an empty one means the same thing."""
    rec = rank_entry.get("optimizer")
    if rec and (rec.get("tensors") or rec.get("scalars") or rec.get("structure")):
        return rec
    return None


def _diff(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    a64, b64 = a.to(torch.float64), b.to(torch.float64)
    d = (a64 - b64).abs()
    denom = torch.maximum(a64.abs(), b64.abs())
    rel = torch.where(
        denom > 0, d / denom.clamp_min(torch.finfo(torch.float64).tiny), torch.zeros_like(d)
    )
    nb = b64.norm()
    return {
        "max_abs": float(d.max()) if d.numel() else 0.0,
        "max_rel": float(rel.max()) if rel.numel() else 0.0,
        "rel_l2": float((a64 - b64).norm() / nb) if float(nb) > 0 else float((a64 - b64).norm()),
    }


def compare_states(a_dir: str | Path, b_dir: str | Path) -> dict[str, Any]:
    ma, mb = read_manifest(a_dir), read_manifest(b_dir)
    ta, tb = ma["tensors"], mb["tensors"]
    keys_a, keys_b = set(ta), set(tb)
    common = sorted(keys_a & keys_b)

    differing = [
        k
        for k in common
        if (ta[k]["blake2b"], ta[k]["dtype"], ta[k]["shape"])
        != (tb[k]["blake2b"], tb[k]["dtype"], tb[k]["shape"])
    ]
    loadable = [k for k in differing if ta[k]["shape"] == tb[k]["shape"]]
    xa = load_tensors(a_dir, loadable) if loadable else {}
    xb = load_tensors(b_dir, loadable) if loadable else {}

    items = []
    by_part: dict[str, dict[str, float]] = {}
    for k in common:
        item: dict[str, Any] = {
            "key": k,
            "dtype_a": ta[k]["dtype"],
            "dtype_b": tb[k]["dtype"],
            "dtype_equal": ta[k]["dtype"] == tb[k]["dtype"],
            "shape_equal": ta[k]["shape"] == tb[k]["shape"],
            "bitwise_equal": k not in differing,
        }
        if k in differing and k in xa:
            item.update(_diff(xa[k], xb[k]))
        else:
            item.update(
                {"max_abs": 0.0, "max_rel": 0.0, "rel_l2": 0.0}
                if k not in differing
                else {"max_abs": float("inf"), "max_rel": float("inf"), "rel_l2": float("inf")}
            )
        items.append(item)
        part = k.split("/", 1)[0]
        agg = by_part.setdefault(part, {"max_abs": 0.0, "max_rel": 0.0, "differing": 0})
        agg["max_abs"] = max(agg["max_abs"], item["max_abs"])
        agg["max_rel"] = max(agg["max_rel"], item["max_rel"])
        agg["differing"] += int(not item["bitwise_equal"])

    oa, ob = ma["optimizer"], mb["optimizer"]
    scalars = {
        "clock_equal": ma["clock"] == mb["clock"],
        "clock_a": ma["clock"],
        "clock_b": mb["clock"],
        "optimizer_scalars_equal": oa["scalar_state"] == ob["scalar_state"],
        "optimizer_hyper_equal": oa["param_groups"] == ob["param_groups"],
        "optimizer_class_equal": oa["class"] == ob["class"],
        # registered names, expanded constructor configuration, role overrides, owner table
        "optimizer_composite_equal": oa.get("composite") == ob.get("composite"),
        # state values that are containers (lists, nested dicts): their structure
        "optimizer_structure_equal": oa.get("structure", {}) == ob.get("structure", {}),
        "schedule_equal": ma["schedule"] == mb["schedule"],
    }
    ranks = {}
    for r in sorted(set(ma["rank_state"]) | set(mb["rank_state"])):
        ra, rb = ma["rank_state"].get(r), mb["rank_state"].get(r)
        ranks[r] = {
            "present_in_both": ra is not None and rb is not None,
            # owner-private optimizer state (matrix optimizers): per-tensor dtype / shape / digest
            "optimizer_private_equal": bool(ra and rb and _private(ra) == _private(rb)),
            "rng_equal": bool(ra and rb and ra["rng"] == rb["rng"]),
            "data_cursor_equal": bool(
                ra
                and rb
                and json.dumps(ra["data_cursor"], sort_keys=True)
                == json.dumps(rb["data_cursor"], sort_keys=True)
            ),
        }
    scalars["optimizer_private_equal"] = all(r["optimizer_private_equal"] for r in ranks.values())
    max_abs = max((i["max_abs"] for i in items), default=0.0)
    max_rel = max((i["max_rel"] for i in items), default=0.0)
    identical = (
        not differing
        and not (keys_a ^ keys_b)
        and scalars["clock_equal"]
        and scalars["optimizer_scalars_equal"]
        and scalars["optimizer_hyper_equal"]
        and scalars["optimizer_class_equal"]
        and scalars["optimizer_composite_equal"]
        and scalars["optimizer_structure_equal"]
        and scalars["optimizer_private_equal"]
        and scalars["schedule_equal"]
        and all(r["rng_equal"] and r["data_cursor_equal"] for r in ranks.values())
    )
    return {
        "a": str(a_dir),
        "b": str(b_dir),
        "identical": identical,
        "n_tensors": len(common),
        "n_differing": len(differing),
        "only_in_a": sorted(keys_a - keys_b),
        "only_in_b": sorted(keys_b - keys_a),
        "max_abs": max_abs,
        "max_rel": max_rel,
        "dtype_all_equal": all(i["dtype_equal"] for i in items) and not (keys_a ^ keys_b),
        "by_part": by_part,
        "scalars": scalars,
        "ranks": ranks,
        "items": items,
    }
