"""Owner assignment for matrix optimizers (docs/constraints.md: whole matrices, never sharded).

Every matrix managed by a matrix optimizer is updated, as one piece, by exactly one *owner* rank;
the result is broadcast to the others. The table is a deterministic function of the ParameterSpec
order, the shapes, the world size and the rule, computed on rank 0 and broadcast so that all ranks
hold the same one; it is written to the checkpoint and the manifest.

Rules
-----
``round_robin``   the i-th matrix (ParameterSpec order) belongs to rank ``i % W`` (default).
``greedy_numel``  matrices by decreasing ``numel`` (ties: spec order), each to the rank with the
                  fewest elements so far (ties: lowest rank): balances the update work.
``layer_round_robin``  all matrices in transformer layer i belong to rank ``i % W``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from physopt.runtime.dist import DistEnv, decide_on_rank0

RULES = ("round_robin", "greedy_numel", "layer_round_robin")
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


@dataclass(frozen=True)
class OwnerTable:
    """``table[name] = owner rank`` for the matrix-optimizer parameters, in spec order."""

    rule: str
    world_size: int
    table: Mapping[str, int]

    def owner(self, name: str) -> int:
        return self.table[name]

    def owned_by(self, rank: int) -> list[str]:
        return [n for n, r in self.table.items() if r == rank]

    def to_json(self) -> dict:
        return {"rule": self.rule, "world_size": self.world_size, "table": dict(self.table)}

    @classmethod
    def from_json(cls, d: Mapping) -> OwnerTable:
        return cls(d["rule"], int(d["world_size"]), dict(d["table"]))

    def digest(self) -> str:
        blob = json.dumps(self.to_json(), sort_keys=False, separators=(",", ":"))
        return hashlib.blake2b(blob.encode(), digest_size=8).hexdigest()

    def loads(self, numels: Mapping[str, int]) -> list[int]:
        """Elements owned per rank (the balance of the assignment)."""
        out = [0] * self.world_size
        for n, r in self.table.items():
            out[r] += numels[n]
        return out


def assign_owners(
    items: Sequence[tuple[str, int]], world_size: int, rule: str = "round_robin"
) -> OwnerTable:
    """``items`` = ``[(name, numel), ...]`` in ParameterSpec order. Pure and deterministic."""
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    if rule not in RULES:
        raise ValueError(f"owner rule must be one of {RULES}, got {rule!r}")
    owners: dict[str, int] = {}
    if rule == "round_robin":
        for i, (name, _) in enumerate(items):
            owners[name] = i % world_size
    elif rule == "layer_round_robin":
        for name, _ in items:
            layer = _LAYER.search(name)
            if layer is None:
                raise ValueError(f"cannot assign matrix {name!r} to a transformer layer")
            owners[name] = int(layer[1]) % world_size
    else:
        load = [0] * world_size
        for name, numel in sorted(items, key=lambda it: -it[1]):  # stable: ties keep spec order
            r = min(range(world_size), key=lambda k: (load[k], k))
            owners[name] = r
            load[r] += numel
    order = {name: i for i, (name, _) in enumerate(items)}
    return OwnerTable(rule, world_size, {n: owners[n] for n in sorted(owners, key=order.get)})  # type: ignore[arg-type]


def build_owner_table(
    items: Sequence[tuple[str, int]], env: DistEnv, rule: str = "round_robin"
) -> OwnerTable:
    """Computed on rank 0 and broadcast: every rank gets the identical table (or the identical
    error)."""
    d = decide_on_rank0(lambda: assign_owners(items, env.world_size, rule).to_json(), env)
    return OwnerTable.from_json(d)
