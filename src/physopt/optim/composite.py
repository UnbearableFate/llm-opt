"""``CompositeOptimizer``: the one optimizer the Runner sees (H00 section 5.2 / 6.1 step 5).

It holds the sub-optimizers (normally one matrix optimizer and one ``torch.optim.AdamW``) and
exposes the surface the Runner, the shadow snapshots and the checkpoints use:
``param_groups`` (the sub-optimizers' own group dicts, concatenated), ``step()``, ``zero_grad()``,
``state_dict()`` / ``load_state_dict()``.

Update with owners (matrices are never sharded)
-----------------------------------------------
After the Runner's all-reduce, non-finite check and clipping, ``step()``

1. runs a unified non-finite gate over *all* gradients on *all* ranks; if any rank sees a non-finite
   gradient every rank raises before a single parameter or state is written, so either all
   sub-optimizers commit or none does;
2. sets ``grad = None`` on the matrices this rank does not own (EO optimizers skip those, so no state
   is created for them) and steps every sub-optimizer;
3. restores the stashed gradients and broadcasts every matrix from its owner (spec order, the same
   collective sequence on every rank). AdamW parameters are replicated and updated everywhere.

With ``W == 1`` the rank owns everything and nothing is broadcast: the path is the stock one,
bit for bit (the gate only reads the gradients).

State layout
------------
``state_dict()`` returns the torch format over the concatenated parameter order and contains what
*this rank holds*: replicated AdamW state and the owner-private matrix state of the matrices it
owns. :meth:`state_scope` tells the checkpoint which is which (matrix state goes to ``rank-xxxx/``,
AdamW state to DCP). ``load_state_dict`` assigns state without torch's dtype policy (which would cast
the FP32 EO state to a FP64 parameter dtype and so change the trajectory).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from physopt.models.spec import ParamGroupSpec
from physopt.optim.owners import OwnerTable
from physopt.runtime.dist import DistEnv


class OptimizerStepError(RuntimeError):
    """A sub-optimizer raised during ``step()`` on some rank; raised on every rank, before any
    broadcast. The run must be restarted from a complete checkpoint (H00 section 6.1)."""


class NonFiniteUpdateError(RuntimeError):
    """A non-finite gradient reached ``step()``; raised on every rank before anything was written."""


@dataclass
class SubOptimizer:
    name: str  # registry name (written to the checkpoint)
    kind: str  # "adamw" (replicated) | "matrix" (owner update + broadcast)
    opt: torch.optim.Optimizer
    config: dict[str, Any]  # the validated constructor configuration

    @property
    def params(self) -> list[torch.nn.Parameter]:
        return [p for g in self.opt.param_groups for p in g["params"]]


def _to_cpu(value: Any) -> Any:
    """Detached CPU copy of a state value; recurses into lists, tuples and dicts."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, list):
        return [_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(v) for v in value)
    if isinstance(value, dict):
        return {k: _to_cpu(v) for k, v in value.items()}
    return value


def _jsonify(obj: Any) -> Any:
    return json.loads(json.dumps(obj))


class CompositeOptimizer:
    def __init__(
        self,
        parts: Sequence[SubOptimizer],
        env: DistEnv,
        *,
        param_names: Mapping[int, str],
        owners: OwnerTable | None = None,
        roles: Mapping[str, str] | None = None,
        guard_nonfinite: bool = True,
    ) -> None:
        self.parts = list(parts)
        self.env = env
        self.owners = owners
        self.roles = dict(roles or {})
        self.guard_nonfinite = guard_nonfinite
        self._names = dict(param_names)  # id(param) -> logical name
        self._matrix: list[tuple[str, torch.nn.Parameter, int]] = []  # (name, param, owner)
        matrix_parts = [p for p in self.parts if p.kind == "matrix"]
        if len(matrix_parts) > 1:
            raise ValueError("at most one matrix optimizer per CompositeOptimizer")
        if matrix_parts:
            if owners is None:
                raise ValueError("a matrix optimizer needs an owner table")
            if owners.world_size != env.world_size:
                raise ValueError(
                    f"owner table is for world size {owners.world_size}, this run has "
                    f"{env.world_size}"
                )
            for p in matrix_parts[0].params:
                name = self._names[id(p)]
                self._matrix.append((name, p, owners.owner(name)))
            if {n for n, _, _ in self._matrix} != set(owners.table):
                raise ValueError("owner table and matrix parameters differ")
        elif owners is not None and owners.table:
            raise ValueError("owner table given but there is no matrix optimizer")
        self._private_ids = {id(p) for _, p, _ in self._matrix}
        self._comm_seconds = 0.0
        self._last_comm = 0.0
        self.last_step: dict[str, float] = {}

    # ---- the optimizer surface the Runner uses ---------------------------------------------
    @property
    def param_groups(self) -> list[dict[str, Any]]:
        """The sub-optimizers' own group dicts (live: ``g["lr"] = ...`` reaches the optimizer)."""
        return [g for part in self.parts for g in part.opt.param_groups]

    @property
    def group_specs(self) -> list[ParamGroupSpec]:
        """One :class:`ParamGroupSpec` per group, aligned with :attr:`param_groups`."""
        return [
            ParamGroupSpec(
                g.get("group_name", f"group{i}"),
                [self._names[id(p)] for p in g["params"]],
                float(g.get("weight_decay", 0.0)),
                g.get("clip_norm"),
                g.get("lr_scale", 1.0),
            )
            for i, g in enumerate(self.param_groups)
        ]

    def all_params(self) -> list[torch.nn.Parameter]:
        return [p for g in self.param_groups for p in g["params"]]

    def set_lr(self, lr: float) -> None:
        """What the Runner does before a step: every group gets ``lr * lr_scale``."""
        for g in self.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1.0)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.all_params():
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def add_param_group(self, group: dict[str, Any]) -> None:
        raise NotImplementedError("a CompositeOptimizer's parameter groups are fixed at build time")

    # ---- step ------------------------------------------------------------------------------
    def _gate(self) -> None:
        grads = [p.grad for p in self.all_params() if p.grad is not None]
        bad = False
        if grads:
            norms = torch.stack([torch.linalg.vector_norm(g).to(torch.float64) for g in grads])
            bad = not bool(torch.isfinite(norms).all())
        if self.env.any_flag(bad):
            raise NonFiniteUpdateError(
                "non-finite gradient at optimizer.step(): refused on every rank before any "
                "parameter or optimizer state was written"
            )

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> None:
        if closure is not None:
            raise ValueError("closure is not supported")
        t0 = time.perf_counter()
        if self.guard_nonfinite:
            self._gate()
        rank = self.env.rank
        stash: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        for _name, p, owner in self._matrix:
            if owner != rank and p.grad is not None:
                stash.append((p, p.grad))
                p.grad = None
        failure: Exception | None = None
        try:
            for part in self.parts:
                part.opt.step()
        except Exception as exc:  # noqa: BLE001 - becomes a collective outcome below
            failure = exc
        finally:
            for p, g in stash:
                p.grad = g
        self._sync(failure)
        t1 = time.perf_counter()
        self.last_step = {"total": t1 - t0, "communication": self._last_comm}

    def _sync(self, failure: Exception | None) -> None:
        """Share the outcome of the local update, then broadcast every matrix from its owner (spec
        order). The outcome is shared *before* the first broadcast: a rank whose update raised must
        not leave the others waiting in a collective, so every rank raises. Everything from the
        end of the local update to the last broadcast is booked as ``communication``: that includes
        the wait for the slowest owner, which is what the step pays for the imbalance."""
        self._last_comm = 0.0
        cuda = self.env.device.type == "cuda"
        if self.env.is_distributed:
            if cuda:
                torch.cuda.synchronize(
                    self.env.device
                )  # local kernels end here (not communication)
            t0 = time.perf_counter()
        failed = self.env.any_flag(failure is not None)
        if failed:
            raise OptimizerStepError(
                "optimizer update failed on at least one rank (this rank: "
                f"{'failed: ' + repr(failure) if failure is not None else 'ok'}); parameters and "
                "optimizer state may be partially written: restart from the last complete "
                "checkpoint"
            ) from failure
        if not self.env.is_distributed or not self._matrix:
            return
        for _name, p, owner in self._matrix:
            data = p.data
            if data.is_contiguous():
                dist.broadcast(data, src=owner)
            else:  # never expected for HF parameters; keep the collective sequence identical
                buf = data.contiguous()
                dist.broadcast(buf, src=owner)
                data.copy_(buf)
        if cuda:
            torch.cuda.synchronize(self.env.device)
        self._last_comm = time.perf_counter() - t0
        self._comm_seconds += self._last_comm

    def pop_reports(self) -> dict[str, dict[str, Any]] | None:
        """Per-step reports of the sub-optimizers that have any (``pop_report()``: the research
        optimizers' diagnostics), keyed by registered name; read once. ``None`` if there is none."""
        out = {}
        for part in self.parts:
            pop = getattr(part.opt, "pop_report", None)
            report = pop() if pop is not None else None
            if report:
                out[part.name] = report
        return out or None

    def cost_counters(self) -> dict[str, dict[str, Any]]:
        """Cumulative cost counters of the sub-optimizers that keep any (``cost_counters()``)."""
        return {
            part.name: part.opt.cost_counters()  # type: ignore[attr-defined]
            for part in self.parts
            if hasattr(part.opt, "cost_counters")
        }

    # ---- research optimizers (h08_rowcol): metrics, events, observer files, requests ---------------
    def metrics(self) -> dict[str, Any]:
        """What the sub-optimizers report about their state (persistent bytes, modes); empty for
        the stock optimizers."""
        out: dict[str, Any] = {}
        for part in self.parts:
            fn = getattr(part.opt, "metrics", None)
            if fn is not None:
                out[part.name] = fn()
        return out

    def drain_events(self) -> list[dict[str, Any]]:
        """Events the sub-optimizers queued (refreshes, mode changes), oldest first; cleared."""
        out: list[dict[str, Any]] = []
        for part in self.parts:
            fn = getattr(part.opt, "drain_events", None)
            if fn is not None:
                out += [{"optimizer": part.name, **e} for e in fn()]
        return out

    def flush_observer(self, directory: Any, committed_steps: int) -> list[str]:
        """Write buffered observer rows of updates ``< committed_steps`` under ``directory``."""
        out: list[str] = []
        for part in self.parts:
            fn = getattr(part.opt, "flush_observer", None)
            if fn is not None:
                out += fn(directory, committed_steps)
        return out

    def request_history(
        self, name: str, mode: str, rank: int = 0, *, from_zero: bool | None = None
    ) -> None:
        """Ask the research optimizer for a history mode / rank on a selected matrix (takes effect
        at its next refresh step)."""
        for part in self.parts:
            fn = getattr(part.opt, "request", None)
            if fn is not None:
                fn(name, mode, rank, from_zero=from_zero)
                return
        raise ValueError("no sub-optimizer takes history requests")

    def pop_comm_seconds(self) -> float:
        """Broadcast + wait time since the last call (the Runner books it as ``communication``)."""
        out, self._comm_seconds = self._comm_seconds, 0.0
        return out

    # ---- state ------------------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        state: dict[int, dict[str, Any]] = {}
        groups: list[dict[str, Any]] = []
        offset = 0
        for part in self.parts:
            sd = part.opt.state_dict()
            n = sum(len(g["params"]) for g in sd["param_groups"])
            for idx in sorted(sd["state"]):
                state[idx + offset] = sd["state"][idx]
            for g in sd["param_groups"]:
                groups.append({**g, "params": [i + offset for i in g["params"]]})
            offset += n
        return {"state": state, "param_groups": groups}

    def load_state_dict(self, sd: Mapping[str, Any]) -> None:
        """Replace hyper-parameters and state (all sub-optimizers; entries for parameters that
        are absent from ``sd`` end up without state). Tensors are assigned as given (the caller
        passes fresh or deep-copied ones) and keep their dtype."""
        groups, state = sd["param_groups"], sd["state"]
        if len(groups) != len(self.param_groups):
            raise ValueError(
                f"state has {len(groups)} parameter groups, this optimizer {len(self.param_groups)}"
            )
        gi = offset = 0
        for part in self.parts:
            live_groups = part.opt.param_groups
            saved = groups[gi : gi + len(live_groups)]
            expect, start = [], offset
            for g in live_groups:
                expect.append(list(range(start, start + len(g["params"]))))
                start += len(g["params"])
            if [list(g["params"]) for g in saved] != expect:
                raise ValueError("saved parameter indices do not match this optimizer's groups")
            for live, sv in zip(live_groups, saved, strict=True):
                live.update({k: v for k, v in sv.items() if k != "params"})
            flat = part.params
            part.opt.state.clear()
            for idx, entry in state.items():
                if offset <= idx < start:
                    part.opt.state[flat[idx - offset]] = dict(entry)
            gi += len(live_groups)
            offset = start

    # ---- checkpoint hooks (physopt.runtime.checkpoint reads these) ---------------------------
    def state_scope(self, param: torch.nn.Parameter) -> str:
        """``"private"``: the state lives on the owner rank only (matrix optimizers) and is saved
        in ``rank-xxxx/``; ``"replicated"``: identical on every rank and saved through DCP."""
        return "private" if id(param) in self._private_ids else "replicated"

    def private_state(self) -> dict[str, dict[str, Any]]:
        """``{parameter name: state entry}`` of what this rank owns (only parameters with state)."""
        out = {}
        for name, p, owner in self._matrix:
            if owner == self.env.rank:
                for part in self.parts:
                    if part.kind == "matrix" and p in part.opt.state and part.opt.state[p]:
                        out[name] = part.opt.state[p]
        return out

    def load_private_state(self, entries: Mapping[str, Mapping[str, Any]]) -> None:
        """Set the owner-private state (everything private is replaced). Refuses state for a
        matrix this rank does not own."""
        mine = {n: p for n, p, o in self._matrix if o == self.env.rank}
        foreign = sorted(set(entries) - set(mine))
        if foreign:
            raise ValueError(f"private state for parameters this rank does not own: {foreign[:5]}")
        for part in self.parts:
            if part.kind == "matrix":
                for p in part.params:
                    part.opt.state.pop(p, None)
                for name, entry in entries.items():
                    part.opt.state[mine[name]] = dict(entry)

    def checkpoint_meta(self) -> dict[str, Any]:
        """JSON-able identity of this optimizer: registered names, expanded constructor
        configuration, role overrides and the owner table. Written to the checkpoint and compared
        on load."""
        return _jsonify(
            {
                "kind": "composite",
                "parts": [
                    {
                        "name": part.name,
                        "kind": part.kind,
                        "config": part.config,
                        "groups": [g.get("group_name") for g in part.opt.param_groups],
                    }
                    for part in self.parts
                ],
                "roles": self.roles,
                "owners": None if self.owners is None else self.owners.to_json(),
            }
        )

    def describe(self) -> dict[str, Any]:
        """``checkpoint_meta`` plus what the manifest reports about the layout of this run."""
        meta = self.checkpoint_meta()
        numels = {n: p.numel() for n, p, _ in self._matrix}
        if self.owners is not None:
            meta["owner_loads"] = self.owners.loads(numels)
            meta["owner_digest"] = self.owners.digest()
        meta["groups"] = [
            {
                "name": gs.name,
                "n_params": len(gs.params),
                "weight_decay": gs.weight_decay,
                "lr_scale": gs.lr_scale,
            }
            for gs in self.group_specs
        ]
        return meta

    # ---- consolidation (single-process equivalent state) --------------------------------------
    def consolidated_state_dict(self) -> dict[str, Any]:
        """Collective. The torch-format state of *all* parameters, as a single-process optimizer
        would hold it: replicated state from this rank, matrix state gathered from the owners
        (CPU copies). Use it to leave the owner layout (controlled fork at another world size)."""
        local = self.state_dict()
        full_state = {i: e for i, e in local["state"].items()}
        index = {id(p): i for i, p in enumerate(self.all_params())}
        mine = {
            index[id(p)]: _to_cpu(e)
            for _n, p, o in self._matrix
            if o == self.env.rank
            for e in [self._entry_of(p)]
            if e
        }
        for idx in list(full_state):  # drop local private entries: re-added from the gather
            if idx in {index[id(p)] for _n, p, _o in self._matrix}:
                del full_state[idx]
        for part_state in self.env.all_gather_object(mine):
            full_state.update(part_state)
        return {"state": dict(sorted(full_state.items())), "param_groups": local["param_groups"]}

    def _entry_of(self, p: torch.nn.Parameter) -> dict[str, Any]:
        for part in self.parts:
            if part.kind == "matrix":
                return part.opt.state.get(p, {})
        return {}
