"""Offline shadow observer of the H08 optimizer (label collection; measurement only).

For every selected matrix the observer keeps, next to whatever the run's own history mode is:

* a full-momentum reference that follows the run's gradient flow (in a full-momentum run it *is* the
  run's own momentum and costs nothing; in a compressed run it is one extra ``m x n`` matrix);
* one compressed shadow per rank ``r`` in ``ranks`` (8/16/32/64), each with its own basis built by
  exactly the refresh rule and seeds the online ``lowrank(r)`` mode uses (never a prefix of a rank-64
  basis), started by projecting the reference at the first refresh (or from zero).

Every update it records, with the optimizer's own ``P_t`` of that matrix: the cosine and relative
error of ``P ⊙ V_r`` against ``P ⊙ V_ref``, the projection residual of ``G`` against the basis in use
for the step, ``‖G‖_F``, ``‖P ⊙ V_ref‖``, a fixed 16-d CountSketch of ``G`` and its direction change
``1 - cos(c_t, c_{t-1})`` (as in the P0 ``core.CountSketch``/``BRun``), and at refreshes the residual
against the basis being replaced, the lost-history norm and the refresh time. The run's own
cosine/relative error/residual/mode are recorded too.

Nothing here reaches the update: the observer reads ``G``, ``P`` and the run's ``V`` and writes only
its own state (inside the optimizer's per-parameter entry under ``obs``, so checkpoints carry it) and
its row buffer, which :meth:`ShadowObserver.flush` writes to the run directory as ``obs-FIRST-LAST.npz``
chunks plus ``meta.json``. Its cost is measured (CUDA events) and reported by :meth:`metrics`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from physopt.optim import h08_history as H

OBSERVER_DIR = "observer"
FORMAT_VERSION = 1
MODE_CODES = {"full": 0, "lowrank": 1, "none": 2, "mlorc": 3}

# per-rank fields [T, M, R] and per-matrix fields [T, M]; ``sketch`` is [T, M, S]
RANK_FIELDS = ("cos", "relerr", "resid", "resid_pre", "lost", "refresh_ms")
MATRIX_FIELDS = (
    "gnorm",
    "pv_ref",
    "dsk",
    "run_cos",
    "run_relerr",
    "run_resid",
    "run_mode",
    "run_rank",
    "run_refresh_ms",
    "run_lost",
)


class ObserverError(RuntimeError):
    pass


@dataclass(frozen=True)
class ObserverConfig:
    ranks: tuple[int, ...]
    sketch_dim: int
    sketch_seed: int
    shadow_from_zero: bool
    beta1: float
    oversampling: int
    seed: int
    refresh_interval: int


@dataclass
class StepInfo:
    """What the optimizer tells the observer about one matrix update."""

    step: int  # n: updates done before this one (0-based index of this update)
    refresh: bool
    tall: bool
    pre_mode: str  # the run's mode before this step's refresh
    pre_rank: int
    pre: Mapping[str, Tensor]  # the run's history tensors before this step (references)
    run_mode: str  # the run's mode in force for this step
    run_rank: int
    run_u: Tensor | None  # the run's basis for this step (lowrank)
    run_u_old: Tensor | None  # the basis replaced at this step's refresh
    run_refresh_ms: float | None
    run_lost: float | None


class CountSketch:
    """Fixed CountSketch of ``vec(G)``: bucket ``h(i)`` in ``[0, dim)`` and sign ``s(i)`` drawn once from
    ``(sketch seed, numel)``. Stored as a dense ``dim x numel`` signed indicator so that the sketch is a
    matrix-vector product (deterministic on CUDA, no atomics). Shared by matrices of one size."""

    MAX_ELEMENTS = 1 << 26

    def __init__(
        self, numel: int, dim: int, seed: int, *, device: torch.device, dtype: torch.dtype
    ):
        if dim * numel > self.MAX_ELEMENTS:
            raise ObserverError(
                f"CountSketch of {numel} elements x {dim} is too large to keep dense"
            )
        gen = torch.Generator(device="cpu")
        gen.manual_seed(H.seed_for("sketch", seed, 0, numel))
        h = torch.randint(0, dim, (numel,), generator=gen)
        s = torch.randint(0, 2, (numel,), generator=gen) * 2 - 1
        mat = torch.zeros(dim, numel, dtype=dtype)
        mat[h, torch.arange(numel)] = s.to(dtype)
        self.mat = mat.to(device)

    @property
    def nbytes(self) -> int:
        return H.tensor_bytes(self.mat)

    @torch.no_grad()
    def __call__(self, g: Tensor) -> Tensor:
        return self.mat @ g.reshape(-1)


class ShadowObserver:
    def __init__(self, config: ObserverConfig, shapes: Mapping[str, tuple[int, ...]]) -> None:
        self.cfg = config
        self.shapes = dict(shapes)
        for name, shape in self.shapes.items():
            for r in config.ranks:
                if r > min(shape):
                    raise ObserverError(
                        f"shadow rank {r} exceeds the smaller side of {name} {tuple(shape)}"
                    )
        self._sketches: dict[tuple[int, str, torch.dtype], CountSketch] = {}
        self._rows: dict[str, list[tuple[int, Tensor]]] = {}
        self._host: dict[tuple[str, int], dict[str, Any]] = {}
        self._cost: list[Any] = []
        self.cost_seconds = 0.0
        self.rows_written = 0

    # ---- helpers -----------------------------------------------------------------------------
    def _sketch(self, g: Tensor) -> CountSketch:
        key = (g.numel(), str(g.device), g.dtype)
        if key not in self._sketches:
            self._sketches[key] = CountSketch(
                g.numel(),
                self.cfg.sketch_dim,
                self.cfg.sketch_seed,
                device=g.device,
                dtype=g.dtype,
            )
        return self._sketches[key]

    @staticmethod
    def _sync(device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _tick(self, device: torch.device) -> Any:
        if device.type == "cuda":
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return time.perf_counter()

    def _tock(self, start: Any, device: torch.device) -> None:
        if device.type == "cuda":
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._cost.append((start, end))
        else:
            self._cost.append(time.perf_counter() - start)

    @staticmethod
    def _dense_history(mode: str, parts: Mapping[str, Tensor], like: Tensor) -> Tensor | None:
        """The run's history before the step as a dense oriented matrix (``None``: no history)."""
        if mode == "full":
            m = parts["M"]
            return m.mT if m.shape != like.shape else m
        if mode == "lowrank" and "U" in parts:
            return parts["U"] @ parts["M"]
        if mode == "mlorc" and "Uf" in parts:
            return (parts["Uf"] * parts["S"]) @ parts["Vh"]
        return None

    @staticmethod
    def _rel(b: Tensor, a: Tensor, na: Tensor) -> Tensor:
        safe = torch.where(na > 0, na, torch.ones_like(na))
        return torch.where(na > 0, torch.linalg.vector_norm(b - a) / safe, torch.zeros_like(na))

    # ---- one update ------------------------------------------------------------------------
    @torch.no_grad()
    def observe(
        self,
        *,
        name: str,
        index: int,
        entry: dict[str, Any],
        g: Tensor,
        grad: Tensor,
        precond: Tensor,
        v_run: Tensor,
        info: StepInfo,
    ) -> None:
        """Record one update of the selected matrix ``name``. ``g``, ``precond`` and ``v_run`` are in
        the oriented frame (``m <= n``); ``grad`` is the gradient as the parameter has it."""
        cfg, dev = self.cfg, g.device
        start = self._tick(dev)
        n = info.step
        obs = entry.setdefault("obs", {})
        nan = torch.full((), float("nan"), dtype=g.dtype, device=dev)

        # ---- the full-momentum reference of the same gradient flow -------------------------------
        stored_ref = obs.get("ref")  # the reference as it was before this update

        def ref_prev() -> Tensor:
            if stored_ref is not None:
                return stored_ref
            dense = self._dense_history(info.pre_mode, info.pre, g)
            return torch.zeros_like(g) if dense is None else dense

        ref_is_run = "ref" not in obs and info.run_mode == "full" and info.pre_mode == "full"
        if ref_is_run:
            v_ref = v_run  # the run's own momentum is the reference
        else:
            v_ref = H.full_v(g, ref_prev(), cfg.beta1)
            obs["ref"] = v_ref
        a = precond * v_ref
        na = torch.linalg.vector_norm(a)

        # ---- the run's own update against the reference ------------------------------------------
        if ref_is_run:  # the run's momentum is the reference: identical, not merely close
            run_cos, run_rel = torch.ones_like(na), torch.zeros_like(na)
        else:
            b_run = precond * v_run
            run_cos = H.cosine(a, b_run)
            run_rel = self._rel(b_run, a, na)
        if info.run_mode == "lowrank":
            run_resid = H.residual(info.run_u, g)
        elif info.run_mode == "full":
            run_resid = torch.zeros_like(na)
        elif info.run_mode == "none":
            run_resid = torch.ones_like(na)
        else:
            run_resid = nan

        # ---- shadows ---------------------------------------------------------------------------
        shadows = obs.setdefault("shadows", {})
        cos, rel, res, res_pre, lost = [], [], [], [], []
        shadow_ms: list[float] = []
        for r in cfg.ranks:
            sh = shadows.get(r)
            pre_res, lost_r, ms = nan, nan, float("nan")
            if info.refresh:
                self._sync(dev)
                t0 = time.perf_counter()
                seed = H.refresh_seed(cfg.seed, index, n // cfg.refresh_interval)
                u_new = H.range_basis(g, r, seed, cfg.oversampling)
                if sh is None:
                    prev = ref_prev()
                    m_new = (
                        torch.zeros(r, g.shape[1], dtype=g.dtype, device=dev)
                        if cfg.shadow_from_zero
                        else H.project_dense(u_new, prev)
                    )
                    lost_r = H.lost_dense_norm(prev, u_new)
                else:
                    m_new = H.transport(sh["M"], sh["U"], u_new)
                    lost_r = H.lost_history_norm(sh["M"], sh["U"], u_new)
                    pre_res = H.residual(sh["U"], g)
                sh = {"U": u_new.contiguous(), "M": m_new.contiguous()}
                shadows[r] = sh
                self._sync(dev)
                ms = (time.perf_counter() - t0) * 1000.0
            elif sh is None:
                raise ObserverError(
                    f"the shadow observer of {name} must start at a refresh step (update {n} is not "
                    f"a multiple of {cfg.refresh_interval}) and be in the checkpoint it resumes from"
                )
            v_r = H.lowrank_v(g, sh["U"], sh["M"], cfg.beta1)
            sh["M"] = H.lowrank_m(sh["U"], v_r)
            b = precond * v_r
            cos.append(H.cosine(a, b))
            rel.append(self._rel(b, a, na))
            res.append(H.residual(sh["U"], g))
            res_pre.append(pre_res)
            lost.append(lost_r)
            shadow_ms.append(ms)

        # ---- gradient features -----------------------------------------------------------------
        sk = self._sketch(grad)(grad)
        prev_sk = obs.get("prev_sketch")
        dsk = nan if prev_sk is None else 1.0 - H.cosine(sk, prev_sk)
        obs["prev_sketch"] = sk
        gnorm = torch.linalg.vector_norm(g)

        row = torch.cat(
            [
                torch.stack(cos),
                torch.stack(rel),
                torch.stack(res),
                torch.stack(res_pre),
                torch.stack(lost),
                torch.stack([gnorm, na, dsk, run_cos, run_rel, run_resid]),
                sk,
            ]
        )
        rows = self._rows.setdefault(name, [])
        while rows and rows[-1][0] >= n:  # a trial step (Runner.shadow) was rolled back
            self._host.pop((name, rows.pop()[0]), None)
        rows.append((n, row))
        self._host[(name, n)] = {
            "shadow_ms": shadow_ms,
            "run_mode": MODE_CODES[info.run_mode],
            "run_rank": info.run_rank,
            "run_ms": info.run_refresh_ms
            if info.refresh and info.run_refresh_ms is not None
            else None,
            "run_lost": info.run_lost,
        }
        self._tock(start, dev)

    # ---- reports -----------------------------------------------------------------------------
    def _collect_cost(self) -> None:
        for item in self._cost:
            if isinstance(item, tuple):
                item[1].synchronize()
                self.cost_seconds += item[0].elapsed_time(item[1]) / 1000.0
            else:
                self.cost_seconds += item
        self._cost = []

    def metrics(self, entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """State bytes of the observer (shadows, reference, previous sketch), the dense CountSketch
        matrices (a fixed workspace) and the time it has cost so far (settled at each flush)."""
        return {
            "ranks": list(self.cfg.ranks),
            "state_bytes": sum(H.entry_bytes(e.get("obs", {})) for e in entries),
            "sketch_matrix_bytes": sum(s.nbytes for s in self._sketches.values()),
            "seconds_settled": self.cost_seconds,
            "rows_buffered": sum(len(r) for r in self._rows.values()),
            "rows_written": self.rows_written,
        }

    @torch.no_grad()
    def flush(self, directory: Any, committed_steps: int, names: Sequence[str]) -> list[str]:
        """Write the buffered rows of updates ``< committed_steps`` to ``directory/observer`` and
        forget every buffered row (rows at or beyond ``committed_steps`` belong to trial steps that
        were rolled back). ``names`` is the matrix order of the arrays."""
        self._collect_cost()
        out: list[str] = []
        if directory is None:  # a rank that does not write: only drop the buffer
            self._rows, self._host = {}, {}
            return out
        per_name: dict[str, list[tuple[int, Tensor]]] = {}
        for name in names:
            per_name[name] = [(s, r) for s, r in self._rows.get(name, []) if s < committed_steps]
        steps = [s for s, _ in per_name[names[0]]] if names else []
        for name in names:
            if [s for s, _ in per_name[name]] != steps:
                raise ObserverError("matrices were recorded at different steps")
        self._rows = {}
        host, self._host = self._host, {}
        if not steps:
            self._write_meta(directory, names, None)
            return out
        R, S = len(self.cfg.ranks), self.cfg.sketch_dim
        stacked = torch.stack(
            [torch.stack([row for _, row in per_name[name]]) for name in names], dim=1
        ).cpu()  # [T, M, F]
        arr = stacked.numpy()
        dt = arr.dtype
        T, M = arr.shape[:2]
        fields: dict[str, np.ndarray] = {"step": np.asarray(steps, dtype=np.int64)}
        for i, key in enumerate(("cos", "relerr", "resid", "resid_pre", "lost")):
            fields[key] = arr[:, :, i * R : (i + 1) * R]
        base = 5 * R
        for i, key in enumerate(("gnorm", "pv_ref", "dsk", "run_cos", "run_relerr", "run_resid")):
            fields[key] = arr[:, :, base + i]
        fields["sketch"] = arr[:, :, base + 6 : base + 6 + S]
        ms = np.full((T, M, R), np.nan, dtype=dt)
        run_mode = np.zeros((T, M), dtype=np.int8)
        run_rank = np.zeros((T, M), dtype=np.int32)
        run_ms = np.full((T, M), np.nan, dtype=dt)
        run_lost = np.full((T, M), np.nan, dtype=dt)
        for j, name in enumerate(names):
            for i, step in enumerate(steps):
                h = host[(name, step)]
                ms[i, j] = h["shadow_ms"]
                run_mode[i, j], run_rank[i, j] = h["run_mode"], h["run_rank"]
                if h["run_ms"] is not None:
                    run_ms[i, j] = h["run_ms"]
                if h["run_lost"] is not None:
                    run_lost[i, j] = h["run_lost"]
        fields.update(
            refresh_ms=ms,
            run_mode=run_mode,
            run_rank=run_rank,
            run_refresh_ms=run_ms,
            run_lost=run_lost,
        )
        folder = Path(directory) / OBSERVER_DIR
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"obs-{steps[0]:06d}-{steps[-1]:06d}.npz"
        np.savez(path, **fields)
        self.rows_written += T
        out.append(str(path))
        self._write_meta(
            directory, names, {"file": path.name, "first": steps[0], "last": steps[-1], "rows": T}
        )
        return out

    def _write_meta(
        self, directory: Any, names: Sequence[str], chunk: dict[str, Any] | None
    ) -> None:
        folder = Path(directory) / OBSERVER_DIR
        folder.mkdir(parents=True, exist_ok=True)
        meta_path = folder / "meta.json"
        chunks: list[dict[str, Any]] = []
        if meta_path.exists():
            chunks = json.loads(meta_path.read_text()).get("chunks", [])
        if chunk is not None:
            chunks = [c for c in chunks if c["file"] != chunk["file"]] + [chunk]
        meta = {
            "version": FORMAT_VERSION,
            "matrices": list(names),
            "shapes": {n: list(self.shapes[n]) for n in names},
            "ranks": list(self.cfg.ranks),
            "sketch_dim": self.cfg.sketch_dim,
            "refresh_interval": self.cfg.refresh_interval,
            "beta1": self.cfg.beta1,
            "oversampling": self.cfg.oversampling,
            "seed": self.cfg.seed,
            "shadow_from_zero": self.cfg.shadow_from_zero,
            "rank_fields": list(RANK_FIELDS),
            "matrix_fields": list(MATRIX_FIELDS),
            "mode_codes": MODE_CODES,
            "chunks": chunks,
            "observer_seconds": self.cost_seconds,
        }
        meta_path.write_text(json.dumps(meta, indent=1))
