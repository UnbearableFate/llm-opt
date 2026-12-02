"""Reader of the shadow observer's per-run arrays and the 128-step window table (H08-P1 labels).

``load_observer(run_dirs)`` concatenates the ``observer/obs-FIRST-LAST.npz`` chunks of one or more run
directories (a prefix run and the runs resumed from its checkpoints) into arrays indexed by update.
Where two directories cover the same update the later directory wins (a resumed run replaces what the
interrupted one wrote after the checkpoint). A gap is an error.

``window_table`` gives, per (matrix, shadow rank, decision point ``t0``): the features known at ``t0``
and the label inputs of the window ``[t0, t0 + window)``. Decision points are
``t0 ≡ 0 (mod interval)`` from ``first`` (512) on, with a full window after them. Features (P0 form,
``research/work/T-0039/plan.md``):

``e_now``     projection residual of the shadow at update ``t0 - 1`` (the basis in use then);
``e_4``       mean of ``e_now`` over ``t0, t0 - 128, t0 - 256, t0 - 384``;
``dsk``       mean CountSketch direction change ``1 - cos(c_t, c_{t-1})`` over ``[t0 - 128, t0)``;
``log2rho``   ``log2(r / m)``, ``m`` the smaller side of the matrix (512 for ``down_proj``);
``gnorm``     ``‖G‖_F`` at ``t0 - 1``.

Label inputs: ``cos_w`` and ``rel_w`` are the window means of the shadow's cosine and relative error.
The failure threshold is not fixed here; ``threshold`` adds ``fail = cos_w < threshold`` when given.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from physopt.optim.h08_observer import FORMAT_VERSION, OBSERVER_DIR

FIRST = 512
INTERVAL = 128
WINDOW = 128


class WindowError(ValueError):
    pass


@dataclass
class Observation:
    steps: np.ndarray  # [T] consecutive update indices
    matrices: list[str]
    ranks: list[int]
    shapes: dict[str, list[int]]
    refresh_interval: int
    fields: dict[str, np.ndarray] = field(
        default_factory=dict
    )  # per-rank [T, M, R], per-matrix [T, M]

    def __len__(self) -> int:
        return len(self.steps)


def load_observer(run_dirs: Sequence[str | Path]) -> Observation:
    meta: dict[str, Any] | None = None
    rows: dict[int, tuple[int, int]] = {}  # step -> (chunk index, row)
    chunks: list[dict[str, np.ndarray]] = []
    for d in run_dirs:
        folder = Path(d) / OBSERVER_DIR
        path = folder / "meta.json"
        if not path.is_file():
            raise WindowError(f"{folder} has no meta.json: the run wrote no observer rows")
        m = json.loads(path.read_text())
        if m.get("version") != FORMAT_VERSION:
            raise WindowError(f"{path}: observer format {m.get('version')} is not {FORMAT_VERSION}")
        key = {k: m[k] for k in ("matrices", "ranks", "refresh_interval", "sketch_dim", "seed")}
        if meta is None:
            meta = m
        elif key != {k: meta[k] for k in key}:
            raise WindowError(
                f"{folder}: matrices / ranks / refresh interval / seed differ from the first run"
            )
        for c in sorted(m["chunks"], key=lambda c: c["first"]):
            with np.load(folder / c["file"]) as z:
                data = {k: z[k] for k in z.files}
            chunks.append(data)
            for i, step in enumerate(data["step"].tolist()):
                rows[step] = (len(chunks) - 1, i)
    if meta is None or not rows:
        raise WindowError("no observer rows found")
    steps = np.array(sorted(rows), dtype=np.int64)
    if len(steps) > 1 and not np.all(np.diff(steps) == 1):
        gaps = steps[1:][np.diff(steps) != 1][:3].tolist()
        raise WindowError(f"observer rows are not contiguous (gap before update(s) {gaps})")
    names = [k for k in chunks[0] if k != "step"]
    fields = {
        k: np.stack([chunks[rows[int(s)][0]][k][rows[int(s)][1]] for s in steps]) for k in names
    }
    return Observation(
        steps,
        list(meta["matrices"]),
        [int(r) for r in meta["ranks"]],
        {k: list(v) for k, v in meta["shapes"].items()},
        int(meta["refresh_interval"]),
        fields,
    )


def decision_points(
    obs: Observation, *, first: int = FIRST, interval: int = INTERVAL, window: int = WINDOW
) -> np.ndarray:
    """Decision updates ``t0`` (multiples of ``interval``, ``>= first``) with ``e_4`` history behind them
    and a full label window after them, all inside the recorded range."""
    lo = int(obs.steps[0]) + (interval * 3 + 1)  # residual at t0 - 1 - 3 * interval must exist
    hi = int(obs.steps[-1]) + 1 - window  # t0 + window - 1 <= last recorded update
    start = max(first, lo)
    start += (-start) % interval
    return np.arange(start, hi + 1, interval, dtype=np.int64)


def window_table(
    obs: Observation,
    *,
    first: int = FIRST,
    interval: int = INTERVAL,
    window: int = WINDOW,
    threshold: float | None = None,
) -> dict[str, np.ndarray]:
    """One row per (matrix, shadow rank, decision point), rows ordered matrix, rank, ``t0``."""
    t0s = decision_points(obs, first=first, interval=interval, window=window)
    if len(t0s) == 0:
        raise WindowError("the recorded range holds no complete decision window")
    f = obs.fields
    off = int(obs.steps[0])
    cols: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "matrix",
            "rank",
            "t0",
            "e_now",
            "e_4",
            "dsk",
            "log2rho",
            "gnorm",
            "cos_w",
            "rel_w",
        )
    }
    for j, name in enumerate(obs.matrices):
        small = min(obs.shapes[name])
        for k, rank in enumerate(obs.ranks):
            res = f["resid"][:, j, k]
            e_now = res[t0s - 1 - off]
            e_4 = np.mean([res[t0s - 1 - i * interval - off] for i in range(4)], axis=0)
            dsk = np.array([np.mean(f["dsk"][t - interval - off : t - off, j]) for t in t0s])
            cos_w = np.array([np.mean(f["cos"][t - off : t + window - off, j, k]) for t in t0s])
            rel_w = np.array([np.mean(f["relerr"][t - off : t + window - off, j, k]) for t in t0s])
            n = len(t0s)
            for key, value in (
                ("matrix", np.full(n, j, dtype=np.int32)),
                ("rank", np.full(n, rank, dtype=np.int32)),
                ("t0", t0s),
                ("e_now", e_now),
                ("e_4", e_4),
                ("dsk", dsk),
                ("log2rho", np.full(n, np.log2(rank / small))),
                ("gnorm", f["gnorm"][t0s - 1 - off, j]),
                ("cos_w", cos_w),
                ("rel_w", rel_w),
            ):
                cols[key].append(value)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    if threshold is not None:
        out["fail"] = (out["cos_w"] < threshold).astype(np.int8)
    return out
