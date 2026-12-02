"""RunLedger: append-only JSONL of every run (H00 section 3.2 / 7.2).

Path: ``$PHYSOPT_LEDGER`` if set, else ``$PHYSOPT_RUNS_ROOT/ledger.jsonl``; the default runs root is
``/home/yu/workspace/llm-opt-runs`` (outside git). A run writes a ``start`` record and, when it ends,
an ``end`` record with the same ``run_id`` (a start without an end is a crashed run). GPU seconds are
``cards in use x actual seconds``.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path
from typing import Any

DEFAULT_RUNS_ROOT = "/home/yu/workspace/llm-opt-runs"


def runs_root() -> Path:
    return Path(os.environ.get("PHYSOPT_RUNS_ROOT", DEFAULT_RUNS_ROOT))


def default_ledger_path() -> Path:
    env = os.environ.get("PHYSOPT_LEDGER")
    return Path(env) if env else runs_root() / "ledger.jsonl"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def platform_name(device_type: str) -> str:
    """``L4`` / ``GH200`` / the raw device name for CUDA, ``cpu`` otherwise."""
    if device_type != "cuda":
        return "cpu"
    import torch

    name = torch.cuda.get_device_name(0)
    for label in ("GH200", "L4"):
        if label in name:
            return label
    return name


class RunLedger:
    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path) if path else default_ledger_path()

    def append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, sort_keys=True) + "\n"
        with open(self.path, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]

    def runs(self) -> dict[str, dict[str, Any]]:
        """run_id -> merged start/end records."""
        out: dict[str, dict[str, Any]] = {}
        for rec in self.read():
            out.setdefault(rec["run_id"], {}).update(rec)
        return out

    def start(self, **fields: Any) -> None:
        self.append({"event": "start", "started_utc": utc_now(), **fields})

    def end(self, run_id: str, **fields: Any) -> None:
        self.append({"event": "end", "run_id": run_id, "ended_utc": utc_now(), **fields})
