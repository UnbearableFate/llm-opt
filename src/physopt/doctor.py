"""``physopt doctor``: record the machine / software environment as JSON.

Every field is either a measured value or ``null`` with a reason under ``unavailable``
(keyed by the dotted field path). Nothing is guessed: a failed probe is never replaced by a
default.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

VENDOR_SUBMODULE = "vendor/muon-moe-routing"
EO_DISTRIBUTION = "emerging-optimizers"
SCHEMA_VERSION = 1


class _Report:
    """Nested dict of probed values plus a flat ``dotted.path -> reason`` map for failed probes."""

    def __init__(self) -> None:
        self.data: dict[str, Any] = {"schema_version": SCHEMA_VERSION}
        self.unavailable: dict[str, str] = {}

    def put(self, path: str, probe: Callable[[], Any]) -> Any:
        """Run ``probe``; store its value, or ``None`` and the failure reason at ``path``."""
        try:
            value = probe()
        except Exception as exc:  # noqa: BLE001 - any probe failure becomes a recorded reason
            value = None
            self.unavailable[path] = f"{type(exc).__name__}: {exc}"
        node = self.data
        *parents, leaf = path.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
        return value


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} exited {out.returncode}: {out.stderr.strip()}")
    return out.stdout.strip()


def _repo_root() -> Path:
    """The git work tree this code runs from (the editable install lives inside it)."""
    here = Path(__file__).resolve().parent
    return Path(_run(["git", "rev-parse", "--show-toplevel"], cwd=here))


def _mem_total_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemTotal not found in /proc/meminfo")


def _cpu_cores() -> dict[str, int | None]:
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {"logical": os.cpu_count(), "usable": usable}


def _eo_source() -> dict[str, Any]:
    """EO version and install origin, read from the installed ``direct_url.json``."""
    dist = metadata.distribution(EO_DISTRIBUTION)
    raw = dist.read_text("direct_url.json")
    if raw is None:
        raise FileNotFoundError("direct_url.json missing: not a direct-URL (git) install")
    direct = json.loads(raw)
    vcs = direct.get("vcs_info", {})
    commit = vcs.get("commit_id")
    if commit is None:
        raise KeyError(f"direct_url.json has no vcs_info.commit_id: {direct}")
    return {
        "version": dist.version,
        "url": direct.get("url"),
        "vcs": vcs.get("vcs"),
        "requested_revision": vcs.get("requested_revision"),
        "commit": commit,
    }


def _nccl_version() -> str:
    import torch

    version = torch.cuda.nccl.version()
    return ".".join(map(str, version)) if isinstance(version, tuple) else str(version)


def _gpus() -> list[dict[str, Any]]:
    import torch

    return [
        {
            "index": i,
            "name": (p := torch.cuda.get_device_properties(i)).name,
            "total_memory_bytes": p.total_memory,
            "compute_capability": f"{p.major}.{p.minor}",
        }
        for i in range(torch.cuda.device_count())
    ]


def _driver_version() -> str:
    versions = sorted(
        set(
            _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines()
        )
    )
    if not versions:
        raise RuntimeError("nvidia-smi listed no GPU")
    return ",".join(versions)


def _dist_backends() -> dict[str, bool]:
    import torch.distributed as dist

    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available in this torch build")
    return {
        "gloo": dist.is_gloo_available(),
        "nccl": dist.is_nccl_available(),
        "mpi": dist.is_mpi_available(),
    }


def _vendor_head(root: Path) -> str:
    """HEAD of the vendor submodule checkout (never the parent repo's HEAD)."""
    sub = (root / VENDOR_SUBMODULE).resolve()
    if not sub.is_dir():
        raise FileNotFoundError(f"{sub} does not exist")
    if Path(_run(["git", "rev-parse", "--show-toplevel"], cwd=sub)).resolve() != sub:
        raise RuntimeError(f"{sub} is not a checked-out git work tree (submodule not initialised)")
    return _run(["git", "rev-parse", "HEAD"], cwd=sub)


def _git_dirty(root: Path) -> bool:
    return bool(_run(["git", "status", "--porcelain"], cwd=root))


def collect() -> dict[str, Any]:
    """Probe the environment. Returns the report dict (with an ``unavailable`` reason map)."""
    r = _Report()
    r.put("hostname", socket.gethostname)
    r.put("cpu.arch", platform.machine)
    r.put("cpu.cores", _cpu_cores)
    r.put("memory_total_bytes", _mem_total_bytes)
    r.put("python", platform.python_version)

    r.put("torch.version", lambda: __import__("torch").__version__)
    r.put("torch.cuda_version", lambda: __import__("torch").version.cuda)
    r.put("torch.cuda_available", lambda: __import__("torch").cuda.is_available())
    r.put("torch.cudnn_version", lambda: __import__("torch").backends.cudnn.version())
    r.put("torch.nccl_version", _nccl_version)
    r.put("torch.distributed_backends", _dist_backends)
    r.put("gpu.driver_version", _driver_version)
    r.put("gpu.devices", _gpus)

    r.put("emerging_optimizers", _eo_source)

    root = r.put("repo.root", lambda: str(_repo_root()))
    if root is None:
        for path in ("repo.commit", "repo.dirty", "repo.vendor_head"):
            r.put(path, _unavailable("repo root not found"))
    else:
        r.put("repo.commit", lambda: _run(["git", "rev-parse", "HEAD"], cwd=Path(root)))
        r.put("repo.dirty", lambda: _git_dirty(Path(root)))
        r.put("repo.vendor_head", lambda: _vendor_head(Path(root)))

    for pkg in ("transformers", "datasets", "tokenizers"):
        r.put(f"packages.{pkg}", lambda pkg=pkg: metadata.version(pkg))

    r.data["unavailable"] = r.unavailable
    return r.data


def _unavailable(reason: str) -> Callable[[], Any]:
    def probe() -> Any:
        raise RuntimeError(reason)

    return probe


def write_report(out: str | os.PathLike[str]) -> dict[str, Any]:
    report = collect()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
