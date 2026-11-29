"""Process-group setup for single process / ``torchrun`` / OpenMPI ``mpirun`` (H00 section 6.3).

* single process: no process group at all (``world_size == 1``, every collective is a no-op);
* ``torchrun``: ``RANK / WORLD_SIZE / LOCAL_RANK / MASTER_ADDR / MASTER_PORT``;
* ``mpirun`` (Open MPI): ``OMPI_COMM_WORLD_RANK / _SIZE / _LOCAL_RANK``; ``MASTER_ADDR`` and
  ``MASTER_PORT`` must be given from outside (``mpirun -x MASTER_ADDR=... -x MASTER_PORT=...``,
  see bb-muon ``ops/miyabi_ddp.pbs``).

CPU uses gloo, CUDA uses nccl. Data parallelism is organised by
``init_device_mesh(device_type, (W,), mesh_dim_names=("dp",))``.

Cross-rank decisions go through :func:`decide_on_rank0` (computed on rank 0 and broadcast,
exceptions included; pattern from bb-muon ``train_ddp.on_primary``) or an ``all_reduce`` flag
(:meth:`DistEnv.any_flag`), so that every rank takes the same branch.
"""

from __future__ import annotations

import datetime
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar

import torch
import torch.distributed as dist

T = TypeVar("T")


class RankZeroError(RuntimeError):
    """Raised on every rank when the operation decided on rank 0 failed there."""


@dataclass
class DistEnv:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    launcher: str = "single"  # single | torchrun | mpirun
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    backend: str | None = None
    mesh: Any = None  # DeviceMesh over ("dp",) when world_size > 1
    owns_group: bool = False

    # ---- queries ----------------------------------------------------------------------
    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def device_type(self) -> str:
        return self.device.type

    def describe(self) -> dict[str, Any]:
        return {
            "launcher": self.launcher,
            "rank": self.rank,
            "world_size": self.world_size,
            "local_rank": self.local_rank,
            "device": str(self.device),
            "backend": self.backend,
        }

    # ---- collectives ------------------------------------------------------------------
    def all_reduce(
        self, tensor: torch.Tensor, op: dist.ReduceOp = dist.ReduceOp.SUM
    ) -> torch.Tensor:
        """In-place all-reduce (no-op for a single process). ``tensor`` must live on ``device``."""
        if self.is_distributed:
            dist.all_reduce(tensor, op=op)
        return tensor

    def sum_int(self, value: int) -> int:
        t = torch.tensor([value], dtype=torch.int64, device=self.device)
        return int(self.all_reduce(t).item())

    def sum_floats(self, values: list[float]) -> list[float]:
        t = torch.tensor(values, dtype=torch.float64, device=self.device)
        return [float(x) for x in self.all_reduce(t).tolist()]

    def any_flag(self, flag: bool) -> bool:
        """True on *every* rank iff the flag is set on at least one rank."""
        t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=self.device)
        return bool(self.all_reduce(t, dist.ReduceOp.MAX).item())

    def all_flag(self, flag: bool) -> bool:
        t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=self.device)
        return bool(self.all_reduce(t, dist.ReduceOp.MIN).item())

    def barrier(self) -> None:
        if self.is_distributed:
            dist.barrier()

    def broadcast_object(self, obj: T, src: int = 0) -> T:
        if not self.is_distributed:
            return obj
        box = [obj if self.rank == src else None]
        dist.broadcast_object_list(box, src=src)
        return box[0]  # type: ignore[return-value]

    def all_gather_object(self, obj: Any) -> list[Any]:
        if not self.is_distributed:
            return [obj]
        out: list[Any] = [None] * self.world_size
        dist.all_gather_object(out, obj)
        return out

    def close(self) -> None:
        if self.owns_group and dist.is_initialized():
            dist.destroy_process_group()
        self.owns_group = False
        self.mesh = None


def decide_on_rank0[T](fn: Callable[[], T], env: DistEnv) -> T:
    """Run ``fn`` on rank 0 only and give every rank the same outcome.

    The result (which must be picklable) is broadcast; if ``fn`` raised on rank 0, *all* ranks
    raise :class:`RankZeroError` (rank 0 chains the original exception), so no rank is left
    waiting in a later collective.
    """
    message: list[Any] = [None]
    original: BaseException | None = None
    if env.rank == 0:
        try:
            message[0] = (True, fn())
        except Exception as exc:  # noqa: BLE001 - the failure is the broadcast payload
            original = exc
            message[0] = (False, f"{type(exc).__name__}: {exc}")
    if env.is_distributed:
        dist.broadcast_object_list(message, src=0)
    ok, payload = message[0]
    if not ok:
        raise RankZeroError(payload) from original
    return payload


# ---------------------------------------------------------------------------------------------
# environment detection / initialisation
# ---------------------------------------------------------------------------------------------
def detect_topology(environ: Mapping[str, str]) -> tuple[str, int, int, int]:
    """(launcher, rank, world_size, local_rank) from environment variables."""
    has_ompi = "OMPI_COMM_WORLD_SIZE" in environ
    has_torch = "RANK" in environ and "WORLD_SIZE" in environ
    if has_ompi:
        rank = int(environ["OMPI_COMM_WORLD_RANK"])
        world = int(environ["OMPI_COMM_WORLD_SIZE"])
        local = int(environ.get("OMPI_COMM_WORLD_LOCAL_RANK", "0"))
        if has_torch and (int(environ["RANK"]) != rank or int(environ["WORLD_SIZE"]) != world):
            raise RuntimeError(
                "RANK/WORLD_SIZE disagree with OMPI_COMM_WORLD_RANK/SIZE: refusing to guess"
            )
        return "mpirun", rank, world, local
    if has_torch:
        return (
            "torchrun",
            int(environ["RANK"]),
            int(environ["WORLD_SIZE"]),
            int(environ.get("LOCAL_RANK", "0")),
        )
    return "single", 0, 1, 0


def init_dist(
    device: str | torch.device | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    init_method: str | None = None,
    timeout_s: float = 1800.0,
) -> DistEnv:
    """Initialise from the launcher's environment.

    ``device``: ``None``/``"auto"`` (CUDA when available, else CPU), ``"cpu"`` or ``"cuda"``.
    ``init_method`` overrides the rendezvous (``file://...``); by default ``tcp://MASTER_ADDR:
    MASTER_PORT`` is used and a missing address under ``mpirun`` is an error.
    """
    environ = os.environ if environ is None else environ
    launcher, rank, world, local = detect_topology(environ)
    if not 0 <= rank < world:
        raise RuntimeError(f"rank {rank} outside world of size {world}")

    kind = "auto" if device is None else str(device)
    if kind == "auto":
        kind = "cuda" if torch.cuda.is_available() else "cpu"
    if kind.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
        dev = torch.device("cuda", local % torch.cuda.device_count())
        torch.cuda.set_device(dev)
        backend = "nccl"
    elif kind == "cpu":
        dev = torch.device("cpu")
        backend = "gloo"
    else:
        raise ValueError(f"unknown device {device!r}")

    if world == 1:
        return DistEnv(0, 1, 0, launcher, dev, None, None, False)

    if init_method is None:
        addr, port = environ.get("MASTER_ADDR"), environ.get("MASTER_PORT")
        if not addr or not port:
            raise RuntimeError(
                f"{launcher}: MASTER_ADDR and MASTER_PORT must be set (under mpirun pass them "
                "with -x MASTER_ADDR=... -x MASTER_PORT=...)"
            )
        init_method = f"tcp://{addr}:{port}"
    kwargs: dict[str, Any] = {}
    if dev.type == "cuda":
        kwargs["device_id"] = dev
    dist.init_process_group(
        backend,
        init_method=init_method,
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=timeout_s),
        **kwargs,
    )
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh(dev.type, (world,), mesh_dim_names=("dp",))
    return DistEnv(rank, world, local, launcher, dev, backend, mesh, True)


# ---------------------------------------------------------------------------------------------
# determinism / precision switches (written to the manifest)
# ---------------------------------------------------------------------------------------------
def apply_determinism(enabled: bool) -> dict[str, Any]:
    """Optionally switch to deterministic algorithms. Returns the state for the manifest.

    ``CUBLAS_WORKSPACE_CONFIG`` is read when cuBLAS is first used, so this must run before the
    first CUDA matmul of the process.
    """
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {
        "requested": bool(enabled),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }
