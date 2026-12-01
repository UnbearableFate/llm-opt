"""Functional derivatives on replicated model blocks at a frozen parameter version."""

from __future__ import annotations

import copy
import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.parallel import DistributedDataParallel

from physopt.models.spec import ModelAdapter, ModelMode, model_mode
from physopt.runtime.clock import Timer, capture_rng, restore_rng
from physopt.runtime.data import MicroBatch
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import masked_sum, token_nll

LossSum = Callable[[Tensor, MicroBatch], Tensor]


def _token_loss_sum(logits: Tensor, batch: MicroBatch) -> Tensor:
    return masked_sum(token_nll(logits, batch.targets), batch.loss_mask)


@dataclass
class ProbeCost:
    """Cumulative local work, including failed probes. `asdict` gives ledger-ready values."""

    probes: int = 0
    forward_passes: int = 0
    forward_tokens: int = 0
    gradient_passes: int = 0  # first reverse sweeps over the local loss sum
    hvp_passes: int = 0  # second reverse sweeps; zero for a disconnected or constant gradient
    matvecs: int = 0  # requested products, including products with an identically zero block
    all_reduces: int = 0
    wall_s: float = 0.0


class ProbeRunner:
    """Read-only probes on an unwrapped ModelAdapter using already materialised microbatches.

    The private module copy contains the current parameter, buffer and module-local Python
    state. It preserves training flags and enters ModelMode.PROBE. Model extensions and loss
    callbacks must respect probe mode and keep side effects local to the copied module. Use
    synchronously at a training step boundary or in the post-backward hook. Selected blocks
    have one FP32 or FP64 dtype, and inputs and model live on the process device.

    With DDP, pass the Runner's DistEnv. All ranks must call with the same selection, loss
    definition, and directions, in the same order. Local batch sizes may differ. The operand
    and output are replicated, ordered by canonical parameter name as supplied by the caller,
    with each parameter flattened in logical row-major order.
    """

    def __init__(self, adapter: ModelAdapter, *, env: DistEnv | None = None, seed: int = 0):
        self.adapter = adapter
        device = adapter.params[0].device
        if env is None and torch.distributed.is_initialized():
            raise ValueError("pass the Runner's DistEnv when using a distributed process group")
        self.env = env if env is not None else DistEnv(device=device)
        if self.env.device != device:
            raise ValueError("the probe device must match the model device")
        self.cost = ProbeCost()
        self._rng = {
            "python": random.Random(seed).getstate(),
            "numpy": np.random.RandomState(seed % 2**32).get_state(),
            "torch_cpu": torch.Generator().manual_seed(seed).get_state(),
            "torch_cuda": (
                torch.Generator(device=device).manual_seed(seed).get_state()
                if device.type == "cuda"
                else None
            ),
        }

    def state_dict(self) -> dict[str, Any]:
        return {"rng": copy.deepcopy(self._rng), "cost": asdict(self.cost)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a rank-private probe checkpoint on the same device type."""
        rng = copy.deepcopy(state["rng"])
        if (rng["torch_cuda"] is not None) != (self.env.device.type == "cuda"):
            raise ValueError("probe RNG checkpoint uses a different device type")
        cost = ProbeCost(**state["cost"])
        self._rng = rng
        self.cost = cost

    @contextmanager
    def _compute(self) -> Iterator[None]:
        device = self.env.device
        timer = Timer(device)
        main_rng = capture_rng(device)
        try:
            restore_rng(self._rng, device)
            # Math SDPA supports the double backward used by the full Hessian.
            with (
                model_mode(ModelMode.PROBE),
                torch.enable_grad(),
                torch.autocast(device_type=device.type, enabled=False),
                sdpa_kernel(SDPBackend.MATH),
            ):
                yield
        finally:
            try:
                self._rng = capture_rng(device)
            finally:
                restore_rng(main_rng, device)
            self.cost.wall_s += timer.lap()

    @contextmanager
    def _check_ranks(self) -> Iterator[None]:
        error = None
        try:
            yield
        except Exception as exc:  # noqa: BLE001 - notify peers before anyone reduces derivatives
            error = exc
        if self.env.is_distributed:
            self.cost.all_reduces += 1
            if self.env.any_flag(error is not None) and error is None:
                raise RuntimeError("probe failed on another rank")
        if error is not None:
            raise error

    def _reduce(self, flat: Tensor) -> Tensor:
        self.cost.all_reduces += int(self.env.is_distributed)
        return self.env.all_reduce(flat.detach())

    @staticmethod
    def _flatten(values: Sequence[Tensor | None], leaves: Sequence[Tensor]) -> Tensor:
        return torch.cat(
            [
                (torch.zeros_like(leaf) if value is None else value).reshape(-1)
                for value, leaf in zip(values, leaves, strict=True)
            ]
        )

    def _differentiate(
        self,
        names: Sequence[str],
        batches: Sequence[MicroBatch],
        loss_sum: LossSum,
        *,
        create_graph: bool,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        self.cost.probes += 1
        self.cost.all_reduces += int(self.env.is_distributed)
        tokens = self.env.sum_int(sum(batch.n_tokens for batch in batches))
        if tokens <= 0:
            raise ValueError("a probe needs positive global valid-token count")

        with self._check_ranks():
            if not names or len(set(names)) != len(names):
                raise ValueError("choose a nonempty sequence of unique canonical names")
            selected = [self.adapter.parameter(name) for name in names]
            dtype = selected[0].dtype
            if dtype not in (torch.float32, torch.float64) or any(
                p.dtype != dtype or p.device != self.env.device for p in selected
            ):
                raise ValueError(
                    "selected parameters must share a float32/float64 dtype and device"
                )
            raw = self.adapter.logits_module()
            if isinstance(raw, DistributedDataParallel):
                raise TypeError("pass an unwrapped ModelAdapter")
            paths = {id(p): name for name, p in raw.named_parameters()}
            snapshot = copy.deepcopy(raw).requires_grad_(False)
            parameters = dict(snapshot.named_parameters())
            leaves_by_path = {
                paths[id(p)]: parameters[paths[id(p)]].detach().requires_grad_() for p in selected
            }
            leaves = tuple(leaves_by_path.values())
            total = None
            for batch in batches:
                batch = batch.to(self.env.device)
                self.cost.forward_passes += 1
                self.cost.forward_tokens += batch.n_tokens
                logits = torch.func.functional_call(snapshot, leaves_by_path, (batch.input_ids,))
                value = loss_sum(logits, batch)
                if value.ndim != 0:
                    raise ValueError("loss_sum must return a scalar sum over the valid tokens")
                total = value if total is None else total + value

            gradients = (None,) * len(leaves)
            if total is not None and total.requires_grad:
                self.cost.gradient_passes += 1
                gradients = torch.autograd.grad(
                    total / tokens, leaves, create_graph=create_graph, allow_unused=True
                )
            flat = self._flatten(gradients, leaves)
        return flat, leaves

    def gradient(
        self,
        names: Sequence[str],
        batches: Sequence[MicroBatch],
        *,
        loss_sum: LossSum = _token_loss_sum,
    ) -> Tensor:
        """Return the selected gradient of global summed loss divided by valid token count."""
        with self._compute():
            flat, _ = self._differentiate(names, batches, loss_sum, create_graph=False)
            return self._reduce(flat)

    @contextmanager
    def loss_hessian(
        self,
        names: Sequence[str],
        batches: Sequence[MicroBatch],
        *,
        loss_sum: LossSum = _token_loss_sum,
    ) -> Iterator[Callable[[Tensor], Tensor]]:
        """Yield a fixed, reusable full loss-Hessian block operator for the supplied batches.

        The graph is held for the duration of the context. Keep the probe window small.
        This includes model second derivatives. H06's GGN requires a separate Jᵀ H_loss J
        operator, which can use the same `krylov` entry point.
        """
        with self._compute():
            flat, leaves = self._differentiate(names, batches, loss_sum, create_graph=True)

        def matvec(direction: Tensor) -> Tensor:
            if flat is None:
                raise RuntimeError("the Hessian probe context has closed")
            with self._compute():
                with self._check_ranks():
                    if (direction.shape, direction.dtype, direction.device) != (
                        flat.shape,
                        flat.dtype,
                        flat.device,
                    ):
                        raise ValueError("direction must match the flattened selected parameters")
                    self.cost.matvecs += 1
                    product = torch.zeros_like(flat)
                    if flat.requires_grad:
                        self.cost.hvp_passes += 1
                        second = torch.autograd.grad(
                            flat,
                            leaves,
                            grad_outputs=direction.detach(),
                            retain_graph=True,
                            allow_unused=True,
                        )
                        product = self._flatten(second, leaves)
                return self._reduce(product)

        try:
            yield matvec
        finally:
            flat, leaves = None, ()
