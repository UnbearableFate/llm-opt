"""Flat parameter layout and the de-decayed displacement of one real optimizer step.

Parameter order. A flat vector holds every *unique* trainable parameter of the model adapter
(``ModelAdapter.named_parameters()`` order: Hugging Face module registration order, the tied
embedding / LM head once, under its first name), each parameter flattened row-major. For
Dense42M ``D = 41,689,600``. Vectors are stored in the parameters' own dtype (FP32 for every
real run; FP64 only in tests that need a tight reference).

De-decayed displacement. With ``theta_n`` the parameters before a real step and ``theta_{n+1}``
after it, ::

    d_n = theta_{n+1} - (1 - eta_n * wd_g) * theta_n

per parameter, where ``eta_n`` is the learning rate the optimizer group used in that step and
``wd_g`` the weight decay of the parameter's group (0 for no-decay groups). The decayed state is
computed exactly as ``torch.optim.AdamW`` does it (``param.mul_(1 - lr * weight_decay)`` in the
parameter dtype), so for AdamW ``d_n`` is the ``-eta_n * m_hat / (sqrt(v_hat) + eps)`` term up
to the rounding of ``theta_{n+1}`` itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from physopt.runtime.runner import Runner, StepResult


@dataclass(frozen=True)
class ParamSlot:
    name: str
    shape: tuple[int, ...]
    offset: int
    numel: int


class ParamLayout:
    """Order, offsets and group hyper-parameters of the flat parameter vector."""

    def __init__(self, runner: Runner) -> None:
        adapter = runner.adapter
        self.params: list[torch.nn.Parameter] = list(adapter.params)
        dtypes = {p.dtype for p in self.params}
        devices = {p.device for p in self.params}
        if len(dtypes) != 1 or len(devices) != 1:
            raise ValueError("the layout needs one dtype and one device for all parameters")
        self.dtype: torch.dtype = dtypes.pop()
        self.device: torch.device = devices.pop()
        slots, offset = [], 0
        for name, p in adapter.named_parameters():
            slots.append(ParamSlot(name, tuple(p.shape), offset, p.numel()))
            offset += p.numel()
        self.slots = slots
        self.size = offset
        self._group_of = {id(p): g for g in runner.optimizer.param_groups for p in g["params"]}
        if set(self._group_of) != {id(p) for p in self.params}:
            raise ValueError("optimizer groups and adapter parameters differ")
        scales = {float(g.get("lr_scale", 1.0)) for g in runner.optimizer.param_groups}
        if scales != {1.0}:
            raise ValueError(
                f"d_n / eta_n is defined for one learning rate; lr_scale values are {scales}"
            )

    # ---- identity ----------------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "dtype": str(self.dtype),
            "order": "ModelAdapter.named_parameters(), each parameter flattened row-major",
            "parameters": [
                {"name": s.name, "shape": list(s.shape), "offset": s.offset} for s in self.slots
            ],
        }

    # ---- flat vectors ------------------------------------------------------------------------
    def empty(self, *, device: torch.device | str | None = None) -> torch.Tensor:
        return torch.empty(self.size, dtype=self.dtype, device=device or self.device)

    @torch.no_grad()
    def read(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """Copy the parameters into a flat vector (``out`` or a new one)."""
        out = self.empty() if out is None else out
        for slot, p in zip(self.slots, self.params, strict=True):
            out[slot.offset : slot.offset + slot.numel].copy_(p.detach().reshape(-1))
        return out

    @torch.no_grad()
    def write(self, flat: torch.Tensor) -> None:
        """Overwrite the parameters in place from a flat vector."""
        for slot, p in zip(self.slots, self.params, strict=True):
            p.detach().copy_(flat[slot.offset : slot.offset + slot.numel].reshape(p.shape))

    # ---- group hyper-parameters --------------------------------------------------------------
    def decay_scalars(self) -> list[tuple[float, float]]:
        """``(lr, weight_decay)`` of each parameter's optimizer group, as the last step used."""
        out = []
        for p in self.params:
            g = self._group_of[id(p)]
            out.append((float(g["lr"]), float(g.get("weight_decay", 0.0))))
        return out

    @torch.no_grad()
    def decay_in_place(self, flat: torch.Tensor, scalars: list[tuple[float, float]]) -> None:
        """``flat <- (1 - lr * wd) * flat`` per parameter, with AdamW's own arithmetic."""
        for slot, (lr, wd) in zip(self.slots, scalars, strict=True):
            if wd != 0.0:
                flat[slot.offset : slot.offset + slot.numel].mul_(1 - lr * wd)

    def adam_state(self, runner: Runner, key: str) -> list[torch.Tensor]:
        """The optimizer's per-parameter state tensor ``key`` (``exp_avg`` / ``exp_avg_sq``)."""
        parts = getattr(runner.optimizer, "parts", None)
        optimizers = [part.opt for part in parts] if parts else [runner.optimizer]
        out = []
        for p in self.params:
            for opt in optimizers:
                state = opt.state.get(p)
                if state and key in state:
                    out.append(state[key])
                    break
            else:
                raise KeyError(f"no optimizer state {key!r} for a parameter")
        return out


@dataclass
class Displacement:
    """The result of one observed real step. Buffers are reused by the next step."""

    result: StepResult
    lr: float
    theta_before: torch.Tensor  # theta_n (flat)
    decayed: torch.Tensor  # (1 - eta_n wd_g) theta_n
    d: torch.Tensor  # theta_{n+1} - decayed  (the de-decayed displacement)


class DisplacementTap:
    """Run real steps through ``Runner.train_step`` and expose ``d_n`` without changing them.

    One step costs two parameter copies and one flat subtraction; the step itself is the
    Runner's, untouched.
    """

    def __init__(self, runner: Runner, layout: ParamLayout | None = None) -> None:
        self.runner = runner
        self.layout = layout or ParamLayout(runner)
        self._before = self.layout.empty()
        self._decayed = self.layout.empty()
        self._d = self.layout.empty()

    @property
    def buffers(self) -> tuple[torch.Tensor, ...]:
        return (self._before, self._decayed, self._d)

    def step(self) -> Displacement | StepResult:
        """One real step. Returns the :class:`Displacement`, or the bare rejected ``StepResult``.

        The step itself runs with gradients enabled, as the Runner needs; only the parameter
        copies and the displacement arithmetic are outside autograd."""
        layout, runner = self.layout, self.runner
        with torch.no_grad():
            layout.read(self._before)
        result = runner.train_step()
        if not result.accepted:
            return result
        with torch.no_grad():
            scalars = layout.decay_scalars()
            lr = float(result.lr)
            if any(abs(group_lr - lr) > 0 for group_lr, _ in scalars):
                raise ValueError("optimizer group learning rates differ from the schedule's")
            self._decayed.copy_(self._before)
            layout.decay_in_place(self._decayed, scalars)
            layout.read(self._d)
            self._d.sub_(self._decayed)
        return Displacement(result, lr, self._before, self._decayed, self._d)
