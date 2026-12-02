"""Per-sequence NLL and parameter JVPs for the dense R1 model."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import torch
from torch.func import functional_call, jvp, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel

from physopt.models.spec import ModelAdapter
from physopt.runtime.runner import token_nll


@dataclass(frozen=True)
class SequenceBatch:
    input_ids: torch.Tensor
    targets: torch.Tensor
    loss_mask: torch.Tensor
    sample_ids: torch.Tensor


@dataclass(frozen=True)
class Projection:
    sample_ids: torch.Tensor
    loss_mask: torch.Tensor
    effective_tokens: torch.Tensor
    mean_nll: torch.Tensor
    derivatives: torch.Tensor  # [sequence, direction], in input order
    seconds: dict[str, float]


def parameter_layout(adapter: ModelAdapter) -> list[dict[str, Any]]:
    """Canonical row-major flat layout, one span per unique Parameter."""
    return [
        {
            "name": spec.name,
            "shape": list(param.shape),
            "dtype": str(param.dtype),
            "aliases": list(spec.aliases),
        }
        for spec, param in zip(adapter.specs, adapter.params, strict=True)
    ]


def sequence_nll(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    # Only the already-shifted target NLL is masked. Attention still sees the packed inputs.
    losses = token_nll(logits, torch.where(valid, targets, 0))
    return torch.where(valid, losses, 0).sum(dim=1) / valid.sum(dim=1)


class SequenceJVP:
    """Snapshot a dense model and evaluate true parameter forward AD.

    Use from a single caller at a time. functional_call temporarily substitutes the
    snapshot into the supplied eval module and restores its original attributes.
    """

    def __init__(
        self, adapter: ModelAdapter, *, bf16: bool = False, batch_directions: bool = False
    ) -> None:
        if any(module.training for module in adapter.model.modules()):
            raise ValueError("the dense model must be in eval mode")
        if adapter.model.config._attn_implementation != "sdpa":
            raise ValueError("the dense model must use SDPA")
        if torch.is_inference_mode_enabled():
            raise RuntimeError("inference_mode disables forward AD")
        self.module = adapter.model
        self.device = adapter.params[0].device
        self.dtype = adapter.params[0].dtype
        if any(p.dtype != self.dtype or p.device != self.device for p in adapter.params):
            raise ValueError("flat directions require one parameter dtype and device")
        self.bf16 = bf16
        self.batch_directions = batch_directions
        self._layout = parameter_layout(adapter)
        self._params = {n: p.detach().clone() for n, p in adapter.named_parameters()}
        self._buffers = {n: b.detach().clone() for n, b in adapter.named_buffers()}
        self._names = tuple(self._params)
        self._shapes = tuple(p.shape for p in self._params.values())
        self._widths = tuple(p.numel() for p in self._params.values())
        self.width = sum(self._widths)

    @property
    def layout(self) -> list[dict[str, Any]]:
        return [{**p, "shape": p["shape"][:], "aliases": p["aliases"][:]} for p in self._layout]

    def validate_layout(self, layout: list[dict[str, Any]]) -> None:
        if layout != self._layout:
            raise ValueError(
                "direction layout must match ordered parameter names, shapes, dtypes and aliases"
            )

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _stage_batch(self, batch: SequenceBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y, mask, ids = batch.input_ids, batch.targets, batch.loss_mask, batch.sample_ids
        if x.ndim != 2 or not x.numel() or y.shape != x.shape or mask.shape != x.shape:
            raise ValueError(
                "inputs, targets and mask must have the same nonempty [sequence, token] shape"
            )
        if ids.shape != (x.shape[0],) or any(t.dtype != torch.int64 for t in (x, y, ids)):
            raise ValueError("inputs, targets and per-sequence sample IDs must be int64")
        valid = mask.eq(1)
        if not ((mask.eq(0) | valid).all() and valid.any(dim=1).all()):
            raise ValueError("loss mask must be binary with at least one valid target per sequence")
        vocab = self.module.config.vocab_size
        if not (((x >= 0) & (x < vocab)).all() and (((y >= 0) & (y < vocab)) | ~valid).all()):
            raise ValueError("an input or valid target is outside the model vocabulary")
        return x.to(self.device), y.to(self.device), valid.to(self.device)

    def _stage_directions(self, directions: torch.Tensor) -> torch.Tensor:
        if directions.ndim != 2 or directions.shape[0] == 0 or directions.shape[1] != self.width:
            raise ValueError(f"expected a nonempty [direction, {self.width}] tangent matrix")
        if directions.dtype != self.dtype:
            raise ValueError(f"direction dtype must be {self.dtype}, got {directions.dtype}")
        staged = directions.detach().to(self.device).contiguous()
        if not torch.isfinite(staged).all():
            raise FloatingPointError("nonfinite parameter tangent")
        return staged

    def _unflatten(self, row: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            name: span.reshape(shape)
            for name, span, shape in zip(
                self._names, row.split(self._widths), self._shapes, strict=True
            )
        }

    def _logits(self, params: Mapping[str, torch.Tensor], inputs: torch.Tensor) -> torch.Tensor:
        return functional_call(
            self.module,
            (params, self._buffers),
            (),
            {"input_ids": inputs, "use_cache": False},
            strict=True,
        ).logits

    def _autocast(self, *, cache_enabled: bool = False):
        return torch.autocast(
            self.device.type,
            dtype=torch.bfloat16,
            enabled=self.bf16,
            cache_enabled=cache_enabled,
        )

    @torch.no_grad()
    def project_chunk(
        self, batch: SequenceBatch, directions: torch.Tensor, *, layout: list[dict[str, Any]]
    ) -> Projection:
        """Project one matrix of directions and return CPU tensors and synchronized timings."""
        if torch.is_inference_mode_enabled():
            raise RuntimeError("inference_mode disables forward AD")
        self.validate_layout(layout)
        self.synchronize()
        start = perf_counter()
        x, targets, valid = self._stage_batch(batch)
        directions = self._stage_directions(directions)
        self.synchronize()
        staged = perf_counter()

        def loss(params):
            return sequence_nll(self._logits(params, x), targets, valid)

        def one_direction(row):
            return jvp(loss, (self._params,), (self._unflatten(row),), strict=True)

        with sdpa_kernel(SDPBackend.MATH), self._autocast():
            if self.batch_directions and len(directions) > 1:
                primal, tangent = vmap(one_direction)(directions)
                means, values = primal.T, tangent.T.contiguous()
            else:
                primals, derivatives = zip(*(one_direction(row) for row in directions))
                means = torch.stack(primals, dim=1)
                values = torch.stack(derivatives, dim=1)
        self.synchronize()
        computed = perf_counter()

        values, means = values.cpu(), means.cpu()
        if not (torch.isfinite(values).all() and torch.isfinite(means).all()):
            raise FloatingPointError("nonfinite sequence NLL or directional derivative")
        ids, mask = batch.sample_ids.detach().cpu().clone(), valid.cpu().clone()
        counts = mask.sum(dim=1)
        return Projection(
            ids,
            mask,
            counts,
            means[:, 0].contiguous(),
            values,
            {
                "staging": staged - start,
                "jvp": computed - staged,
                "return": perf_counter() - computed,
            },
        )

    def project(
        self, batch: SequenceBatch, chunks: Iterable[torch.Tensor], *, layout: list[dict[str, Any]]
    ) -> Iterator[Projection]:
        """Consume ordered tangent chunks lazily, preserving sequence and direction order."""
        self.validate_layout(layout)
        for chunk in chunks:
            yield self.project_chunk(batch, chunk, layout=layout)

    @torch.no_grad()
    def compare_to_sdpa(self, batch: SequenceBatch, row: torch.Tensor) -> dict[str, Any]:
        """Compare a dual primal and a standalone math primal with ordinary R1 SDPA."""
        if torch.is_inference_mode_enabled():
            raise RuntimeError("inference_mode disables forward AD")
        x, targets, valid = self._stage_batch(batch)
        (row,) = self._stage_directions(row.unsqueeze(0))

        def logits(params):
            return self._logits(params, x)

        with self._autocast(cache_enabled=True):
            ordinary = logits(self._params)
        with sdpa_kernel(SDPBackend.MATH), self._autocast():
            self.synchronize()
            start = perf_counter()
            plain = logits(self._params)
            self.synchronize()
            primal_seconds = perf_counter() - start
            dual, _ = jvp(logits, (self._params,), (self._unflatten(row),), strict=True)
        expected_nll = sequence_nll(ordinary, targets, valid)
        result = {
            "standalone_math_logits_seconds": primal_seconds,
            "logits_dtype": str(ordinary.dtype),
        }
        for name, got in (("standalone_math", plain), ("dual_math", dual)):
            dtype = torch.promote_types(ordinary.dtype, torch.float32)
            diff = got.to(dtype) - ordinary.to(dtype)
            nll_diff = sequence_nll(got, targets, valid) - expected_nll
            if not (torch.isfinite(diff).all() and torch.isfinite(nll_diff).all()):
                raise FloatingPointError(f"nonfinite {name} comparison")
            result[name] = {
                "logits_max_abs": diff.abs().max().item(),
                "logits_rms": diff.square().mean().sqrt().item(),
                "sequence_nll_max_abs": nll_diff.abs().max().item(),
            }
        return result
