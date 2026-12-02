"""Block derivatives and the projected response used by H06-P1."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.autograd import forward_ad
from torch.nn.attention import SDPBackend, sdpa_kernel

from physopt.models.spec import ModelMode, model_mode
from physopt.runtime.clock import capture_rng, restore_rng
from physopt.runtime.data import MicroBatch
from physopt.runtime.runner import masked_sum, token_nll
from physopt.services.krylov import KrylovResult, krylov


def rows(batch: MicroBatch, indices: list[int]) -> MicroBatch:
    mask = batch.loss_mask[indices]
    return MicroBatch(
        batch.input_ids[indices],
        batch.targets[indices],
        mask,
        [batch.sample_ids[i] for i in indices],
        [batch.domain_ids[i] for i in indices],
        [batch.group_ids[i] for i in indices],
        False,
        int(mask.sum()),
    )


def cosine(left: Tensor, right: Tensor) -> float | None:
    denominator = left.norm() * right.norm()
    if not bool(denominator.isfinite()) or denominator == 0:
        return None
    return float((left.flatten().dot(right.flatten()) / denominator).clamp(-1, 1))


@dataclass
class DerivativeCost:
    h_forwards: int = 0
    h_reverses: int = 0
    h_tokens: int = 0  # valid tokens, each processed once forward and once reverse
    products: int = 0
    ggn_forwards: int = 0
    jvps: int = 0
    vjps: int = 0
    ggn_forward_tokens: int = 0
    ggn_jvp_tokens: int = 0
    ggn_vjp_tokens: int = 0


class BlockDerivatives:
    """Functional FP32 (or test FP64) probes, isolated from train gradients and RNG.

    Only the block is differentiable. The native forward-mode dual gives logits and
    Jv in one forward, and its primal graph supplies the VJP. Chunking probe rows
    bounds memory without changing the token normalization or Lanczos product count.
    """

    def __init__(self, model: nn.Module, block: Tensor):
        self.model = model
        self.block = block.detach().requires_grad_()
        self.parameters = {}
        for name, parameter in model.named_parameters():
            self.parameters[name] = parameter.detach()
            if parameter is block:
                self.block_name = name
        self.buffers = {name: buf.detach().clone() for name, buf in model.named_buffers()}
        self.cost = DerivativeCost()

    def logits(self, block: Tensor, batch: MicroBatch) -> Tensor:
        parameters = {**self.parameters, self.block_name: block}
        return torch.func.functional_call(
            self.model, (parameters, self.buffers), (batch.input_ids,)
        )

    def domain_gradients(self, main: list[MicroBatch]) -> tuple[Tensor, Tensor]:
        device = self.block.device
        rng = capture_rng(device)
        try:
            with (
                model_mode(ModelMode.PROBE),
                torch.enable_grad(),
                torch.autocast(device.type, enabled=False),
            ):
                gradients = []
                for domain in (0, 1):
                    indices = [
                        [i for i, d in enumerate(batch.domain_ids) if d == domain] for batch in main
                    ]
                    batches = [
                        rows(batch, indices_)
                        for batch, indices_ in zip(main, indices, strict=True)
                        if indices_
                    ]
                    tokens = sum(batch.n_tokens for batch in batches)
                    if not tokens:
                        raise ValueError("the main batch needs both domains")
                    gradient = torch.zeros_like(self.block)
                    for batch in batches:
                        logits = self.logits(self.block, batch)
                        loss = masked_sum(token_nll(logits, batch.targets), batch.loss_mask)
                        gradient.add_(torch.autograd.grad(loss / tokens, self.block)[0])
                        self.cost.h_forwards += 1
                        self.cost.h_reverses += 1
                        self.cost.h_tokens += batch.n_tokens
                        del logits, loss
                    gradients.append(gradient.flatten())
                return gradients[0], gradients[1]
        finally:
            restore_rng(rng, device)

    def ggn(self, probe: list[MicroBatch], lam: float) -> Callable[[Tensor], Tensor]:
        # Use global per-domain valid-token means even when a chunk contains only one domain.
        count = [
            sum(int(b.loss_mask[[d == i for d in b.domain_ids]].sum()) for b in probe)
            for i in (0, 1)
        ]
        if min(count) <= 0:
            raise ValueError("the probe needs both domains")
        weights = self.block.new_tensor(
            [weight / n for weight, n in zip((1 - lam, lam), count, strict=True)]
        )
        scales = [
            weights[batch.domain_ids][:, None, None] * batch.loss_mask[:, :, None]
            for batch in probe
        ]
        rng = capture_rng(self.block.device)

        def product(vector: Tensor) -> Tensor:
            self.cost.products += 1
            device = self.block.device
            caller_rng = capture_rng(device)
            try:
                restore_rng(rng, device)
                with (
                    model_mode(ModelMode.PROBE),
                    torch.enable_grad(),
                    torch.autocast(device.type, enabled=False),
                    sdpa_kernel(SDPBackend.MATH),
                ):
                    total = torch.zeros_like(self.block)
                    for batch, scale in zip(probe, scales, strict=True):
                        with forward_ad.dual_level():
                            dual = forward_ad.make_dual(self.block, vector.reshape_as(self.block))
                            logits, jv = forward_ad.unpack_dual(self.logits(dual, batch))
                        self.cost.ggn_forwards += 1
                        self.cost.jvps += 1
                        self.cost.ggn_forward_tokens += batch.n_tokens
                        self.cost.ggn_jvp_tokens += batch.n_tokens
                        with torch.no_grad():
                            p = logits.softmax(dim=-1)
                            curvature_jv = (jv - (p * jv).sum(dim=-1, keepdim=True)) * p * scale
                        del dual, jv, p
                        total.add_(torch.autograd.grad(logits, self.block, curvature_jv)[0])
                        self.cost.vjps += 1
                        self.cost.ggn_vjp_tokens += batch.n_tokens
                        del logits, curvature_jv
                    return total.flatten()
            finally:
                restore_rng(caller_rng, device)

        return product


@dataclass
class Response:
    direction: Tensor | None = None
    basis: Tensor | None = None
    coefficients: Tensor | None = None
    info: dict = field(default_factory=dict)


class NonfiniteProduct(Exception):
    """Numerical breakdown of the operator."""


@torch.no_grad()
def solve_response(
    result: KrylovResult, h: Tensor, damping: float, residual_limit: float
) -> Response:
    basis, projected = result.basis, result.projected
    rank = projected.shape[0]
    info = {"rank": rank, "lanczos_tail_norm": result.tail_norm}
    response = Response(basis=basis, info=info)
    if rank == 0:
        info["disable_reason"] = "empty_basis"
        return response
    if not bool(basis.isfinite().all() and projected.isfinite().all()):
        info["disable_reason"] = "nonfinite_projection"
        return response
    try:
        eig = torch.linalg.eigvalsh(projected)
        mu = damping * max(float(projected.trace()) / rank, 1e-8)
        system = projected + mu * torch.eye(rank, device=h.device, dtype=h.dtype)
        rhs = basis.T @ h
        info.update(eigen_min=float(eig[0]), eigen_max=float(eig[-1]), mu=mu)
        coefficients, status = torch.linalg.solve_ex(system, rhs)
    except torch.linalg.LinAlgError:
        info["disable_reason"] = "solve_failed"
        return response
    if int(status) != 0:
        info["disable_reason"] = "solve_failed"
        return response
    direction = basis @ coefficients
    coefficient_norm = float(coefficients.norm())
    if not (bool(direction.norm().isfinite()) and math.isfinite(coefficient_norm)):
        info["disable_reason"] = "nonfinite_solution"
        return response
    residual = float(
        (system @ coefficients - rhs).norm() / rhs.norm().clamp_min(torch.finfo(h.dtype).tiny)
    )
    info.update(
        residual=residual if math.isfinite(residual) else None, coefficient_norm=coefficient_norm
    )
    if not math.isfinite(residual):
        info["disable_reason"] = "nonfinite_residual"
    elif residual > residual_limit:
        info["disable_reason"] = "residual_above_limit"
    else:
        response.direction = direction
        response.coefficients = coefficients
        info.update(disable_reason=None, cos_response_h=cosine(direction, h))
    return response


def response_for(
    operator: Callable[[Tensor], Tensor],
    h: Tensor,
    rank: int,
    damping: float,
    residual_limit: float,
) -> Response:
    norm = h.norm()
    if not bool(norm.isfinite()):
        return Response(info={"rank": 0, "disable_reason": "nonfinite_h"})
    if norm == 0:
        return Response(info={"rank": 0, "disable_reason": "zero_h"})

    def checked(vector: Tensor) -> Tensor:
        product = operator(vector)
        if not bool(product.norm().isfinite()):
            raise NonfiniteProduct
        return product

    try:
        result = krylov(checked, h, rank, symmetric=True)
    except NonfiniteProduct:
        return Response(info={"rank": 0, "disable_reason": "nonfinite_product"})
    return solve_response(result, h, damping, residual_limit)


def randomized_response(response: Response, generator: torch.Generator) -> tuple[Tensor, dict]:
    a, basis = response.coefficients, response.basis
    assert a is not None and basis is not None and response.direction is not None
    z = torch.randn(a.shape, dtype=a.dtype, generator=generator).to(a.device)
    coeff = (a.norm() / z.norm()) * z
    direction = basis @ coeff
    return direction, {
        "random_coefficient_norm": float(coeff.norm()),
        "cos_response_random": cosine(response.direction, direction),
    }


@torch.no_grad()
def displacement(
    direction: Tensor | None, delta_lam: float, alpha: float, cap: float | None, ema: float
) -> tuple[Tensor | None, float, float, bool]:
    if direction is None or delta_lam == 0 or alpha == 0:
        return None, 0.0, 0.0, False
    delta = direction * (-alpha * delta_lam)
    raw_norm = float(delta.norm())
    limit = cap * ema if cap is not None else raw_norm
    if raw_norm > limit:
        delta.mul_(limit / raw_norm)
        return delta, raw_norm, float(delta.norm()), True
    return delta, raw_norm, raw_norm, False
