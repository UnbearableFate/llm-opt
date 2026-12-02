import math

import pytest
import torch
from torch import nn

from physopt.experiments.h06_p1_control import (
    BlockDerivatives,
    displacement,
    randomized_response,
    response_for,
    solve_response,
)
from physopt.experiments.h06_p1_runner import ForkSchedule, ForkSpec, match_units
from physopt.experiments.runspec import CONFIGS_DIR
from physopt.runtime.clock import capture_rng, rng_digests
from physopt.runtime.data import Sample, collate
from physopt.runtime.runner import masked_sum, token_nll
from physopt.services.krylov import KrylovResult


def test_paths_and_lr():
    for arm, ramp in (("fast", range(1373, 1679)), ("slow", range(610, 2442))):
        fork = ForkSpec.load(CONFIGS_DIR / "h06_p1" / f"{arm}.yaml")
        assert all(
            math.isclose(fork.lam(t) + fork.lam(fork.steps + 1 - t), 1.0)
            for t in range(1, fork.steps + 1)
        )
        assert [t for t in range(1, fork.steps + 1) if fork.delta(t)] == list(ramp)
    fast = ForkSpec.load(CONFIGS_DIR / "h06_p1" / "fast.yaml")
    assert fast.refresh_steps() == {1 + 32 * k for k in range(42, 53)}
    assert fast.ramp_end() == 1679
    schedule = ForkSchedule(3e-4, 1000, 0.05, 0.1, 2048)
    assert schedule.lr(2048) == 0
    assert schedule.lr(2073) == pytest.approx(1.5e-4)
    assert schedule.lr(2098) == pytest.approx(3e-4)
    assert schedule.lr(2573) == pytest.approx(1.65e-4)
    assert schedule.lr(3048) == pytest.approx(3e-5)


def test_displacement_and_match_units():
    direction = torch.tensor([3.0, 4.0])
    assert displacement(direction, 0, 1, None, 1) == (None, 0.0, 0.0, False)
    change, raw, final, clipped = displacement(direction, 0.2, 0.5, None, 1)
    torch.testing.assert_close(change, torch.tensor([-0.3, -0.4]))
    assert raw == final == 0.5 and not clipped
    change, raw, final, clipped = displacement(direction, 0.2, 0.5, 0.3, 1)
    assert clipped and final == pytest.approx(0.3) and raw == 0.5
    torch.testing.assert_close(change, torch.tensor([-0.18, -0.24]))
    assert match_units(8, 16384, 4096) == 12
    assert match_units(2, 7, 3) == 5


class NonlinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(5, 2, dtype=torch.float64)
        self.block = nn.Linear(2, 2, bias=False, dtype=torch.float64)
        self.head = nn.Linear(2, 5, bias=False, dtype=torch.float64)

    def forward(self, x):
        return self.head(self.block(self.emb(x)).tanh())


def model_and_batches():
    torch.manual_seed(19)
    model = NonlinearModel()
    samples = [
        Sample([0, 1, 2], [1, 2, 3], [1, 0, 1], 0, 0, 11),
        Sample([4, 3, 1], [3, 1, 2], [1, 1, 1], 1, 0, 51),
        Sample([1, 2, 3], [2, 3, 4], [1, 0, 0], 0, 0, 19),
    ]
    return model, [collate(samples[:2], 3), collate(samples[2:], 3)]


def test_domain_gradients_and_ggn_agree_with_explicit_calculations():
    model, batches = model_and_batches()
    parameter = model.block.weight
    parameter.grad = torch.full_like(parameter, 17)
    rng = rng_digests(capture_rng())
    derivatives = BlockDerivatives(model, parameter)
    result = derivatives.domain_gradients(batches)
    for domain, actual in enumerate(result):
        n, loss = 0, 0
        for b in batches:
            mask = b.loss_mask * torch.tensor([d == domain for d in b.domain_ids])[:, None]
            loss += masked_sum(token_nll(model(b.input_ids), b.targets), mask)
            n += int(mask.sum())
        expected = torch.autograd.grad(loss / n, parameter)[0].flatten()
        torch.testing.assert_close(actual, expected)
    assert torch.equal(parameter.grad, torch.full_like(parameter, 17))
    assert rng_digests(capture_rng()) == rng
    assert derivatives.cost.h_tokens == 6

    lam = 0.31
    explicit = parameter.new_zeros(parameter.numel(), parameter.numel())
    for b in batches:

        def logits(w, input_ids=b.input_ids):
            return torch.func.functional_call(model, {"block.weight": w}, (input_ids,))

        j = torch.func.jacrev(logits)(parameter).flatten(-2).detach()
        p = logits(parameter).softmax(-1).detach()
        h = torch.diag_embed(p) - p[..., :, None] * p[..., None, :]
        row = parameter.new_tensor([(1 - lam) / 3 if d == 0 else lam / 3 for d in b.domain_ids])
        explicit += torch.einsum("blvi,blvw,blwj,bl,b->ij", j, h, j, b.loss_mask.to(j.dtype), row)
    vec = parameter.new_tensor([1.0, -2, 1.5, 0.25])
    operator = derivatives.ggn(batches, lam)
    torch.testing.assert_close(operator(vec), explicit @ vec, atol=1e-14, rtol=1e-12)
    assert derivatives.cost.products == 1
    assert derivatives.cost.ggn_forwards == derivatives.cost.jvps == derivatives.cost.vjps == 2
    assert (
        derivatives.cost.ggn_forward_tokens
        == derivatives.cost.ggn_jvp_tokens
        == derivatives.cost.ggn_vjp_tokens
        == 6
    )
    assert torch.equal(parameter.grad, torch.full_like(parameter, 17))
    assert rng_digests(capture_rng()) == rng


def test_krylov_solve_and_randomized_response():
    h = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float64)
    values = h.new_tensor([0.5, 1, 2])
    response = response_for(lambda v: values * v, h, 3, 0.1, 1e-3)
    assert response.info["disable_reason"] is None
    u = response.basis
    torch.testing.assert_close(u.T @ u, torch.eye(3, dtype=h.dtype))
    torch.testing.assert_close(u[:, 0], h / h.norm())
    projected = u.T @ (values[:, None] * u)
    torch.testing.assert_close(projected, projected.T)
    mu = 0.1 * float(values.mean())
    assert response.info["mu"] == pytest.approx(mu)
    torch.testing.assert_close(response.direction, h / (values + mu))
    g = torch.Generator().manual_seed(7)
    rand, report = randomized_response(response, g)
    assert rand.norm() == pytest.approx(float(response.direction.norm()))
    assert report["random_coefficient_norm"] == pytest.approx(response.info["coefficient_norm"])
    torch.testing.assert_close(u @ (u.T @ rand), rand)


@pytest.mark.parametrize(
    "h,product,rank,reason",
    [
        ([0.0], 1.0, 1, "zero_h"),
        ([float("nan")], 1.0, 1, "nonfinite_h"),
        ([1.0], float("inf"), 1, "nonfinite_product"),
        ([1.0], 1.0, 0, "empty_basis"),
    ],
)
def test_lanczos_disables_invalid_responses(h, product, rank, reason):
    response = response_for(lambda v: v * product, torch.tensor(h), rank, 0.1, 1e-3)
    assert response.info["disable_reason"] == reason
    assert response.direction is None


@pytest.mark.parametrize(
    "projection,damping,reason",
    [([[float("nan")]], 1.0, "nonfinite_projection"), ([[-1.0]], 1e8, "solve_failed")],
)
def test_solve_disables_invalid_projections(projection, damping, reason):
    result = KrylovResult(torch.ones(1, 1), torch.tensor(projection), 1, 0.0)
    response = solve_response(result, torch.ones(1), damping, 1e-3)
    assert response.info["disable_reason"] == reason
    assert response.direction is None


@pytest.mark.parametrize(
    "coeff,reason",
    [(0.0, "residual_above_limit"), (float("inf"), "nonfinite_solution")],
)
def test_solve_checks_solution_even_with_success_status(monkeypatch, coeff, reason):
    monkeypatch.setattr(
        torch.linalg,
        "solve_ex",
        lambda *_: (torch.tensor([coeff]), torch.tensor(0)),
    )
    result = KrylovResult(torch.ones(1, 1), torch.ones(1, 1), 1, 0.0)
    response = solve_response(result, torch.ones(1), 0.1, 1e-3)
    assert response.info["disable_reason"] == reason
