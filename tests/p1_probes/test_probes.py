import copy
import random

import numpy as np
import pytest
import torch
from torch import nn

from physopt.models.dense import build_dense
from physopt.models.spec import ModelAdapter, ModelMode, current_mode, model_mode
from physopt.runtime.clock import capture_rng, rng_digests
from physopt.runtime.data import MicroBatch, SyntheticSource
from physopt.runtime.dist import init_dist
from physopt.runtime.runner import Runner, RunnerConfig
from physopt.services.krylov import krylov
from physopt.services.probes import ProbeRunner


def batch(xs, mask):
    tokens = torch.tensor([xs])
    return MicroBatch(
        tokens, torch.zeros_like(tokens), torch.tensor([mask]), [], [], [], False, sum(mask)
    )


def squared_loss(logits, mb):
    return (logits.square() * mb.loss_mask).sum() / 2


class QuadraticLogits(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.7, dtype=torch.float64))
        self.alias = self.weight
        self.offset = nn.Parameter(torch.tensor(-0.1, dtype=torch.float64))
        self.scale = nn.Parameter(torch.tensor(1.1, dtype=torch.float64))
        self.unused = nn.Parameter(torch.tensor(0.3, dtype=torch.float64))

    def forward(self, input_ids, use_cache=False):
        return self.scale * input_ids * (self.alias * self.weight + self.offset * input_ids)


def test_selected_full_hessian_and_gradient_match_explicit_reference():
    model = QuadraticLogits()
    probe = ProbeRunner(ModelAdapter(model))
    batches = [batch([4, 2, 3], [0, 1, 0]), batch([1, 5, 3], [1, 1, 0])]
    names = ["offset", "unused", "weight"]
    x = torch.tensor([2.0, 1.0, 5.0], dtype=model.weight.dtype)
    theta = torch.stack([model.offset, model.unused, model.weight]).detach().requires_grad_()

    def outputs(z):
        return model.scale.detach() * x * (z[2].square() + z[0] * x)

    def objective(z):
        return outputs(z).square().mean() / 2

    H = torch.autograd.functional.hessian(objective, theta)
    J = torch.autograd.functional.jacobian(outputs, theta)
    assert not torch.allclose(H, J.mT @ J / x.numel())
    g = torch.autograd.grad(objective(theta), theta)[0]
    torch.testing.assert_close(probe.gradient(names, batches, loss_sum=squared_loss), g)
    with probe.loss_hessian(names, batches, loss_sum=squared_loss) as hvp:
        eye = torch.eye(3, dtype=H.dtype)
        torch.testing.assert_close(torch.column_stack([hvp(e) for e in eye]), H)
        before = hvp(eye[0])
        # A later main-parameter version does not affect an operator already in use.
        with torch.no_grad():
            model.weight.add_(1)
        torch.testing.assert_close(hvp(eye[0]), before, atol=0, rtol=0)
        assert not before.requires_grad
    with pytest.raises(RuntimeError, match="closed"):
        hvp(eye[0])
    assert probe.cost.probes == 2
    assert probe.cost.forward_passes == 4 and probe.cost.forward_tokens == 6
    assert probe.cost.gradient_passes == 2
    assert probe.cost.hvp_passes == probe.cost.matvecs == 5
    assert probe.cost.wall_s > 0


class StochasticLogits(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.8))
        self.register_buffer("calls", torch.zeros((), dtype=torch.int64))
        self.cache = []

    def forward(self, input_ids, use_cache=False):
        assert current_mode() is ModelMode.PROBE and self.training
        self.cache.append(input_ids.numel())
        self.calls += 1
        return self.weight * (
            torch.rand_like(input_ids, dtype=torch.float32) + random.random() + np.random.rand()
        )


def test_private_rng_and_state_restore_after_failed_probe():
    model = StochasticLogits()
    probe = ProbeRunner(ModelAdapter(model), seed=70)
    model.weight.grad = torch.tensor(2.0)
    initial = probe.state_dict()
    batches = [batch([1, 2], [1, 1])]
    names = ["weight"]

    def fail(*_):
        raise ValueError("failed after stochastic forward")

    with model_mode(ModelMode.TRAIN):
        rng = rng_digests(capture_rng())
        with pytest.raises(ValueError, match="failed after stochastic forward"):
            probe.gradient(names, batches, loss_sum=fail)
        assert probe.cost.forward_passes == 1 and probe.cost.gradient_passes == 0
        assert rng_digests(capture_rng()) == rng
        actual = probe.gradient(names, batches, loss_sum=squared_loss)
        checkpoint = probe.state_dict()
        next_value = probe.gradient(names, batches, loss_sum=squared_loss)
        resumed = ProbeRunner(ModelAdapter(model), seed=722)
        resumed.load_state_dict(checkpoint)
        assert torch.equal(resumed.gradient(names, batches, loss_sum=squared_loss), next_value)
        assert resumed.cost.gradient_passes == probe.cost.gradient_passes
        assert rng_digests(capture_rng()) == rng
        assert current_mode() is ModelMode.TRAIN

    clean = ProbeRunner(ModelAdapter(model))
    clean.load_state_dict(initial)
    first = clean.gradient(names, batches, loss_sum=squared_loss)
    assert not torch.equal(actual, first)
    assert torch.equal(clean.gradient(names, batches, loss_sum=squared_loss), actual)
    assert model.cache == [] and model.calls == 0 and model.training
    assert model.weight.grad == 2

    with probe.loss_hessian(names, batches, loss_sum=lambda logits, mb: logits.sum()) as op:
        assert op(torch.ones(1)).item() == 0  # linear objective: no second reverse sweep
    assert probe.cost.matvecs == 1 and probe.cost.hvp_passes == 0
    with pytest.raises(ValueError, match="positive global"):
        probe.gradient(names, [])


def test_dense_tiny_selected_block_inside_post_backward_hook():
    def make_runner():
        source = SyntheticSource(
            vocab_size=512,
            sequence_length=8,
            global_batch_sequences=2,
            num_sequences=16,
            seed=4,
        )
        return Runner(build_dense("tiny", seed=3), source, RunnerConfig(microbatch_size=1))

    active = make_runner()
    control = make_runner()
    assert active.train_step().accepted and control.train_step().accepted
    probe = ProbeRunner(active.adapter, env=active.env)
    selected = next(s.name for s in active.adapter.specs if s.layer == 1 and s.role == "mlp_down")

    def check_at_main_gradient(runner, ctx):
        assert len(runner.optimizer.state) > 0
        rng = rng_digests(capture_rng())
        clock = runner.clock.as_dict()
        cursor = copy.deepcopy(runner.source.state_dict())
        buffers = [(b, b._version, b.detach().clone()) for _, b in runner.adapter.named_buffers()]
        grads = [p.grad for p in runner.adapter.params]
        versions = [(p._version, p.grad._version) for p in runner.adapter.params]
        h = runner.adapter.parameter(selected).grad.flatten()

        # Deliberately retain one graph across a short sequence of expensive products.
        with probe.loss_hessian([selected], ctx.microbatches[:1]) as op:
            result = krylov(op, h, rank=3)
        assert result.matvecs == probe.cost.matvecs == probe.cost.hvp_passes == 3
        assert probe.cost.forward_passes == probe.cost.gradient_passes == 1
        assert probe.cost.forward_tokens == ctx.microbatches[0].n_tokens
        assert result.projected.norm().isfinite() and result.projected.norm() > 0
        assert runner.clock.as_dict() == clock and runner.source.state_dict() == cursor
        assert rng_digests(capture_rng()) == rng
        for p, grad, version in zip(runner.adapter.params, grads, versions, strict=True):
            assert p.grad is grad and (p._version, grad._version) == version
        for buffer, version, saved in buffers:
            assert buffer._version == version and torch.equal(buffer, saved)

    active.add_post_backward_hook(check_at_main_gradient)
    assert active.train_step().accepted and control.train_step().accepted
    assert active.clock.as_dict() == control.clock.as_dict()
    assert active.cost.forward_tokens == control.cost.forward_tokens
    for p, q in zip(active.adapter.params, control.adapter.params, strict=True):
        assert torch.equal(p, q)
        for key, value in active.optimizer.state[p].items():
            assert torch.equal(value, control.optimizer.state[q][key])


def _check_distributed(rank, rendezvous):
    env = init_dist(
        "cpu",
        environ={"RANK": str(rank), "WORLD_SIZE": "2", "LOCAL_RANK": str(rank)},
        init_method=f"file://{rendezvous}",
        timeout_s=30,
    )
    try:
        adapter = ModelAdapter(QuadraticLogits())
        # The main model participates in DDP, but the oracle uses the raw adapter.
        ddp = nn.parallel.DistributedDataParallel(adapter.logits_module(), device_mesh=env.mesh)
        probe = ProbeRunner(adapter, env=env)
        solo = ProbeRunner(adapter, env=type(env)())
        global_batches = [batch([1, 2], [0, 1]), batch([1, 3], [1, 1])]
        names = ["weight", "offset"]
        direction = torch.tensor([0.3, 0.1], dtype=torch.float64)
        for local in ([global_batches[rank]], global_batches if rank == 0 else []):
            want = solo.gradient(names, global_batches, loss_sum=squared_loss)
            got = probe.gradient(names, local, loss_sum=squared_loss)
            torch.testing.assert_close(got, want)
            with (
                solo.loss_hessian(names, global_batches, loss_sum=squared_loss) as correct,
                probe.loss_hessian(names, local, loss_sum=squared_loss) as op,
            ):
                torch.testing.assert_close(op(direction), correct(direction))
        assert probe.cost.hvp_passes == (2 if rank == 0 else 1)
        assert probe.cost.matvecs == 2
        assert probe.cost.all_reduces == 14

        # If rank 0 fails before reducing the gradient, rank 1 should raise as well.
        def failure(logits, mb):
            if rank == 0:
                raise ValueError("local probe failure")
            return squared_loss(logits, mb)

        expected = ValueError if rank == 0 else RuntimeError
        with pytest.raises(expected, match="probe fail"):
            probe.gradient(names, [global_batches[rank]], loss_sum=failure)
        torch.testing.assert_close(
            probe.gradient(names, global_batches[rank : rank + 1], loss_sum=squared_loss), want
        )
        assert all(p.grad is None for p in ddp.parameters())
    finally:
        env.close()


def test_probe_reduces_uneven_global_token_sums_and_empty_rank(tmp_path):
    torch.multiprocessing.spawn(_check_distributed, args=(tmp_path / "rendezvous",), nprocs=2)
