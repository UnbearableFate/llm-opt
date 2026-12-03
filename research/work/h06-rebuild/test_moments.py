import random

import numpy as np
import pytest
import torch

from physopt.experiments.h06_rebuild import PLANS, Usage, configuration
from physopt.experiments.h06_rebuild_moments import (
    M,
    V,
    adam_optimizer,
    calibrate,
    check_intervention,
    describe,
    install,
    snapshot,
)
from physopt.models.spec import ModelAdapter
from physopt.optim.composite import CompositeOptimizer, SubOptimizer
from physopt.runtime.data import Sample
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner, RunnerConfig

# Two microbatches, with different numbers of valid targets in the two domains.
SAMPLES = {
    0: ([7, 8], [1, 0], [1, 0], 0),
    1: ([5, 4], [0, 1], [1, 1], 1),
    2: ([8, 1], [0, 1], [1, 0], 0),
    3: ([7, 3], [1, 1], [1, 1], 1),
    4: ([3, 2], [1, 0], [1, 0], 0),
    5: ([4, 9], [0, 0], [1, 1], 1),
}
OBSERVED = [(1, [0, 1]), (2, [2, 3])]


class Source:
    sequence_length = 2

    def __init__(self):
        self.pos = 4

    def next_global_batch(self):
        ids = [self.pos, self.pos + 1]
        self.pos += 2
        return ids

    def get(self, sample_id):
        x, y, mask, domain = SAMPLES[sample_id]
        return Sample(x, y, mask, domain, domain, sample_id)

    def state_dict(self):
        return {"position": self.pos}


class BinaryModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.23, dtype=torch.float64))
        self.bias = torch.nn.Parameter(torch.tensor(-0.7, dtype=torch.float64))
        self.register_buffer("offset", torch.tensor(0.16, dtype=torch.float64))

    def forward(self, input_ids, use_cache):
        # Exercise all host RNGs without introducing variance into the known answer.
        random.random()
        np.random.random()
        torch.rand(())
        score = input_ids * self.weight + self.bias + self.offset
        return torch.stack((torch.zeros_like(score), score), dim=-1)


def runner():
    model = BinaryModel()
    model.eval()
    adapter = ModelAdapter(model)
    env = DistEnv(device=torch.device("cpu"))
    adam = torch.optim.AdamW(model.parameters(), betas=(0.9, 0.95), weight_decay=0.2)
    composite = CompositeOptimizer(
        [SubOptimizer("adamw_torch", "adamw", adam, {})],
        env,
        param_names={id(p): n for n, p in adapter.named_parameters()},
    )
    live = Runner(
        adapter,
        Source(),
        RunnerConfig(
            betas=(0.9, 0.95),
            weight_decay=0.2,
            microbatch_size=1,
            clip_norm=1,
            clip_policy="global",
            domain_loss_weights=(0.5, 0.5),
        ),
        env,
        optimizer=composite,
    )
    live.clock.successful_steps = 5
    live.clock.committed_main_tokens = 15
    for p in model.parameters():
        adam.state[p] = {
            "step": torch.tensor(5.0),
            M: torch.full_like(p, 0.21),
            V: torch.full_like(p, 0.33),
        }
    return live


def analytic_gradient(ids):
    parts = []
    for sample in ids:
        x, y, mask, _ = SAMPLES[sample]
        dx = []
        for token, target, valid in zip(x, y, mask, strict=True):
            if valid:
                logit = 0.23 * token - 0.7 + 0.16
                error = 1 / (1 + np.exp(-logit)) - target
                dx.append(np.array([token, 1.0]) * error)
        parts.append(np.mean(dx, axis=0))
    return 0.5 * (parts[0] + parts[1])


def test_frozen_gradient_window_matches_independent_closed_form():
    live = runner()
    parent = snapshot(live)
    traces = []
    per_batch = []
    charges = []
    gradients = [analytic_gradient(ids) for _, ids in OBSERVED]

    def observe(step, result):
        assert step == OBSERVED[len(traces)][0]
        grad = gradients[len(traces)]
        clip = min(1.0, 1 / (np.linalg.norm(grad) + 1e-6))
        assert result.domain_tokens == (1, 2)
        assert result.microbatches == 2
        assert result.clip_coef == pytest.approx(clip, abs=1e-14)
        traces.append(clip)
        per_batch.append([float(p.grad) for p in live.adapter.params])

    moments = calibrate(live, OBSERVED, observe, lambda: charges.append(1))
    assert min(traces) < 1 and len(charges) == 2
    clipped = np.asarray(gradients) * np.array(traces)[:, None]
    np.testing.assert_allclose(per_batch, clipped, rtol=0, atol=1e-14)
    for key, beta, values in ((M, 0.9, clipped), (V, 0.95, clipped**2)):
        # Independent normalized geometric weighting of the two individually clipped
        # batch gradients, then convert to the existing 5-step AdamW bias convention.
        expected = (beta * values[0] + values[1]) / (1 + beta) * (1 - beta**5)
        np.testing.assert_allclose(
            [float(moments[n][key]) for n in ("weight", "bias")],
            expected,
            rtol=0,
            atol=1e-14,
        )
    assert snapshot(live) == parent
    assert all(p.grad is None for p in live.adapter.params)

    m_only = runner()
    m_parent = snapshot(m_only)
    install(m_only, moments, "m")
    m_state = snapshot(m_only)
    check_intervention(m_parent, m_state, describe(moments), "m")
    install(live, moments, "mv")
    mv_state = snapshot(live)
    check_intervention(parent, mv_state, describe(moments), "mv")
    adam = adam_optimizer(live)
    for n, p in live.adapter.named_parameters():
        assert m_state["adam"][n][M] == mv_state["adam"][n][M]
        assert m_state["adam"][n][V] == parent["adam"][n][V]
        assert adam.state[p]["step"].item() == 5
    assert live.train_step().sample_ids == [4, 5]
    assert all(adam.state[p]["step"].item() == 6 for p in live.adapter.params)


def test_failed_calibration_leaves_cursor_rng_moments_and_gradients_intact():
    live = runner()
    before = snapshot(live)

    def fail(step, result):
        raise ValueError("fixture failure")

    with pytest.raises(ValueError, match="fixture failure"):
        calibrate(live, OBSERVED, fail, lambda: None)
    assert snapshot(live) == before
    assert all(p.grad is None for p in live.adapter.params)


def test_calibration_rejects_a_forward_that_mutates_model_buffers():
    live = runner()
    model = live.adapter.model

    def mutate(*args):
        model.offset.add_(1)

    model.register_forward_hook(mutate)
    with pytest.raises(ValueError, match="parameter or buffer changed"):
        calibrate(live, OBSERVED, lambda *args: None, lambda: None)
    assert all(p.grad is None for p in live.adapter.params)


def test_resource_envelopes_are_independent():
    smoke, formal = configuration("smoke-l4"), configuration("formal")
    assert smoke["calibration_steps"] == [32, 33] and smoke["continuation_scores"] == [1]
    assert formal["calibration_steps"] == [1398, 1525] and formal["absolute_adam_step"] == 7628
    assert formal["continuation_scores"] == [32, 256]
    usage = Usage(PLANS["smoke-l4"])
    for key in usage.limits:
        usage.charge(key, 65536)
        with pytest.raises(ValueError, match=key):
            usage.charge(key, 1)
