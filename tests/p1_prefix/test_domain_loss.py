import math

import pytest
import torch
from torch import nn

from physopt.models.spec import ModelAdapter
from physopt.runtime.data import Sample
from physopt.runtime.runner import Runner, RunnerConfig


class BinaryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_odds = nn.Parameter(torch.tensor(math.log(3), dtype=torch.float64))

    def forward(self, input_ids, use_cache=False):
        scores = torch.stack((self.log_odds, torch.zeros_like(self.log_odds)))
        return scores.expand(*input_ids.shape, 2)


class MaskedBatch:
    sequence_length = 3

    def __init__(self, empty_code=False):
        # Two sequences per domain but three valid A tokens and four valid B tokens.
        rows = [(0, [0, 1, 1], 1), (1, [0, 1, 0], 2), (0, [0, 1, 0], 2), (1, [1, 1, 0], 2)]
        self.samples = {}
        for i, (domain, targets, valid) in enumerate(rows):
            if empty_code and domain == 1:
                valid = 0
            self.samples[i] = Sample(
                torch.zeros(3, dtype=torch.long),
                torch.tensor(targets),
                torch.arange(3) < valid,
                domain,
                i,
                i,
            )

    def next_global_batch(self):
        return list(self.samples)

    def get(self, sample_id):
        return self.samples[sample_id]


@pytest.mark.parametrize("weighted", [False, True])
def test_gradient_matches_hand_calculation_across_microbatches(weighted):
    model = BinaryModel()
    kwargs = {"domain_loss_weights": (0.8, 0.2)} if weighted else {}
    runner = Runner(
        ModelAdapter(model),
        MaskedBatch(),
        RunnerConfig(microbatch_size=1, clip_norm=None, **kwargs),
    )
    grads = []
    runner.add_post_backward_hook(lambda _runner, _ctx: grads.append(model.log_odds.grad.item()))
    step = runner.train_step()
    a = -(2 * math.log(0.75) + math.log(0.25)) / 3
    b = -(math.log(0.75) + 3 * math.log(0.25)) / 4
    assert step.accepted and step.n_tokens == 7
    if weighted:
        assert grads == pytest.approx([0.8 * (0.75 - 2 / 3) + 0.2 * (0.75 - 1 / 4)])
        assert step.loss == pytest.approx(0.8 * a + 0.2 * b)
        assert step.domain_tokens == (3, 4)
        assert step.domain_mean_nll == pytest.approx((a, b))
    else:
        assert grads == pytest.approx([0.75 - 3 / 7])
        assert step.loss == pytest.approx((3 * a + 4 * b) / 7)
        assert step.domain_tokens == ()


def test_zero_valid_tokens_in_one_domain_cannot_commit():
    model = BinaryModel()
    runner = Runner(
        ModelAdapter(model),
        MaskedBatch(empty_code=True),
        RunnerConfig(domain_loss_weights=(0.8, 0.2)),
    )
    step = runner.train_step()
    assert not step.accepted and step.reason == "missing_domain_tokens"
    assert step.domain_tokens == (3, 0)
    assert runner.clock.consumed_tokens == 3
    assert runner.clock.committed_main_tokens == 0
    assert runner.cost.backward_passes == 0
    assert not runner.optimizer.state
