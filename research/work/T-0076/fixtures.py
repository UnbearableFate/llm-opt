"""Two CPU fixtures for the S0 audit. No model or tokens from the R1 run are loaded."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import pairwise
import math

import numpy as np
import torch
from torch import nn

from audit import ARMS, DEV_FINGERPRINT, require, retention, validate_eval
from physopt.experiments.h07_p1.layout import Displacement, DisplacementTap
from physopt.models.spec import ModelAdapter
from physopt.runtime.data import Sample
from physopt.runtime.runner import Runner, RunnerConfig

COEFFICIENTS = (0.0, 0.5, 1.0)
HISTORY = 4


@dataclass(frozen=True)
class LegacyRow:
    step: int
    group: str
    basis_version: int
    x_pre: np.ndarray
    proposal_u: np.ndarray
    log_m_rms: float


def causal_features(rows):
    """Align old rows to post-update decision time and return features with four real updates."""
    history = deque(maxlen=HISTORY)
    features = {}
    previous = None
    for row, next_row in pairwise(rows):
        key = (row.group, row.basis_version)
        if previous != (key, row.step - 1):
            history.clear()
        history.append(row.proposal_u)
        previous = (key, row.step)
        if (next_row.group, next_row.basis_version, next_row.step) != (*key, row.step + 1):
            history.clear()
            continue
        if len(history) == HISTORY:
            features[row.group, row.step] = np.concatenate(
                (next_row.x_pre, [row.log_m_rms], np.asarray(history).ravel())
            )
    return features


def toy_replay(group, future_delta=0.0, switch_basis=False):
    """Independent toy trajectory with nonzero decay and an optional change after update 4."""
    theta = np.array([1.0, -2.0, 0.3])
    m = np.zeros_like(theta)
    basis = np.eye(3)[:, :2]
    rows, post = [], {}
    for step in range(1, 22):
        if switch_basis and step == 9:
            basis = np.eye(3)[:, 1:]
        version = int(switch_basis and step >= 9)
        change = future_delta if step >= 5 else 0.0
        gradient = np.array([(-1) ** step, step + change, 0.3])
        m = 0.8 * m + 0.2 * gradient
        eta = 0.1
        proposal = -eta * m
        rows.append(LegacyRow(step, group, version, basis.T @ theta, basis.T @ proposal / eta,
                              math.log(float(np.linalg.norm(m) / np.sqrt(m.size)))))
        theta = 0.97 * theta + proposal
        post[step] = theta.copy()
    # An independent toy probe value, available only after the 16 following updates.
    score = float(np.linalg.norm(post[4 + 16] - np.array([2.0, 1.0, -0.5])) ** 2)
    return rows, post, score


def fit_scaler(features, fit_groups):
    fit = np.stack([value for (group, _), value in features.items() if group in fit_groups])
    scale = fit.std(axis=0)
    return fit.mean(axis=0), np.where(scale > 0, scale, 1.0)


def causality_fixture():
    fit, _, _ = toy_replay("fit")
    held, truth, score = toy_replay("score")
    perturbed, changed_truth, changed_score = toy_replay("score", future_delta=25.0)
    original = causal_features(fit + held)
    altered = causal_features(fit + perturbed)
    center, scale = fit_scaler(original, {"fit"})
    for unperturbed, changed in zip((center, scale), fit_scaler(altered, {"fit"}), strict=True):
        np.testing.assert_array_equal(unperturbed, changed)

    decision = ("score", 4)
    np.testing.assert_array_equal(original[decision][:2], truth[4][:2])
    require(not np.array_equal(original[decision][:2], held[3].x_pre),
            "causality fixture cannot distinguish post-step x from the same row's pre-step x")
    np.testing.assert_array_equal(original[decision][3:], np.concatenate([r.proposal_u for r in held[:4]]))
    np.testing.assert_array_equal(original[decision], altered[decision])
    # Fixed illustrative choice, with no score or future update inputs.
    choices = [0.5 if np.sum(((rows[decision] - center) / scale)[-2:]) < 0 else 1.0
               for rows in (original, altered)]
    require(choices[0] == choices[1] and score != changed_score
            and not np.array_equal(truth[5], changed_truth[5])
            and not np.array_equal(original["score", 5], altered["score", 5]),
            "future perturbation did not preserve the decision and change later outcomes")
    require(not any(("score", step) in original for step in (1, 2, 3, 21)),
            "history crossed the trajectory boundary or consumed an unavailable post-state")

    switched, _, _ = toy_replay("refresh", switch_basis=True)
    refreshed = causal_features(switched)
    require(not any(("refresh", step) in refreshed for step in range(8, 12))
            and ("refresh", 12) in refreshed,
            "history carried old coordinates across a basis change")
    return {"history_length": HISTORY, "decision_after_step": 4, "perturbation_first_step": 5,
            "first_decision_after_basis_reset": 12, "score_after_step": 20}


def retention_fixture():
    # Variable lengths make unweighted averaging wrong.
    nll = np.array([[7.0, 9.0], [8.0, 7.0], [6.0, 9.0], *([[7.0, 9.0]] * 4)])
    counts = np.array([[2, 0], [1, 1], [0, 2]])
    result = retention(nll, np.array([1, 3]), counts)
    np.testing.assert_allclose([result["v0"], result["denominator"]], [4.0, 0.25])
    np.testing.assert_allclose(result["denominator_interval"], [-0.9375, 0.6458333333333333])
    require(not result["identifiable"] and result["arms"]["proj8"]["retention"] == 1.0,
            "synthetic paired ratio or identification status differs")
    # Two draws have a positive denominator, with retention 1 and 0 respectively.
    np.testing.assert_allclose(result["arms"]["proj8"]["interval"], [0.025, 0.975])
    require(result["arms"]["proj8"]["undefined"] == 1, "undefined bootstrap ratio was included")
    flat = retention(np.repeat(nll[:1], len(ARMS) + 1, axis=0), np.array([1, 3]), counts)
    require(flat["arms"]["full"] == {
        "nll": 4.0, "retention": None, "interval": [None, None], "undefined": 3,
    },
            "zero full improvement generated a retention estimate")

    data = {
        "step": np.array(128), "fork_step": np.array(3052),
        "fingerprint": np.array(DEV_FINGERPRINT), "runner_style_sum": np.array(0.0),
        "sample_ids": (1 << 56 | 1024 << 32) + np.arange(980, dtype=np.int64),
        "n_tokens": np.full(980, 1024, dtype=np.int64), "nll_sum": np.zeros(980),
    }
    validate_eval(data, data, path="paired fixture", step=128, fork_step=3052)
    reordered = {**data, "sample_ids": data["sample_ids"][::-1]}
    try:
        validate_eval(reordered, data, path="realignment fixture", step=128, fork_step=3052)
    except ValueError as error:
        require("dev IDs" in str(error), "realignment fixture failed for the wrong reason")
    else:
        raise AssertionError("evaluation silently accepted reordered IDs")


class TwoLogits(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[0.8, -0.3], [0.2, 0.4]], dtype=torch.float64))
        self.bias = nn.Parameter(torch.tensor([0.1, -0.2], dtype=torch.float64))

    def forward(self, input_ids, use_cache=False):
        features = nn.functional.one_hot(input_ids % 2, 2).to(torch.float64)
        logits = nn.functional.linear(features, self.weight, self.bias)
        # The first two batches have an exact zero gradient, with graph and counters intact.
        return logits * (input_ids >= 2).unsqueeze(-1)


class ToyBatches:
    sequence_length = 2

    def __init__(self):
        self.position = 0

    def next_global_batch(self):
        ids = list(range(self.position, self.position + 2))
        self.position += 2
        return ids

    def get(self, sample_id):
        token = 0 if sample_id < 4 else 2
        return Sample([token, token + 1], [sample_id % 2, 0], [1, 1], 0, "synthetic", sample_id)

    def state_dict(self):
        return {"position": self.position}

    def load_state_dict(self, state):
        self.position = state["position"]


def gradient_reference(theta, step):
    # The first two batches have zero weight in the model. Thereafter each batch
    # has both labels for feature 0, and only label 0 for feature 1.
    if step <= 2:
        return np.zeros(6)
    logits = theta[:4].reshape(2, 2) + theta[4:, None]
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=0)
    grad_w = (probabilities - [[0.5, 1.0], [0.5, 0.0]]) / 2
    return np.concatenate((grad_w.ravel(), grad_w.sum(axis=1)))


def reference_arm(coefficient):
    cfg = RunnerConfig(microbatch_size=1, lr=0.1, target_tokens=16, warmup_fraction=0.25,
                       min_lr_ratio=0.2, clip_norm=0.25, autocast="none", timing=False)
    source = ToyBatches()
    runner = Runner(ModelAdapter(TwoLogits()), source, cfg)
    require(isinstance(runner.optimizer, torch.optim.AdamW), "fixture needs stock AdamW")
    tap = DisplacementTap(runner)
    theta = np.array([0.8, -0.3, 0.2, 0.4, 0.1, -0.2])
    first_m = np.zeros_like(theta)
    second_m = np.zeros_like(theta)
    cumulative_decay = 0.0
    decay_rates = np.array([0.1] * 4 + [0.0] * 2)
    basis = torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float64) / math.sqrt(2)
    expected_lrs = (0.0, 0.1, 0.08, 0.04)
    trace = []
    for step, lr in enumerate(expected_lrs, 1):
        raw_grad = gradient_reference(theta, step)
        clip = min(1.0, 0.25 / (np.linalg.norm(raw_grad) + 1e-6))
        g = raw_grad * clip
        first_m = 0.9 * first_m + 0.1 * g
        second_m = 0.95 * second_m + 0.05 * g ** 2
        m_hat = first_m / (1 - 0.9 ** step)
        v_hat = second_m / (1 - 0.95 ** step)
        d = -lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        decayed = theta * (1 - lr * decay_rates)
        projected = np.zeros_like(d)
        projected[[0, 4]] = (d[0] + d[4]) / 2
        theta = decayed + (d - projected) + coefficient * projected
        cumulative_decay += lr * 0.1

        out = tap.step()
        require(isinstance(out, Displacement), "synthetic CPU optimizer step was rejected")
        realized_full = tap.layout.read()
        np.testing.assert_allclose([out.lr, out.result.grad_norm, out.result.clip_coef],
                                   [lr, np.linalg.norm(raw_grad), clip], atol=1e-13, rtol=0)
        require(tap.layout.decay_scalars() == [(out.lr, 0.1), (out.lr, 0.0)],
                "unexpected original weight and bias decay groups")
        np.testing.assert_allclose(out.decayed.numpy(), decayed, atol=1e-13, rtol=0)
        np.testing.assert_allclose(out.d.numpy(), d, atol=1e-13, rtol=0)
        pd = basis * torch.dot(basis, out.d)
        adjusted = out.d + (coefficient - 1.0) * pd
        capture = float(torch.linalg.vector_norm(pd)) / float(torch.linalg.vector_norm(out.d)) if out.d.any() else 0.0
        if step <= 2:
            require(capture == 0.0 and not adjusted.any(), "zero displacement did not remain zero")
        else:
            require(0 < capture < 1, "fixture needs nontrivial projected and complement components")
        before_commit = runner.clock.as_dict(), source.state_dict(), runner.cost.backward_passes
        tap.layout.write(out.decayed + adjusted)
        require(before_commit == (runner.clock.as_dict(), source.state_dict(), runner.cost.backward_passes),
                "applying the action changed clocks, cursor or backward counts")
        np.testing.assert_allclose(tap.layout.read().numpy(), theta, atol=1e-13, rtol=0)
        if coefficient == 1:
            torch.testing.assert_close(tap.layout.read(), realized_full, atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            torch.cat([v.ravel() for v in tap.layout.adam_state(runner, "exp_avg")]).numpy(),
            first_m, atol=1e-13, rtol=0,
        )
        np.testing.assert_allclose(
            torch.cat([v.ravel() for v in tap.layout.adam_state(runner, "exp_avg_sq")]).numpy(),
            second_m, atol=1e-13, rtol=0,
        )
        require(all(float(runner.optimizer.state[p]["step"]) == step for p in tap.layout.params),
                "AdamW bias-correction count differs")
        clock = runner.clock
        np.testing.assert_allclose(clock.cumulative_decay, cumulative_decay, atol=1e-13, rtol=0)
        require(clock.successful_steps == clock.param_version == step
                and clock.consumed_tokens == clock.committed_main_tokens == step * 4
                and source.position == runner.cost.backward_passes == step * 2
                and out.result.sample_ids == [step * 2 - 2, step * 2 - 1],
                "action failed to preserve the real LR/data clock or gradient work")
        trace.append((runner.clock.as_dict(), source.state_dict(), runner.cost.backward_passes))
    return trace, theta


def run_fixtures():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    retention_fixture()
    traces, final_states = zip(*(reference_arm(a) for a in COEFFICIENTS), strict=True)
    require(all(trace == traces[0] for trace in traces), "fixture clocks differ across coefficients")
    require(not np.allclose(final_states[0], final_states[1])
            and not np.allclose(final_states[1], final_states[2]),
            "coefficient changes had no effect on the synthetic trajectory")
    return {"reference": {"coefficients": list(COEFFICIENTS), "updates_per_coefficient": 4,
                          "synthetic_tokens_total": 48, "backward_passes_total": 24,
                          "zero_displacement_steps_per_coefficient": [1, 2]},
            "causality": causality_fixture()}
