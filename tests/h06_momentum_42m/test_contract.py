from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from physopt.data.dataset import SequenceDataset
from physopt.data.runtime_source import MixedFixedTokenSource
from physopt.experiments import assemble
from physopt.experiments import h06_momentum_42m as fork
from physopt.experiments.driver import runner_config, seed_rank
from physopt.experiments.runspec import load_runspec
from physopt.runtime.clock import rng_digests
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner


class MaskedDev(SequenceDataset):
    def read(self, indices):
        batch = super().read(indices)
        for row, index in enumerate(indices):
            batch["loss_mask"][row, : index % 3] = 0
        return batch


def dataset(domain: int, split: str) -> SequenceDataset:
    tokens = np.random.default_rng(13 + 3 * domain + int(split == "dev")).integers(0, 512, 97)
    cls = MaskedDev if split == "dev" else SequenceDataset
    return cls(
        tokens,
        np.array([0, 15, 55, 97]),
        np.array([0, 1, 2]),
        [f"{split}-{domain}-{group}" for group in range(3)],
        split=split,
        domain_id=domain,
        seq_len=8,
        fingerprint="fixture-v2",
    )


def check_state(actual, expected, multiplier: float = 1.0) -> None:
    for key in ("params", "buffers"):
        for a, e in zip(actual[key], expected[key], strict=True):
            torch.testing.assert_close(a, e, rtol=0, atol=0)
    for key in ("cursor", "clock"):
        assert actual[key] == expected[key]
    assert rng_digests(actual["rng"]) == rng_digests(expected["rng"])
    assert actual["optimizer"]["param_groups"] == expected["optimizer"]["param_groups"]
    assert actual["optimizer"]["state"].keys() == expected["optimizer"]["state"].keys()
    for idx, observed in actual["optimizer"]["state"].items():
        reference = expected["optimizer"]["state"][idx]
        assert observed.keys() == reference.keys() == {"exp_avg", "exp_avg_sq", "step"}
        for key, vec in observed.items():
            wanted = reference[key] * multiplier if key == "exp_avg" else reference[key]
            torch.testing.assert_close(vec, wanted, rtol=0, atol=0)


def test_paired_dense_contract(monkeypatch):
    seed_rank(13, 0)
    base = load_runspec(fork.R4)
    spec = replace(
        base,
        model=replace(base.model, name="tiny", precision="fp64"),
        data=replace(base.data, sequence_length=8, global_batch_sequences=4),
        runtime=replace(base.runtime, device="cpu", microbatch_size=3),
    )
    env = DistEnv(device=torch.device("cpu"))
    adapter = assemble.build_adapter(spec, seed=13, device=env.device)
    datasets = {(i, split): dataset(i, split) for i in range(2) for split in ("train", "dev")}
    source = MixedFixedTokenSource(
        datasets[0, "train"], datasets[1, "train"], seed=13, global_batch=4
    )
    optimizer = assemble.build_optimizer_for(spec, adapter, env)
    runner = Runner(adapter, source, runner_config(spec), env, optimizer=optimizer)
    for _ in range(3):
        assert runner.train_step().accepted
    initial = runner._snapshot()
    pristine = copy.deepcopy(initial)
    fork.start_switch(runner)
    baseline = {}
    for step in range(1, 4):
        assert runner.train_step().accepted
        baseline[step] = runner._snapshot()
    runner._restore(initial)
    arrived = source.peek_global_batch()

    rows, states, forks, frozen = [], {}, {}, []
    opt = fork.inherited_adamw(runner)

    def emit(row):
        rows.append(row)
        if row["kind"] == "step":
            states[row["arm"], row["step"]] = runner._snapshot()
        if row["kind"] == "fork":
            clone = runner._snapshot()
            for group in opt.param_groups:
                for param in group["params"]:
                    for key, live in opt.state[param].items():
                        assert all(
                            live.data_ptr() != saved[key].data_ptr()
                            for saved in initial["optimizer"]["state"].values()
                        )
            forks[row["arm"]] = clone

    def open_dataset(_spec, domain, split):
        if split == "dev":
            assert len(frozen) == 1
            assert all(r.get("step", 1) == 1 for r in rows)
        return datasets[fork.DOMAINS.index(domain), split]

    monkeypatch.setattr(fork, "dataset_for", open_dataset)
    trace = fork.Trace(emit, env.device)
    fork.run_branches(
        runner,
        spec,
        trace,
        3,
        frozen.append,
        lambda groups: fork.DevScorer(spec, groups, smoke=False),
    )

    check_state(initial, pristine)
    assert len(forks) == 6
    for arm, clone in forks.items():
        check_state(clone, initial, fork.ACTIONS[arm.split(".")[1]])
    for step, expected in baseline.items():
        check_state(states["ordinary.retain", step], expected)
        check_state(states["equal_length.retain", step], expected)

    steps = {(r["arm"], r["step"]): r for r in rows if r["kind"] == "step"}
    groups = fork.layer_groups(runner.adapter)
    assert set(groups) == {"shared_embedding", "layer_0", "layer_1", "final_norm"}
    assert len(groups["shared_embedding"]) == 1
    assert runner.adapter.shared_map() == {"model.embed_tokens.weight": ["lm_head.weight"]}
    assert (
        sum(p.numel() for members in groups.values() for _, p in members)
        == adapter.num_parameters()
    )
    for (arm, step), row in steps.items():
        retain = steps["ordinary.retain", step]
        assert row["sample_ids"] == retain["sample_ids"]
        assert row["adam_step_range"] == [3 + step] * 2
        assert row["train_valid_tokens"] == 32
        assert row["train_domain_tokens"] == {"text": 16, "code": 16}
        if arm.startswith("equal_length"):
            for name, layer in row["layers"].items():
                target = retain["layers"][name]["adaptive_applied_norm"]
                assert layer["adaptive_applied_norm"] == pytest.approx(target, abs=1e-13)
                assert layer["direction_cosine"] == pytest.approx(1.0, abs=1e-10)
            assert row["layers"]["shared_embedding"]["decay_norm"] > 0
            assert row["layers"]["final_norm"]["decay_norm"] == 0

    assert trace.training_tokens == 6 * 3 * 32
    assert trace.probe_tokens == 2 * 2 * 8
    assert set(trace.scored_steps.values()) == {3}
    (decision,) = frozen
    assert decision["arrived_sample_ids"] == arrived
    runner._restore(initial)
    batch_grad = {}
    for domain, probe in decision["probe"].items():
        assert probe["split"] == "train"
        assert set(probe["sample_ids"]) <= set(arrived)
        batch_grad[domain], _ = fork.probe_gradient(runner, probe["sample_ids"])
    for action in fork.ACTIONS:
        after = states[f"ordinary.{action}", 1]["params"]
        delta = [p - before for p, before in zip(after, initial["params"], strict=True)]
        for domain, grad in batch_grad.items():
            expected = sum(float((g * d).sum()) for g, d in zip(grad, delta, strict=True))
            assert decision["domain_predicted_delta_nll"][action][domain] == pytest.approx(expected)
    for q, choice in decision["targets"].items():
        for action, value in choice["predicted_delta_nll"].items():
            domain = decision["domain_predicted_delta_nll"][action]
            assert value == pytest.approx(
                (1 - float(q)) * domain["text"] + float(q) * domain["code"]
            )
        assert choice["chosen"] == min(
            choice["predicted_delta_nll"], key=choice["predicted_delta_nll"].get
        )

    for row in (r for r in rows if r["kind"] == "score"):
        runner._restore(states[row["arm"], row["step"]])
        adapter.model.eval()
        for name, result in row["domains"].items():
            dev = datasets[fork.DOMAINS.index(name), "dev"]
            batch = dev.read(range(dev.n_sequences))
            with torch.no_grad():
                logits = adapter.logits_module()(torch.as_tensor(batch["input_ids"]))
                nll = nn.functional.cross_entropy(
                    logits.transpose(1, 2), torch.as_tensor(batch["targets"]), reduction="none"
                )
            mask = torch.as_tensor(batch["loss_mask"]).bool()
            assert result["samples"] == dev.n_sequences
            assert result["valid_tokens"] == int(mask.sum()) < dev.n_sequences * dev.seq_len
            assert result["nll_sum"] == pytest.approx(float(nll[mask].sum()))
            assert result["nll"] == pytest.approx(float(nll[mask].mean()))
        for q, value in row["q_nll"].items():
            expected = (1 - float(q)) * row["domains"]["text"]["nll"] + float(q) * row["domains"][
                "code"
            ]["nll"]
            assert value == pytest.approx(expected)
    assert trace.score_tokens == 6 * 3 * 2 * (12 * 8 - 12)


@pytest.mark.parametrize(
    ("delta", "target", "status", "applied"),
    [
        (0.0, 0.0, "both_zero", 0.0),
        (0.0, 2.0, "zero_source", 0.0),
        (1.0, 0.0, "zero_target", 0.0),
        (1.0, 2.0, "matched", 2.0),
    ],
)
def test_zero_norms_and_separate_decay(delta, target, status, applied):
    param = nn.Parameter(torch.tensor([2.0 + delta], dtype=torch.float64))
    layer = fork.record_move(
        {"layer_0": [("param", param)]},
        {param: torch.tensor([3.0], dtype=param.dtype)},
        {param: torch.tensor([2.0], dtype=param.dtype)},
        {"layer_0": target},
    )["layer_0"]
    assert layer["match"] == status
    assert layer["adaptive_applied_norm"] == applied
    assert layer["decay_norm"] == 1
    assert float(param.detach()) == 2 + applied
