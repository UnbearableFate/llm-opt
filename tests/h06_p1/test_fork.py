import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
import torch

from physopt.experiments.compare import compare_states
from physopt.experiments.evidence import read_jsonl
from physopt.experiments.h06_p1 import R4, make_runner, run_fork, summarize, target_metrics
from physopt.experiments.h06_p1_runner import (
    ARMS,
    ForkMethod,
    ForkSpec,
    probe_batches,
    repeat_updates,
)
from physopt.experiments.runspec import CONFIGS_DIR, RunSpec, load_runspec
from physopt.runtime.checkpoint import load_rank_state, save_checkpoint
from physopt.runtime.clock import capture_rng, rng_digests
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner


@pytest.fixture
def prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("PHYSOPT_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("PHYSOPT_LEDGER", str(tmp_path / "ledger.jsonl"))
    domains = {}
    for domain, offset in (("text", 0), ("code", 100)):
        folder = tmp_path / "tiny" / domain
        folder.mkdir(parents=True)
        np.save(folder / "tokens.npy", np.arange(49, dtype=np.uint16) + offset)
        np.save(folder / "offsets.npy", np.array([0, 49]))
        np.save(folder / "group_idx.npy", np.array([0]))
        (folder / "groups.json").write_text(json.dumps([domain]))
        arrays = {
            name: {"path": f"{domain}/{name}.{ext}"}
            for name, ext in (
                ("tokens", "npy"),
                ("offsets", "npy"),
                ("group_idx", "npy"),
                ("groups", "json"),
            )
        }
        domains[domain] = {
            "splits": {split: {"n_tokens": 49, "files": arrays} for split in ("train", "dev")}
        }
    manifest = tmp_path / "data.json"
    manifest.write_text(json.dumps({"version": "tiny", "result": {"domains": domains}}))
    raw = load_runspec(R4).to_dict()
    raw["model"].update(name="tiny", precision="fp32")
    raw["runtime"].update(device="cpu", microbatch_size=2)
    raw["data"].update(manifest=str(manifest), sequence_length=4, global_batch_sequences=4)
    raw["protocol"].update(steps=3, target_main_tokens=48)
    raw["resources"].update(max_main_tokens=48)
    spec = RunSpec.from_dict(raw)
    runner = make_runner(spec, DistEnv())
    # The unactivated ForkRunner uses the ordinary R4 path.
    ordinary = Runner(
        runner.adapter,
        runner.source,
        runner.base_config,
        runner.env,
        optimizer=runner.optimizer,
        group_specs=runner.group_specs,
    )
    for _ in range(3):
        assert ordinary.train_step().accepted
    parent = tmp_path / "prefix"
    save_checkpoint(ordinary, parent, runspec=spec.to_dict(), runspec_digest=spec.digest())
    return parent, spec


def config(arm):
    return replace(
        ForkSpec.load(CONFIGS_DIR / "h06_p1" / f"{arm}.yaml"),
        steps=24,
        refresh_every=4,
        rank=3,
        eval_every=8,
        checkpoint_steps=[8, 11, 24],
        block="model.layers.0.mlp.up_proj.weight",
        smoke=True,
    )


def test_pairing_method_state_resume_and_evaluation(prefix, tmp_path):
    parent, _ = prefix
    traces, results, roots = {}, {}, {}
    for arm in ARMS:
        root = tmp_path / arm
        roots[arm] = root
        results[arm] = run_fork(
            config(arm),
            parent,
            root,
            control=roots["ctrl"] if arm == "extra" else None,
        )
        traces[arm] = read_jsonl(root / "metrics.jsonl")
    summary = summarize(list(roots.values()), 100.0)
    assert set(summary["arms"]) == set(ARMS)
    for arm in ARMS:
        assert results[arm]["committed_main_tokens"] == 24 * 16
        evals = read_jsonl(roots[arm] / "eval.jsonl")
        assert [e["step"] for e in evals] == [0, 8, 16, 24]
        assert evals[0]["V_end"] == results["fast"]["initial_eval"]["V_end"]
        assert results[arm]["times_s"]["eval"] == sum(e["times_s"]["eval"] for e in evals)
        assert summary["arms"][arm]["time_to_target_s"] == evals[1]["wall_seconds"]
        for row in traces[arm]:
            a, b = row["domain_means"]
            assert row["loss"] == pytest.approx((1 - row["lambda"]) * a + row["lambda"] * b)
            assert row["main_domain_tokens"] == [8, 8]
    for arm in ("ctrl", "extra", "rand"):
        head = "checkpoints/step-000008"
        assert compare_states(roots["fast"] / head, roots[arm] / head)["identical"]
    for arm in ("ctrl", "rand"):
        assert any(row["delta_norm"] > 0 for row in traces[arm])
        assert all(row["delta_norm"] == 0 for row in traces[arm] if row["delta_lambda"] == 0)
        assert all(row["delta_norm"] <= 0.3 * row["ema"] + 1e-8 for row in traces[arm])
        assert {row["step"] for row in traces[arm] if row["refresh"]} == {9, 13}
        assert {p.name for p in (roots[arm] / "blocks").glob("*.pt")} == {
            "step-000009.pt",
            "step-000013.pt",
            "step-000014.pt",
        }
    assert results["extra"]["extra_units"] == results["ctrl"]["control_units"]
    assert results["extra"]["extra_tokens"] == results["extra"]["extra_units"] * 16
    assert results["extra"]["ctrl_overhead_over_extra"] > 0
    for a, b in zip(traces["fast"], traces["extra"], strict=True):
        assert a["lr"] == b["lr"]

    for name, source, step in (("mid", "rand", 11), ("shared", "fast", 8)):
        target = tmp_path / name
        checkpoint = roots[source] / f"checkpoints/step-{step:06d}"
        if name == "mid":
            standalone = tmp_path / "relocated" / "checkpoints" / checkpoint.name
            shutil.copytree(checkpoint, standalone)
            checkpoint = standalone
        run_fork(config("rand"), parent, target, resume=checkpoint)
        checkpoint = "checkpoints/step-000024"
        original, resumed = roots["rand"] / checkpoint, target / checkpoint
        assert compare_states(original, resumed)["identical"]
        a, b = (load_rank_state(path, 0)["modules"][0] for path in (original, resumed))
        assert a["ema"] == b["ema"]
        assert torch.equal(a["generator"], b["generator"])
        resumed_steps = read_jsonl(target / "metrics.jsonl")
        for left, right in zip(traces["rand"], resumed_steps, strict=True):
            for field in (
                "lambda",
                "delta_lambda",
                "loss",
                "delta_norm",
                "ema",
                "sample_ids_digest",
            ):
                assert left[field] == right[field]


def test_refresh_and_extra_do_not_change_main_state(prefix, tmp_path):
    _, spec = prefix
    fork = config("ctrl")
    runner = make_runner(spec, DistEnv())
    start = min(fork.refresh_steps()) - 1
    runner.clock.successful_steps = start
    runner.start_fork(fork, 0, 0, 16)
    method = ForkMethod(runner, fork, 0, tmp_path)

    def observe(r, ctx):
        cursor = r.source.state_dict()
        clock = r.clock.as_dict()
        optimizer = r.optimizer.state_dict()
        rng = rng_digests(capture_rng())
        grads = [p.grad.clone() for p in r.adapter.params]
        method.after_backward(r, ctx)
        assert method.record["refresh"]["products"] > 0
        assert r.source.state_dict() == cursor and r.clock.as_dict() == clock
        assert r.optimizer.state_dict() == optimizer
        assert rng_digests(capture_rng()) == rng
        assert all(torch.equal(g, p.grad) for g, p in zip(grads, r.adapter.params, strict=True))

    runner.add_post_backward_hook(observe)
    runner.train_step()
    runner._post_backward_hooks.clear()
    probe = probe_batches(
        runner._load_microbatches(runner._local_slots(runner.source.peek_global_batch())[1]), 2, 2
    )
    cursor, clock = runner.source.state_dict(), runner.clock.as_dict()
    groups = runner.optimizer.param_groups
    decays = [g["weight_decay"] for g in groups]
    observed = []
    original_step = runner.optimizer.step

    def inspect_step():
        observed.append([(g["lr"], g["weight_decay"]) for g in groups])
        original_step()

    runner.optimizer.step = inspect_step
    repeat_updates(runner, probe, 0.7, 2e-4, 3)
    assert observed == [[(2e-4, 0.0) for _ in groups]] * 3
    assert [g["weight_decay"] for g in groups] == decays
    assert runner.source.state_dict() == cursor and runner.clock.as_dict() == clock
    assert runner.lr == runner.schedule.lr(clock["committed_main_tokens"])
    block_state = next(iter(runner.optimizer.state_dict()["state"].values()))
    assert block_state["step"] == 4


def test_extra_can_resume_after_the_same_control_reference_is_extended(prefix, tmp_path):
    parent, _ = prefix
    ctrl, extra = tmp_path / "ctrl", tmp_path / "extra"
    checkpoint = "checkpoints/step-000011"
    run_fork(config("ctrl"), parent, ctrl, stop=11)
    run_fork(config("extra"), parent, extra, stop=11, control=ctrl)
    reference = run_fork(config("ctrl"), parent, ctrl, resume=ctrl / checkpoint)
    resumed = run_fork(config("extra"), parent, extra, resume=extra / checkpoint, control=ctrl)
    assert resumed["sample_sequence_digest"] == reference["sample_sequence_digest"]
    assert resumed["extra_units"] == reference["control_units"]
    full = tmp_path / "straight"
    run_fork(config("extra"), parent, full, control=ctrl)
    final = "checkpoints/step-000024"
    assert compare_states(extra / final, full / final)["identical"]


def test_integral_interpolates_crossing_and_requires_consecutive_passes():
    evals = [{"wall_seconds": 2 * i, "V_end": loss} for i, loss in enumerate([3, 1, 3, 1, 1])]
    assert target_metrics(evals, 2) == (1.5, 8)
    assert target_metrics(evals[:-1], 2) == (1.5, None)
