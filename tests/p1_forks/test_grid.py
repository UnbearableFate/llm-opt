from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from physopt.experiments.driver import run_training
from physopt.experiments.evidence import read_jsonl
from physopt.experiments.ledger import RunLedger
from physopt.experiments.p1_forks import CostMatch, ForkArm, ForkPair, run_fork_grid
from physopt.experiments.runspec import RunSpec
from physopt.runtime.checkpoint import file_digest, load_rank_state, read_manifest
from physopt.runtime.data import SyntheticSource
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import masked_sum, token_nll


@pytest.fixture(scope="module")
def prefix(tmp_path_factory):
    root = tmp_path_factory.mktemp("forks")
    spec = RunSpec.from_dict(
        {
            "experiment": {"seed": 37, "matched_baseline": "adamw", "tag": "fork-parent"},
            "model": {"name": "tiny", "precision": "fp32"},
            "data": {"sequence_length": 8, "global_batch_sequences": 2, "num_sequences": 16},
            "runtime": {"device": "cpu", "microbatch_size": 1, "deterministic": True},
            "protocol": {"steps": 2, "target_main_tokens": 512, "checkpoint_every": 1},
            "resources": {
                "max_gpus": 1,
                "max_wall_hours": 0.1,
                "max_gpu_hours": 0.1,
                "max_main_tokens": 512,
                "max_trials": 3,
            },
        }
    )
    ledger = RunLedger(root / "ledger.jsonl")
    run = run_training(spec, DistEnv(), root=root, ledger=ledger)
    assert run.ok and run.checkpoint is not None
    return run, ledger


def _probe(context):
    costs = {
        "forward_passes": 0,
        "forward_tokens": 0,
        "gradient_passes": 0,
        "hvp_passes": 0,
        "matvecs": 0,
    }
    context.track_work("probe", lambda: costs)
    shared = torch.zeros(4, dtype=torch.float32)
    context.track_state("workspace", lambda: (shared, shared[1:]))

    def hvp(runner, step):
        batch = step.microbatches[0]
        param = runner.adapter.params[-1]
        with sdpa_kernel(SDPBackend.MATH):
            logits = runner.adapter.logits_module()(batch.input_ids)
            costs["forward_passes"] += 1
            costs["forward_tokens"] += batch.n_tokens
            loss = masked_sum(token_nll(logits, batch.targets), batch.loss_mask)
            (gradient,) = torch.autograd.grad(loss, param, create_graph=True)
            costs["gradient_passes"] += 1
            (product,) = torch.autograd.grad(gradient.sum(), param)
            costs["hvp_passes"] += 1
            costs["matvecs"] += 1
            assert torch.isfinite(product).all()

    context.runner.add_post_backward_hook(hvp)


def _state_control(context):
    optimizer_bytes = context.measure_state()
    tensor = torch.zeros(context.budget - optimizer_bytes, dtype=torch.uint8)
    context.track_state("control_state", lambda: tensor)


def _sha_tree(path):
    return {str(p.relative_to(path)): file_digest(p) for p in path.rglob("*") if p.is_file()}


def test_real_forks_match_actual_work_and_deduplicate_prefix(prefix, tmp_path):
    run, ledger = prefix
    paths = [run.checkpoint.parent / "step-000001", run.checkpoint]
    before = {path: _sha_tree(path) for path in paths}
    report = run_fork_grid(
        [ForkPair(path, seed=91) for path in paths],
        [
            ForkArm("probe", 1, setup=_probe),
            ForkArm("calls", 4, CostMatch("gradient_calls", reference="probe")),
            ForkArm(
                "state", 1, CostMatch("persistent_bytes", reference="probe"), setup=_state_control
            ),
            ForkArm("wall", 1, CostMatch("wall_seconds", reference="probe", tolerance=2.0)),
        ],
        root=tmp_path,
        ledger=ledger,
    )
    assert report["ok"], report["attempts"]
    assert all(report["parent_unchanged"].values())
    assert {path: _sha_tree(path) for path in paths} == before
    assert len(report["shared_prefix"]) == 1
    assert report["shared_prefix"][0]["wall_seconds"] == run.wall_seconds
    assert report["totals"]["shared_prefix"]["gradient_calls"] == {"known": 4, "unmeasured": 0}
    assert report["totals"]["post_fork"]["gradient_calls"] == {"known": 24, "unmeasured": 0}
    assert report["totals"]["combined"]["committed_main_tokens"]["known"] == (
        run.clock["committed_main_tokens"]
        + sum(row["committed_main_tokens"] for row in report["attempts"])
    )

    for path in paths:
        pair_rows = {row["arm"]: row for row in report["attempts"] if row["parent"] == str(path)}
        probe, calls, state, wall = (
            pair_rows[name] for name in ("probe", "calls", "state", "wall")
        )
        assert all(row["seed"] == 91 and row["data_seed"] == 37 for row in pair_rows.values())
        assert calls["match"] == {
            **asdict(CostMatch("gradient_calls", reference="probe")),
            "budget": 4,
            "actual": 4,
            "residual": 0,
            "status": "matched",
        }
        assert calls["clock_delta"]["successful_steps"] == 2
        assert calls["pairing"]["status"] == "matched_prefix"
        assert probe["pairing"]["reference_unpaired_main_attempts"] == 1
        assert probe["work"]["extra"]["probe"]["matvecs"] == 1
        assert probe["persistent_delta_bytes"] == 16
        assert state["match"]["actual"] == probe["persistent_bytes"]
        assert wall["match"]["budget"] == probe["wall_seconds"]
        assert wall["match"]["actual"] > 0
        parent = read_manifest(path)
        child = read_manifest(calls["final_checkpoint"])
        assert child["clock"]["successful_steps"] == parent["clock"]["successful_steps"] + 2
        assert child["data_fingerprint"] == parent["data_fingerprint"]
        traces = {
            arm: read_jsonl(Path(row["evidence_dir"]) / "metrics.jsonl")
            for arm, row in pair_rows.items()
        }
        first_batch = traces["probe"][0]["sample_ids"]
        assert all(first_batch == trace[0]["sample_ids"] for trace in traces.values())
        source = SyntheticSource(
            vocab_size=512,
            sequence_length=8,
            global_batch_sequences=2,
            num_sequences=16,
            seed=37,
        )
        source.load_state_dict(load_rank_state(path, 0)["data_cursor"])
        assert first_batch == source.next_global_batch()
    assert "Derivative calls" in (tmp_path / "summary.md").read_text()


def _fail_after_backward(context):
    def fail(runner, step):
        raise RuntimeError("arm failed after backward")

    context.runner.add_post_backward_hook(fail)


def test_mismatch_failure_and_retry_remain_visible(prefix, tmp_path):
    run, ledger = prefix

    def skip_batch(context):
        context.runner.source.next_global_batch()

    report = run_fork_grid(
        [ForkPair(run.checkpoint)],
        [
            ForkArm("baseline", 2),
            ForkArm("off-by-one", 2, CostMatch("gradient_calls", budget=3)),
            ForkArm("zero-wall", 2, CostMatch("wall_seconds", budget=0.0)),
            ForkArm("too-much-state", 2, CostMatch("persistent_bytes", budget=0)),
            ForkArm("mispaired", 2, setup=skip_batch),
            ForkArm("flaky", 1, setup=_fail_after_backward),
            ForkArm("blocked", 1, CostMatch("gradient_calls", reference="flaky")),
        ],
        root=tmp_path,
        ledger=ledger,
    )
    assert not report["ok"]
    rows = {row["arm"]: row for row in report["attempts"]}
    assert (
        rows["baseline"]["initial_state"]["rng"]
        == read_manifest(run.checkpoint)["rank_state"]["0"]["rng"]
    )
    assert rows["off-by-one"]["match"]["status"] == "mismatch"
    assert rows["off-by-one"]["match"]["residual"] == 1
    assert rows["zero-wall"]["exit_reason"] == "wall_budget_reached"
    assert rows["zero-wall"]["gradient_calls"] == 0
    assert rows["zero-wall"]["match"]["residual"] > 0
    assert rows["too-much-state"]["exit_reason"] == "persistent_budget_exceeded"
    assert rows["too-much-state"]["match"]["status"] == "mismatch"
    assert rows["mispaired"]["pairing"]["first_different_main_attempt"] == 1
    assert rows["flaky"]["status"] == "failed"
    assert rows["flaky"]["gradient_calls"] == 2
    assert rows["flaky"]["exit_reason"] == "RuntimeError: arm failed after backward"
    assert rows["blocked"]["status"] == "blocked"

    retry = run_fork_grid(
        [ForkPair(run.checkpoint)],
        [ForkArm("baseline", 1), ForkArm("flaky", 1)],
        root=tmp_path,
        ledger=ledger,
    )
    assert retry["ok"]
    flaky = [row for row in retry["attempts"] if row["arm"] == "flaky"]
    assert [row["status"] for row in flaky] == ["failed", "finished"]
    assert flaky[0]["run_id"] != flaky[1]["run_id"]
    assert len(retry["shared_prefix"]) == 1
    assert retry["totals"]["post_fork"]["gradient_calls"]["known"] == 18
