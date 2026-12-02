import json

import numpy as np
import pytest

from physopt.experiments.compare import compare_states
from physopt.experiments.driver import SOURCE_FACTORIES, run_training
from physopt.experiments.evidence import read_jsonl
from physopt.experiments.ledger import RunLedger
from physopt.experiments.runspec import CONFIGS_DIR, RunSpec, load_runspec
from physopt.runtime.checkpoint import load_rank_state, read_manifest, tensor_digest
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner


def prefix(arm):
    return load_runspec(CONFIGS_DIR / "p1_prefix" / f"{arm}.yaml")


def test_frozen_recipes_and_committed_checkpoint_steps():
    r1, r4 = prefix("r1"), prefix("r4")
    for spec, budget in ((r1, 200_000_000), (r4, 100_000_000)):
        assert spec.model.name == "dense_42m"
        assert spec.optimizer.name == "adamw_torch"
        assert spec.experiment.seed == spec.data_seed == 0
        assert spec.data.split == "train"
        assert (spec.data.sequence_length, spec.data.global_batch_sequences) == (1024, 16)
        assert spec.optimizer.lr == 3e-4
        assert (spec.optimizer.warmup_fraction, spec.optimizer.min_lr_ratio) == (0.05, 0.1)
        assert spec.runtime.deterministic
        assert spec.protocol.final_checkpoint
        assert spec.target_main_tokens == spec.resources.max_main_tokens == budget
        assert spec.protocol.steps == budget // 16_384
        assert RunSpec.from_dict(spec.to_dict()).digest() == spec.digest()
    assert (r1.data.kind, r1.data.domain) == ("fixed_tokens", "text")
    assert r1.data.manifest == "src/physopt/configs/data/v2.json"  # RQ-0004 option A
    assert r4.data.manifest == "src/physopt/configs/data/v1.json"  # R4 belongs to H06; re-pointed there
    steps = r1.protocol.checkpoint_steps
    assert len(steps) == 6
    for nominal, early, fork in zip(
        (50_000_000, 100_000_000, 150_000_000), steps[::2], steps[1::2], strict=True
    ):
        assert fork == round(nominal / 16_384)
        assert early == fork - 64 - 256 - 1
        assert early * 16_384 > r1.target_main_tokens * r1.optimizer.warmup_fraction
    assert r4.data.kind == "mixed_fixed_tokens"
    assert r4.data.domain_loss_weights == (0.8, 0.2)


@pytest.fixture
def tiny_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("PHYSOPT_DATA_ROOT", str(tmp_path))
    domains = {}
    for domain, num_sequences, shift in (("text", 5, 0), ("code", 3, 15)):
        d = tmp_path / "tiny" / domain
        d.mkdir(parents=True)
        n = 4 * num_sequences + 1
        np.save(d / "tokens.npy", np.arange(n, dtype=np.uint16) + shift)
        np.save(d / "offsets.npy", np.array([0, n]))
        np.save(d / "group_idx.npy", np.array([0]))
        (d / "groups.json").write_text(json.dumps([domain]))
        files = {
            name: {"path": f"{domain}/{name}.{ext}"}
            for name, ext in (
                ("tokens", "npy"),
                ("offsets", "npy"),
                ("group_idx", "npy"),
                ("groups", "json"),
            )
        }
        domains[domain] = {"splits": {"train": {"n_tokens": n, "files": files}}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"version": "tiny", "result": {"domains": domains}}))
    return path


def tiny_prefix(arm, manifest, *, steps, milestones=()):
    raw = prefix(arm).to_dict()
    raw["model"].update(name="tiny", precision="fp32")
    raw["runtime"].update(device="cpu", microbatch_size=2, timing=False)
    raw["data"].update(manifest=str(manifest), sequence_length=4, global_batch_sequences=4)
    raw["protocol"].update(
        steps=steps, target_main_tokens=steps * 16, checkpoint_steps=milestones, log_every=1
    )
    raw["resources"].update(max_main_tokens=steps * 16)
    return RunSpec.from_dict(raw)


@pytest.fixture
def train(tmp_path):
    ledger = RunLedger(tmp_path / "ledger.jsonl")

    def run(spec, run_id, **kwargs):
        outcome = run_training(
            spec, DistEnv(), root=tmp_path / "runs", ledger=ledger, run_id=run_id, **kwargs
        )
        assert outcome.ok
        assert outcome.checkpoint is not None
        return outcome

    return run


def test_r1_replays_basis_fit_and_fork(tiny_manifest, train, monkeypatch):
    early, fork = 20, 341
    spec = tiny_prefix("r1", tiny_manifest, steps=fork, milestones=(early, fork))
    trace = {}
    original = Runner.train_step

    def trace_step(self):
        result = original(self)
        assert result.accepted
        trace[self.clock.successful_steps] = (
            result.sample_ids,
            result.lr,
            result.loss,
            tensor_digest(self.adapter.params[0]),
        )
        return result

    monkeypatch.setattr(Runner, "train_step", trace_step)
    straight = train(spec, "straight")
    assert straight.exit_reason == "steps_reached"
    checkpoints = straight.run_dir / "checkpoints"
    assert sorted(p.name for p in checkpoints.iterdir()) == ["step-000020", "step-000341"]
    start = checkpoints / "step-000020"
    saved = read_manifest(start)
    assert saved["clock"]["successful_steps"] == early
    assert saved["extra"]["tag"] == "scheduled"
    assert saved["runspec_digest"] == spec.digest()
    assert saved["runspec"] == spec.to_dict()
    window = {i: trace[i] for i in range(early + 1, fork + 1)}
    trace.clear()

    replay = train(spec, "replay", resume=start, stop_after_steps=fork)
    assert trace == window
    assert len(trace) == 64 + 256 + 1
    assert compare_states(straight.checkpoint, replay.checkpoint)["identical"]


def test_r4_resumes_next_batch_model_optimizer_and_exposure(tiny_manifest, train):
    spec = tiny_prefix("r4", tiny_manifest, steps=4, milestones=(2,))
    straight = train(spec, "straight")
    start = straight.run_dir / "checkpoints" / "step-000002"
    source = SOURCE_FACTORIES[spec.data.kind](spec, 512)
    first, second = source.next_global_batch(), source.next_global_batch()
    expected_next = source.peek_global_batch()
    assert [source.get(i).domain_id for i in first] == [0, 1, 0, 1]
    assert set(first[::2]).isdisjoint(second[::2])
    resumed = SOURCE_FACTORIES[spec.data.kind](spec, 512)
    resumed.load_state_dict(load_rank_state(start, 0)["data_cursor"])
    assert resumed.exposure() == source.exposure()
    assert resumed.next_global_batch() == expected_next

    replay = train(spec, "replay", resume=start)
    assert compare_states(straight.checkpoint, replay.checkpoint)["identical"]
    a, b = read_manifest(straight.checkpoint), read_manifest(replay.checkpoint)
    report = a["extra"]["domain_exposure"]
    assert report == b["extra"]["domain_exposure"]
    domains = report["by_domain_id"]
    assert domains["0"]["exposed_tokens"] == domains["1"]["exposed_tokens"] == 32
    assert domains["0"]["repeated_tokens"] == 12
    assert domains["1"]["repeated_tokens"] == 20
    assert domains["0"]["weighted_committed_tokens"] == pytest.approx(25.6)
    assert domains["1"]["weighted_committed_tokens"] == pytest.approx(6.4)
    assert report["nominal_minus_valid_tokens"] == report["text_minus_code_committed_tokens"] == 0
    metrics = read_jsonl(replay.run_dir / "metrics.jsonl")
    for row in metrics:
        assert row["n_tokens"] == 16 and row["domain_tokens"] == [8, 8]
        text, code = row["domain_mean_nll"]
        assert row["loss"] == pytest.approx(0.8 * text + 0.2 * code)
