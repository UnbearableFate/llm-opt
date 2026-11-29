"""Checkpoint identity checks, completion marker, atomicity, launch modes and verification."""

import json
import shutil

import pytest
import rt_helpers
import torch
from rt_helpers import FAKE_PROVENANCE, make_runner, make_source, state_digests

from physopt.models.dense import DENSE_SPECS, DenseSpec, build_dense
from physopt.runtime import checkpoint as ck
from physopt.runtime.checkpoint import (
    CheckpointError,
    CheckpointMismatchError,
    is_complete,
    load_checkpoint,
    read_manifest,
    save_checkpoint,
)
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner, RunnerConfig


@pytest.fixture
def trained(tmp_path):
    """A runner after 3 steps and a complete checkpoint of it."""
    runner = make_runner(DistEnv(), mb=2)
    for _ in range(3):
        runner.train_step()
    path = save_checkpoint(
        runner, tmp_path / "ck", provenance=FAKE_PROVENANCE, runspec={"x": 1}, runspec_digest="abc"
    )
    return runner, path


def fresh(**kw):
    return make_runner(DistEnv(), mb=2, model_seed=7, **kw)


def renamed_adapter():
    adapter = build_dense("tiny")
    attn = adapter.model.model.layers[0].self_attn
    attn.q2 = attn.q_proj  # same Parameter, new module path
    del attn.q_proj
    from physopt.models.spec import ModelAdapter

    return ModelAdapter(adapter.model)


def runner_with(adapter):
    return Runner(adapter, make_source(), RunnerConfig(microbatch_size=2), DistEnv())


def test_manifest_records_everything_h00_asks_for(trained):
    _, path = trained
    m = read_manifest(path)
    assert m["complete"] is True and m["format"] == ck.FORMAT
    # model + buffers + config + shared parameter map
    assert m["params"][0]["name"] == "model.embed_tokens.weight"
    assert m["shared_params"] == {"model.embed_tokens.weight": ["lm_head.weight"]}
    assert [b["name"] for b in m["buffers"]] and m["model_config"]["hidden_size"] == 64
    # optimizer state, group order, dtypes
    assert [g["name"] for g in m["optimizer"]["param_groups"]] == ["decay", "no_decay"]
    exp_avg = [k for k in m["tensors"] if k.endswith("/exp_avg")]
    assert exp_avg and all(m["tensors"][k]["dtype"] == "torch.float32" for k in exp_avg)
    # clocks, scheduler, rng + cursor per rank, runspec, provenance, data fingerprint
    assert m["clock"]["successful_steps"] == 3 and m["schedule"]["target_tokens"] == 10_000
    assert set(m["rank_state"]["0"]) >= {"rng", "data_cursor"}
    assert set(m["rank_state"]["0"]["rng"]) == {"python", "numpy", "torch_cpu", "torch_cuda"}
    assert m["runspec"] == {"x": 1} and m["runspec_digest"] == "abc"
    assert m["provenance"]["code"]["commit"] == "test"
    assert m["data_fingerprint"] and m["world_size"] == 1
    assert (path / "rank-0000" / "state.pt").is_file() and (path / "dcp" / ".metadata").is_file()
    assert not list(path.parent.glob(".*tmp*")), "temporary directory must be gone"


def test_resume_restores_exactly_and_reports_verification(trained):
    runner, path = trained
    events = []
    other = fresh()
    other.event_sink = lambda n, p: events.append((n, p))
    report = load_checkpoint(other, path, expected_runspec_digest="abc")
    assert report["ok"] and report["tensors_checked"] > 30 and report["scalars_checked"] > 5
    assert state_digests(other) == state_digests(runner)
    assert events[-1][0] == "resume_verification" and events[-1][1]["mismatches"] == []


def test_renamed_reshaped_or_reordered_parameters_refuse_to_load(trained):
    _, path = trained
    with pytest.raises(CheckpointMismatchError, match="names differ"):
        load_checkpoint(runner_with(renamed_adapter()), path)

    wider = DenseSpec("tiny_wide", 2, 64, 192, 4, vocab=512, head_dim=16, max_positions=128)
    with pytest.raises(CheckpointMismatchError, match="shape of"):
        load_checkpoint(runner_with(build_dense(wider)), path)

    adapter = build_dense("tiny")
    adapter.specs.reverse()
    adapter.params.reverse()
    adapter._index = {s.name: i for i, s in enumerate(adapter.specs)}
    with pytest.raises(CheckpointMismatchError, match="order"):
        load_checkpoint(runner_with(adapter), path)

    with pytest.raises(CheckpointMismatchError, match="dtype"):
        load_checkpoint(make_runner(DistEnv(), dtype=torch.float64, mb=2), path)

    assert DENSE_SPECS["tiny"].layers == 2  # the tests above rely on this base shape


def test_a_different_model_config_refuses_even_with_identical_shapes(trained, tmp_path):
    _, path = trained
    other = fresh()
    other.adapter.model.config.rms_norm_eps = 1e-3  # same parameters, different function
    with pytest.raises(CheckpointMismatchError, match=r"model config differs.*rms_norm_eps"):
        load_checkpoint(other, path)
    with pytest.raises(CheckpointMismatchError, match="model config differs"):
        load_checkpoint(other, path, mode="weights_only")
    # a library upgrade alone is not an architecture change
    upgraded = tmp_path / "upgraded"
    shutil.copytree(path, upgraded)
    m = json.loads((upgraded / "manifest.json").read_text())
    m["model_config"]["transformers_version"] = "0.0.1"
    (upgraded / "manifest.json").write_text(json.dumps(m))
    assert load_checkpoint(fresh(), upgraded)["ok"]


def test_a_different_data_source_refuses_full_resume_but_not_weights_only(trained):
    _, path = trained
    other_data = make_runner(DistEnv(), mb=2, model_seed=7, source=make_source(seed=99))
    with pytest.raises(CheckpointMismatchError, match="data fingerprint"):
        load_checkpoint(other_data, path)

    # a source that cannot say what it is cannot be matched to the checkpoint either
    class Anonymous:
        sequence_length = 16

        def __init__(self):
            self.inner = make_source()

        def next_global_batch(self):
            return self.inner.next_global_batch()

        def get(self, i):
            return self.inner.get(i)

        def state_dict(self):
            return self.inner.state_dict()

        def load_state_dict(self, s):
            self.inner.load_state_dict(s)

    with pytest.raises(CheckpointMismatchError, match="data fingerprint"):
        load_checkpoint(make_runner(DistEnv(), mb=2, source=Anonymous()), path)
    assert load_checkpoint(other_data, path, mode="weights_only")["ok"]


def test_a_changed_runspec_digest_refuses_full_resume(trained):
    _, path = trained
    with pytest.raises(CheckpointMismatchError, match="RunSpec digest"):
        load_checkpoint(fresh(), path, expected_runspec_digest="different")


def test_a_different_topology_refuses_full_resume(trained, tmp_path):
    _, path = trained
    forged = tmp_path / "forged"
    shutil.copytree(path, forged)
    manifest = json.loads((forged / "manifest.json").read_text())
    manifest["world_size"] = 2
    (forged / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(CheckpointMismatchError, match="world size 2"):
        load_checkpoint(fresh(), forged)
    # weights-only migration across topologies is allowed
    other = fresh()
    load_checkpoint(other, forged, mode="weights_only", verify_files=False)


def test_a_checkpoint_without_the_completion_marker_is_never_loaded(trained, tmp_path):
    _, path = trained
    broken = tmp_path / "no_marker"
    shutil.copytree(path, broken)
    (broken / "manifest.json").unlink()
    assert not is_complete(broken)
    for fn in (read_manifest, lambda p: load_checkpoint(fresh(), p)):
        with pytest.raises(CheckpointError, match="no manifest.json"):
            fn(broken)
    # a not-yet-published temporary directory is refused by name as well
    tmp = tmp_path / ".step-3.tmp-deadbeef"
    shutil.copytree(path, tmp)
    with pytest.raises(CheckpointError, match="temporary"):
        read_manifest(tmp)
    # and an incomplete flag in the manifest
    flagged = tmp_path / "flagged"
    shutil.copytree(path, flagged)
    m = json.loads((flagged / "manifest.json").read_text())
    m["complete"] = False
    (flagged / "manifest.json").write_text(json.dumps(m))
    assert not is_complete(flagged)
    with pytest.raises(CheckpointError, match="not a complete"):
        read_manifest(flagged)


def test_corrupted_or_truncated_files_are_detected(trained, tmp_path):
    _, path = trained
    bad = tmp_path / "bad"
    shutil.copytree(path, bad)
    victim = max((bad / "dcp").glob("*.distcp"), key=lambda p: p.stat().st_size)
    data = bytearray(victim.read_bytes())
    data[len(data) // 2] ^= 0xFF
    victim.write_bytes(bytes(data))
    with pytest.raises(CheckpointMismatchError, match="hash mismatch"):
        load_checkpoint(fresh(), bad)
    victim.write_bytes(bytes(data[:-10]))
    with pytest.raises(CheckpointMismatchError, match="size"):
        load_checkpoint(fresh(), bad)


def test_verification_after_load_catches_a_value_that_differs(trained):
    _runner, path = trained
    other = fresh()
    load_checkpoint(other, path)
    with torch.no_grad():
        other.adapter.params[3].view(-1)[0] += 1e-7
    report = ck._verify_loaded(other, read_manifest(path), set(ck.BRANCH_KNOWN), None)
    assert not report["ok"] and any("blake2b" in m for m in report["mismatches"])
    other.clock.successful_steps += 1
    other.optimizer.param_groups[0]["eps"] = 1e-3
    report = ck._verify_loaded(other, read_manifest(path), set(ck.BRANCH_KNOWN), None)
    joined = " ".join(report["mismatches"])
    assert "clock" in joined and "hyper-parameters" in joined


def test_save_is_atomic_and_never_overwrites(trained, tmp_path, monkeypatch):
    runner, path = trained
    before = sorted(p.name for p in path.rglob("*"))
    with pytest.raises(FileExistsError):
        save_checkpoint(runner, path, provenance=FAKE_PROVENANCE)
    assert sorted(p.name for p in path.rglob("*")) == before and is_complete(path)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(ck.dcp, "save", boom)
    target = tmp_path / "never"
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(runner, target, provenance=FAKE_PROVENANCE)
    assert not target.exists(), "a failed save must not leave a final directory"
    assert not list(tmp_path.glob(".never.tmp-*")), "and must clean its temporary directory"


def test_checkpoint_inside_shadow_is_refused(trained, tmp_path):
    runner, _ = trained
    with runner.shadow(), pytest.raises(CheckpointError, match="shadow"):
        save_checkpoint(runner, tmp_path / "inside", provenance=FAKE_PROVENANCE)


def test_weights_only_loads_the_model_and_nothing_else(trained):
    runner, path = trained
    other = fresh()
    report = load_checkpoint(other, path, mode="weights_only")
    assert report["ok"]
    assert all(
        torch.equal(p, q) for p, q in zip(other.adapter.params, runner.adapter.params, strict=True)
    )
    assert other.clock.as_dict() == type(other.clock)().as_dict()
    assert other.optimizer.state_dict()["state"] == {}
    assert other.source.state_dict()["position"] == 0


def test_branch_requires_an_explicit_known_inherit_list(trained):
    runner, path = trained
    with pytest.raises(CheckpointError, match="explicit"):
        load_checkpoint(fresh(), path, mode="branch")
    with pytest.raises(CheckpointError, match="explicit"):
        load_checkpoint(fresh(), path, mode="branch", inherit=[])
    with pytest.raises(CheckpointError, match="unknown inherit"):
        load_checkpoint(fresh(), path, mode="branch", inherit=["momentum_history"])
    with pytest.raises(NotImplementedError, match="clock"):
        load_checkpoint(fresh(), path, mode="branch", inherit=["model", "clock"])
    other = fresh()
    load_checkpoint(other, path, mode="branch", inherit=["model", "optimizer"])
    assert (
        state_digests(other)["param/model.norm.weight"]
        == state_digests(runner)["param/model.norm.weight"]
    )
    assert len(other.optimizer.state_dict()["state"]) == len(runner.optimizer.state_dict()["state"])
    assert other.clock.successful_steps == 0 and other.source.state_dict()["position"] == 0


def test_unknown_launch_mode(trained):
    with pytest.raises(CheckpointError, match="unknown launch mode"):
        load_checkpoint(fresh(), trained[1], mode="teleport")


def test_find_latest_ignores_incomplete_directories(trained, tmp_path):
    runner, path = trained
    runner.train_step()
    save_checkpoint(runner, tmp_path / "ck4", provenance=FAKE_PROVENANCE)
    (tmp_path / "junk").mkdir()
    shutil.copytree(path, tmp_path / "half")
    (tmp_path / "half" / "manifest.json").unlink()
    assert ck.find_latest(tmp_path) == tmp_path / "ck4"
    assert ck.find_latest(tmp_path / "junk") is None


def test_rank_files_and_resume_with_a_module_state(tmp_path):
    """A research module's replicated and rank-private state round-trips through the checkpoint."""

    class Counter:
        name = "counter"

        def __init__(self):
            self.t, self.private = torch.zeros(3), {"hits": 0}

        def state_dict(self):
            return {"t": self.t}

        def load_state_dict(self, s):
            self.t = s["t"].clone()

        def rank_state_dict(self):
            return dict(self.private)

        def load_rank_state_dict(self, s):
            self.private = dict(s)

        def after_backward(self, runner, ctx):
            pass

        def after_commit(self, runner, ctx):
            self.t += 1
            self.private["hits"] += 1

    def build():
        r = make_runner(DistEnv(), mb=2)
        mod = Counter()
        r.modules = [mod]
        return r, mod

    a, _ma = build()
    for _ in range(4):
        a.train_step()
    path = save_checkpoint(a, tmp_path / "m", provenance=FAKE_PROVENANCE)
    b, mb_ = build()
    load_checkpoint(b, path)
    assert torch.equal(mb_.t, torch.full((3,), 4.0)) and mb_.private == {"hits": 4}
    # a checkpoint that holds module state cannot be loaded into a runner without that module
    c = make_runner(DistEnv(), mb=2)
    with pytest.raises(CheckpointMismatchError, match="modules"):
        load_checkpoint(c, path)
    assert rt_helpers  # (module imported for fixtures above)
