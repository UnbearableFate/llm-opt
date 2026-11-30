"""Routing evidence of the MoE recipes at every step (also between metric samples), and the hash document keys
the driver binds to a packed sequence with two documents."""

from __future__ import annotations

import driver_helpers as dh
import pytest
import torch

from physopt.data.tokenizer import EOS_ID
from physopt.experiments import assemble, driver
from physopt.experiments import models as model_registry
from physopt.experiments.ledger import RunLedger
from physopt.experiments.runspec import load_runspec
from physopt.recipes.common_hypotheses import dataset_spans, sequence_group_key_fn
from physopt.runtime.checkpoint import load_rank_state
from physopt.runtime.data import collate
from physopt.runtime.dist import DistEnv


def test_routing_evidence_is_written_at_every_step_when_metrics_are_sampled(tmp_path):
    run = dh.run_arm(
        tmp_path,
        dh.cfg("cpu_moe_tiny32k_hash_adamw_torch"),
        sets=("protocol.steps=4", "protocol.log_every=2"),
    )
    rows = dh.metrics(run)
    assert [r["step"] for r in rows] == [1, 2, 3, 4]  # one row per step
    for r in rows:
        assert r["accepted"] and r["routing_check"]["ok"]
        assert r["routing_check"]["layer_sums"] == [2.0 * r["n_tokens"]] * 2
        assert (
            r["routing"] and r["routing"]["moe/L1/experts_active"] > 0
        )  # telemetry of that very step
    sampled = [r["step"] for r in rows if r["sampled"]]
    assert sampled == [2, 4]  # log_every = 2: the ordinary metrics are sampled as before
    for r in rows:
        assert ("loss" in r) == r["sampled"] and ("times" in r) == r["sampled"]
    # the telemetry belongs to its own step: it changes from one step to the next
    assert rows[0]["routing"] != rows[1]["routing"]
    assert (run / "summary.md").read_text().count(
        "loss: first"
    ) == 1  # the summary reads the full rows only
    # telemetry off: the check stays on every step, the telemetry block is absent
    off = dh.run_arm(
        tmp_path,
        dh.cfg("cpu_moe_tiny32k_hash_adamw_torch"),
        sets=("protocol.steps=3", "protocol.log_every=2", "runtime.routing_telemetry=false"),
    )
    rows = dh.metrics(off)
    assert len(rows) == 3 and all(r["routing_check"]["ok"] and "routing" not in r for r in rows)


def test_a_resumed_run_keeps_the_last_committed_check(tmp_path):
    cont, _, resumed = dh.continuous_and_resumed(
        tmp_path, dh.cfg("cpu_moe_tiny32k_hash_adamw_torch")
    )
    for run in (cont, resumed):
        mod = load_rank_state(dh.final_checkpoint(run), 0)["modules"][0]
        assert mod["last_check"]["ok"] and mod["last_check"]["n_tokens"] > 0
    assert (
        load_rank_state(dh.final_checkpoint(cont), 0)["modules"]
        == load_rank_state(dh.final_checkpoint(resumed), 0)["modules"]
    )


def test_the_driver_keys_each_document_of_a_packed_sequence_separately(monkeypatch):
    """Not a determinism check: the callback ``assemble`` binds to a hash model gives the tokens before and after
    an EOS the keys of two different documents, where a sequence-level key would give them one."""
    monkeypatch.chdir(dh.REPO)
    spec = load_runspec(dh.REPO / dh.cfg("cpu_moe_tiny32k_hash_adamw_torch"))
    info = model_registry.model_info(spec.model.name)
    source = driver.SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    spans = dataset_spans(source.dataset)
    found = None
    for _ in range(60):
        found = next((i for i in source.next_global_batch() if len(spans(i)) >= 2), None)
        if found is not None:
            break
    assert found is not None, "no packed sequence with two documents in the first 60 batches"
    first_doc, second_doc = spans(found)[:2]
    assert first_doc != second_doc

    sample = source.get(found)
    mb = collate([sample], source.sequence_length)
    first_eos = int((sample.input_ids == EOS_ID).nonzero()[0])

    env = DistEnv()
    adapter = assemble.build_adapter(spec, seed=0, device="cpu")
    optimizer = assemble.build_optimizer_for(spec, adapter, env)
    asm = assemble.build_runner(spec, env, adapter, source, optimizer, driver.runner_config(spec))
    recorder = (
        asm.runner.adapter.model._recorder
    )  # what the model asks for the keys of a training forward
    bound = recorder.doc_key_fn
    keys = bound(mb)[0]
    assert (keys[: first_eos + 1] == first_doc).all()  # the EOS belongs to the document it ends
    assert keys[first_eos + 1] == second_doc
    seq_level = sequence_group_key_fn()(mb)[0]
    assert torch.unique(seq_level).numel() == 1 and not torch.equal(keys, seq_level)
    # a training forward gets exactly these keys (the Runner binds the microbatch it is running)
    shape = (1, sample.input_ids.numel())
    assert recorder.doc_keys(shape, torch.device("cpu")) is None  # nothing bound outside a forward
    asm.runner.current_microbatch = mb
    try:
        recorded = recorder.doc_keys(shape, torch.device("cpu"))
    finally:
        asm.runner.current_microbatch = None
    assert torch.equal(recorded, keys)


@pytest.mark.parametrize("name", ["cpu_moe_tiny32k_hash_adamw_torch"])
def test_hash_assembly_refuses_data_without_document_boundaries(name, monkeypatch):
    monkeypatch.chdir(dh.REPO)
    spec = load_runspec(dh.REPO / dh.cfg(name))
    info = model_registry.model_info(spec.model.name)
    source = driver.SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    synthetic = driver.SOURCE_FACTORIES["synthetic"](spec, info.vocab)
    assert hasattr(source, "dataset") and not hasattr(synthetic, "dataset")
    with pytest.raises(ValueError, match="no sequence-level fallback"):
        assemble._hash_doc_key_fn(synthetic)


@pytest.mark.parametrize("config", ["cpu_ref_tiny_adamw", "cpu_moe_tiny32k_hash_adamw_torch"])
def test_fail_run_writes_the_rejected_attempts_row_and_the_run_still_fails(
    config, tmp_path, monkeypatch
):
    """RV-0025#F1: with the shipped ``nonfinite_policy: fail_run`` the error leaves ``train_step`` before any row is
    written. The attempt was counted and checked, so its row (check kept, telemetry null) is written first; the
    run ends as failed all the same."""
    monkeypatch.chdir(dh.REPO)
    spec = load_runspec(dh.REPO / dh.cfg(config), ["protocol.steps=3"])
    assert spec.runtime.nonfinite_policy == "fail_run"
    dh.inject_nan_gradient(monkeypatch, 2)
    out = driver.run_training(
        spec, DistEnv(), root=tmp_path / "runs", ledger=RunLedger(tmp_path / "l.jsonl")
    )
    assert not out.ok and out.exit_reason == "nonfinite_fail_run"
    m = dh.manifest(out.run_dir)
    assert m["status"] == "failed" and m["final_clock"]["rejected_steps"] == 1
    assert any(e["event"] == "run_failed" for e in dh.events(out.run_dir))
    rows = dh.metrics(out.run_dir)
    assert [r["accepted"] for r in rows] == [True, False]
    rejected = rows[1]
    assert rejected["reason"] == "nonfinite" and rejected["n_tokens"] > 0
    chk = rejected["routing_check"]
    assert chk["ok"] and chk["n_tokens"] == rejected["n_tokens"]
    assert chk["layer_sums"] == [2.0 * rejected["n_tokens"]] * len(chk["layer_sums"])
    assert rejected["routing"] is None  # telemetry belongs to committed steps
    assert rows[0]["routing"] and rows[0]["routing_check"]["ok"]


def test_a_dense_fail_run_is_unchanged(tmp_path, monkeypatch):
    """No routing module: a Dense run that fails on a non-finite gradient writes the same rows as before."""
    monkeypatch.chdir(dh.REPO)
    spec = load_runspec(dh.REPO / dh.cfg("cpu_dense_tiny32k_adamw_torch"), ["protocol.steps=3"])
    dh.inject_nan_gradient(monkeypatch, 2)
    out = driver.run_training(
        spec, DistEnv(), root=tmp_path / "runs", ledger=RunLedger(tmp_path / "l.jsonl")
    )
    assert not out.ok and out.exit_reason == "nonfinite_fail_run"
    assert [r["accepted"] for r in dh.metrics(out.run_dir)] == [True]
