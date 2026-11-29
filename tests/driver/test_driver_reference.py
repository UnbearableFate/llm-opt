"""The reference recipe (vendored muon-moe-routing) through the driver: tfg shards, loss-free bias that moves only
on successful steps, clipping per optimizer unit, the optimizer layer on its groups, resume."""

from __future__ import annotations

import math

import driver_helpers as dh
import pytest

from physopt.experiments import driver
from physopt.experiments.ledger import RunLedger
from physopt.experiments.runspec import load_runspec
from physopt.recipes.reference_data import DEFAULT_DATA_DIR, TfgShardSource
from physopt.runtime.checkpoint import load_tensors, read_manifest
from physopt.runtime.data import SyntheticSource
from physopt.runtime.dist import DistEnv

THREE = ("protocol.steps=3",)
RATE = 1e-3  # tfg BIAS_UPDATE_RATE


def bias_state(run):
    ck = dh.final_checkpoint(run)
    t = load_tensors(
        ck, [k for k in read_manifest(ck)["tensors"] if "bias_updates" in k or "router_bias" in k]
    )
    updates = int(next(v for k, v in t.items() if k.endswith("bias_updates")))
    biases = [v for k, v in t.items() if "router_bias" in k]
    return updates, biases


def test_reference_runs_three_steps_on_the_tfg_shards(tmp_path):
    run = dh.run_arm(tmp_path, dh.cfg("cpu_ref_tiny_adamw"), sets=THREE)
    m = dh.manifest(run)
    assert m["exit_reason"] == "steps_reached" and m["final_clock"]["successful_steps"] == 3
    assert (
        m["recipe"]["recipe"] == "reference_reproduction" and m["recipe"]["tier"] == "ref_tiny16k"
    )
    assert m["recipe"]["partition"] == "adamw" and list(m["recipe"]["clip"]["units"]) == ["adamw"]
    assert m["model"]["total_parameters"] > m["model"]["active_parameters"] > 0
    assert m["data"]["kind"] == "tfg_shards"
    rows = [r for r in dh.metrics(run) if r["accepted"]]
    assert len(rows) == 3
    for r in rows:
        chk = r["routing_check"]
        assert chk["ok"] and chk["layer_sums"] == [float(chk["k"] * r["n_tokens"])] * 2
        assert any(k.endswith("/bias_span") for k in r["routing"])
    updates, biases = bias_state(run)
    assert updates == 3  # one loss-free update per successful step
    assert all(float(b.abs().max()) <= 3 * RATE + 1e-9 for b in biases)
    assert any(float(b.abs().max()) > 0 for b in biases)


def test_the_shard_directory_and_revision_are_part_of_the_source_identity():
    kw = {"sequence_length": 64, "global_batch_sequences": 8, "seed": 0}
    plain = TfgShardSource(DEFAULT_DATA_DIR, "train", **kw)
    pinned = TfgShardSource(DEFAULT_DATA_DIR, "train", revision="62fe597", **kw)
    other = TfgShardSource(DEFAULT_DATA_DIR, "train", revision="deadbeef", **kw)
    assert len({plain.fingerprint(), pinned.fingerprint(), other.fingerprint()}) == 3
    spec = load_runspec(dh.REPO / dh.cfg("cpu_ref_tiny_adamw"))
    assert spec.data.shard_dir == str(DEFAULT_DATA_DIR)
    src = driver.SOURCE_FACTORIES["tfg_shards"](spec, 16_384)
    assert src.revision == spec.data.revision and src.data_dir == DEFAULT_DATA_DIR
    with pytest.raises(ValueError, match="16384"):
        driver.SOURCE_FACTORIES["tfg_shards"](spec, 32_000)


def clip_metrics(run):
    return [r["routing"] for r in dh.metrics(run) if r["accepted"]], [
        r["grad_norm"] for r in dh.metrics(run) if r["accepted"]
    ]


def post_clip_norm(m):
    """The global gradient norm after tfg's per-unit clipping, from the units' pre-clip norms."""
    total = 0.0
    for unit in ("adamw", "matrix"):
        if f"clip/{unit}/grad_norm" in m:
            n, coef = m[f"clip/{unit}/grad_norm"], m[f"clip/{unit}/coef"]
            total += (n * coef) ** 2
    return math.sqrt(total)


@pytest.mark.parametrize(
    ("adamw_clip", "muon_clip", "clipped", "free"),
    [(0.001, 1000.0, "adamw", "matrix"), (1000.0, 0.001, "matrix", "adamw")],
)
def test_clipping_is_per_optimizer_unit(tmp_path, adamw_clip, muon_clip, clipped, free):
    run = dh.run_arm(
        tmp_path,
        dh.cfg("cpu_ref_tiny_muon_eo_stock"),
        sets=(*THREE, f"reference.adamw_clip={adamw_clip}", f"reference.muon_clip={muon_clip}"),
    )
    m = dh.manifest(run)
    assert set(m["recipe"]["clip"]["units"]) == {"adamw", "matrix"}
    assert m["recipe"]["clip"]["units"]["matrix"]["clip_norm"] == muon_clip
    assert m["recipe"]["partition"] == "muon_except_router"
    metrics, grad_norms = clip_metrics(run)
    assert len(metrics) == 3
    for mm, gn in zip(metrics, grad_norms, strict=True):
        assert mm[f"clip/{clipped}/coef"] < 1.0, "the unit with the tiny threshold is clipped"
        assert mm[f"clip/{free}/coef"] == 1.0, "the other unit is left alone"
        assert mm[f"clip/{clipped}/grad_norm"] > 0.001
        # the Runner's own clipping is off: its grad_norm is the post-clip norm of the units together
        assert gn == pytest.approx(post_clip_norm(mm), rel=1e-5)


def test_the_optimizer_layer_drives_the_groups_of_a_tfg_partition(tmp_path):
    run = dh.run_arm(tmp_path, dh.cfg("cpu_ref_tiny_muon_eo_stock"), sets=THREE)
    ck = read_manifest(dh.final_checkpoint(run))
    comp = ck["optimizer"]["composite"]
    assert [p["name"] for p in comp["parts"]] == ["muon_eo_stock", "adamw_torch"]
    assert comp["roles"] == {
        "router": "adamw",
        "experts": "matrix",
        "shared": "matrix",
        "attention": "matrix",
        "dense": "matrix",
    }
    matrices = set(comp["owners"]["table"])
    assert matrices and all(
        ".experts." in n or ".shared_expert." in n or ".attn." in n or ".ffn." in n
        for n in matrices
    )
    assert not any(".router." in n or "embed" in n or "lm_head" in n for n in matrices)


def test_a_router_group_at_its_own_lr_is_tfgs_legacy_adamw_only(tmp_path):
    """The Runner's AdamW over tfg's groups honours reference.router_lr_multiplier; run it."""
    run = dh.run_arm(
        tmp_path, dh.cfg("cpu_ref_tiny_adamw"), sets=(*THREE, "reference.router_lr_multiplier=2.0")
    )
    groups = read_manifest(dh.final_checkpoint(run))["optimizer"]["param_groups"]
    by_name = {g["name"]: g["hyper"]["lr"] for g in groups}
    assert by_name["adamw/router"] == pytest.approx(2.0 * by_name["adamw/matrices"])


def test_reference_adamw_resume_is_bitwise_w1(tmp_path):
    cont, _, resumed = dh.continuous_and_resumed(tmp_path, dh.cfg("cpu_ref_tiny_adamw"))
    dh.assert_bitwise_equal_states(cont, resumed)
    updates, _ = bias_state(resumed)
    assert updates == 4  # the bias update counter and the router_bias buffers resumed exactly


def test_reference_eo_muon_resume_is_bitwise_on_two_ranks(tmp_path):
    cont, _, resumed = dh.continuous_and_resumed(
        tmp_path, dh.cfg("cpu_ref_tiny_muon_eo_stock"), world=2
    )
    rep = dh.assert_bitwise_equal_states(cont, resumed)
    assert rep["scalars"]["optimizer_private_equal"]
    assert read_manifest(dh.final_checkpoint(cont))["world_size"] == 2


def test_the_bias_moves_only_on_successful_steps_through_the_driver(tmp_path, monkeypatch):
    """One batch has no valid token: that step is rejected, and the loss-free bias and the exposure stay out of it."""
    overrides = [
        "model.name=ref_tiny",
        "data.kind=synthetic",
        "data.shard_dir=null",
        "data.revision=null",
        "data.num_sequences=96",
        "protocol.steps=3",
    ]
    spec = load_runspec(dh.REPO / dh.cfg("cpu_ref_tiny_adamw"), overrides)
    d = spec.data
    kw = {
        "vocab_size": 512,
        "sequence_length": d.sequence_length,
        "global_batch_sequences": d.global_batch_sequences,
        "num_sequences": d.num_sequences,
        "seed": spec.data_seed,
    }
    probe = SyntheticSource(**kw)
    probe.next_global_batch()
    second = probe.next_global_batch()  # the ids of the second global batch
    monkeypatch.setitem(
        driver.SOURCE_FACTORIES, "synthetic", lambda s, v: SyntheticSource(**kw, empty_ids=second)
    )
    out = driver.run_training(
        spec, DistEnv(), root=tmp_path / "runs", ledger=RunLedger(tmp_path / "l.jsonl")
    )
    assert out.ok and out.clock["successful_steps"] == 3 and out.clock["rejected_steps"] == 1
    ck = read_manifest(out.checkpoint)
    t = load_tensors(
        out.checkpoint, [k for k in ck["tensors"] if "bias_updates" in k or "exposure" in k]
    )
    assert int(next(v for k, v in t.items() if k.endswith("bias_updates"))) == 3
    exposure = next(v for k, v in t.items() if k.endswith("exposure"))
    tokens = out.clock["committed_main_tokens"]
    assert (
        float(exposure.sum()) == 2 * 2 * tokens
    )  # 2 mixture layers x top-2 x committed tokens only
    assert any(e["event"] == "step_rejected" for e in dh.events(out.run_dir))
    # the rejected step's row has no routing evidence of its own: null, not the previous step's numbers
    rows = dh.metrics(out.run_dir)
    (rejected,) = [r for r in rows if not r["accepted"]]
    assert rejected["reason"] == "no_valid_tokens" and rejected["n_tokens"] == 0
    assert rejected["routing_check"] is None and rejected["routing"] is None
    done = [r for r in rows if r["accepted"]]
    assert len(done) == 3 and all(r["routing_check"]["ok"] for r in done)
    assert done[0]["routing"] != done[1]["routing"]  # each accepted step has its own telemetry


def test_a_step_rejected_for_a_nonfinite_gradient_keeps_its_own_count_check(tmp_path, monkeypatch):
    """RV-0022#F8: the check ran on the rejected attempt (it was counted); its row keeps it. The telemetry of a
    rejected step stays null."""
    from physopt.experiments import assemble

    spec = load_runspec(
        dh.REPO / dh.cfg("cpu_ref_tiny_adamw"),
        ["runtime.nonfinite_policy=reject", "protocol.steps=3"],
    )
    original = assemble.build_runner

    def with_nan_on_step_two(*args, **kwargs):
        asm = original(*args, **kwargs)
        seen = {"n": 0}

        def inject(runner, ctx):
            seen["n"] += 1
            if seen["n"] == 2:  # after backward, before the finiteness check
                next(p for p in runner.adapter.params if p.grad is not None).grad.view(-1)[0] = (
                    float("nan")
                )

        asm.runner.add_post_backward_hook(inject)
        return asm

    monkeypatch.setattr(assemble, "build_runner", with_nan_on_step_two)
    out = driver.run_training(
        spec, DistEnv(), root=tmp_path / "runs", ledger=RunLedger(tmp_path / "l.jsonl")
    )
    assert out.ok and out.clock["successful_steps"] == 3 and out.clock["rejected_steps"] == 1
    rows = dh.metrics(out.run_dir)
    (rejected,) = [r for r in rows if not r["accepted"]]
    assert rejected["reason"] == "nonfinite" and rejected["n_tokens"] > 0
    chk = rejected["routing_check"]
    assert chk["ok"] and chk["n_tokens"] == rejected["n_tokens"]
    assert chk["layer_sums"] == [2.0 * rejected["n_tokens"]] * 2  # the attempt's own counts, k = 2
    assert rejected["routing"] is None
    accepted = [r for r in rows if r["accepted"]]
    assert len(accepted) == 3 and all(r["routing_check"]["ok"] for r in accepted)
    assert all(r["routing_check"]["n_tokens"] == r["n_tokens"] for r in accepted)
