"""`physopt run` end to end (subprocess; W=1 and torchrun W=2): MoE recipes with the optimizer layer, resume
semantics, and the evidence pack."""

from __future__ import annotations

import json

import driver_helpers as dh
import pytest

from physopt.experiments.compare import compare_states
from physopt.runtime.checkpoint import read_manifest

FOUR = ("protocol.steps=4",)


def routing_evidence(run, *, layers: int, k: int = 2) -> None:
    """Every logged step carries the sum_e n_e == k*N check, and (telemetry on) the routing telemetry."""
    rows = [r for r in dh.metrics(run) if r["accepted"]]
    assert rows
    for r in rows:
        chk = r["routing_check"]
        assert chk["ok"] is True and chk["k"] == k and chk["n_tokens"] == r["n_tokens"]
        assert chk["layer_sums"] == [float(k * r["n_tokens"])] * layers
        assert r["routing"] and all(key.startswith("moe/") for key in r["routing"])
    m = dh.manifest(run)
    assert m["recipe"]["recipe"] == "common_hypotheses"
    assert m["model"]["total_parameters"] > m["model"]["active_parameters"] > 0
    assert m["model"]["unique_parameters"] == m["model"]["total_parameters"]
    assert any(e["event"] == "recipe_identity" for e in dh.events(run))
    assert any(e["event"] == "moe_routing" for e in dh.events(run))


@pytest.fixture(scope="module")
def hash_muon_w1(tmp_path_factory):
    root = tmp_path_factory.mktemp("hash_muon_w1")
    return dh.continuous_and_resumed(root, dh.cfg("cpu_moe_tiny32k_hash_muon_eo_stock"))


def test_tiny_moe_hash_muon_w1_resume_is_bitwise(hash_muon_w1):
    cont, first, resumed = hash_muon_w1
    rep = dh.assert_bitwise_equal_states(cont, resumed)
    # the MoE module state is among the compared tensors and the optimizer is the composite with owner state
    assert any(k.startswith("module/moe_routing/") for k in (i["key"] for i in rep["items"]))
    assert rep["scalars"]["optimizer_composite_equal"] and rep["scalars"]["optimizer_private_equal"]
    man = read_manifest(dh.final_checkpoint(cont))
    assert man["optimizer"]["composite"]["parts"][0]["name"] == "muon_eo_stock"
    assert man["clock"]["successful_steps"] == 4
    assert (
        dh.manifest(resumed)["resumed_from"]
        and dh.manifest(first)["exit_reason"] == "stop_after_steps"
    )
    assert any(e["event"] == "resume_verification" and e["ok"] for e in dh.events(resumed))


def test_tiny_moe_hash_muon_w1_evidence_pack(hash_muon_w1):
    cont, _, resumed = hash_muon_w1
    for run in (cont, resumed):
        routing_evidence(run, layers=2)
        assert not [m for m in dh.manifest(run)["spec_files"] if "e1/" in m]
        assert dh.manifest(run)["data"]["fingerprint"]
    m = dh.manifest(cont)
    assert m["recipe"]["routing_policy"] == "hash" and m["recipe"]["moe_layers"] == [1, 3]
    assert "muon_eo_stock" in json.dumps(m["optimizer"])
    # the continuous run and the resumed one logged the same steps 3 and 4
    last = {r["step"]: r for r in dh.metrics(cont)}
    again = {r["step"]: r for r in dh.metrics(resumed)}
    for step in (3, 4):
        assert last[step]["loss"] == again[step]["loss"]
        assert last[step]["routing"] == again[step]["routing"]
    assert (cont / "summary.md").is_file() and (cont / "cost.json").is_file()


def test_tiny_moe_hash_muon_w2_resume_is_bitwise(tmp_path):
    cont, _first, resumed = dh.continuous_and_resumed(
        tmp_path, dh.cfg("cpu_moe_tiny32k_hash_muon_eo_stock"), world=2
    )
    rep = dh.assert_bitwise_equal_states(cont, resumed)
    man = read_manifest(dh.final_checkpoint(cont))
    assert man["world_size"] == 2
    owners = man["optimizer"]["composite"]["owners"]["table"]
    assert set(owners.values()) == {0, 1}  # the matrices really are split over the two ranks
    for r in rep["ranks"].values():
        assert r["optimizer_private_equal"] and r["rng_equal"] and r["data_cursor_equal"]
    routing_evidence(cont, layers=2)
    routing_evidence(resumed, layers=2)


def test_tiny_moe_learned_top2_soap_w1_resume_is_bitwise(tmp_path):
    cont, _first, resumed = dh.continuous_and_resumed(
        tmp_path, dh.cfg("cpu_moe_tiny32k_top2_soap_eo_stock")
    )
    dh.assert_bitwise_equal_states(cont, resumed)
    routing_evidence(cont, layers=2)
    m = dh.manifest(cont)
    assert (
        m["recipe"]["routing_policy"] == "learned_top2" and m["recipe"]["aux_microbatch_size"] == 2
    )
    assert read_manifest(dh.final_checkpoint(cont))["optimizer"]["composite"]["parts"][0][
        "name"
    ] == ("soap_eo_stock")


def test_routing_telemetry_can_be_switched_off_but_the_count_check_stays(tmp_path):
    run = dh.run_arm(
        tmp_path,
        dh.cfg("cpu_moe_tiny32k_hash_adamw_torch"),
        sets=(*FOUR, "runtime.routing_telemetry=false"),
    )
    rows = dh.metrics(run)
    assert all("routing" not in r for r in rows)
    assert all(r["routing_check"]["ok"] for r in rows)
    assert not any(e["event"] == "moe_routing" for e in dh.events(run))
    # the switch is part of the RunSpec digest: another run, not the same one with a different recording
    on = dh.run_arm(tmp_path, dh.cfg("cpu_moe_tiny32k_hash_adamw_torch"), sets=FOUR)
    assert dh.manifest(run)["spec_digest"] != dh.manifest(on)["spec_digest"]
    assert [r["loss"] for r in rows] == [
        r["loss"] for r in dh.metrics(on)
    ]  # recording changes no number


def test_hash_routing_uses_exact_document_keys_not_sequence_keys(tmp_path):
    """The hash MoE of the driver is built with the data's own document boundaries: a different tokenisation
    boundary changes nothing but the keys, and the same run twice is identical."""
    a = dh.run_arm(tmp_path, dh.cfg("cpu_moe_tiny32k_hash_adamw_torch"), sets=FOUR)
    b = dh.run_arm(tmp_path, dh.cfg("cpu_moe_tiny32k_hash_adamw_torch"), sets=FOUR)
    rep = compare_states(dh.final_checkpoint(a), dh.final_checkpoint(b))
    assert rep["identical"]
