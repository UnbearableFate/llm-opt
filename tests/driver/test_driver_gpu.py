"""GPU smoke through the CLI on the local L4: 5 steps each of M67 hash + EO Muon and Dense 42M + EO SOAP on the
real fixed-token data, with the complete evidence pack. Only shows the arms run (s/step and peak memory are
estimates for E-2 planning, not timing evidence). Skipped, visibly, without CUDA."""

from __future__ import annotations

import json

import driver_helpers as dh
import pytest
import torch

from physopt.experiments.evidence import EVIDENCE_FILES, RunDir

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")

CASES = [
    ("l4_moe_m67_hash_muon_eo_stock", "moe"),
    ("l4_dense42m_soap_eo_stock", "dense"),
]


@pytest.mark.parametrize(("config", "kind"), CASES)
def test_l4_smoke_five_steps(config, kind, tmp_path):
    run = dh.run_arm(tmp_path, dh.cfg(config), sets=("protocol.steps=5",), timeout=1800)
    assert RunDir(run, writer=False).missing_evidence() == []
    assert all((run / n).is_file() for n in EVIDENCE_FILES)
    m = dh.manifest(run)
    assert (
        m["status"] == "finished" and m["exit_reason"] == "steps_reached" and m["platform"] == "L4"
    )
    assert m["final_clock"]["successful_steps"] == 5 and m["final_checkpoint"]
    rows = dh.metrics(run)
    assert len(rows) == 5 and all(
        r["accepted"] and torch.isfinite(torch.tensor(r["loss"])) for r in rows
    )
    assert all(r["mem"]["max_allocated"] > 0 for r in rows)
    if kind == "moe":
        assert (
            m["recipe"]["routing_policy"] == "hash"
            and m["model"]["active_parameters"] == 41_705_984
        )
        assert all(
            r["routing_check"]["ok"]
            and r["routing_check"]["layer_sums"] == [2.0 * r["n_tokens"]] * 4
            for r in rows
        )
    steady = [sum(r["times"].values()) for r in rows[1:]]
    print(
        json.dumps(
            {
                "config": config,
                "s_per_step_steady": sum(steady) / len(steady),
                "peak_allocated_gib": max(r["mem"]["max_allocated"] for r in rows) / 2**30,
                "peak_reserved_gib": max(r["mem"]["max_reserved"] for r in rows) / 2**30,
            }
        )
    )
