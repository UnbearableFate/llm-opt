from __future__ import annotations

import copy
import math
import os
import subprocess
import sys

import pytest

from physopt.data.manifest import data_root
from physopt.experiments.e3_miyabi import run_arm
from physopt.experiments.e3_protocol import (
    EO_COMMIT,
    ROOT,
    VENDOR_COMMIT,
    InvalidRun,
    check_topology,
    make_plan,
    runspec,
)
from physopt.experiments.e3_report import calibration_limits, read_json, summarize, validate_trace
from physopt.optim.owners import assign_owners

MODULE = "physopt.experiments.e3_miyabi"


def command(*args, world=1):
    launcher = (
        ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"] if world == 2 else []
    )
    environ = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    invocation = [sys.executable, *launcher, "-m", MODULE, *map(str, args)]
    result = subprocess.run(
        invocation, cwd=ROOT, env=environ, text=True, capture_output=True, timeout=180, check=False
    )
    assert result.returncode == 0, f"{invocation}\n{result.stdout}\n{result.stderr}"


def test_e3_timing_and_pair_use_pinned_e2_specs():
    cases = {
        "dense42m": ("dense_42m", "adamw_torch"),
        "dense110m": ("dense_110m", "adamw_torch"),
        "m67_hash": ("moe_m67", "muon_eo_stock"),
    }
    for case, identity in cases.items():
        plan = make_plan(f"timing_{case}", 0, "miyabi")
        spec = runspec(plan)
        assert (plan.world, plan.warmup, plan.config["steps"], plan.steps) == (1, 20, 100, 120)
        assert (spec.model.name, spec.optimizer.name) == identity
        assert (spec.data.domain, spec.data.split) == ("text", "train")
        assert spec.target_main_tokens == 120 * 1024 * 16
        assert not spec.runtime.routing_telemetry
    first, second = (runspec(make_plan(arm, 0, "miyabi")) for arm in ("muon_w1", "muon_w2"))
    assert first.data == second.data and first.optimizer == second.optimizer
    assert first.runtime.microbatch_size == second.runtime.microbatch_size
    assert first.model.precision == second.model.precision == "fp32"
    assert first.optimizer.matrix["fp32_matmul_prec"] == "highest"
    assert first.optimizer.owner_rule == "layer_round_robin"


def test_layer_owner_groups_the_whole_layer():
    params = [
        (f"model.layers.{layer}.{name}", 64)
        for layer in range(4)
        for name in ("mlp.up_proj.weight", "self_attn.q_proj.weight")
    ]
    actual = assign_owners(params, 2, "layer_round_robin")
    assert list(actual.table.values()) == [0, 0, 1, 1, 0, 0, 1, 1]
    with pytest.raises(ValueError, match="transformer layer"):
        assign_owners([("unclassified.weight", 64)], 2, "layer_round_robin")


def test_calibration_floors_and_rejects_bad_noise():
    observations = {
        "repeat": {"loss_abs": 0, "parameter_rel_l2": 2e-7, "parameter_max_abs": 0},
        "reverse": {"loss_abs": 2e-6, "parameter_rel_l2": 0, "parameter_max_abs": 0},
    }
    assert calibration_limits(observations) == {
        "loss_abs": 8e-6,
        "parameter_rel_l2": 1e-6,
        "parameter_max_abs": 1e-6,
    }
    observations["reverse"]["loss_abs"] = float("nan")
    with pytest.raises(InvalidRun, match="finite"):
        calibration_limits(observations)
    observations["reverse"]["loss_abs"] = 1
    with pytest.raises(InvalidRun, match="ceiling"):
        calibration_limits(observations)


def gh200_rank(rank, device="cuda:0"):
    host = f"node-{rank}"
    return {
        "topology": {
            "rank": rank,
            "world_size": 2,
            "local_rank": 0,
            "device": device,
            "launcher": "mpirun",
            "backend": "nccl",
        },
        "actual_backend": "nccl",
        "collective_sum": 3,
        "hostname": host,
        "boot_id": host,
        "lock_blob": "a" * 40,
        "python_prefix": "/envs/aaaaaaaaaaaa-cu130",
        "doctor": {
            "hostname": host,
            "cpu": {"arch": "aarch64"},
            "repo": {"commit": "b" * 40, "dirty": False, "vendor_head": VENDOR_COMMIT},
            "emerging_optimizers": {"commit": EO_COMMIT},
            "torch": {
                "version": "2.12.1+cu130",
                "cuda_available": True,
                "cuda_version": "13.0",
                "nccl_version": "2.29.2",
                "distributed_backends": {"nccl": True},
            },
            "gpu": {
                "driver_version": "580.100",
                "devices": [
                    {
                        "name": "NVIDIA GH200 120GB",
                        "index": 0,
                        "total_memory_bytes": 128_000_000_000,
                    },
                ],
            },
        },
    }


def test_miyabi_topology_checks_actual_backend_and_two_hosts():
    plan = make_plan("muon_w2", 0, "miyabi")
    ranks = [gh200_rank(0), gh200_rank(1)]
    allocation = ["node-0.miyabi", "node-1.miyabi"]
    check_topology(plan, ranks, allocation)
    ranks[1]["boot_id"] = ranks[0]["boot_id"]
    with pytest.raises(InvalidRun, match="distinct PBS nodes"):
        check_topology(plan, ranks, allocation)
    ranks[1] = gh200_rank(1)
    ranks[1]["actual_backend"] = "gloo"
    with pytest.raises(InvalidRun, match="process group"):
        check_topology(plan, ranks, allocation)
    ranks[1] = gh200_rank(1)
    ranks[1]["doctor"]["cpu"]["arch"] = "x86_64"
    with pytest.raises(InvalidRun, match="aarch64"):
        check_topology(plan, ranks, allocation)


def test_missing_calibration_fails_before_launch(tmp_path):
    plan = make_plan("adamw_w2", 0, "cpu-contract")
    with pytest.raises(InvalidRun, match="frozen W1 calibration before launch"):
        run_arm(plan, tmp_path / "out", tmp_path, None)
    assert not (tmp_path / "out").exists()


def test_summary_refuses_missing_measurements(tmp_path):
    report = summarize(tmp_path, 0, "miyabi")
    assert not report["pass"]
    assert "timing_m67_hash" in report["invalid_arms"]
    assert "muon_w2" in report["invalid_arms"]


@pytest.mark.skipif(
    not (data_root() / "v1" / "text" / "train.tokens.npy").is_file(),
    reason="needs staged text.train v1",
)
@pytest.mark.parametrize("pair", ["adamw", "muon"])
def test_real_w1_calibration_and_w2_gloo(tmp_path, pair):
    root = tmp_path
    reference = root / f"{pair}_w1"
    for suffix in ("w1", "w1_repeat", "w1_reverse"):
        name = f"{pair}_{suffix}"
        extra = ["--reference", reference] if suffix != "w1" else []
        command("run-arm", "--profile", "cpu-contract", "--arm", name, "--out", root / name, *extra)
    command("freeze", "--profile", "cpu-contract", "--pair", pair, "--root", root)
    certificate = root / f"{pair}-calibration.json"
    trace_path = root / f"{pair}_w2"
    command(
        "run-arm",
        "--profile",
        "cpu-contract",
        "--arm",
        f"{pair}_w2",
        "--out",
        trace_path,
        "--reference",
        reference,
        "--calibration",
        certificate,
        world=2,
    )
    assert read_json(trace_path / "manifest.json")["metrics"]["passed"] is True
    trace = read_json(trace_path / "trace.json")
    plan = make_plan(f"{pair}_w2", 0, "cpu-contract")
    assert trace["ranks"][0]["actual_backend"] == "gloo"
    assert len(trace["steps"]) == 3
    offline = copy.deepcopy(trace)
    row = offline["steps"][1]
    row["lr"] = math.nextafter(row["lr"], math.inf)
    for state in row["rank_states"]:
        state["lr"] = row["lr"]
    assert validate_trace(plan, offline)["passed"] is True
    if pair == "muon":
        invalid = copy.deepcopy(trace)
        invalid["steps"][0]["rank_states"][1]["private_state"].clear()
        with pytest.raises(InvalidRun, match="owner state"):
            validate_trace(plan, invalid)
    trace["steps"][0]["loss"] = float("inf")
    with pytest.raises(InvalidRun, match="finite"):
        validate_trace(plan, trace)
