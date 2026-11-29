"""Dense 42M on the local CUDA device with synthetic data: 10 steps + save/resume, evidence complete.

Only shows that it runs and the evidence pack is complete; the formal GPU acceptance is E-1. Skipped
(visibly, see the reason in the summary) when CUDA is not available.
"""

import json
from pathlib import Path

import pytest
import torch

from physopt.experiments import driver
from physopt.experiments.evidence import RunDir, read_jsonl
from physopt.experiments.ledger import RunLedger
from physopt.experiments.runspec import load_runspec
from physopt.runtime.dist import init_dist

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available: GPU smoke NOT run"
)
CFG = Path(driver.__file__).parents[1] / "configs" / "smoke_dense42m_l4.yaml"


@pytest.mark.parametrize("deterministic", [False, True], ids=["default", "deterministic"])
def test_dense_42m_smoke_on_cuda(tmp_path, deterministic):
    spec = load_runspec(CFG, [f"runtime.deterministic={str(deterministic).lower()}"])
    env = init_dist("cuda")
    ledger = RunLedger(tmp_path / "ledger.jsonl")
    torch.cuda.reset_peak_memory_stats()
    report = driver.run_smoke(spec, env, root=tmp_path / "runs", ledger=ledger)
    assert report["ok"], report["problems"]
    first, second = report["first"], report["second"]
    assert first["exit_reason"] == "stop_after_steps" and second["exit_reason"] == "steps_reached"
    assert second["clock"]["successful_steps"] == 10 and second["clock"]["rejected_steps"] == 0
    assert second["gpu_seconds"] > 0

    for leg in (first, second):
        run = Path(leg["run_dir"])
        assert RunDir(run, writer=False).missing_evidence() == []
        manifest = json.loads((run / "manifest.json").read_text())
        assert manifest["model"]["unique_parameters"] == 41_689_600
        assert manifest["precision"] == {"params": "torch.float32", "autocast": "torch.bfloat16"}
        assert manifest["determinism"]["deterministic_algorithms"] is deterministic
        assert manifest["platform"] in {"L4", "GH200"} or "NVIDIA" in manifest["platform"]
        metrics = read_jsonl(run / "metrics.jsonl")
        assert all(m["accepted"] and torch.isfinite(torch.tensor(m["loss"])) for m in metrics)
        assert all(m["mem"]["max_allocated"] > 0 and m["mem"]["max_reserved"] > 0 for m in metrics)
        cost = json.loads((run / "cost.json").read_text())
        assert cost["n_gpus"] == 1 and cost["peaks"][0]["max_allocated"] > 0
        assert cost["gpu_seconds"] > 0 and cost["gpu_seconds"] <= cost["wall_seconds"]
    ver = next(
        e
        for e in read_jsonl(Path(second["run_dir"]) / "events.jsonl")
        if e["event"] == "resume_verification"
    )
    assert ver["ok"] and ver["mismatches"] == [] and ver["tensors_checked"] > 100
    end = ledger.read()[-1]
    assert end["event"] == "end" and end["n_gpus"] == 1 and end["gpu_seconds"] > 0
    assert any(r["platform"] != "cpu" for r in ledger.runs().values())
