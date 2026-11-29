"""run_training on CPU: evidence pack, ledger, stop rules, resume through the driver, compare-states."""

import json
import shutil
from pathlib import Path

import pytest

from physopt import cli
from physopt.experiments import driver
from physopt.experiments.compare import compare_states
from physopt.experiments.evidence import EVIDENCE_FILES, RunDir, read_jsonl
from physopt.experiments.ledger import RunLedger
from physopt.experiments.runspec import load_runspec
from physopt.runtime.checkpoint import CheckpointMismatchError, find_latest, read_manifest
from physopt.runtime.dist import DistEnv

CFG = Path(driver.__file__).parents[1] / "configs" / "smoke_tiny_cpu.yaml"


def run(tmp_path, overrides=(), **kw):
    spec = load_runspec(CFG, list(overrides))
    out = driver.run_training(
        spec, DistEnv(), root=tmp_path / "runs", ledger=RunLedger(tmp_path / "ledger.jsonl"), **kw
    )
    return spec, out


def test_a_run_leaves_a_complete_evidence_pack_and_ledger_records(tmp_path):
    spec, out = run(tmp_path)
    assert out.ok and out.exit_reason == "steps_reached" and out.clock["successful_steps"] == 8
    assert RunDir(out.run_dir, writer=False).missing_evidence() == []
    for name in EVIDENCE_FILES:
        assert (out.run_dir / name).stat().st_size > 0

    metrics = read_jsonl(out.run_dir / "metrics.jsonl")
    assert len(metrics) == 8
    m = metrics[3]
    for key in (
        "step",
        "clock",
        "loss",
        "lr",
        "grad_norm",
        "update_norm",
        "clip_coef",
        "clipped",
        "times",
        "mem",
        "n_tokens",
        "accepted",
        "tokens_per_s",
    ):
        assert key in m, key
    assert set(m["clock"]) == {
        "successful_steps",
        "consumed_tokens",
        "committed_main_tokens",
        "rejected_steps",
        "shadow_steps",
        "macro_steps",
        "param_version",
        "cumulative_decay",
    }
    assert {"data", "forward_backward", "clip", "optimizer"} <= set(m["times"])
    assert {"max_allocated", "max_reserved", "cpu_peak_rss"} == set(m["mem"]) and m["mem"][
        "cpu_peak_rss"
    ] > 0
    assert (
        metrics[0]["lr"] == 0.0 and metrics[2]["lr"] > 0
    )  # warmup from zero, a function of tokens
    assert [x["step"] for x in metrics] == list(range(1, 9))

    manifest = json.loads((out.run_dir / "manifest.json").read_text())
    assert manifest["status"] == "finished" and manifest["spec_digest"] == spec.digest()
    assert (
        manifest["spec"]["resources"]["max_main_tokens"] == 100000
    )  # the expanded spec is archived
    assert manifest["provenance"]["code"]["commit"] and "dirty" in manifest["provenance"]["code"]
    assert manifest["provenance"]["env"]["torch"]["version"]
    assert manifest["model"]["unique_parameters"] == 115_008
    assert manifest["model"]["shared"] == {"model.embed_tokens.weight": ["lm_head.weight"]}
    assert manifest["determinism"]["float32_matmul_precision"] == "highest"

    cost = json.loads((out.run_dir / "cost.json").read_text())
    assert cost["tokens"]["successful_steps"] == 8 and cost["work"]["microbatches"] > 0
    assert cost["gpu_seconds"] == 0 and cost["n_gpus"] == 0 and cost["wall_seconds"] > 0
    assert cost["peaks"][0]["cpu_peak_rss"] > 0

    summary = (out.run_dir / "summary.md").read_text()
    assert out.run_id in summary and "steps_reached" in summary and "loss: first" in summary

    ledger = RunLedger(tmp_path / "ledger.jsonl")
    start, end = ledger.read()
    assert (start["event"], end["event"]) == ("start", "end") and start["run_id"] == end[
        "run_id"
    ] == out.run_id
    assert start["spec_digest"] == spec.digest() and start["platform"] == "cpu"
    assert start["commit"] and "dirty" in start and start["evidence_dir"] == str(out.run_dir)
    assert (
        start["resources"]["max_gpu_hours"] == 0.25
        and start["matched_baseline"] == "smoke-tiny-cpu"
    )
    assert end["exit_reason"] == "steps_reached" and end["gpu_seconds"] == 0.0
    assert end["committed_main_tokens"] == out.clock["committed_main_tokens"]
    assert ledger.runs()[out.run_id]["exit_reason"] == "steps_reached"


def test_loss_decreases_on_the_learnable_synthetic_data(tmp_path):
    _, out = run(
        tmp_path, ["protocol.steps=40", "protocol.target_main_tokens=8000", "optimizer.lr=0.01"]
    )
    losses = [m["loss"] for m in read_jsonl(out.run_dir / "metrics.jsonl")]
    assert min(losses[-5:]) < losses[0] - 0.3


@pytest.mark.parametrize(
    "overrides,reason",
    [
        (
            [
                "protocol.steps=1000",
                "protocol.target_main_tokens=1000000",
                "resources.max_main_tokens=300",
            ],
            "max_main_tokens",
        ),
        (
            [
                "protocol.steps=1000",
                "protocol.target_main_tokens=400",
                "resources.max_main_tokens=1000000",
            ],
            "target_reached",
        ),
        (["resources.max_wall_hours=1.0e-12"], "max_wall_hours"),
    ],
)
def test_limits_stop_the_run_normally_and_are_recorded(tmp_path, overrides, reason):
    _, out = run(tmp_path, overrides)
    assert out.ok and out.exit_reason == reason
    manifest = json.loads((out.run_dir / "manifest.json").read_text())
    assert manifest["exit_reason"] == reason
    horizon = manifest["lr_horizon"]
    assert horizon["source"] == "protocol.target_main_tokens"
    assert horizon["truncated_by_cap"] is (
        horizon["target_main_tokens"] > horizon["max_main_tokens"]
    )
    assert RunLedger(tmp_path / "ledger.jsonl").read()[-1]["exit_reason"] == reason
    assert (out.run_dir / "summary.md").is_file() and out.checkpoint is not None
    if reason == "max_main_tokens":
        assert (
            300 <= out.clock["committed_main_tokens"] < 300 + 8 * 32
        )  # stopped by the first step past it


def test_gpu_cards_are_counted_per_cuda_rank():
    import torch

    assert driver.gpu_cards(DistEnv(world_size=4, device=torch.device("cuda", 0))) == 4
    assert driver.gpu_cards(DistEnv(world_size=4)) == 0  # CPU ranks occupy no card


def test_gpu_hours_limit_charges_cards_times_seconds(tmp_path, monkeypatch):
    """Pretend the (CPU) run occupies 2 cards: the GPU-hour limit trips and the ledger charges
    cards x seconds."""
    monkeypatch.setattr(driver, "gpu_cards", lambda env: 2)
    spec = load_runspec(
        CFG,
        [
            "resources.max_gpus=2",
            "resources.max_gpu_hours=1.0e-12",
            "protocol.steps=1000",
            "protocol.target_main_tokens=100000",
        ],
    )
    out = driver.run_training(
        spec, DistEnv(), root=tmp_path / "r", ledger=RunLedger(tmp_path / "l.jsonl")
    )
    assert out.ok and out.exit_reason == "max_gpu_hours"
    end = RunLedger(tmp_path / "l.jsonl").read()[-1]
    assert end["n_gpus"] == 2 and end["gpu_seconds"] > 0
    # charged for the whole invocation (model build, DDP construction, ...), not just the step loop
    assert end["gpu_seconds"] == pytest.approx(2 * end["wall_seconds"])
    cost = json.loads((out.run_dir / "cost.json").read_text())
    assert cost["n_gpus"] == 2 and cost["gpu_seconds"] == pytest.approx(end["gpu_seconds"])
    # asking for more cards than resources.max_gpus allows is refused before anything starts
    with pytest.raises(ValueError, match="max_gpus"):
        driver.run_training(
            load_runspec(CFG),
            DistEnv(),
            root=tmp_path / "r2",
            ledger=RunLedger(tmp_path / "l2.jsonl"),
        )


def _forge_usage(checkpoint: Path, dest: Path, wall: float, gpu: float) -> Path:
    shutil.copytree(checkpoint, dest)
    m = json.loads((dest / "manifest.json").read_text())
    m["extra"]["usage"] = {"wall_seconds": wall, "gpu_seconds": gpu}
    (dest / "manifest.json").write_text(json.dumps(m))
    return dest


def test_budgets_are_cumulative_over_resumes(tmp_path, monkeypatch):
    _, first = run(tmp_path, stop_after_steps=3)
    usage = read_manifest(first.checkpoint)["extra"]["usage"]
    assert usage["wall_seconds"] > 0 and usage["gpu_seconds"] == 0  # CPU: no cards
    _, second = run(tmp_path, resume=first.checkpoint)
    cost = json.loads((second.run_dir / "cost.json").read_text())
    assert cost["prior_wall_seconds"] == pytest.approx(usage["wall_seconds"])
    assert cost["cumulative_wall_seconds"] == pytest.approx(
        usage["wall_seconds"] + cost["wall_seconds"]
    )
    end = RunLedger(tmp_path / "ledger.jsonl").read()[-1]
    assert end["cumulative_wall_seconds"] == pytest.approx(cost["cumulative_wall_seconds"])

    # a resume does not get a fresh budget: what the earlier invocations spent counts
    spent = _forge_usage(first.checkpoint, tmp_path / "spent", wall=0.25 * 3600 + 1, gpu=0.0)
    _, out = run(tmp_path, resume=spent)
    assert out.exit_reason == "max_wall_hours" and out.clock["successful_steps"] == 3

    monkeypatch.setattr(driver, "gpu_cards", lambda env: 1)
    spent_gpu = _forge_usage(
        first.checkpoint, tmp_path / "spent_gpu", wall=1.0, gpu=0.25 * 3600 + 1
    )
    _, out = run(tmp_path, resume=spent_gpu)
    assert out.exit_reason == "max_gpu_hours" and out.clock["successful_steps"] == 3
    cost = json.loads((out.run_dir / "cost.json").read_text())
    assert cost["cumulative_gpu_seconds"] > 0.25 * 3600 and cost["gpu_seconds"] < 60


def test_backend_single_refuses_a_multi_rank_launch(tmp_path):
    spec = load_runspec(CFG)
    with pytest.raises(ValueError, match="backend is 'single'"):
        driver.run_training(
            spec, DistEnv(world_size=2), root=tmp_path / "r", ledger=RunLedger(tmp_path / "l.jsonl")
        )


def test_stop_and_resume_through_the_driver_equals_a_continuous_run(tmp_path):
    _spec, whole = run(tmp_path)
    _, first = run(tmp_path, stop_after_steps=4)
    assert first.exit_reason == "stop_after_steps" and first.clock["successful_steps"] == 4
    # resume from the *run directory*: the latest complete checkpoint is found
    _, second = run(tmp_path, resume=first.run_dir)
    assert second.exit_reason == "steps_reached" and second.clock["successful_steps"] == 8

    report = compare_states(whole.checkpoint, second.checkpoint)
    assert report["identical"], {k: v for k, v in report.items() if k != "items"}
    assert report["max_abs"] == 0.0 and report["dtype_all_equal"]

    events = read_jsonl(second.run_dir / "events.jsonl")
    ver = next(e for e in events if e["event"] == "resume_verification")
    assert ver["ok"] and ver["mismatches"] == [] and ver["tensors_checked"] > 30
    assert json.loads((second.run_dir / "manifest.json").read_text())["resumed_from"] == str(
        first.checkpoint
    )
    assert "resume verification" in (second.run_dir / "summary.md").read_text()
    ledger_runs = RunLedger(tmp_path / "ledger.jsonl").runs()
    assert ledger_runs[second.run_id]["resumed_from"] == str(first.checkpoint)
    assert find_latest(first.run_dir / "checkpoints") == first.checkpoint


def test_resume_under_a_different_runspec_is_refused_and_recorded(tmp_path):
    _, first = run(tmp_path, stop_after_steps=3)
    with pytest.raises(CheckpointMismatchError, match="RunSpec digest"):
        run(tmp_path, ["optimizer.lr=0.5"], resume=first.checkpoint)
    last = RunLedger(tmp_path / "ledger.jsonl").read()[-1]
    assert last["event"] == "end" and last["exit_reason"].startswith(
        "error: CheckpointMismatchError"
    )


def test_nonfinite_under_fail_run_ends_the_run_with_evidence(tmp_path):
    _, out = run(tmp_path, ["optimizer.lr=1.0e30", "protocol.steps=20"])
    assert not out.ok and out.exit_reason == "nonfinite_fail_run"
    assert RunDir(out.run_dir, writer=False).missing_evidence() == [
        "checkpoints/<complete checkpoint>"
    ]
    events = read_jsonl(out.run_dir / "events.jsonl")
    assert any(e["event"] == "step_rejected" and e["reason"] == "nonfinite" for e in events)
    assert any(e["event"] == "run_failed" for e in events)
    assert RunLedger(tmp_path / "ledger.jsonl").read()[-1]["exit_reason"] == "nonfinite_fail_run"


def test_nonfinite_under_reject_keeps_going(tmp_path):
    _, out = run(
        tmp_path,
        [
            "optimizer.lr=1.0e30",
            "protocol.steps=3",
            "runtime.nonfinite_policy=reject",
            "protocol.max_consecutive_rejections=3",
        ],
    )
    assert out.exit_reason in {"too_many_rejections", "steps_reached"}
    assert out.clock["rejected_steps"] >= 1
    assert (
        out.clock["committed_main_tokens"] < out.clock["consumed_tokens"]
    )  # rejected tokens: consumed only


def test_fixed_tokens_data_is_wired_to_the_data_stream(tmp_path):
    # E-1 connected data.kind=fixed_tokens to the pinned data stream (T-0003); a manifest that
    # does not exist is an error of the data layer, not a silent fallback to synthetic data.
    with pytest.raises(FileNotFoundError):
        run(tmp_path, ["data.kind=fixed_tokens", "data.manifest=some.json"])


def test_compare_states_cli(tmp_path, capsys):
    _, a = run(tmp_path)
    _, b = run(tmp_path, ["optimizer.lr=0.5"])  # same steps, different trajectory
    out_json = tmp_path / "cmp.json"
    assert (
        cli.main(["compare-states", str(a.checkpoint), str(a.checkpoint), "--require-equal"]) == 0
    )
    assert json.loads(capsys.readouterr().out)["identical"] is True
    assert (
        cli.main(
            [
                "compare-states",
                str(a.checkpoint),
                str(b.checkpoint),
                "--require-equal",
                "--out",
                str(out_json),
            ]
        )
        == 1
    )
    report = json.loads(out_json.read_text())
    assert report["identical"] is False and report["max_abs"] > 0 and report["n_differing"] > 0
    assert report["dtype_all_equal"] is True
    worst = max(report["items"], key=lambda i: i["max_abs"])
    assert {"key", "dtype_a", "dtype_b", "max_abs", "max_rel", "rel_l2", "bitwise_equal"} <= set(
        worst
    )
    assert read_manifest(a.checkpoint)["clock"]["successful_steps"] == 8


def test_cli_smoke_on_cpu(tmp_path, capsys):
    cfg = str(CFG)
    assert cli.main(["smoke", "--config", cfg, "--runs-root", str(tmp_path / "runs")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["problems"] == []
    assert report["first"]["exit_reason"] == "stop_after_steps"
    assert report["second"]["exit_reason"] == "steps_reached"
    assert report["second"]["clock"]["successful_steps"] == 8
