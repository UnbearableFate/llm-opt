"""Tiny CPU end to end: replay, primary arms, 512-style extension, analysis, CLI."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import yaml
from h07p1_helpers import EARLY, FORK

from physopt.experiments.h07_p1.__main__ import main
from physopt.experiments.h07_p1.analysis import analyze
from physopt.experiments.h07_p1.arms import read_arm_evals
from physopt.experiments.h07_p1.config import ForkPoint
from physopt.experiments.h07_p1.pipeline import run_fork


@pytest.fixture(scope="module")
def e2e(tiny):
    out = tiny["root"] / "e2e"
    cfg = tiny["cfg"]
    primary = run_fork(cfg, "T", out, env=tiny["env"], ledger=tiny["ledger"])
    ext = run_fork(cfg, "T", out, env=tiny["env"], ledger=tiny["ledger"], tag="ext")
    summary = analyze(cfg, out)
    return {**tiny, "out": out, "primary": primary, "ext": ext, "summary": summary}


def test_layout_and_run_records(e2e):
    root = e2e["out"] / "T"
    assert (root / "replay" / "replay.json").is_file()
    for tag in ("primary", "ext"):
        assert (root / tag / "run.json").is_file() and (
            root / tag / "grid" / "summary.json"
        ).is_file()
    assert e2e["primary"]["grid_ok"] and e2e["ext"]["grid_ok"]
    assert e2e["primary"]["arms"] == ["full", "proj2", "proj4", "comp2", "fresh2", "fresh4"]
    assert (e2e["out"] / "summary.json").is_file() and (e2e["out"] / "summary.md").is_file()
    with pytest.raises(FileExistsError):
        run_fork(e2e["cfg"], "T", e2e["out"], env=e2e["env"], ledger=e2e["ledger"])


def test_evaluation_files_per_arm_and_step(e2e):
    eval_dir = e2e["out"] / "T" / "primary" / "eval"
    full = read_arm_evals(eval_dir, "full")
    assert sorted(full) == [0, 2, 4, 8]
    for arm in ("proj2", "proj4", "comp2", "fresh2", "fresh4"):
        assert sorted(read_arm_evals(eval_dir, arm)) == [2, 4, 8]
    ids = full[0]["sample_ids"]
    assert len(ids) == 12 and full[0]["n_tokens"].sum() == 12 * 8
    for arm in ("proj2", "comp2"):  # the same dev sequences in the same order for every arm
        assert np.array_equal(read_arm_evals(eval_dir, arm)[8]["sample_ids"], ids)
    ext_dir = e2e["out"] / "T" / "ext" / "eval"
    ext_full = read_arm_evals(ext_dir, "full")
    assert sorted(ext_full) == [0, 4, 8, 12]  # the extension re-evaluates the fork too
    assert np.array_equal(ext_full[0]["nll_sum"], full[0]["nll_sum"])
    for arm in ("proj2", "proj4"):
        assert sorted(read_arm_evals(ext_dir, arm)) == [4, 8, 12]
    # extension steps coincide with the primary run's at the shared steps (same trajectory)
    for step in (4, 8):
        assert np.array_equal(
            read_arm_evals(ext_dir, "full")[step]["nll_sum"], full[step]["nll_sum"]
        )
        assert np.array_equal(
            read_arm_evals(ext_dir, "proj4")[step]["nll_sum"],
            read_arm_evals(eval_dir, "proj4")[step]["nll_sum"],
        )


def test_run_validity_flags(e2e):
    v = e2e["summary"]["validity"]["T"]
    assert v["replay"]["compare_fork"]["identical"] is True
    log = v["replay"]["r1_log_check"]  # R1 logged every replayed step 4..14
    assert log["steps_compared"] == FORK - EARLY and log["all_equal"] is True
    assert v["full_vs_r1_log"]["steps_compared"] == 0  # R1's tiny log ends at the fork
    assert v["full_vs_r1_log"]["all_equal"] is None
    assert v["extension_v0_matches_primary"] is True
    check = v["fork_evaluation"]
    assert check["repeat_bitwise_identical"] is True and check["runner_style_sum_equal"] is True
    assert check["tokens_equal"] and check["per_sequence_total_relative_difference"] < 1e-6
    grid = v["primary_grid"]
    assert grid["ok"] and grid["all_finished"] and grid["clock_delta_equal_across_arms"]
    assert grid["backward_passes_equal"] and grid["cumulative_decay_equal"]
    assert set(grid["pairing"].values()) == {"matched"}, grid["pairing"]
    assert v["extension_grid"]["ok"] and v["projected_span_ok"] is True
    arms = v["primary_arms"]
    assert arms["full"]["projection"]["gradient_passes"] == 0
    assert arms["proj2"]["projection"]["projected_steps"] == 8
    p2 = arms["proj2"]["projection"]
    assert p2["matvecs"] == 8 * 2 and p2["matvec_columns"] == 8 * 2 * 2  # U^T d and U c, rank 2
    assert p2["diagnostic_matvecs"] == 8 * 4 and p2["residual_checks"] == 8  # residual_every = 1
    full = arms["full"]["projection"]  # observes the two fixed bases, projects nothing
    assert full["matvecs"] == 0 and full["diagnostic_matvecs"] == 8 * 2
    assert full["diagnostic_matvec_columns"] == 8 * (2 + 4)
    assert arms["proj2"]["evaluation"]["evaluations"] == 3
    assert arms["full"]["evaluation"]["evaluations"] == 5  # V_0 twice, then 2, 4, 8


def test_summary_gate_and_files(e2e):
    s = e2e["summary"]
    assert s["missing_checkpoints"] == [] and set(s["checkpoints"]) == {"T"}
    res = s["checkpoints"]["T"]
    assert res["status"] in {"identifiable", "needs_extension", "excluded"}
    assert set(res["retention_by_step"]) >= {"proj2", "proj4", "comp2", "fresh2", "fresh4"}
    assert s["gate1"]["outcome"] in {"pass", "fail", "undetermined"}
    assert s["gate1"]["missing_checkpoints"] == [] and s["gate1"]["incomplete_checkpoints"] == []
    assert res["problems"] == []  # both runs reached the configured horizons
    # one checkpoint cannot make two identifiable checkpoints
    assert s["gate1"]["outcome"] == "undetermined"
    text = (e2e["out"] / "summary.md").read_text()
    assert "# H07-P1 gate 1" in text and "Run validity" in text
    assert "extension V_0 equals primary V_0 yes" in text
    assert "over the 6-step window" in text  # the tiny prefix's window, not the real 256
    on_disk = json.loads((e2e["out"] / "summary.json").read_text())
    assert on_disk["gate1"]["outcome"] == s["gate1"]["outcome"]
    assert on_disk["config"]["horizon"] == 8


def test_full_arm_observes_captured_fractions_and_proj_matches_at_full_rank_limit(e2e):
    arm = json.loads((e2e["out"] / "T" / "primary" / "eval" / "full" / "arm.json").read_text())
    by_rank = arm["mean_captured_by_rank"]
    assert arm["mean_captured"] is None and set(by_rank) == {"2", "4"}
    assert 0.0 < by_rank["2"] <= by_rank["4"] <= 1.0 + 1e-9
    # a proj arm reports its own rank's mean; the same fixed basis gives the same fractions
    proj = json.loads((e2e["out"] / "T" / "primary" / "eval" / "proj2" / "arm.json").read_text())
    assert proj["mean_captured"] == pytest.approx(
        by_rank["2"], rel=0.5
    )  # different states after step 1
    assert 0.0 < proj["mean_captured"] <= 1.0 + 1e-9


def test_cli_runs_replay_arms_and_analysis(e2e, tmp_path):
    cfg_path = tmp_path / "gate1.yaml"
    cfg_path.write_text(yaml.safe_dump(json.loads(json.dumps(e2e["cfg"].to_dict()))))
    out = tmp_path / "cli"
    ledger = tmp_path / "ledger.jsonl"
    common = ["--config", str(cfg_path), "--out", str(out)]
    assert main(["replay", *common, "--fork", "T", "--device", "cpu", "--ledger", str(ledger)]) == 0
    assert (out / "T" / "replay" / "replay.json").is_file()
    arms = ["run-fork", *common, "--fork", "T", "--device", "cpu", "--ledger", str(ledger)]
    assert main([*arms, "--arms", "full,proj2", "--horizon", "4", "--eval-steps", "2,4"]) == 0
    assert sorted(read_arm_evals(out / "T" / "primary" / "eval", "proj2")) == [2, 4]
    assert main(["analyze", *common]) == 0
    assert (out / "summary.json").is_file()
    with pytest.raises(FileExistsError):
        main(arms)
    with pytest.raises(KeyError, match="no fork named"):
        main(["run-fork", *common, "--fork", "Q", "--device", "cpu"])
    with pytest.raises(ValueError, match="evaluation steps beyond the horizon"):
        main([*arms, "--tag", "late", "--arms", "full", "--horizon", "2", "--eval-steps", "4"])


def test_a_configured_fork_without_results_keeps_the_gate_provisional(e2e, tmp_path):
    cfg = dataclasses.replace(e2e["cfg"], forks=(*e2e["cfg"].forks, ForkPoint("U", EARLY, FORK)))
    (tmp_path / "T").symlink_to(e2e["out"] / "T")
    summary = analyze(cfg, tmp_path)
    assert summary["missing_checkpoints"] == ["U"]
    assert summary["gate1"]["missing_checkpoints"] == ["U"] and not summary["gate1"]["final"]
    assert "forks without results: U" in (tmp_path / "summary.md").read_text()
    only_t = analyze(cfg, tmp_path, forks=["T"])  # a subset does not make the gate final either
    assert only_t["gate1"]["missing_checkpoints"] == ["U"]
