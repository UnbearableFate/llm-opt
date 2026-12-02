"""E-0016: the sealed run configuration and manifest say what plan.md § 2 (T-0041) pre-registered."""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from physopt.experiments.h07_p1.analysis import gate1
from physopt.experiments.h07_p1.config import load_config

ROOT = Path(__file__).resolve().parents[2]
GATE1 = ROOT / "src/physopt/configs/h07_p1/gate1.yaml"
MANIFEST = ROOT / "src/physopt/configs/h07_p1/e16_arms.yaml"
R1 = ROOT / "src/physopt/configs/p1_prefix/r1.yaml"


def test_gate1_config_is_the_preregistered_design():
    cfg = load_config(GATE1)
    assert [(f.name, f.early_step, f.fork_step) for f in cfg.forks] == [
        ("50M", 2731, 3052),
        ("100M", 5783, 6104),
        ("150M", 8834, 9155),
    ]
    assert all(f.fork_step - f.early_step == 64 + 256 + 1 for f in cfg.forks)
    assert cfg.ranks == (8, 16)
    assert (cfg.basis_steps, cfg.window_steps) == (64, 256)
    assert math.isclose(cfg.rho, math.exp(-1 / 256))
    assert [(a.name, a.kind, a.rank) for a in cfg.arms] == [
        ("full", "full", None),
        ("proj8", "proj", 8),
        ("proj16", "proj", 16),
        ("comp8", "comp", 8),
        ("fresh8", "fresh", 8),
        ("fresh16", "fresh", 16),
    ]
    assert cfg.horizon == 128 and cfg.eval_steps == (32, 64, 128)
    assert cfg.extension.arms == ("full", "proj8", "proj16")
    assert cfg.extension.horizon == 512
    assert cfg.extension.eval_steps == (32, 64, 128, 256, 512)
    assert (cfg.eval_domain, cfg.eval_split, cfg.eval_limit) == ("text", "dev", None)
    assert cfg.eval_at_fork_arms == ("full",) and cfg.check_runner_evaluate
    assert (cfg.bootstrap_resamples, cfg.bootstrap_seed) == (10_000, 0)
    assert cfg.retention_threshold == 0.9 and cfg.alpha == 0.05
    # rev 3 (T-0041 plan section 5): cross-platform replay drift limits
    assert cfg.drift_limits == {
        "loss_rel": 0.01,
        "param_rel_l2": 0.01,
        "angle_max_deg": 10.0,
        "angle_forks": ["50M"],
    }


def test_forks_are_r1_scheduled_checkpoints():
    r1 = yaml.safe_load(R1.read_text())
    scheduled = set(r1["protocol"]["checkpoint_steps"])
    cfg = load_config(GATE1)
    for f in cfg.forks:
        assert {f.early_step, f.fork_step} <= scheduled


def test_manifest_matches_config():
    man = yaml.safe_load(MANIFEST.read_text())
    cfg = load_config(GATE1)
    assert man["experiment"] == "E-0016" and man["hypothesis"] == "H-0039"
    assert Path(man["config"]) == GATE1.relative_to(ROOT)
    assert man["r1"]["checkpoints"] == sorted(
        {s for f in cfg.forks for s in (f.early_step, f.fork_step)}
    )
    primary = [
        a
        for a in man["arms"]
        if a["config"]["kind"] == "run-fork" and a["config"]["tag"] == "primary"
    ]
    assert [a["config"]["fork"] for a in primary] == [f.name for f in cfg.forks]
    for a in primary:
        c = a["config"]
        assert c["arms"] == [arm.name for arm in cfg.arms]
        assert c["horizon"] == cfg.horizon and tuple(c["eval_steps"]) == cfg.eval_steps
    (ext,) = [a for a in man["arms"] if a["config"].get("tag") == "ext"]
    assert tuple(ext["config"]["arms"]) == cfg.extension.arms
    assert ext["config"]["horizon"] == cfg.extension.horizon
    assert (ROOT / man["r1"]["data_manifest"]).is_file()
    assert man["platform"]["gpu"] == "GH200" and (ROOT / man["platform"]["pbs"]).is_file()
    assert man["budget"]["l4_hours"] == 0 and man["budget"]["gh200_hours_max"] == 0.5
    assert man["r1"]["commit"].startswith("04b620e")


def _ckpt(status, r8=None, r16=None):
    return {
        "status": status,
        "gate_retention": {"proj8": {"retention": r8}, "proj16": {"retention": r16}},
    }


def test_gate_rule_cases_from_the_plan():
    forks = ["50M", "100M", "150M"]
    # pass at rank 16 only
    res = gate1(
        {
            "50M": _ckpt("identifiable", 0.5, 0.95),
            "100M": _ckpt("identifiable", 0.95, 0.91),
            "150M": _ckpt("identifiable", 0.95, 0.90),
        },
        expected=forks,
    )
    assert res["outcome"] == "pass" and res["final"]
    assert not res["by_rank"]["8"]["holds"] and res["by_rank"]["16"]["holds"]
    # an excluded fork does not count; two identifiable ones decide
    res = gate1(
        {
            "50M": _ckpt("identifiable", 0.92, 0.2),
            "100M": _ckpt("excluded"),
            "150M": _ckpt("identifiable", 0.9, 0.2),
        },
        expected=forks,
    )
    assert res["outcome"] == "pass" and res["by_rank"]["8"]["holds"]
    # fail: each rank misses 0.9 at some identifiable fork
    res = gate1(
        {
            "50M": _ckpt("identifiable", 0.3, 0.95),
            "100M": _ckpt("identifiable", 0.95, 0.4),
            "150M": _ckpt("needs_extension"),
        },
        expected=forks,
    )
    assert res["outcome"] == "fail" and res["final"]
    # fewer than two identifiable forks: undetermined
    res = gate1(
        {
            "50M": _ckpt("identifiable", 0.99, 0.99),
            "100M": _ckpt("excluded"),
            "150M": _ckpt("excluded"),
        },
        expected=forks,
    )
    assert res["outcome"] == "undetermined" and res["final"]
    # a provisional pass is not final while a fork waits for its extension
    res = gate1(
        {
            "50M": _ckpt("identifiable", 0.99, 0.99),
            "100M": _ckpt("identifiable", 0.99, 0.99),
            "150M": _ckpt("needs_extension"),
        },
        expected=forks,
    )
    assert res["outcome"] == "pass" and not res["final"]


def test_target_environment_smoke_covers_the_design():
    """RV-0069 F3: the GH200 smoke runs gate1.yaml's six arms, the extension and analysis
    through the same drift limits, on a prefix logged past its fork."""
    gate = load_config(GATE1)
    smoke = load_config(ROOT / "src/physopt/configs/h07_p1/smoke_gate1_full.yaml")
    assert [(a.name, a.kind, a.rank) for a in smoke.arms] == [
        (a.name, a.kind, a.rank) for a in gate.arms
    ]
    assert smoke.extension.arms == gate.extension.arms
    assert {k: v for k, v in smoke.drift_limits.items() if k != "angle_forks"} == {
        k: v for k, v in gate.drift_limits.items() if k != "angle_forks"
    }
    prefix = yaml.safe_load(
        (ROOT / "src/physopt/configs/h07_p1/smoke_prefix_full.yaml").read_text()
    )
    (fork,) = smoke.forks
    assert prefix["protocol"]["checkpoint_steps"] == [fork.early_step, fork.fork_step]
    assert prefix["protocol"]["steps"] >= fork.fork_step + smoke.extension.horizon
    assert prefix["protocol"]["log_every"] == 1 and prefix["runtime"]["track_update_norm"]
    assert prefix["protocol"]["target_main_tokens"] == prefix["protocol"]["steps"] * 16 * 1024
