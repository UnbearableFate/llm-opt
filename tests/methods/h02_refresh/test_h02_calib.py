"""Semantic tests of the E-0017 calibration driver (physopt.experiments.h02_p1.calib): the LR rule,
the arm configuration, the dev evaluator, an LR arm end to end on CPU, pytest-count parsing and the summary."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from physopt.experiments.h02_p1 import calib
from physopt.experiments.runspec import load_runspec

LADDER = calib.LADDER


# --- arm names -----------------------------------------------------------------------------------------
def test_lr_names_round_trip_and_reject_off_ladder_values():
    assert [calib.lr_name(v) for v in LADDER] == [
        "lr_1e-4",
        "lr_3e-4",
        "lr_1e-3",
        "lr_3e-3",
        "lr_1e-2",
        "lr_3e-2",
        "lr_1e-1",
    ]
    for v in LADDER:
        assert calib.lr_of(calib.lr_name(v)) == v
    with pytest.raises(ValueError):
        calib.lr_name(2.5e-3)
    with pytest.raises(ValueError):
        calib.lr_of("timing_F_K8")
    assert "gpu_tests" in calib.all_arms() and "timing_every" in calib.all_arms()


# --- the LR rule -----------------------------------------------------------------------------------------
def test_round_one_then_neighbours_of_the_best():
    assert calib.next_lrs({}) == [3e-4, 3e-3, 3e-2]
    assert calib.next_lrs({3e-4: 4.0}) == [3e-3, 3e-2]
    assert calib.next_lrs({3e-4: 4.0, 3e-3: 3.6, 3e-2: 3.9}) == [1e-3, 1e-2]
    assert calib.next_lrs({3e-4: 4.0, 3e-3: 3.9, 3e-2: 3.6}) == [1e-2, 1e-1]
    # best at the top rung, both of its neighbours tested -> done
    assert calib.next_lrs({3e-4: 4.0, 3e-3: 3.9, 3e-2: 3.7, 1e-2: 3.8, 1e-1: 3.6}) == []


def test_failed_runs_count_as_tested_and_are_never_best():
    res = {3e-4: 4.0, 3e-3: 3.6, 3e-2: None}
    assert calib.next_lrs(res) == [1e-3, 1e-2]
    res.update({1e-3: 3.8, 1e-2: None})
    assert calib.next_lrs(res) == []  # best 3e-3 bracketed by 1e-3 and a failed 1e-2
    ch = calib.choose_lr(res)
    assert ch["chosen"] == 3e-3 and ch["bracketed"] and ch["complete"]


def test_all_failed_walks_down_the_ladder():
    assert calib.next_lrs({3e-4: None, 3e-3: None, 3e-2: None}) == [1e-4]
    assert calib.next_lrs({1e-4: None, 3e-4: None, 3e-3: None, 3e-2: None}) == []
    assert calib.choose_lr({3e-4: None})["chosen"] is None


def test_runs_stay_within_the_cap_and_the_ladder():
    # the ladder has 7 rungs, so the cap of 8 (source § 4) is never the binding limit
    assert len(LADDER) <= calib.MAX_LR_RUNS
    full = {v: 3.0 for v in LADDER}
    assert calib.next_lrs(full) == []
    with pytest.raises(ValueError):
        calib.next_lrs({2e-3: 3.0})


@pytest.mark.parametrize("opt", range(len(LADDER)))
def test_rule_brackets_any_single_minimum_within_budget(opt):
    """For a convex profile in log LR with its minimum at any rung, the loop ends bracketed at that rung."""

    def nll(lr: float) -> float:
        return 3.5 + 0.2 * (math.log10(lr) - math.log10(LADDER[opt])) ** 2

    res: dict[float, float | None] = {}
    while todo := calib.next_lrs(res):
        for lr in todo:
            res[lr] = nll(lr)
    assert len(res) <= calib.MAX_LR_RUNS
    ch = calib.choose_lr(res)
    assert ch["best"] == LADDER[opt] and ch["bracketed"] and ch["complete"]


def test_tie_picks_the_smaller_lr():
    ch = calib.choose_lr({3e-4: 3.505, 3e-3: 3.500, 3e-2: 3.6, 1e-3: 3.52, 1e-2: 3.55})
    assert ch["best"] == 3e-3 and ch["chosen"] == 3e-4 and ch["within_tie"] == [3e-4, 3e-3]
    ch = calib.choose_lr({3e-4: 3.52, 3e-3: 3.500, 3e-2: 3.6})
    assert ch["chosen"] == 3e-3 and not ch["complete"]


# --- the arm's RunSpec ------------------------------------------------------------------------------------
def test_lr_arm_runspec_is_the_h02_recipe():
    spec = load_runspec(
        calib.REPO / calib.GH200_CONFIG, calib.lr_overrides(3e-3, calib.SCREEN_STEPS)
    )
    m = dict(spec.optimizer.matrix)
    assert spec.optimizer.name == "shampoo_refresh"
    assert m["lr"] == 3e-3 and spec.optimizer.lr == calib.ADAMW_LR
    assert (m["arm"], m["K"], m["momentum"], m["repair"], m["block_size"]) == (
        "F",
        10,
        0.9,
        "none",
        1024,
    )
    assert (m["shampoo_beta"], m["p_root_inv"], m["scale_mode"], m["weight_decay"]) == (
        0.95,
        4,
        "spectral",
        0.1,
    )
    assert spec.optimizer.warmup_fraction == 0.02 and spec.optimizer.min_lr_ratio == 1.0
    assert spec.protocol.target_main_tokens == 100_000_000 and spec.protocol.steps == 1221
    assert spec.protocol.final_checkpoint is False
    assert spec.runtime.deterministic and spec.runtime.microbatch_size == 16
    assert spec.model.name == "dense_42m" and spec.data.sequence_length == 1024
    assert spec.data.global_batch_sequences == 16 and spec.data.domain == "text"
    assert spec.data.split == "train" and spec.optimizer.clip_norm == 1.0
    assert 1221 * 16 * 1024 >= 20_000_000 > 1220 * 16 * 1024


# --- the dev evaluator on the real dev split ------------------------------------------------------------
class _Uniform(torch.nn.Module):
    def __init__(self, vocab: int) -> None:
        super().__init__()
        self.vocab = vocab

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(*x.shape, self.vocab)


def test_dev_evaluator_gives_log_vocab_for_a_uniform_model():
    spec = load_runspec(calib.REPO / calib.GH200_CONFIG, calib.lr_overrides(3e-3, 10))
    try:
        evaluate = calib.make_dev_evaluator(spec, n_sequences=2)
    except (FileNotFoundError, OSError) as exc:  # data not on this machine
        pytest.skip(f"v1 dev split unavailable: {exc}")
    model = _Uniform(32000)
    runner = SimpleNamespace(
        adapter=SimpleNamespace(logits_module=lambda: model, model=model),
        env=SimpleNamespace(device=torch.device("cpu")),
        _autocast=contextlib.nullcontext,
    )
    model.train()
    out = evaluate(runner)
    assert out["tokens"] == 2 * 1024 and out["sequences"] == 2
    assert out["nll"] == pytest.approx(math.log(32000), rel=1e-6)
    assert model.training  # restored


# --- result manifests as rl run import-result reads them ----------------------------------------------
MANIFEST = calib.REPO / "src/physopt/configs/h02_p1/calib/arms.yaml"


def _canonical(
    arm, seed, split, config
):  # rl's manifest.config_digest input (no allowed overrides here)
    return json.dumps(
        {
            "arm": str(arm),
            "seed": None if seed is None else str(seed),
            "split": split,
            "config": config,
        },
        sort_keys=True,
    )


def assert_importable(man: dict, out_dir: Path) -> None:
    """What rl compares on import: the arm exists in the manifest, the seed is one of its seeds, and (arm, seed,
    split, config) equal the arm's; every artifact is a repository path under ARTIFACT_ROOT/<arm>/ whose blake2b
    digest is the file's (the fetched copy is checked the same way)."""
    arms = {a["name"]: a for a in yaml.safe_load(MANIFEST.read_text())["arms"]}
    arm = arms[man["arm"]]
    seeds = arm.get("seeds")
    if seeds is not None:
        assert str(man["seed"]) in {str(x) for x in seeds}
    assert _canonical(man["arm"], man.get("seed"), man["split"], man["config"]) == _canonical(
        arm["name"], man.get("seed"), arm["split"], arm.get("config") or {}
    )
    assert man["status"] in ("complete", "partial") and man["artifacts"]
    prefix = f"{calib.ARTIFACT_ROOT}/{out_dir.name}/"
    for art in man["artifacts"]:
        assert art["path"].startswith(prefix) and not Path(art["path"]).is_absolute()
        local = out_dir / art["path"].removeprefix(prefix)
        assert art["digest"] == calib.file_digest(local)
        h = hashlib.blake2b(local.read_bytes(), digest_size=32).hexdigest()
        assert art["digest"] == f"blake2b:{h}"


def test_every_manifest_arm_declares_what_its_results_report():
    arms = yaml.safe_load(MANIFEST.read_text())["arms"]
    assert [a["name"] for a in arms] == calib.all_arms()
    for a in arms:
        ident = calib.arm_identity(a["name"])
        assert (a.get("config") or {}) == ident["config"] and a["split"] == ident["split"]
        assert (a.get("seeds") is None) == (ident["seed"] is None)
    assert [float(v) for v in yaml.safe_load(MANIFEST.read_text())["lr_ladder"]] == list(LADDER)


def test_timing_arm_manifest_is_importable(tmp_path: Path, monkeypatch):
    from physopt.methods.h02_refresh import smoke

    def fake_run_mode(mode, out, **kw):
        (out / mode).mkdir(parents=True)
        (out / mode / "result.json").write_text("{}")
        (out / mode / "steps.jsonl").write_text("{}\n")
        return {
            "tokens_per_second": 1.0,
            "step_seconds_mean": 0.1,
            "events": {
                "seconds_per_event": 0.2,
                "seconds_per_repair_step": None,
                "event_steps": 3,
                "repair_steps": 0,
            },
            "cuda_peak_allocated_mb": 0.0,
            "losses": {"all_finite": True},
        }

    monkeypatch.setattr(smoke, "run_mode", fake_run_mode)
    calib.run_timing_arm("every", tmp_path)
    man = json.loads((tmp_path / "timing_every" / "manifest.json").read_text())
    assert man["config"] == {"mode": "every"} and man["split"] == "train" and man["seed"] == 0
    assert len(man["artifacts"]) == 3
    assert_importable(man, tmp_path / "timing_every")


def test_gpu_tests_manifest_is_importable(tmp_path: Path, monkeypatch):
    import subprocess

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(
            cmd, 0, "17 passed, 1 skipped, 165 deselected in 9.0s\n", ""
        )

    monkeypatch.setattr(calib.subprocess, "run", fake_run)
    res = calib.run_gpu_tests(tmp_path)
    man = json.loads((tmp_path / "gpu_tests" / "manifest.json").read_text())
    assert res["status"] == "complete" and "seed" not in man and man["config"] == {}
    assert man["split"] == "none" and man["run_config"]["command"][-1] == "cuda"
    assert_importable(man, tmp_path / "gpu_tests")


# --- an LR arm end to end on CPU (tiny model, synthetic data, stub evaluator) ------------------------
TINY = "src/physopt/configs/h02_p1/cpu_tiny_shampoo_refresh.yaml"


def _stub_factory(values):
    calls = iter(values)

    def factory(spec, n):
        return lambda runner: {"nll": next(calls), "tokens": 64, "sequences": 2}

    return factory


def test_lr_arm_runs_and_writes_result_and_manifest(tmp_path: Path):
    res = calib.run_lr_arm(
        1e-2,
        tmp_path,
        config=TINY,
        steps=4,
        eval_at=(0, 2, 4),
        report_every=1,
        evaluator_factory=_stub_factory([6.0, 5.0, 4.5]),
    )
    d = tmp_path / "lr_1e-2"
    assert res["status"] == "complete" and res["steps_done"] == 4
    assert [e["step"] for e in res["dev"]] == [0, 2, 4] and res["dev_nll_final"] == 4.5
    assert res["config"]["matrix"]["lr"] == 1e-2 and res["config"]["adamw_lr"] == calib.ADAMW_LR
    assert res["events"] >= 1 and set(res["update_rms_median"]) <= {"attention", "mlp", "other"}
    assert res["update_rms_median"]
    man = json.loads((d / "manifest.json").read_text())
    assert (
        man["status"] == "complete"
        and man["arm"] == "lr_1e-2"
        and man["metrics"]["dev_nll_final"] == 4.5
    )
    assert man["outcome"] == "complete" and man["run_config"]["matrix"]["lr"] == 1e-2
    assert_importable(man, d)
    assert len((d / "steps.jsonl").read_text().splitlines()) == 4
    assert calib.lr_results(tmp_path) == {1e-2: 4.5}


def test_lr_arm_with_non_finite_dev_nll_is_a_failed_run(tmp_path: Path):
    res = calib.run_lr_arm(
        1e-2,
        tmp_path,
        config=TINY,
        steps=4,
        eval_at=(2, 4),
        evaluator_factory=_stub_factory([float("nan")]),
    )
    assert res["status"] == "failed" and res["failure"]["step"] == 2 and res["steps_done"] == 2
    man = json.loads((tmp_path / "lr_1e-2" / "manifest.json").read_text())
    # an instability is a result of the LR screen: importable (status complete), outcome failed, never best
    assert (
        man["status"] == "complete"
        and man["outcome"] == "failed"
        and man["metrics"]["failed"] == 1.0
    )
    assert_importable(man, tmp_path / "lr_1e-2")
    assert calib.lr_results(tmp_path) == {1e-2: None}


# --- pytest counts, spikes, summary ------------------------------------------------------------------
def test_parse_pytest_counts():
    c = calib.parse_pytest_counts("....\n18 passed, 136 deselected in 41.2s\n")
    assert c["passed"] == 18 and c["deselected"] == 136 and c["failed"] == 0
    c = calib.parse_pytest_counts(
        "F.\n1 failed, 3 passed, 1 skipped, 2 deselected, 1 error in 1.0s\n"
    )
    assert (c["failed"], c["passed"], c["skipped"], c["deselected"], c["errors"]) == (1, 3, 1, 2, 1)
    assert calib.parse_pytest_counts("no tests ran in 0.1s\n")["passed"] == 0


def test_max_spike():
    losses = [3.0] * 60 + [5.0] + [3.0] * 10
    s = calib.max_spike(losses, window=50)
    assert s == {"value": 2.0, "step": 60}
    assert calib.max_spike([1.0] * 10, window=50) == {"value": None, "step": None}


def _fake_timing(step_s: float, spe: float, events: int, repair=None):
    return {
        "smoke": {
            "tokens_per_second": 16384 / step_s,
            "step_seconds_mean": step_s,
            "steps": {"timed": 200},
            "cuda_peak_allocated_mb": 1000.0,
            "events": {
                "seconds_per_event": spe,
                "event_steps": events,
                "seconds_per_repair_step": repair,
            },
        }
    }


def test_summary_choice_and_stage_costs(tmp_path: Path):
    for lr, v in {3e-4: 3.7, 3e-3: 3.5, 3e-2: None, 1e-3: 3.55, 1e-2: 3.6}.items():
        d = tmp_path / calib.lr_name(lr)
        d.mkdir()
        (d / "result.json").write_text(
            json.dumps(
                {
                    "status": "complete" if v else "failed",
                    "failure": None,
                    "dev": [{"step": 1221, "nll": v or float("nan")}],
                    "dev_nll_final": v,
                    "train_loss_last100_mean": 3.4,
                    "max_spike": {"value": 0.1, "step": 7},
                    "update_rms_median": {"mlp": 0.2},
                    "events": 123,
                    "wall_seconds": 100.0,
                }
            )
        )
    for m, args in {
        "F_K8": (0.10, 0.08, 25),
        "F_K64": (0.09, 0.08, 4),
        "every": (0.17, 0.08, 200),
        "qr_full_K16": (0.18, 0.08, 13, 0.09),
    }.items():
        d = tmp_path / f"timing_{m}"
        d.mkdir()
        (d / "result.json").write_text(json.dumps(_fake_timing(*args)))
    s = calib.summarize(tmp_path)
    assert s["choice"]["chosen"] == 3e-3 and s["choice"]["complete"] and s["next_lrs"] == []
    sc = s["stage_costs"]
    assert sc["base_step_s"] == pytest.approx(0.09 - 0.08 * 4 / 200)
    assert sc["gpu_hours"]["C_prefix"] == pytest.approx(
        6104 * (sc["base_step_s"] + 0.08 / 10) / 3600
    )
    assert sc["gpu_hours"]["total"] > 0
    assert (tmp_path / "summary.md").exists() and json.loads(
        (tmp_path / "summary.json").read_text()
    )


def test_check_data_on_the_local_v1_split_files():
    try:
        out = calib.check_data("src/physopt/configs/data/v1.json")
    except RuntimeError as exc:
        pytest.skip(f"v1 data unavailable here: {exc}")
    assert {"text/train/tokens", "text/dev/tokens"} <= set(out["files"]) or len(out["files"]) >= 2
    assert all(f.startswith(("text/train/", "text/dev/")) for f in out["files"])
    with pytest.raises(RuntimeError):
        calib.check_data("src/physopt/configs/data/v1.json", splits=("text/nosuchsplit",))


def test_a_training_failure_at_the_runner_is_a_failed_run_but_a_bug_propagates(
    tmp_path: Path, monkeypatch
):
    from physopt.methods.h02_refresh.shampoo import RefreshError
    from physopt.runtime.runner import Runner

    real = Runner.train_step
    calls = {"n": 0}

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RefreshError("eigh failed", step=2, stage="eigh", param="x")
        return real(self, *a, **k)

    monkeypatch.setattr(Runner, "train_step", flaky)
    res = calib.run_lr_arm(
        1e-2, tmp_path, config=TINY, steps=4, eval_at=(4,), evaluator_factory=_stub_factory([4.0])
    )
    assert (
        res["status"] == "failed"
        and res["steps_done"] == 2
        and "RefreshError" in res["failure"]["reason"]
    )

    def buggy(self, *a, **k):
        raise KeyError("a bug, not an instability")

    monkeypatch.setattr(Runner, "train_step", buggy)
    with pytest.raises(KeyError):
        calib.run_lr_arm(
            1e-2,
            tmp_path / "b",
            config=TINY,
            steps=2,
            eval_at=(2,),
            evaluator_factory=_stub_factory([4.0]),
        )


# RV-0052 F1: the composite optimizer wraps every sub-optimizer exception into OptimizerStepError; only an
# instability behind it may end the arm as a failed run, a bug inside the optimizer must propagate.
def _patch_optimizer_step(monkeypatch, exc_factory, at_call: int):
    from physopt.methods.h02_refresh.shampoo import ScheduledShampoo

    real = ScheduledShampoo.step
    calls = {"n": 0}

    def patched(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == at_call:
            raise exc_factory()
        return real(self, *a, **k)

    monkeypatch.setattr(ScheduledShampoo, "step", patched)


def test_refresh_error_inside_the_optimizer_is_a_failed_run(tmp_path: Path, monkeypatch):
    from physopt.methods.h02_refresh.shampoo import RefreshError

    _patch_optimizer_step(
        monkeypatch, lambda: RefreshError("eigh failed", step=2, stage="eigh", param="x"), 3
    )
    res = calib.run_lr_arm(
        1e-2, tmp_path, config=TINY, steps=4, eval_at=(4,), evaluator_factory=_stub_factory([4.0])
    )
    assert res["status"] == "failed" and res["steps_done"] == 2
    assert "OptimizerStepError" in res["failure"]["reason"]
    assert res["failure"]["cause"].startswith("RefreshError")
    assert calib.lr_results(tmp_path) == {1e-2: None}


def test_linalg_error_inside_the_optimizer_is_a_failed_run(tmp_path: Path, monkeypatch):
    _patch_optimizer_step(monkeypatch, lambda: torch.linalg.LinAlgError("ill-conditioned"), 2)
    res = calib.run_lr_arm(
        1e-2, tmp_path, config=TINY, steps=3, eval_at=(3,), evaluator_factory=_stub_factory([4.0])
    )
    assert res["status"] == "failed" and "LinAlgError" in res["failure"]["cause"]


@pytest.mark.parametrize("bug", [KeyError, TypeError, IndexError])
def test_a_bug_inside_the_optimizer_propagates(tmp_path: Path, monkeypatch, bug):
    from physopt.optim.composite import OptimizerStepError

    _patch_optimizer_step(monkeypatch, lambda: bug("a bug, not an instability"), 2)
    with pytest.raises(OptimizerStepError) as info:
        calib.run_lr_arm(
            1e-2,
            tmp_path,
            config=TINY,
            steps=3,
            eval_at=(3,),
            evaluator_factory=_stub_factory([4.0]),
        )
    assert isinstance(info.value.__cause__, bug)
    assert not (tmp_path / "lr_1e-2" / "result.json").exists()  # no result: not counted as tested
    assert calib.lr_results(tmp_path) == {}


def test_instability_cause_follows_only_optimizer_wrappers():
    from physopt.methods.h02_refresh.shampoo import RefreshError
    from physopt.optim.composite import NonFiniteUpdateError, OptimizerStepError
    from physopt.runtime.runner import NonFiniteStepError

    def wrap(inner, outer=OptimizerStepError):
        try:
            try:
                raise inner
            except Exception as e:
                raise outer("wrapped") from e
        except Exception as w:  # noqa: BLE001 - the test returns the wrapper it built
            return w

    r = RefreshError("x", step=1, stage="eigh")
    assert calib.instability_cause(r) is r
    assert calib.instability_cause(wrap(r)) is r
    assert calib.instability_cause(wrap(wrap(r))) is r
    assert isinstance(calib.instability_cause(NonFiniteStepError("x")), NonFiniteStepError)
    assert isinstance(calib.instability_cause(NonFiniteUpdateError("x")), NonFiniteUpdateError)
    assert calib.instability_cause(wrap(KeyError("bug"))) is None
    assert calib.instability_cause(OptimizerStepError("no cause")) is None
    assert calib.instability_cause(wrap(r, outer=RuntimeError)) is None  # only optimizer wrappers


def test_choice_flags_a_best_at_the_ladder_edge():
    ch = calib.choose_lr({3e-4: 3.7, 3e-3: 3.6, 3e-2: 3.5, 1e-2: 3.55, 1e-1: 3.4})
    assert ch["best"] == 1e-1 and ch["bracketed"] and ch["at_edge"]
    ch = calib.choose_lr({3e-4: 3.7, 3e-3: 3.5, 3e-2: 3.6, 1e-3: 3.55, 1e-2: 3.56})
    assert ch["best"] == 3e-3 and not ch["at_edge"]
