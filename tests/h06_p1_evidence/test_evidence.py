"""Semantic tests of the E-0021 evidence configs, decision rule and final-test check (CPU, tiny data)."""

import json
import math
import shutil
from dataclasses import replace

import numpy as np
import pytest

from physopt.data.dataset import FinalTestAccessError, SequenceDataset
from physopt.experiments import h06_p1
from physopt.experiments import h06_p1_evidence as E
from physopt.experiments.evidence import read_jsonl
from physopt.experiments.h06_p1 import R4, make_runner, run_fork
from physopt.experiments.h06_p1_runner import ForkSpec
from physopt.experiments.runspec import RunSpec, load_runspec
from physopt.runtime.checkpoint import save_checkpoint
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner

FROZEN = {
    "lr": 6e-4,
    "lr_label": "6e-4",
    "margin": 0.008,
    "n_hat": 0.004,
    "V_target": 2.9,
    "control": {"damping": 1.0, "alpha": 0.25, "cap": 1.0, "rank": 8, "refresh_every": 32},
    "r4_checkpoint": "x",
}


def frozen_file(tmp_path, **changes):
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps({**FROZEN, **changes}))
    return path


# ---- configs -----------------------------------------------------------------------------------------------------
def test_arm_specs_differ_only_in_method_and_carry_the_frozen_values():
    specs = {arm: E.arm_spec(arm, FROZEN) for arm in E.ARMS}
    for arm, spec in specs.items():
        assert (spec.arm, spec.lr, spec.steps, spec.smoke) == (arm, 6e-4, E.FINAL_STEP, False)
        assert (spec.damping, spec.alpha, spec.cap, spec.rank, spec.refresh_every) == (
            1.0,
            0.25,
            1.0,
            8,
            32,
        )
        base = ForkSpec.load(E.CONFIGS / f"{arm}.yaml")
        assert (
            replace(spec, lr=base.lr, damping=base.damping, alpha=base.alpha, cap=base.cap) == base
        )
    ctrl, extra = specs["ctrl"], specs["extra"]
    # the driver's --match-control condition (h06_p1.control_reference)
    assert replace(ctrl, arm="extra", extra_rule=extra.extra_rule) == extra
    assert replace(specs["rand"], arm="ctrl") == ctrl
    assert specs["slow"].width == 0.6 and all(specs[a].width == 0.1 for a in E.ARMS if a != "slow")


def test_smoke_specs_exercise_refreshes_on_the_ramp():
    for arm in E.ARMS:
        spec = E.arm_spec(arm, FROZEN, smoke=True)
        assert spec.smoke and spec.steps == 96 and spec.lr == 6e-4
        assert spec.steps in spec.checkpoint_steps and spec.steps % spec.eval_every == 0
    fast = E.arm_spec("ctrl", FROZEN, smoke=True)
    assert len(fast.refresh_steps()) >= 2


def test_load_frozen_refuses_incomplete_or_other_rank(tmp_path):
    assert E.load_frozen(frozen_file(tmp_path)) == FROZEN
    with pytest.raises(ValueError):
        E.load_frozen(frozen_file(tmp_path, control={**FROZEN["control"], "rank": 4}))
    raw = dict(FROZEN)
    del raw["margin"]
    (tmp_path / "bad.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        E.load_frozen(tmp_path / "bad.json")


def test_written_configs_load_back_to_the_specs(tmp_path):
    paths = E.write_configs(frozen_file(tmp_path), tmp_path / "evidence")
    assert len(paths) == 2 * len(E.ARMS)
    for arm in E.ARMS:
        assert ForkSpec.load(paths[arm]) == E.arm_spec(arm, FROZEN)
        assert ForkSpec.load(paths[f"smoke/{arm}"]) == E.arm_spec(arm, FROZEN, smoke=True)


# ---- rule --------------------------------------------------------------------------------------------------------
def evals(values, walls, steps=None):
    steps = steps or [0, 1525, E.FINAL_STEP]
    return [{"step": s, "V_end": v, "wall_seconds": w} for s, v, w in zip(steps, values, walls)]


def test_training_clock_starts_after_the_step0_evaluation():
    rows = E.training_clock(evals([4.0, 3.0, 2.0], [12.0, 110.0, 210.0])[::-1])
    assert [r["wall_seconds"] for r in rows] == [0.0, 98.0, 198.0] and rows[0]["step"] == 0
    with pytest.raises(ValueError):
        E.training_clock(evals([3.0, 2.0], [110.0, 210.0], [1525, E.FINAL_STEP]))


def test_value_at_wall_interpolates_and_holds_after_finish():
    rows = evals([4.0, 3.0, 2.0], [10.0, 110.0, 210.0])
    assert E.value_at_wall(rows, 60.0) == pytest.approx(3.5)
    assert E.value_at_wall(rows, 110.0) == pytest.approx(3.0)
    assert E.value_at_wall(rows, 500.0) == 2.0
    with pytest.raises(ValueError):
        E.value_at_wall(rows, 5.0)
    with pytest.raises(ValueError):
        E.value_at_wall(evals([4.0, 3.0], [10.0, 20.0], [0, 1525]), 15.0)  # unfinished
    with pytest.raises(ValueError):
        E.value_at_wall(evals([4.0, 3.0, 2.0], [10.0, 9.0, 210.0]), 50.0)


FINAL = {"slow": 2.90, "fast": 2.95, "ctrl": 2.93, "rand": 2.945, "extra": 2.94}


def test_decide_dev_pass_then_test():
    m = 0.01
    dev = E.decide(FINAL, 2.905, m)
    assert dev["status"] is None and not dev["failed"]
    assert dev["dev_gaps"]["fast"] == pytest.approx(0.02)
    assert (
        E.decide(FINAL, 2.905, m, {"ctrl": 3.0, "fast": 3.1, "extra": 3.05, "rand": 3.01})["status"]
        == "supported"
    )
    test_fail = E.decide(FINAL, 2.905, m, {"ctrl": 3.0, "fast": 3.1, "extra": 3.0, "rand": 3.01})
    assert test_fail["status"] == "challenged" and test_fail["failed"] == ["test_direction"]


@pytest.mark.parametrize(
    "change,failed",
    [
        ({"extra": 2.935}, "better_than_extra"),  # gap 0.005 < m
        ({"rand": 2.93}, "better_than_rand"),
        ({"fast": 2.939}, "better_than_fast"),
    ],
)
def test_decide_each_comparison_can_challenge(change, failed):
    out = E.decide({**FINAL, **change}, 2.905, 0.01)
    assert out["status"] == "challenged" and out["failed"] == [failed]


def test_decide_margin_boundary_and_equal_time():
    exact = {
        "slow": 2.0,
        "fast": 2.5,
        "ctrl": 2.25,
        "rand": 2.5,
        "extra": 2.5,
    }  # binary-exact values
    assert (
        E.decide(exact, 2.25, 0.25)["status"] is None
    )  # gaps of exactly m; exactly slow + m at equal time
    out = E.decide(FINAL, 2.9101, 0.01)
    assert out["failed"] == ["equal_time_vs_slow"]
    with pytest.raises(ValueError):
        E.decide({**FINAL, "rand": math.nan}, 2.9, 0.01)
    with pytest.raises(ValueError):
        E.decide(FINAL, math.inf, 0.01)
    with pytest.raises(ValueError):
        E.decide(FINAL, 2.9, 0.0)
    with pytest.raises(ValueError):
        E.decide(FINAL, 2.9, 0.01, {"ctrl": 3.0, "fast": 3.1, "extra": math.nan, "rand": 3.2})


def test_formal_event_and_eval_counts():
    """The walltime estimate's formal counts (RV-0061#F2): 11 ramp refreshes + the ramp end, 12 evaluations."""
    ctrl = E.arm_spec("ctrl", FROZEN)
    assert len(ctrl.refresh_steps()) == 11 and min(ctrl.refresh_steps()) == 1345
    assert E.event_steps(ctrl) == ctrl.refresh_steps() | {1679}
    assert E.event_steps(E.arm_spec("extra", FROZEN)) == E.event_steps(ctrl)
    assert E.event_steps(E.arm_spec("slow", FROZEN)) == set()
    assert E.eval_steps(ctrl) == [0, *range(305, 3051, 305), 3051] and len(E.eval_steps(ctrl)) == 12
    smoke = E.arm_spec("ctrl", FROZEN, smoke=True)
    assert len(smoke.refresh_steps()) == 2 and len(E.eval_steps(smoke)) == 3
    assert [len(x) for x in E.event_classes(ctrl)] == [11, 1]  # priced apart (RV-0062#F2)
    assert [len(x) for x in E.event_classes(smoke)] == [2, 1]
    assert E.event_classes(E.arm_spec("slow", FROZEN)) == (set(), set())


def test_estimate_prices_refreshes_and_the_ramp_end_apart(tmp_path):
    """Synthetic smoke: ordinary step 0.2 s, refresh-grid step +3 s, ramp-end step +0.5 s. The formal ctrl
    estimate must carry 11 x 3 + 1 x 0.5, not 12 x the pooled mean (2 x 3 + 0.5) / 3."""
    runs = tmp_path / "runs"
    for arm in E.ARMS:
        spec = E.arm_spec(arm, FROZEN, smoke=True)
        grid, end = E.event_classes(spec)
        wall, rows, ev = 4.0, [], [{"step": 0, "wall_seconds": 4.0, "times_s": {"eval": 1.0}}]
        for t in range(1, spec.steps + 1):
            extra = 3.0 if t in grid else 0.5 if t in end else 0.0
            times = {"main": 0.2 + extra, "eval": 0.0, "checkpoint": 0.0}
            wall += times["main"]
            if t in E.eval_steps(spec):
                times["eval"] = 1.0
                wall += 1.0
                ev.append({"step": t, "wall_seconds": wall, "times_s": {"eval": 1.0}})
            rows.append({"step": t, "wall_seconds": wall, "times_s": times})
        (runs / arm).mkdir(parents=True)
        (runs / arm / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (runs / arm / "eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ev))
    est = E.walltime_estimate(runs, frozen_file(tmp_path))
    ctrl = est["arms"]["ctrl"]
    assert (ctrl["grid_s"], ctrl["ramp_end_s"]) == (pytest.approx(3.0), pytest.approx(0.5))
    assert ctrl["estimate_s"] == pytest.approx(3.0 + 3051 * 0.2 + 11 * 3.0 + 0.5 + 12 * 1.0)
    assert est["arms"]["slow"]["estimate_s"] == pytest.approx(3.0 + 3051 * 0.2 + 12 * 1.0)


def test_prelude_from_job_txt(tmp_path):
    assert E._prelude_seconds(tmp_path) == E.PRELUDE_S
    (tmp_path / "job.txt").write_text(
        "job 1.opbs host mg1 commit abc mode smoke start 2026-12-02T05:00:00Z\nNVIDIA GH200\n"
        "arm slow start 2026-12-02T05:01:30Z\narm slow end 2026-12-02T05:03:00Z\n"
    )
    assert E._prelude_seconds(tmp_path) == 90.0


# ---- final test split --------------------------------------------------------------------------------------------
def test_final_test_split_redirects_only_inside_the_context(monkeypatch):
    calls = []

    class Fake:
        @staticmethod
        def open(**kwargs):
            calls.append(kwargs)
            return object()

    monkeypatch.setattr(h06_p1, "SequenceDataset", Fake)
    spec = load_runspec(R4)
    with E.final_test_split():
        h06_p1.make_evaluator(spec)
    assert h06_p1.SequenceDataset is Fake
    h06_p1.make_evaluator(spec)
    assert [(c["split"], c.get("allow_final_test", False)) for c in calls] == [
        ("test", True)
    ] * 2 + [("dev", False)] * 2
    assert [c["domain"] for c in calls] == ["text", "code"] * 2


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """The T-0046 tiny prefix (tests/h06_p1/test_fork.py) with a test split identical to dev."""
    monkeypatch.setenv("PHYSOPT_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("PHYSOPT_LEDGER", str(tmp_path / "ledger.jsonl"))
    domains = {}
    for domain, offset in (("text", 0), ("code", 100)):
        folder = tmp_path / "tiny" / domain
        folder.mkdir(parents=True)
        np.save(folder / "tokens.npy", np.arange(49, dtype=np.uint16) + offset)
        np.save(folder / "offsets.npy", np.array([0, 49]))
        np.save(folder / "group_idx.npy", np.array([0]))
        (folder / "groups.json").write_text(json.dumps([domain]))
        files = {
            name: {"path": f"{domain}/{name}.{ext}"}
            for name, ext in (
                ("tokens", "npy"),
                ("offsets", "npy"),
                ("group_idx", "npy"),
                ("groups", "json"),
            )
        }
        domains[domain] = {
            "splits": {
                split: {"n_tokens": 49, "files": files} for split in ("train", "dev", "test")
            }
        }
    manifest = tmp_path / "data.json"
    manifest.write_text(json.dumps({"version": "tiny", "result": {"domains": domains}}))
    raw = load_runspec(R4).to_dict()
    raw["model"].update(name="tiny", precision="fp32")
    raw["runtime"].update(device="cpu", microbatch_size=2)
    raw["data"].update(manifest=str(manifest), sequence_length=4, global_batch_sequences=4)
    raw["protocol"].update(steps=3, target_main_tokens=48)
    raw["resources"].update(max_main_tokens=48)
    spec = RunSpec.from_dict(raw)
    runner = make_runner(spec, DistEnv())
    ordinary = Runner(
        runner.adapter,
        runner.source,
        runner.base_config,
        runner.env,
        optimizer=runner.optimizer,
        group_specs=runner.group_specs,
    )
    for _ in range(3):
        assert ordinary.train_step().accepted
    parent = tmp_path / "prefix"
    save_checkpoint(ordinary, parent, runspec=spec.to_dict(), runspec_digest=spec.digest())
    return parent


def tiny_spec(arm, frozen=None, smoke=False):
    """Stands in for E.arm_spec on the tiny model (the formal fork needs the real R4)."""
    return replace(
        ForkSpec.load(E.CONFIGS / f"{arm}.yaml"),
        steps=24,
        refresh_every=4,
        rank=3,
        eval_every=8,
        checkpoint_steps=[8, 24],
        block="model.layers.0.mlp.up_proj.weight",
        smoke=True,
    )


def test_end_to_end_on_tiny_runs(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(E, "FINAL_STEP", 24)
    monkeypatch.setattr(E, "arm_spec", tiny_spec)
    runs = tmp_path / "runs"
    for arm in E.ARMS:
        run_fork(
            tiny_spec(arm), tiny, runs / arm, control=runs / "ctrl" if arm == "extra" else None
        )
    frozen = frozen_file(tmp_path, V_target=100.0)
    out = E.run_decide(runs, frozen)
    final = {arm: read_jsonl(runs / arm / "eval.jsonl")[-1]["V_end"] for arm in E.ARMS}
    assert out["final"] == final and out["test_V_end"] is None
    assert out["status"] in (None, "challenged")
    assert set(out["summary"]["arms"]) == set(E.ARMS)
    diag = out["diagnostics"]["control"]
    assert diag["ctrl"]["ramp_steps"] == diag["rand"]["ramp_steps"] > 0
    assert 0 < diag["ctrl"]["control_time_share"] < 1
    assert set(out["diagnostics"]["timing"]) == set(E.ARMS)
    # equal time on the training clock: from the end of each arm's step-0 evaluation
    slow = read_jsonl(runs / "slow" / "eval.jsonl")
    assert out["setup_seconds"]["slow"] == slow[0]["wall_seconds"] > 0
    assert out["slow_wall"] == pytest.approx(slow[-1]["wall_seconds"] - slow[0]["wall_seconds"])
    ctrl = E.training_clock(read_jsonl(runs / "ctrl" / "eval.jsonl"))
    assert ctrl[0]["wall_seconds"] == 0
    assert out["ctrl_at_slow_wall"] == E.value_at_wall(ctrl, out["slow_wall"])
    # trials: the smoke check passes on matched runs and the estimate reproduces each arm's wall time when
    # the formal counts equal the run's (arm_spec is the tiny one here)
    shutil.copy(frozen, runs / "frozen.json")
    check = E.smoke_check(runs, frozen)
    assert check["passed"] and check["units"]["ctrl"] == check["units"]["extra"] > 0, check
    local = tmp_path / "local"
    local.mkdir()
    shutil.copy(frozen, local / "frozen.json")
    shutil.copytree(runs / "rand", local / "rand")
    assert E.local_smoke_check(local, frozen)["passed"]
    metrics = local / "rand" / "metrics.jsonl"
    metrics.write_text("\n".join(metrics.read_text().splitlines()[:-1]) + "\n")
    assert not E.local_smoke_check(local, frozen)["passed"]
    with pytest.raises(FileNotFoundError):
        E.smoke_check(local, frozen)
    est = E.walltime_estimate(runs, frozen)
    for arm in E.ARMS:
        last = read_jsonl(runs / arm / "metrics.jsonl")[-1]
        assert est["arms"][arm]["estimate_s"] == pytest.approx(last["wall_seconds"], rel=1e-9)
    ctrl = est["arms"]["ctrl"]
    assert (ctrl["grid_steps"], ctrl["ramp_end_steps"]) == (2, 1)  # {9, 13} and the ramp end
    assert (est["arms"]["slow"]["grid_steps"], est["arms"]["slow"]["ramp_end_steps"]) == (0, 0)
    assert est["prelude_s"] == E.PRELUDE_S and est["within_budget"]
    assert est["walltime_s"] % 300 == 0 and est["walltime_s"] >= 1.5 * est["estimate_s"]
    bad = tmp_path / "bad"
    shutil.copytree(runs, bad)
    result = json.loads((bad / "extra" / "result.json").read_text())
    (bad / "extra" / "result.json").write_text(
        json.dumps({**result, "extra_units": 1 + result["extra_units"]})
    )
    check = E.smoke_check(bad, frozen)
    assert not check["passed"] and not check["checks"]["extra_matched"]
    with pytest.raises(ValueError):  # the smoke must come from the same frozen.json
        E.smoke_check(runs, frozen_file(tmp_path / "bad", lr=1e-3))
    # a run with another configuration is refused
    monkeypatch.setattr(
        E, "arm_spec", lambda arm, frozen, smoke=False: replace(tiny_spec(arm), lr=1e-3)
    )
    with pytest.raises(ValueError):
        E.run_decide(runs, frozen)
    monkeypatch.setattr(E, "arm_spec", tiny_spec)

    # the test split stays closed after a dev failure
    monkeypatch.setattr(E, "run_decide", lambda runs, frozen: {"status": "challenged"})
    assert E.run_test_eval(runs, frozen) is None and not (runs / "test_eval.json").exists()
    assert not (tmp_path / "events.jsonl").exists() and not (runs / "test_eval.started").exists()
    # an interrupted opening leaves its marker and is not repeated (RV-0060#F2)
    monkeypatch.setattr(E, "run_decide", lambda runs, frozen: {"status": None})
    crashed = tmp_path / "crashed"
    shutil.copytree(runs, crashed)
    real_eval = E.test_eval_run

    def crash(checkpoint):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(E, "test_eval_run", crash)
    with pytest.raises(RuntimeError):
        E.run_test_eval(crashed, frozen)
    assert (crashed / "test_eval.started").exists() and not (crashed / "test_eval.json").exists()
    monkeypatch.setattr(E, "test_eval_run", real_eval)
    with pytest.raises(ValueError):
        E.run_test_eval(crashed, frozen)
    # after a dev pass it is read once, through the driver's evaluator (test files = dev files here)
    result = E.run_test_eval(runs, frozen)
    for arm in E.ARMS:
        last = read_jsonl(runs / arm / "eval.jsonl")[-1]
        assert result[arm]["V_A"] == pytest.approx(last["V_A"], rel=1e-6)
        assert result[arm]["V_B"] == pytest.approx(last["V_B"], rel=1e-6)
        assert result[arm]["V_end"] == pytest.approx(last["V_end"], rel=1e-6)
    events = read_jsonl(tmp_path / "events.jsonl")
    assert [e["event"] for e in events] == ["final_test_access"] * 2 * len(E.ARMS)
    with pytest.raises(ValueError):
        E.run_test_eval(runs, frozen)


def test_closed_split_still_refuses_outside_the_context(tiny):
    with pytest.raises(FinalTestAccessError):
        SequenceDataset.open(
            domain="text", split="test", seq_len=4, manifest=load_runspec(R4).data.manifest
        )
