"""The fork helper: a fork changes beta1 and the schedule, keeps m and the factors, starts with an
event, records the arm, saves a checkpoint that resumes as the fork, and a replicate row reads another
stretch of the data stream (same for every arm of the row)."""

import json
from pathlib import Path

import pytest
import torch

from physopt.experiments.compare import compare_states
from physopt.experiments.driver import run_training
from physopt.experiments.evidence import read_jsonl
from physopt.experiments.ledger import RunLedger
from physopt.experiments.p1_forks import ForkArm, ForkPair, run_fork_grid
from physopt.experiments.runspec import load_runspec
from physopt.methods.h02_refresh.diagnostics import find_optimizer
from physopt.methods.h02_refresh.forks import (
    ArmSettings,
    ForkSetup,
    checkpoint_arm,
    fork_arm,
    grid_arms,
    run_h02_forks,
)
from physopt.runtime.checkpoint import find_latest, load_rank_state, read_manifest
from physopt.runtime.dist import DistEnv

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "src" / "physopt" / "configs" / "h02_p1" / "cpu_tiny_shampoo_refresh.yaml"
M = "optimizer.matrix."
SEED = load_runspec(CONFIG).experiment.seed
PREFIX_STEPS = 6  # arm F, K = 4: events at 0 and 4, so the checkpoint is two steps into a window
KEPT = ("exp_avg", "L", "R", "PL", "PR", "QL", "QR", "lamL", "lamR", "step")
RESET = {"sched_step": 0, "last_event": -1, "n_events": 0, "blend_j": 0}


@pytest.fixture(scope="module")
def prefix(tmp_path_factory):
    root = tmp_path_factory.mktemp("h02_forks")
    spec = load_runspec(
        CONFIG,
        [
            f"{M}arm=F",
            f"{M}K=4",
            f"protocol.steps={PREFIX_STEPS}",
            "protocol.target_main_tokens=20000",
        ],
    )
    ledger = RunLedger(root / "ledger.jsonl")
    run = run_training(spec, DistEnv(), root=root, ledger=ledger)
    assert run.ok and run.checkpoint is not None
    return run, ledger


def _flat(value):
    if isinstance(value, torch.Tensor):
        return [value.detach().clone()]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _flat(v)]
    return [value]


def _snapshot(opt):
    return {
        "cfg": opt.arm_config(),
        "groups": [{k: g[k] for k in ("momentum", "arm", "K", "repair")} for g in opt.param_groups],
        "state": [{k: _flat(v) for k, v in st.items()} for st in opt.state.values()],
    }


class Snapshot:
    """Wraps a ForkSetup: the optimizer state just before and just after the arm is installed."""

    def __init__(self, inner):
        self.inner, self.before, self.after = inner, None, None

    def __call__(self, context):
        opt = find_optimizer(context.runner)
        self.before = _snapshot(opt)
        self.inner(context)
        self.after = _snapshot(opt)


def _load_json(path):
    return json.loads(Path(path).read_text())


def _rows(report):
    return {row["arm"]: row for row in report["attempts"]}


def _reports(row):
    """The optimizer reports (one dict per optimizer step) of a fork arm, in order."""
    events = read_jsonl(Path(row["evidence_dir"]) / "events.jsonl")
    return [e["reports"]["shampoo_refresh"] for e in events if e["event"] == "optimizer_report"]


def _sample_ids(row):
    return [
        m["sample_ids"]
        for m in read_jsonl(Path(row["evidence_dir"]) / "metrics.jsonl")
        if m.get("metric") == "main_step"
    ]


def test_setup_changes_beta1_and_the_schedule_and_keeps_m_and_the_factors(prefix, tmp_path):
    run, ledger = prefix
    settings = ArmSettings("P", 8, window=64, beta1=0.8, repair="qr_basis")
    snap = Snapshot(ForkSetup(settings, update_rms=True))
    report = run_fork_grid(
        [ForkPair(run.checkpoint)],
        [
            ForkArm("ref", 2, setup=ForkSetup(ArmSettings("every", 1))),
            ForkArm("fork", 3, setup=snap),
        ],
        root=tmp_path,
        ledger=ledger,
    )
    assert report["ok"], report["attempts"]
    assert all(report["parent_unchanged"].values())
    before, after = snap.before, snap.after
    # the parent's recipe, as saved
    assert (
        before["cfg"]["arm"] == "F" and before["cfg"]["K"] == 4 and before["cfg"]["momentum"] == 0.9
    )
    # what the arm changes
    assert after["cfg"] == {
        **before["cfg"],
        "arm": "P",
        "K": 8,
        "window": 64,
        "repair": "qr_basis",
        "momentum": 0.8,
    }
    assert {tuple(g.values()) for g in after["groups"]} == {(0.8, "P", 8, "qr_basis")}
    # what it keeps: m, L, R, the stored preconditioners and bases, and the step counter that bias-corrects
    assert len(before["state"]) == len(after["state"]) > 0
    for b, a in zip(before["state"], after["state"]):
        for key in KEPT:
            assert len(b[key]) == len(a[key]), key
            assert all(
                torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y
                for x, y in zip(b[key], a[key])
            ), key
        assert b["step"] == [PREFIX_STEPS] and b["exp_avg"][0].abs().sum() > 0 and len(b["L"]) >= 1
        assert all(a[k] == [v] for k, v in RESET.items())  # the schedule restarts at its step 0
    # not vacuous: the parent has stored preconditioners (one per block) that survive the installation
    assert all(len(b["PL"]) == len(b["L"]) == len(b["PR"]) for b in before["state"])


def test_fork_step_zero_is_an_event_and_the_arm_is_recorded(prefix, tmp_path):
    run, ledger = prefix
    arms = [
        fork_arm("ref", ArmSettings("every", 1, beta1=0.9), 3),
        fork_arm("f8", ArmSettings("F", 8, beta1=0.8), 5, update_rms=True),
        fork_arm("s8", ArmSettings("S", 8, beta1=0.9), 5),
    ]
    report = run_fork_grid([ForkPair(run.checkpoint)], arms, root=tmp_path, ledger=ledger)
    assert report["ok"], report["attempts"]
    rows = _rows(report)

    # the fork's step 0 is an event (age 0), whatever the parent's position in its window was
    for name in ("f8", "s8"):
        reports = _reports(rows[name])
        assert [r["sched_step"] for r in reports] == [0, 1, 2, 3, 4]
        assert [r["event"] for r in reports] == [True, False, False, False, False]
        assert [r["age"] for r in reports] == [0, 1, 2, 3, 4]
        assert all(r["arm"] == name[0].upper() for r in reports)
    assert all(r["event"] and r["age"] == 0 for r in _reports(rows["ref"]))
    # S: the first event has no old preconditioner to blend with
    assert all(r["alpha"] in (None, 1.0) for r in _reports(rows["s8"])[:1])
    # the counters of the fork alone (the parent's steps are not in them)
    assert rows["f8"]["work"]["extra"]["h02_refresh"]["steps"] == 5
    assert rows["f8"]["work"]["extra"]["h02_refresh"]["event_steps"] == 1
    assert rows["ref"]["work"]["extra"]["h02_refresh"]["event_steps"] == 3

    # the arm that ran is in the evidence directory, the cost record and the checkpoint
    for name, steps in (("f8", 5), ("s8", 5)):
        row = rows[name]
        arm_json = _load_json(Path(row["evidence_dir"]) / "h02_arm.json")
        eff = arm_json["effective"]
        assert arm_json["parent"]["arm"] == "F" and arm_json["parent"]["K"] == 4
        assert arm_json["cursor_offset_batches"] == 0 and arm_json["fork_seed"] == SEED
        assert row["work"]["extra"]["h02_arm"]["effective"] == eff
        events = [
            e
            for e in read_jsonl(Path(row["evidence_dir"]) / "events.jsonl")
            if e["event"] == "h02_arm_installed"
        ]
        assert len(events) == 1 and events[0]["effective"] == eff
        saved = checkpoint_arm(row["final_checkpoint"])
        assert (saved["arm"], saved["K"], saved["momentum"]) == (
            eff["arm"],
            eff["K"],
            eff["momentum"],
        )
        assert saved == {k: eff[k] for k in saved}
        assert row["clock_delta"]["successful_steps"] == steps
    assert checkpoint_arm(rows["f8"]["final_checkpoint"])["momentum"] == 0.8
    assert (
        checkpoint_arm(run.checkpoint)["arm"] == "F"
        and checkpoint_arm(run.checkpoint)["momentum"] == 0.9
    )


def test_a_fork_checkpoint_resumes_as_the_fork(prefix, tmp_path):
    """fork N steps -> its checkpoint -> continue N more steps *without* setup  ==  fork 2N steps."""
    run, ledger = prefix
    settings = ArmSettings("P", 8, window=64, beta1=0.8, repair="qr_full")
    n = 3

    def other(step_count):
        return fork_arm("other", ArmSettings("every", 1), step_count)

    first = run_fork_grid(
        [ForkPair(run.checkpoint)],
        [fork_arm("fork", settings, n), other(n)],
        root=tmp_path / "first",
        ledger=ledger,
    )
    whole = run_fork_grid(
        [ForkPair(run.checkpoint)],
        [fork_arm("fork", settings, 2 * n), other(2 * n)],
        root=tmp_path / "whole",
        ledger=ledger,
    )
    assert first["ok"] and whole["ok"]
    mid = _rows(first)["fork"]["final_checkpoint"]
    want = _rows(whole)["fork"]["final_checkpoint"]
    assert checkpoint_arm(mid) == checkpoint_arm(want)
    assert checkpoint_arm(mid)["arm"] == "P" and checkpoint_arm(mid)["repair"] == "qr_full"
    # negative control: the other arm of the same grid ends in a different state
    assert not compare_states(want, _rows(whole)["other"]["final_checkpoint"])["identical"]

    # no setup: the optimizer carries the configuration of the checkpoint (arm, K, beta1, position)
    cont = run_fork_grid(
        [ForkPair(Path(mid))],
        [ForkArm("again", n), ForkArm("again2", n)],
        root=tmp_path / "cont",
        ledger=ledger,
    )
    assert cont["ok"], cont["attempts"]
    got = _rows(cont)["again"]["final_checkpoint"]
    rep = compare_states(want, got)
    assert rep["identical"], {k: rep[k] for k in ("n_differing", "max_abs", "scalars")}
    assert checkpoint_arm(got) == checkpoint_arm(want)
    # the continuation stays on the fork's own schedule: its parameters differ from a plain F continuation
    assert read_manifest(got)["clock"]["successful_steps"] == PREFIX_STEPS + 2 * n
    sc = read_manifest(got)["rank_state"]["0"]["optimizer"]["scalars"]
    assert all(e["sched_step"] == 2 * n for e in sc.values())

    # and a fork checkpoint can itself be forked again (a new arm at its step 0)
    again = run_fork_grid(
        [ForkPair(Path(mid))],
        [fork_arm("refork", ArmSettings("J", 8, window=64, schedule_seed=3), 2), other(2)],
        root=tmp_path / "refork",
        ledger=ledger,
    )
    assert again["ok"], again["attempts"]
    rr = _reports(_rows(again)["refork"])
    assert [r["sched_step"] for r in rr] == [0, 1] and rr[0]["event"] and rr[0]["arm"] == "J"


def test_replicate_row_reads_another_stretch_of_the_stream_equally_for_every_arm(prefix, tmp_path):
    run, ledger = prefix
    offset, steps, seed = 3, 4, 7
    arms = grid_arms([0.9], [4], steps, cursor_offsets={seed: offset})
    assert [a.name for a in arms] == ["ref_b0.9", "F_b0.9_K4"]
    report = run_h02_forks(
        [run.checkpoint, run.checkpoint],
        arms,
        root=tmp_path,
        ledger=ledger,
        fork_seeds=[None, seed],
    )
    assert report["ok"], report["attempts"]
    main = {r["arm"]: r for r in report["attempts"] if r["seed"] != seed}
    repl = {r["arm"]: r for r in report["attempts"] if r["seed"] == seed}
    assert set(main) == set(repl) == {"ref_b0.9", "F_b0.9_K4"}
    ids = {name: _sample_ids(r) for name, r in main.items()}
    rids = {name: _sample_ids(r) for name, r in repl.items()}
    # inside a row every arm sees the same batches (paired); the data do not depend on the arm
    assert ids["ref_b0.9"] == ids["F_b0.9_K4"] and rids["ref_b0.9"] == rids["F_b0.9_K4"]
    assert len(ids["ref_b0.9"]) == steps
    # the replicate row is the main stream advanced by `offset` batches
    assert rids["ref_b0.9"][0] != ids["ref_b0.9"][0]
    assert rids["ref_b0.9"][: steps - offset] == ids["ref_b0.9"][offset:]
    for r in repl.values():
        rec = _load_json(Path(r["evidence_dir"]) / "h02_arm.json")
        assert rec["cursor_offset_batches"] == offset and rec["fork_seed"] == seed
    for r in main.values():
        assert _load_json(Path(r["evidence_dir"]) / "h02_arm.json")["cursor_offset_batches"] == 0
    # the same source (fingerprint), another position: the replicate's final cursor is `offset` batches further
    a, b = main["F_b0.9_K4"]["final_checkpoint"], repl["F_b0.9_K4"]["final_checkpoint"]
    assert read_manifest(a)["data_fingerprint"] == read_manifest(b)["data_fingerprint"]
    assert load_rank_state(a, 0)["data_cursor"] != load_rank_state(b, 0)["data_cursor"]


def test_grid_arms_names_and_order():
    arms = grid_arms([0.9, 0.99], [4, 16], 5)
    assert [a.name for a in arms] == [
        "ref_b0.9",
        "F_b0.9_K4",
        "F_b0.9_K16",
        "ref_b0.99",
        "F_b0.99_K4",
        "F_b0.99_K16",
    ]
    assert all(a.steps == 5 and isinstance(a.setup, ForkSetup) for a in arms)
    ref, f4 = arms[0].setup.settings, arms[1].setup.settings
    assert (ref.arm, ref.K, ref.beta1) == ("every", 1, 0.9) and (f4.arm, f4.K, f4.beta1) == (
        "F",
        4,
        0.9,
    )
    names = [a.name for a in grid_arms([0.9], [16], 5, arm="S", reference=False)]
    assert names == ["S_b0.9_K16"]
    with pytest.raises(ValueError, match="does not combine"):
        grid_arms([0.9], [16], 5, arm="S", repair="qr_full")
    with pytest.raises(ValueError):
        grid_arms([1.0], [16], 5)


@pytest.mark.parametrize(
    "kw,fragment",
    [
        ({"arm": "X", "K": 4}, "unknown schedule arm"),
        ({"arm": "F", "K": 0}, "K must be >= 1"),
        ({"arm": "F", "K": 4, "repair": "qr"}, "repair must be one of"),
        ({"arm": "S", "K": 4, "repair": "qr_basis"}, "does not combine"),
        ({"arm": "F", "K": 4, "beta1": 1.0}, "beta1"),
        ({"arm": "P", "K": 10, "window": 1024}, "not an integer"),
    ],
)
def test_arm_settings_are_validated_when_built(kw, fragment):
    with pytest.raises(ValueError, match=fragment):
        ArmSettings(**kw)


def test_probe_every_needs_a_probe_batch():
    with pytest.raises(ValueError, match="ProbeBatch"):
        ForkSetup(ArmSettings("F", 4), probe_every=2)


def test_fork_run_continues_the_parent_run_when_no_setup_is_given(prefix, tmp_path):
    """Control for the comparison above: two arms without setup continue the parent's own recipe."""
    run, ledger = prefix
    report = run_fork_grid(
        [ForkPair(run.checkpoint)], [ForkArm("a", 4), ForkArm("b", 4)], root=tmp_path, ledger=ledger
    )
    assert report["ok"]
    spec = load_runspec(
        CONFIG,
        [
            f"{M}arm=F",
            f"{M}K=4",
            f"protocol.steps={PREFIX_STEPS + 4}",
            "protocol.target_main_tokens=20000",
        ],
    )
    straight = run_training(spec, DistEnv(), root=tmp_path / "straight", ledger=ledger)
    rep = compare_states(
        find_latest(straight.run_dir / "checkpoints"), _rows(report)["a"]["final_checkpoint"]
    )
    assert rep["identical"], {k: rep[k] for k in ("n_differing", "max_abs", "scalars")}
