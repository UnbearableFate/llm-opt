"""Fixtures for the H07-P1 gate-1 tests: an R1-like tiny prefix and one shared replay."""

from __future__ import annotations

import pytest
from h07p1_helpers import EARLY, FORK, tiny_config, tiny_spec, write_tiny_data

from physopt.experiments.driver import run_training
from physopt.experiments.h07_p1.replay import run_replay
from physopt.experiments.ledger import RunLedger
from physopt.runtime.dist import DistEnv


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """R1-like tiny prefix (checkpoints at EARLY and FORK) plus data; module scoped."""
    root = tmp_path_factory.mktemp("h07p1")
    mp = pytest.MonkeyPatch()
    manifest = write_tiny_data(root / "data", mp)
    spec = tiny_spec(manifest)
    ledger = RunLedger(root / "ledger.jsonl")
    outcome = run_training(spec, DistEnv(), root=root / "runs", ledger=ledger, run_id="r1")
    assert outcome.ok and outcome.exit_reason == "steps_reached"
    cfg = tiny_config(outcome.run_dir)
    yield {
        "root": root,
        "manifest": manifest,
        "spec": spec,
        "ledger": ledger,
        "r1_run": outcome.run_dir,
        "cfg": cfg,
        "early": outcome.run_dir / "checkpoints" / f"step-{EARLY:06d}",
        "fork": outcome.run_dir / "checkpoints" / f"step-{FORK:06d}",
        "env": DistEnv(),
    }
    mp.undo()


@pytest.fixture(scope="module")
def replayed(tiny):
    """One shared replay of the tiny prefix (bases, series, integrity record)."""
    out = tiny["root"] / "shared-replay"
    info = run_replay(
        tiny["cfg"], tiny["cfg"].fork_named("T"), out, env=tiny["env"], ledger=tiny["ledger"]
    )
    return {**tiny, "replay": info, "replay_dir": out}
