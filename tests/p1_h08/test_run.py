"""The driver path with ``h08_rowcol``: ``run_training`` on a tiny CPU Dense (synthetic data, refresh every
4 updates), its evidence files, the observer chunks it writes, and a resume from its checkpoints.

The tiny model is ``tiny32k`` (2 layers, hidden 64, ffn 128): the selected ``down_proj`` matrices are
64 x 128. Layer 0 keeps the full momentum, layer 1 carries a rank-16 history; shadows at ranks 4/8/16/32.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from physopt.experiments.compare import compare_states
from physopt.experiments.driver import run_training
from physopt.experiments.runspec import CONFIGS_DIR, load_runspec
from physopt.optim import h08_history as H
from physopt.optim.h08_windows import load_observer
from physopt.runtime.dist import DistEnv

DOWN0 = "model.layers.0.mlp.down_proj.weight"
DOWN1 = "model.layers.1.mlp.down_proj.weight"
STEPS = 12
K = 4
TEMPLATE = """
extends: [{c}/e2_ready/base_adamw.yaml, {c}/e2_ready/shape_cpu_dense_tiny32k.yaml]
experiment: {{tag: h08-run-test, recipe: common_hypotheses, hypothesis: H-0031, stage: P1, matched_baseline: h08_rowcol_full, seed: 3}}
data: {{kind: synthetic, sequence_length: 32, global_batch_sequences: 8, num_sequences: 512}}
runtime: {{deterministic: true}}
optimizer:
  name: h08_rowcol
  lr: 0.003
  matrix:
    eps1: 1.0e-30
    refresh_interval: {k}
    oversampling: 8
    seed: 3
    from_zero: false
    history:
      layers.0.mlp.down_proj.weight: {{mode: full, rank: 0}}
      layers.1.mlp.down_proj.weight: {{mode: lowrank, rank: 16}}
    observer: {{enabled: {observer}, ranks: [4, 8, 16, 32], sketch_dim: 16, sketch_seed: 5, shadow_from_zero: false}}
protocol: {{steps: {steps}, target_main_tokens: 3072, checkpoint_steps: [4, 8], log_every: 2}}
resources: {{max_gpus: 1, max_wall_hours: 0.25, max_gpu_hours: 0.25, max_main_tokens: 3072, max_trials: 3}}
"""


def make_spec(directory: Path, *, observer: bool = True):
    path = directory / f"cfg-{'on' if observer else 'off'}.yaml"
    path.write_text(
        TEMPLATE.format(c=CONFIGS_DIR, k=K, steps=STEPS, observer=str(observer).lower())
    )
    spec = load_runspec(path)
    assert spec.validate() == []
    return spec


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def refresh_events(*runs: Path) -> list[dict]:
    return [
        e for run in runs for e in jsonl(run / "events.jsonl") if e["event"] == "optimizer_refresh"
    ]


@pytest.fixture(scope="module")
def work(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("h08-run")


@pytest.fixture(scope="module")
def continuous(work):
    outcome = run_training(make_spec(work), DistEnv(), root=work / "continuous")
    assert outcome.ok and outcome.exit_reason == "steps_reached"
    return outcome


# ---------------------------------------------------------------------------------------------
# evidence of an uninterrupted run
# ---------------------------------------------------------------------------------------------
def test_the_run_reaches_its_steps(continuous):
    assert continuous.clock["successful_steps"] == STEPS
    assert continuous.clock["rejected_steps"] == 0
    assert continuous.checkpoint is not None


def test_sampled_metric_rows_carry_the_optimizer_state(continuous):
    rows = jsonl(continuous.run_dir / "metrics.jsonl")
    sampled = [r for r in rows if "optimizer_state" in r]
    assert [r["step"] for r in sampled] == [2, 4, 6, 8, 10, 12]  # log_every = 2
    assert all(("loss" in r) == ("optimizer_state" in r) for r in rows)
    for r in sampled:
        state = r["optimizer_state"]["h08_rowcol"]
        assert state["modes"] == {DOWN0: ["full", 0], DOWN1: ["lowrank", 16]}
        assert state["state_bytes_total"] > state["state_bytes_selected"] > 0
        assert state["observer"]["ranks"] == [4, 8, 16, 32]
    # refreshes of the rank-16 matrix: updates 0, 4, 8 (the refresh index is update // 4)
    refreshes = {r["step"]: r["optimizer_state"]["h08_rowcol"]["refreshes"] for r in sampled}
    assert refreshes == {2: 1, 4: 1, 6: 2, 8: 2, 10: 3, 12: 3}


def test_refresh_events_report_time_workspace_and_lost_history(continuous):
    events = refresh_events(continuous.run_dir)
    assert [(e["step"], e["name"]) for e in events] == [(s, DOWN1) for s in (0, 4, 8)]
    first, *later = events
    assert first["from"] == ["none", 16] and first["to"] == ["lowrank", 16]
    assert first["lost_history_norm"] == 0.0  # nothing to lose at the first basis
    for e in later:
        assert e["from"] == e["to"] == ["lowrank", 16]
        assert e["lost_history_norm"] > 0.0  # the new basis cannot hold all of the old history
    for e in events:
        assert e["optimizer"] == "h08_rowcol"
        assert e["refresh_ms"] > 0.0
        assert e["workspace_bytes"] == H.refresh_workspace_bytes(64, 128, 16, 8)


def test_the_manifest_reports_the_final_state_and_the_byte_formulas(continuous):
    manifest = json.loads((continuous.run_dir / "manifest.json").read_text())
    state = manifest["optimizer_final_state"]["h08_rowcol"]
    assert state["refreshes"] == 3
    by_matrix = state["state_bytes_by_selected"]
    # from the actual tensors, equal to the formulas of the spec (4[mn + m + n] and 4[r(m+n) + m + n])
    assert by_matrix[DOWN0] == H.formula_bytes("full", 64, 128) == 4 * (64 * 128 + 64 + 128)
    assert by_matrix[DOWN1] == H.formula_bytes("lowrank", 64, 128, 16) == 4 * (16 * 192 + 192)
    assert state["state_bytes_selected"] == sum(by_matrix.values())
    observer = state["observer"]
    assert observer["rows_written"] == STEPS and observer["rows_buffered"] == 0
    assert observer["seconds_settled"] > 0.0  # the observer's cost is reported


def test_the_observer_chunks_are_complete_and_agree_with_the_online_run(continuous):
    obs = load_observer([continuous.run_dir])
    assert obs.steps.tolist() == list(range(STEPS))
    assert obs.matrices == [DOWN0, DOWN1] and obs.ranks == [4, 8, 16, 32]
    f = obs.fields
    assert f["cos"].shape == (STEPS, 2, 4) and f["sketch"].shape == (STEPS, 2, 16)
    assert np.isfinite(f["cos"]).all() and np.isfinite(f["gnorm"]).all()
    # the full-mode matrix is its own reference
    assert (f["run_cos"][:, 0] == 1).all() and (f["run_relerr"][:, 0] == 0).all()
    # the online rank-16 history and the offline rank-16 shadow are the same computation: bit-equal columns
    k = obs.ranks.index(16)
    assert np.array_equal(f["run_cos"][:, 1], f["cos"][:, 1, k])
    assert np.array_equal(f["run_relerr"][:, 1], f["relerr"][:, 1, k])
    assert np.array_equal(f["run_resid"][:, 1], f["resid"][:, 1, k])
    # richer shadows track the reference better at every update after the first basis
    assert (np.diff(f["relerr"][K:, 1, :], axis=1) <= 1e-6).all()
    assert (f["run_mode"][:, 1] != f["run_mode"][:, 0]).any() or f["run_rank"][0, 1] == 16


def test_with_the_observer_off_nothing_is_written_and_the_trajectory_is_unchanged(work, continuous):
    off = run_training(make_spec(work, observer=False), DistEnv(), root=work / "off")
    assert off.ok and not (off.run_dir / "observer").exists()
    rows = jsonl(off.run_dir / "metrics.jsonl")
    assert all("observer" not in r["optimizer_state"]["h08_rowcol"] for r in rows if "loss" in r)
    # the measurement never feeds back: every parameter and every training tensor is bit-identical
    cmp = compare_states(continuous.checkpoint, off.checkpoint)
    params = [i for i in cmp["items"] if i["key"].startswith("model/")]
    assert len(params) == 20 and all(i["bitwise_equal"] for i in params)
    assert cmp["scalars"]["clock_equal"] and cmp["scalars"]["schedule_equal"]
    # and so are the online history tensors of the compressed matrix (only the observer's own state differs)
    optimizer = [i for i in cmp["items"] if i["key"].startswith("opt/") and "/obs/" not in i["key"]]
    assert any(DOWN1 in i["key"] and i["key"].endswith("/U") for i in optimizer)
    assert all(i["bitwise_equal"] for i in cmp["items"] if "/obs/" not in i["key"])
    assert cmp["only_in_a"] and all("/obs/" in k for k in cmp["only_in_a"] + cmp["only_in_b"])


# ---------------------------------------------------------------------------------------------
# resume through the driver
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("stop", [4, 6])  # on a refresh boundary, and between refreshes
def test_a_resumed_run_ends_bit_identical_and_its_observer_rows_continue(work, continuous, stop):
    spec = make_spec(work)
    first = run_training(spec, DistEnv(), root=work / f"first-{stop}", stop_after_steps=stop)
    assert first.exit_reason == "stop_after_steps" and first.clock["successful_steps"] == stop
    resumed = run_training(spec, DistEnv(), root=work / f"resumed-{stop}", resume=first.run_dir)
    assert resumed.ok and resumed.clock["successful_steps"] == STEPS

    cmp = compare_states(continuous.checkpoint, resumed.checkpoint)
    assert cmp["identical"], [i["key"] for i in cmp["items"] if not i["bitwise_equal"]]
    assert cmp["n_differing"] == 0 and not cmp["only_in_a"] and not cmp["only_in_b"]

    # refresh events: none replayed, none lost
    assert [(e["step"], e["name"]) for e in refresh_events(first.run_dir, resumed.run_dir)] == [
        (s, DOWN1) for s in (0, 4, 8)
    ]
    # observer arrays: the first run holds updates [0, stop), the resumed run the rest; together they equal
    # the uninterrupted run (wall-clock fields excepted)
    a = load_observer([first.run_dir])
    assert a.steps.tolist() == list(range(stop))
    b = load_observer([resumed.run_dir])
    assert b.steps.tolist() == list(range(stop, STEPS))
    joined = load_observer([first.run_dir, resumed.run_dir])
    whole = load_observer([continuous.run_dir])
    assert joined.steps.tolist() == whole.steps.tolist()
    assert set(joined.fields) == set(whole.fields)
    for key in whole.fields:
        if "refresh_ms" in key:
            continue
        # resid_pre is NaN where no basis was refreshed
        assert np.array_equal(joined.fields[key], whole.fields[key], equal_nan=True), key


def test_a_changed_optimizer_configuration_is_refused_on_resume(work):
    spec = make_spec(work)
    first = run_training(spec, DistEnv(), root=work / "first-cfg", stop_after_steps=4)
    path = work / "cfg-changed.yaml"
    path.write_text(
        TEMPLATE.format(
            c=CONFIGS_DIR, k=K * 2, steps=STEPS, observer="true"
        )  # another refresh interval
    )
    with pytest.raises(Exception, match="RunSpec digest .* differs"):
        run_training(load_runspec(path), DistEnv(), root=work / "refused", resume=first.run_dir)
