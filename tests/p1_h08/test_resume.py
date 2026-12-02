"""Checkpoint / resume of the h08_rowcol run is bitwise: parameters, every optimizer state tensor
(variable-shaped U, M, MLorc factors, R, C, v), mode and rank, pending request, refresh counters, the
observer's state, the clocks, the data cursor and the RNG; mid-window, and across a rank change."""

from pathlib import Path

import h08_helpers as T
import numpy as np
import pytest

from physopt.experiments.compare import compare_states
from physopt.optim import h08_windows as W
from physopt.runtime.checkpoint import (
    CheckpointMismatchError,
    load_checkpoint,
    read_manifest,
    save_checkpoint,
)

K = 4
OBS = T.observer_config(ranks=(4, 8, 16))


def lowrank(r0=8, r1=16):
    return {T.DOWN0: ("lowrank", r0), T.DOWN1: ("lowrank", r1)}


# (history, requests {update index: (name, mode, rank[, from_zero])}, checkpoint steps)
SCENARIOS = {
    "full": (None, {}, (5,)),
    "lowrank_mid_window": (lowrank(), {}, (6,)),  # between the refreshes at 4 and 8
    "lowrank_at_refresh": (lowrank(), {}, (8,)),  # the next update is a refresh step
    "none_and_mlorc": ({T.DOWN0: ("none", 0), T.DOWN1: ("mlorc", 8)}, {}, (7,)),
    # the request is pending at the checkpoint (made before update 5, applied at 8)
    "pending_request": (lowrank(), {5: (T.FULL0, "lowrank", 16)}, (6,)),
    # the rank change took effect at 8; the checkpoint is after it, between refreshes
    "after_rank_change": (
        lowrank(),
        {5: (T.FULL0, "lowrank", 4), 6: (T.FULL1, "lowrank", 8)},
        (10,),
    ),
    "full_to_lowrank": (None, {5: (T.FULL0, "lowrank", 8), 9: (T.FULL1, "mlorc", 8)}, (7, 10)),
    "lowrank_to_full_and_none": (
        lowrank(),
        {2: (T.FULL0, "full", 0), 3: (T.FULL1, "none", 0)},
        (6, 9),
    ),
}


def run_with_checkpoints(matrix, steps, requests, ckpt_steps, root: Path):
    runner = T.make_runner(matrix)
    done = 0
    for c in sorted(ckpt_steps):
        T.train(runner, c - done, {i: r for i, r in requests.items() if done <= i < c})
        done = c
        save_checkpoint(runner, root / f"step-{c}")
    T.train(runner, steps - done, {i: r for i, r in requests.items() if i >= done})
    return runner


@pytest.mark.parametrize("name", list(SCENARIOS))
@pytest.mark.parametrize("observer", [False, True])
def test_resume_is_bitwise_identical_to_the_uninterrupted_run(name, observer, tmp_path):
    history, requests, ckpts = SCENARIOS[name]
    matrix = T.extras(history, K=K, seed=9, observer=OBS if observer else None)
    steps = 15
    cont = run_with_checkpoints(matrix, steps, requests, ckpts, tmp_path / "cont")
    want = T.digests(cont)
    for c in ckpts:
        # a new Runner with a different initial model: nothing may depend on it
        resumed = T.make_runner(matrix, model_seed=123)
        report = load_checkpoint(resumed, tmp_path / "cont" / f"step-{c}")
        assert report["ok"] and resumed.clock.successful_steps == c
        T.train(resumed, steps - c, {i: r for i, r in requests.items() if i >= c})
        assert T.digests(resumed) == want, (name, observer, c)
        end = save_checkpoint(resumed, tmp_path / f"resumed-{c}")
        # the stored state of the two final states is identical, item by item
    final_cont = save_checkpoint(cont, tmp_path / "final-cont")
    cmp = compare_states(final_cont, tmp_path / f"resumed-{ckpts[-1]}")
    assert cmp["identical"], cmp
    del end


def test_the_checkpoint_holds_variable_shaped_history_modes_and_requests(tmp_path):
    runner = T.make_runner(T.extras(lowrank(8, 16), K=K, observer=OBS))
    T.train(runner, 6, {5: (T.FULL0, "lowrank", 32)})
    path = save_checkpoint(runner, tmp_path / "ckpt")
    manifest = read_manifest(path)
    t = manifest["tensors"]
    assert t[f"opt/{T.FULL0}/U"]["shape"] == [32, 8] and t[f"opt/{T.FULL0}/M"]["shape"] == [8, 64]
    assert t[f"opt/{T.FULL1}/U"]["shape"] == [32, 16] and t[f"opt/{T.FULL1}/M"]["shape"] == [16, 64]
    assert t[f"opt/{T.FULL0}/R"]["shape"] == [32] and t[f"opt/{T.FULL0}/C"]["shape"] == [64]
    assert t["opt/model.embed_tokens.weight/R"]["shape"] == [64] and t["opt/model.norm.weight/v"][
        "shape"
    ] == [32]
    assert (
        "opt/model.layers.0.mlp.up_proj.weight/M" in t
    )  # non-selected matrices keep the full momentum
    sc = manifest["optimizer"]["scalar_state"][T.FULL0]
    assert sc["step"] == 6 and sc["mode"] == "lowrank" and sc["rank"] == 8 and sc["refreshes"] == 2
    assert (sc["pending_mode"], sc["pending_rank"]) == ("lowrank", 32) and sc[
        "pending_zero"
    ] is False
    # the observer's shadows are in the checkpoint too (nested containers keyed by rank)
    assert f"opt/{T.FULL0}/obs/sshadows/i4/sU" in t or any(
        "shadows" in k and k.startswith(f"opt/{T.FULL0}/") for k in t
    )
    assert manifest["optimizer"]["composite"]["parts"][0]["name"] == "h08_rowcol"
    assert manifest["optimizer"]["composite"]["parts"][0]["config"]["history"][T.DOWN0] == {
        "mode": "lowrank",
        "rank": 8,
    }


def test_a_changed_configuration_is_refused(tmp_path):
    runner = T.make_runner(T.extras(lowrank(), K=K))
    T.train(runner, 3)
    path = save_checkpoint(runner, tmp_path / "ckpt")
    for other in (
        T.extras(lowrank(), K=8),
        T.extras(lowrank(), K=K, seed=8),
        T.extras(lowrank(4, 16), K=K),
        T.extras(lowrank(), K=K, observer=OBS),
    ):
        fresh = T.make_runner(other)
        with pytest.raises(CheckpointMismatchError):
            load_checkpoint(fresh, path)


def test_the_observer_arrays_of_a_resumed_run_continue_the_interrupted_ones(tmp_path):
    matrix = T.extras(lowrank(), K=K, seed=9, observer=OBS)
    cont = T.make_runner(matrix)
    T.train(cont, 14)
    cont.optimizer.flush_observer(tmp_path / "cont", 14)
    part = T.make_runner(matrix)
    T.train(part, 6)
    part.optimizer.flush_observer(tmp_path / "part", 6)  # what the driver does at a checkpoint
    save_checkpoint(part, tmp_path / "ckpt")
    resumed = T.make_runner(matrix, model_seed=5)
    load_checkpoint(resumed, tmp_path / "ckpt")
    T.train(resumed, 8)
    resumed.optimizer.flush_observer(tmp_path / "resumed", 14)
    a = W.load_observer([tmp_path / "cont"])
    b = W.load_observer([tmp_path / "part", tmp_path / "resumed"])
    assert a.steps.tolist() == b.steps.tolist() == list(range(14))
    for key in a.fields:
        if key.endswith("_ms") or key == "refresh_ms":
            continue  # timings are not reproducible
        assert np.array_equal(a.fields[key], b.fields[key], equal_nan=True), key
