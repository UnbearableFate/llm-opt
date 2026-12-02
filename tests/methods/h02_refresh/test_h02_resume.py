"""Save in the middle of a window / in the middle of an S blend / during QR repair, resume in a fresh
Runner: bit for bit the continuous run (parameters, all optimizer state, schedule position, ages,
blend state, RNG, data cursor), on CPU and on the GPU."""

from pathlib import Path

import pytest
import torch

from physopt.experiments.compare import compare_states
from physopt.experiments.driver import run_training
from physopt.experiments.ledger import RunLedger
from physopt.experiments.runspec import load_runspec
from physopt.runtime.checkpoint import find_latest, read_manifest
from physopt.runtime.dist import DistEnv

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "src" / "physopt" / "configs" / "h02_p1" / "cpu_tiny_shampoo_refresh.yaml"
M = "optimizer.matrix."

CASES = {
    # name: (matrix overrides, total steps, steps before the interruption, what the checkpoint holds)
    "s_blend": ({"arm": "S", "K": 8, "q": 4}, 16, 10, "blend"),
    "p_window": ({"arm": "P", "K": 8, "window": 64}, 24, 11, "window"),
    "j_window": ({"arm": "J", "K": 8, "window": 64, "schedule_seed": 5}, 24, 13, "window"),
    "qr_full": ({"arm": "F", "K": 4, "repair": "qr_full"}, 12, 7, "window"),
    "qr_basis": ({"arm": "P", "K": 8, "window": 64, "repair": "qr_basis"}, 24, 9, "window"),
}


def _spec(case, device):
    overrides, steps, _, _ = CASES[case]
    sets = [f"{M}{k}={v}" for k, v in overrides.items()]
    # a long LR horizon: the run ends by ``steps``, not by reaching the 2,000-token horizon of the tiny config
    sets += [
        f"protocol.steps={steps}",
        "protocol.target_main_tokens=20000",
        f"runtime.device={device}",
    ]
    return load_runspec(CONFIG, sets)


def _run(root, spec, **kw):
    out = run_training(spec, DistEnv(), root=root, ledger=RunLedger(root / "ledger.jsonl"), **kw)
    assert out.ok, out
    return out


def _private(checkpoint):
    return read_manifest(checkpoint)["rank_state"]["0"]["optimizer"]


def _positions(checkpoint):
    sc = _private(checkpoint)["scalars"]
    return {
        name: {k: e[k] for k in ("step", "sched_step", "last_event", "n_events", "blend_j")}
        for name, e in sc.items()
    }


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
        ),
    ],
)
def test_resume_in_the_middle_equals_the_continuous_run_bitwise(case, device, tmp_path):
    spec = _spec(case, device)
    overrides, total, stop, what = CASES[case]
    cont = _run(tmp_path, spec)
    first = _run(tmp_path, spec, stop_after_steps=stop)
    resumed = _run(tmp_path, spec, resume=first.checkpoint)

    # the interruption really is in the middle of a window / a blend
    pos = _positions(first.checkpoint)
    assert pos and all(p["step"] == stop and p["sched_step"] == stop for p in pos.values())
    if what == "blend":
        assert all(0 < p["blend_j"] < overrides["q"] for p in pos.values()), pos
        tensors = _private(first.checkpoint)["tensors"]
        assert any("PL_old" in k for k in tensors)  # the old preconditioner is saved while blending
    if what == "window":
        assert any(
            0 < stop - p["last_event"] < overrides["K"] + overrides["K"] // 4 for p in pos.values()
        )
        assert all(p["blend_j"] == 0 for p in pos.values())

    a, b = find_latest(cont.run_dir / "checkpoints"), find_latest(resumed.run_dir / "checkpoints")
    rep = compare_states(a, b)
    assert rep["identical"], {k: rep[k] for k in ("n_differing", "max_abs", "scalars")}
    assert rep["scalars"]["optimizer_private_equal"] and rep["scalars"]["optimizer_composite_equal"]
    # schedule position, ages and blend state at the end
    assert _positions(a) == _positions(b)
    assert all(p["sched_step"] == total for p in _positions(b).values())
    # the optimizer's own report of the last step agrees (age, events so far)
    ma, mb = read_manifest(a), read_manifest(b)
    assert ma["optimizer"]["param_groups"] == mb["optimizer"]["param_groups"]
    assert ma["clock"] == mb["clock"] and ma["tensors"].keys() == mb["tensors"].keys()


def test_the_comparison_sees_a_difference_in_schedule_position(tmp_path):
    """Negative control: a run that resumed with a different schedule seed (J) is not identical."""
    case = "j_window"
    spec = _spec(case, "cpu")
    other = load_runspec(
        CONFIG,
        [f"{M}{k}={v}" for k, v in {**CASES[case][0], "schedule_seed": 6}.items()]
        + [
            f"protocol.steps={CASES[case][1]}",
            "protocol.target_main_tokens=20000",
            "runtime.device=cpu",
        ],
    )
    a = _run(tmp_path, spec)
    b = _run(tmp_path, other)
    rep = compare_states(
        find_latest(a.run_dir / "checkpoints"), find_latest(b.run_dir / "checkpoints")
    )
    assert not rep["identical"]


def test_fresh_runner_loads_the_schedule_the_checkpoint_was_saved_with(tmp_path):
    """The group hyper-parameters (arm, K, ...) come from the checkpoint, not from the spec the
    Runner was built with: that is what makes a fork checkpoint resume as the fork."""
    from physopt.experiments import assemble, driver
    from physopt.experiments import models as registry_models
    from physopt.methods.h02_refresh.diagnostics import find_optimizer
    from physopt.runtime.checkpoint import load_checkpoint

    spec = _spec("p_window", "cpu")
    first = _run(tmp_path, spec, stop_after_steps=11)
    assert first.checkpoint is not None
    info = registry_models.model_info(spec.model.name)
    adapter = assemble.build_adapter(spec, seed=spec.experiment.seed, device="cpu")
    source = driver.SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    optimizer = assemble.build_optimizer_for(spec, adapter, DistEnv())
    runner = assemble.build_runner(
        spec, DistEnv(), adapter, source, optimizer, driver.runner_config(spec)
    ).runner
    opt = find_optimizer(runner)
    # tamper with the live optimizer: it is overwritten by the load, whatever the Runner was built with
    opt.install_arm(
        arm="F", K=3, delta=None, window=1024, q=4, schedule_seed=0, repair="none", momentum=0.5
    )
    load_checkpoint(runner, first.checkpoint, mode="resume", expected_runspec_digest=spec.digest())
    cfg = opt.arm_config()
    assert (cfg["arm"], cfg["K"], cfg["window"], cfg["momentum"]) == ("P", 8, 64, 0.9)
