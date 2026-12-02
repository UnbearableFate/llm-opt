"""Tiny CPU replay: bitwise fork state, the recorded series against an independent
recomputation, and causality of the fixed and the fresh bases."""

import dataclasses
import json

import numpy as np
import torch
from h07p1_helpers import BASIS_STEPS, EARLY, FORK, RANKS, WINDOW_STEPS, fresh_runner

from physopt.experiments.evidence import read_jsonl
from physopt.experiments.h07_p1.layout import Displacement, DisplacementTap, ParamLayout
from physopt.experiments.h07_p1.linalg import basis_coefficients, orthonormal_error
from physopt.experiments.h07_p1.replay import run_replay
from physopt.experiments.h07_p1.sketch import RHO, WeightedSketch
from physopt.experiments.h07_p1.store import load_basis
from physopt.runtime.checkpoint import file_digest, load_tensors, read_manifest


def test_replay_reaches_the_saved_fork_state_bitwise(replayed):
    info = replayed["replay"]
    compare = info["compare_fork"]
    assert compare["identical"], compare
    assert compare["n_differing"] == 0 and compare["max_abs"] == 0.0
    assert compare["scalars"]["clock_equal"] and compare["scalars"]["optimizer_scalars_equal"]
    assert all(r["rng_equal"] and r["data_cursor_equal"] for r in compare["ranks"].values())
    assert info["replayed_steps"] == BASIS_STEPS + WINDOW_STEPS + 1
    assert info["start_step"] == EARLY
    assert read_manifest(replayed["fork"])["clock"]["successful_steps"] == FORK
    # the replay's own loss / lr / grad-norm rows agree with R1's log at every step R1 logged
    log = info["r1_log_check"]
    assert log["steps_compared"] == BASIS_STEPS + WINDOW_STEPS + 1
    assert log["steps_bitwise_equal"] == log["steps_compared"]
    assert info["layout"]["size"] == ParamLayout(fresh_runner(replayed)[0]).size


def test_bases_are_saved_with_digests_and_are_orthonormal(replayed):
    info = replayed["replay"]
    for kind in ("fixed", "fresh"):
        for r in RANKS:
            path = replayed["replay_dir"] / "bases" / f"{kind}_r{r}.npy"
            assert info["bases"]["files"][kind][str(r)] == str(path)
            assert info["bases"]["digests"][kind][str(r)] == file_digest(path)
            basis = load_basis(path, "cpu", expected_digest=file_digest(path))
            assert basis.shape == (info["layout"]["size"], r) and basis.dtype == torch.float32
            assert orthonormal_error(basis) < 1e-6
    for r in RANKS:  # sketch vs exact top-r subspace of the 64(-here 4)-step window
        angles = info["exact_vs_sketch"][str(r)]
        assert 0 <= angles["max_angle_deg"] < 90 and len(angles["angles_deg"]) == r
        assert len(angles["exact_singular_values"]) == r


def _independent_trajectory(tiny):
    """Replay the prefix again with a bare tap: theta_n, d_n and eta_n of every step."""
    runner, _ = fresh_runner(tiny, "early")
    layout = ParamLayout(runner)
    tap = DisplacementTap(runner, layout)
    steps = []
    for _ in range(BASIS_STEPS + WINDOW_STEPS + 1):
        out = tap.step()
        assert isinstance(out, Displacement)
        steps.append((out.theta_before.clone(), out.d.clone(), out.lr, out.result))
    return steps, runner


def test_window_series_match_an_independent_recomputation(replayed):
    steps, _ = _independent_trajectory(replayed)
    series = np.load(replayed["replay_dir"] / "window_series.npz")
    window = steps[BASIS_STEPS : BASIS_STEPS + WINDOW_STEPS]
    assert series["step"].tolist() == list(range(EARLY + BASIS_STEPS + 1, FORK))
    theta_ref = window[0][0]  # the state after the basis window = theta_n of the first window step
    for r in RANKS:
        basis = load_basis(replayed["replay_dir"] / "bases" / f"fixed_r{r}.npy", "cpu")
        a_ref = basis_coefficients(basis, theta_ref).numpy()
        assert np.allclose(series[f"a_ref_r{r}"], a_ref, rtol=0, atol=1e-12)
        for i, (theta, d, lr, result) in enumerate(window):
            c = basis_coefficients(basis, d).numpy()
            assert np.isclose(
                series[f"captured_r{r}"][i],
                np.linalg.norm(c) / float(torch.linalg.vector_norm(d.double())),
                rtol=1e-9,
            )
            assert np.allclose(series[f"u_r{r}"][i], c / lr, rtol=1e-9, atol=1e-12)
            x = basis_coefficients(basis, theta).numpy() - a_ref
            assert np.allclose(series[f"x_r{r}"][i], x, rtol=1e-9, atol=1e-12)
        assert np.all(series[f"x_r{r}"][0] == 0)  # x vanishes at theta_ref
    for i, (_, d, lr, result) in enumerate(window):
        assert series["lr"][i] == lr and series["log_lr"][i] == np.log(lr)
        assert series["loss"][i] == result.loss
        assert series["grad_norm"][i] == result.grad_norm
        pre = series["log_rms_grad_pre_clip"][i]
        post = series["log_rms_grad_post_clip"][i]
        assert np.isclose(pre - post, -np.log(result.clip_coef), atol=1e-12)
        assert np.isclose(np.exp(pre), result.grad_norm / np.sqrt(d.numel()), rtol=1e-12)
    for key in ("log_rms_exp_avg", "log_rms_exp_avg_sq", "log_rms_sqrt_exp_avg_sq"):
        assert np.all(np.isfinite(series[key])), key


def test_fresh_basis_is_the_sketch_of_the_pre_fork_updates_only(replayed):
    steps, _ = _independent_trajectory(replayed)
    for r in RANKS:
        sketch = WeightedSketch(steps[0][1].numel(), r, rho=RHO)
        for _, d, lr, _ in steps:  # every update up to and including the one reaching the fork
            sketch.append(d / lr)
        expected, _ = sketch.basis(r)
        fresh = load_basis(replayed["replay_dir"] / "bases" / f"fresh_r{r}.npy", "cpu")
        assert torch.allclose(fresh, expected, atol=1e-6)
        fixed = WeightedSketch(steps[0][1].numel(), r, rho=RHO)
        for _, d, lr, _ in steps[:BASIS_STEPS]:
            fixed.append(d / lr)
        fixed_expected, _ = fixed.basis(r)
        stored = load_basis(replayed["replay_dir"] / "bases" / f"fixed_r{r}.npy", "cpu")
        assert torch.allclose(stored, fixed_expected, atol=1e-6)


def test_changing_data_after_the_basis_window_does_not_change_fixed_u(replayed, tmp_path):
    cfg, tiny = replayed["cfg"], replayed
    fork = cfg.fork_named("T")

    def perturb(runner):
        original = runner.source.get
        start = runner.clock.successful_steps + BASIS_STEPS

        def get(sample_id):
            sample = original(sample_id)
            if runner.clock.successful_steps >= start:  # a batch of a step after the basis window
                sample = dataclasses.replace(sample, input_ids=(sample.input_ids + 1) % 512)
            return sample

        runner.source.get = get

    out = tmp_path / "perturbed"
    info = run_replay(
        dataclasses.replace(cfg, keep_replay_checkpoint=True),
        fork,
        out,
        env=tiny["env"],
        ledger=tiny["ledger"],
        on_runner=perturb,
        l4_fixed_bases=replayed["replay_dir"] / "bases",
    )
    base = replayed["replay"]["bases"]["digests"]
    for r in RANKS:
        assert info["bases"]["digests"]["fixed"][str(r)] == base["fixed"][str(r)]  # unchanged
        assert (
            info["bases"]["digests"]["fresh"][str(r)] != base["fresh"][str(r)]
        )  # follows the data
    assert not info["compare_fork"]["identical"]  # the perturbed trajectory left R1's
    series = np.load(tmp_path / "perturbed" / "window_series.npz")
    original = np.load(replayed["replay_dir"] / "window_series.npz")
    assert not np.array_equal(series["captured_r2"], original["captured_r2"])
    drift = json.loads((out / "replay.json").read_text())["platform_drift"]
    assert set(drift["fixed_basis_angles"]) == {"2", "4"}
    assert all(a["max_angle_deg"] < 0.05 for a in drift["fixed_basis_angles"].values())
    ref = read_jsonl(tiny["r1_run"] / "metrics.jsonl")[EARLY:FORK]
    actual = read_jsonl(out / "run" / "metrics.jsonl")
    assert [s["step"] for s in drift["step_drift"]["steps"]] == list(range(EARLY + 1, FORK + 1))
    for key in ("loss", "grad_norm", "update_norm"):
        expected = [abs(a[key] - b[key]) / abs(b[key]) for a, b in zip(actual, ref, strict=True)]
        assert expected == [s["relative"][key] for s in drift["step_drift"]["steps"]]
        assert drift["step_drift"]["max_relative"][key] == max(expected)

    state_path = info["compare_fork"]["replayed"]
    ref_state, replay_state = load_tensors(tiny["fork"]), load_tensors(state_path)
    for group in ("parameters", "exp_avg", "exp_avg_sq"):
        keys = [
            k
            for k in ref_state
            if k.startswith("model/" if group == "parameters" else "opt/")
            and (group == "parameters" or k.endswith("/" + group))
        ]
        a = torch.cat([replay_state[k].double().flatten() for k in keys])
        b = torch.cat([ref_state[k].double().flatten() for k in keys])
        assert np.isclose(drift["fork_state"][group]["rel_l2"], (a - b).norm() / b.norm())
        assert drift["fork_state"][group]["max_abs"] == float((a - b).abs().max())


def test_optimizer_scale_statistics_are_log_rms_of_the_state(tiny):
    from physopt.experiments.h07_p1.replay import optimizer_scale_stats

    runner, _ = fresh_runner(tiny, "fork")
    runner.train_step()
    layout = ParamLayout(runner)
    m = torch.cat([t.double().reshape(-1) for t in layout.adam_state(runner, "exp_avg")])
    v = torch.cat([t.double().reshape(-1) for t in layout.adam_state(runner, "exp_avg_sq")])
    stats = optimizer_scale_stats(layout, runner)
    assert np.isclose(stats["log_rms_exp_avg"], 0.5 * np.log(float((m**2).mean())), rtol=1e-12)
    assert np.isclose(stats["log_rms_exp_avg_sq"], 0.5 * np.log(float((v**2).mean())), rtol=1e-12)
    assert np.isclose(stats["log_rms_sqrt_exp_avg_sq"], 0.5 * np.log(float(v.mean())), rtol=1e-12)
