import json

import numpy as np
import pytest

from physopt.experiments.n2_response import runner
from physopt.experiments.n2_response.__main__ import main
from physopt.experiments.n2_response.design import (
    FIR_LAGS,
    STREAMS,
    TARGET_RMS,
    TRAIN_STEPS,
    TUNE_STEPS,
    Cell,
    excitation,
    excitation_report,
    held_out,
)
from physopt.experiments.n2_response.models import (
    MODELS,
    RIDGES,
    InputWindow,
    Observation,
    fit_models,
    predict_all,
)
from physopt.experiments.n2_response.scoring import direction_gold, prediction_score
from physopt.experiments.n2_response.systems import make_system, paired


def test_role_streams_are_independent_replayable_and_inputs_are_stratified():
    cell = Cell("slow", 16, seed=17)
    prefixes = {name: cell.rng(name).integers(2**30, size=8) for name in STREAMS}
    assert len({tuple(x) for x in prefixes.values()}) == len(STREAMS)
    cell.rng("train_input").standard_normal(5000)
    for name, prefix in prefixes.items():
        np.testing.assert_array_equal(cell.rng(name).integers(2**30, size=8), prefix)
    assert not np.array_equal(cell.noise("test_noise", 32, 0), cell.noise("direction_noise", 32, 0))
    assert not np.array_equal(
        cell.noise("direction_noise", 32, 0, 0), cell.noise("direction_noise", 32, 0, 1)
    )
    assert not np.array_equal(
        cell.noise("test_noise", 32, 0), Cell("slow", 128, 17).noise("test_noise", 32, 0)[:, :16]
    )
    waves = held_out(cell)
    assert len({(w.shape, w.sign, w.amplitude) for w in waves}) == 8
    assert len({w.name for w in waves}) == 8
    for w in waves:
        assert np.max(np.abs(w.epsilon)) == w.amplitude
        assert np.all(w.sign * w.epsilon[:64] > 0)
        assert np.any(w.sign * w.epsilon < 0) == (w.shape == "bipolar")
        assert w.epsilon[-1] == 0


@pytest.mark.parametrize("steps", (TRAIN_STEPS, TUNE_STEPS))
def test_excitation_has_resolved_tones_and_full_lag_rank_with_equal_power_diagnostics(steps):
    cell = Cell("slow", 16, 17)
    signals, bins = excitation(cell.rng("train_input"), steps)
    for signal in signals.values():
        assert np.sqrt(np.mean(signal**2)) == pytest.approx(TARGET_RMS)
        assert abs(signal.mean()) < 1e-14
        assert np.max(np.abs(signal)) <= 0.1
    report = excitation_report(signals["excitation"], bins)
    assert report["resolved_tone_count"] >= 3
    assert report["fir_design_rank"] == FIR_LAGS
    assert report["fir_design_condition"] < 100
    assert set(np.flatnonzero(np.abs(np.fft.rfft(signals["smooth"])) > 1e-10)) == set(bins)


def synthetic_observation(seed, steps):
    rng = np.random.default_rng(seed)
    u = rng.uniform(-0.04, 0.04, steps)
    y = np.zeros(steps + 1)
    for t, value in enumerate(u):
        y[t + 1] = 0.83 * y[t] + 0.5 * value
    return Observation(InputWindow(u, 0), y)


def test_dmdc_rollout_is_open_loop_and_models_are_causal():
    train = synthetic_observation(1, TRAIN_STEPS)
    tune = synthetic_observation(2, TUNE_STEPS)
    fits = fit_models(train, tune)
    gold = synthetic_observation(3, 160)
    prediction, errors = predict_all(fits, gold.window)
    assert not errors
    assert set(prediction) == set(MODELS)
    assert all(len(fit.candidates) == len(RIDGES) for fit in fits.values())
    np.testing.assert_allclose(prediction["dmdc"], gold.response, atol=2e-8)
    mutated = gold.window.epsilon.copy()
    mutated[40:] = -mutated[40:]
    alternate, errors = predict_all(fits, InputWindow(mutated, 0))
    assert not errors
    for name in MODELS:
        np.testing.assert_array_equal(prediction[name][:41], alternate[name][:41])


def test_memoryless_control_does_not_reward_lag_and_null_has_no_direction():
    for family in ("memoryless", "null"):
        cell = Cell(family, 16, 91)
        system = make_system(family, 16, cell.rng("system"))
        observations = []
        for owner, steps in (("train", TRAIN_STEPS), ("tune", TUNE_STEPS)):
            signals, _ = excitation(cell.rng(f"{owner}_input"), steps)
            u = signals["excitation"]
            pair = paired(system, u, cell.noise(f"{owner}_noise", steps))
            observations.append(Observation(InputWindow(u, 0), pair.response))
        fits = fit_models(*observations)
        for wave in held_out(cell):
            window = InputWindow(wave.epsilon, 0)
            predictions, failures = predict_all(fits, window)
            assert not failures
            measured = paired(
                system, wave.epsilon, cell.noise("test_noise", wave.epsilon.size)
            ).response
            # Exact algebraic controls have no dependence on the branch draws.
            replicates = np.stack([measured, measured])
            gold = direction_gold(measured, replicates)
            affine = prediction_score(predictions["affine"], measured, gold)
            kernel = prediction_score(predictions["kernel"], measured, gold)
            if family == "memoryless":
                assert affine["nrmse"] < 5e-8
                assert affine["nrmse"] <= kernel["nrmse"]
                assert affine["direction_correct"]
            else:
                assert all(np.count_nonzero(pred) == 0 for pred in predictions.values())
                assert kernel["status"] == "zero_response"
                assert kernel["nrmse"] == 0
                assert kernel["direction_correct"] is None


def test_direction_threshold_uses_independent_replicates_and_counts_failures():
    y = np.r_[0.0, np.repeat(0.05, 16)]
    uncertain = direction_gold(y, np.stack([-y, y]))
    assert not uncertain["resolvable"]
    assert prediction_score(y, y, uncertain)["direction_correct"] is None
    resolved = direction_gold(y, np.stack([0.99 * y, 1.01 * y]))
    assert resolved["resolvable"]
    score = prediction_score(np.full(y.shape, np.nan), y, resolved)
    assert score["status"] == "nonfinite_prediction"
    assert score["direction_correct"] is False
    false_signal = prediction_score(y, y * 0, direction_gold(y * 0, np.stack([y * 0] * 2)))
    assert false_signal["status"] == "false_nonzero"
    assert false_signal["nrmse"] is None


def test_all_rejected_candidates_keep_failure_reasons_and_raw_time_axis():
    train = synthetic_observation(1, 200)
    tune = synthetic_observation(2, 200)
    train.response[19] = np.nan
    fits = fit_models(train, tune)
    predictions, failures = predict_all(fits, tune.window)
    for name in MODELS:
        assert fits[name].model is None
        assert len(fits[name].candidates) == len(RIDGES)
        assert all("nonfinite identification" in row["failure"] for row in fits[name].candidates)
        assert predictions[name].shape == tune.response.shape
        assert np.isnan(predictions[name]).all()
        assert failures[name] == "all fit candidates rejected"


def test_cell_cli_predicts_all_windows_before_observation_and_retains_raw_failure(
    tmp_path, monkeypatch
):
    out = tmp_path / "case"
    original_pair = runner.paired
    original_predict = runner.predict_all
    prediction_calls = []
    pair_calls = []

    def predictions(fits, window):
        assert len(pair_calls) == 2  # only identification and tuning observations exist
        result = original_predict(fits, window)
        prediction_calls.append(result)
        return result

    def pairs(system, u, draws):
        pair = original_pair(system, u, draws)
        pair_calls.append(u.size)
        if len(pair_calls) > 2:
            assert len(prediction_calls) == 8
        if len(pair_calls) == 3:
            pair.intervention.loss[20] = np.nan  # poison the first scoring gold
        return pair

    monkeypatch.setattr(runner, "predict_all", predictions)
    monkeypatch.setattr(runner, "paired", pairs)
    assert (
        main(["cell", "--family", "switch", "--dimension", "16", "--seed", "17", "--out", str(out)])
        == 0
    )
    report = json.loads((out / "report.json").read_text())["cells"][0]
    assert report["split"] == "development"
    first = report["held_out"][0]
    second = report["held_out"][1]
    assert first["scores"]["kernel"]["status"] == "nonfinite_observation"
    assert first["scores"]["kernel"]["after_switch"]["status"] == "scored"
    assert second["scores"]["kernel"]["before_switch"]["status"] == "scored"
    assert report["summary"]["models"]["kernel"]["nrmse_count"] == 7
    assert report["summary"]["models"]["kernel"]["numerical_failures"] == 1
    assert report["per_estimator_budget"]["held_out_observation_rows_used"] == 0
    with np.load(out / "raw.npz") as archive:
        prefix = f"switch/{first['raw_prefix']}"
        assert np.isnan(archive[f"{prefix}/response"][20])
        assert archive[f"{prefix}/direction_response"].shape[0] == 8
        for name in MODELS:
            np.testing.assert_array_equal(
                archive[f"{prefix}/prediction/{name}"], prediction_calls[0][0][name]
            )
