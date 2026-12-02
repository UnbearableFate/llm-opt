"""Semantic tests of the E-0019 sweep driver (physopt.experiments.h02_p1.sweep): the recipe and the plan
constants, the pre-registered C1 rule on constructed rows (peaks, tau, spikes, divergence, outcomes, bands), the
secondary quantities, and the prefix -> rows -> analysis pipeline end to end on CPU (and on CUDA when present)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
import torch
import yaml

from physopt.experiments.h02_p1 import calib, sweep
from physopt.experiments.h02_p1.sweep import KS, f_name, ref_name

REPO = calib.REPO
TOKENS_PER_STEP = 16 * 1024


# --- the recipe and the constants ------------------------------------------------------------------------
def test_prefix_recipe_is_the_h02_recipe_on_data_v2():
    spec = sweep.load_spec(sweep.SweepPlan())
    m = dict(spec.optimizer.matrix)
    assert spec.optimizer.name == "shampoo_refresh"
    assert (m["arm"], m["K"], m["momentum"], m["repair"], m["block_size"], m["schedule_seed"]) == (
        "F",
        10,
        0.9,
        "none",
        1024,
        0,
    )
    assert (m["shampoo_beta"], m["p_root_inv"], m["scale_mode"], m["weight_decay"], m["eps"]) == (
        0.95,
        4,
        "spectral",
        0.1,
        1e-8,
    )
    assert spec.optimizer.lr == calib.ADAMW_LR and spec.optimizer.clip_norm == 1.0
    assert spec.optimizer.warmup_fraction == 0.02 and spec.optimizer.min_lr_ratio == 1.0
    assert spec.data.manifest == "src/physopt/configs/data/v2.json"
    assert (spec.data.domain, spec.data.split, spec.data.sequence_length) == ("text", "train", 1024)
    assert spec.data.global_batch_sequences * spec.data.sequence_length == TOKENS_PER_STEP
    assert spec.model.name == "dense_42m" and spec.runtime.deterministic
    assert spec.runtime.device == "cuda" and spec.runtime.microbatch_size == 16
    assert spec.experiment.seed == 0
    p = spec.protocol
    assert p.steps == sweep.PREFIX_STEPS and p.checkpoint_steps == (sweep.PREFIX_STEPS,)
    assert p.final_checkpoint is False and p.target_main_tokens == 100_000_000
    assert (
        sweep.PREFIX_STEPS * TOKENS_PER_STEP
        >= 100_000_000
        > (sweep.PREFIX_STEPS - 1) * TOKENS_PER_STEP
    )
    # a fork never stops at the token cap: prefix + the longest planned fork (stage E: 6,144 steps) fit
    assert spec.resources.max_main_tokens >= (sweep.PREFIX_STEPS + 6144) * TOKENS_PER_STEP
    assert spec.resources.max_gpus == 1


def test_matrix_lr_is_the_e0017_choice():
    """The prefix LR is E-0017's choice (calib.choose_lr), read from its fetched summary."""
    summary = REPO / "research" / "work" / "T-0048" / "e0017" / "summary.json"
    assert summary.exists(), "E-0017 summary not in the tree yet (merge T-0048 first)"
    choice = json.loads(summary.read_text())["choice"]
    spec = sweep.load_spec(sweep.SweepPlan())
    assert choice["chosen"] is not None and spec.optimizer.matrix["lr"] == choice["chosen"]


def test_plan_constants():
    assert sweep.ROW_BETAS == (0.8, 0.9, 0.95, 0.98) and KS == (8, 16, 32, 64)
    assert (
        sweep.FORK_STEPS * TOKENS_PER_STEP >= 20_000_000 > (sweep.FORK_STEPS - 1) * TOKENS_PER_STEP
    )
    assert sweep.WINDOW == (611, 1221) and sweep.DEV_AT[-1] == sweep.FORK_STEPS
    assert sweep.REPLICATE_BETA in sweep.ROW_BETAS
    assert (
        sweep.REPLICATE_OFFSET >= sweep.FORK_STEPS
    )  # the replicate's batches are disjoint from the rows'
    assert sweep.all_arms() == [
        "smoke",
        "prefix",
        "row_b0.8",
        "row_b0.9",
        "row_b0.95",
        "row_b0.98",
        "rep_b0.9",
    ]
    assert [sweep.parse_row(a) for a in sweep.all_arms()[2:]] == [
        (0.8, False),
        (0.9, False),
        (0.95, False),
        (0.98, False),
        (0.9, True),
    ]
    for bad in ("row_b0.7", "rep_b0.8", "prefix", "row_"):
        with pytest.raises(ValueError):
            sweep.parse_row(bad)


def test_data_v2_has_room_and_the_same_dev_split_as_v1():
    v2 = json.loads((REPO / "src/physopt/configs/data/v2.json").read_text())["result"]["domains"][
        "text"
    ]
    v1 = json.loads((REPO / "src/physopt/configs/data/v1.json").read_text())["result"]["domains"][
        "text"
    ]
    batches = v2["splits"]["train"]["sequences"]["1024"]["n_sequences"] // 16
    # prefix + the main rows' stretch + the replicate's stretch, and the stage-E forks, without repetition
    assert sweep.PREFIX_STEPS + sweep.FORK_STEPS + sweep.REPLICATE_OFFSET <= batches
    assert sweep.PREFIX_STEPS + 6144 <= batches
    assert (
        v2["splits"]["dev"]["files"] == v1["splits"]["dev"]["files"]
    )  # E-0017 evaluated on the same set


def test_smoke_plan_loads_on_the_real_recipe():
    spec = sweep.load_spec(sweep.SMOKE_PLAN)
    assert spec.protocol.steps == sweep.SMOKE_PREFIX_STEPS
    assert spec.protocol.checkpoint_steps == (sweep.SMOKE_PREFIX_STEPS,)
    assert spec.protocol.final_checkpoint is False and spec.model.name == "dense_42m"


def test_manifest_names_the_arms_and_constants():
    man = yaml.safe_load((REPO / "src/physopt/configs/h02_p1/sweep/arms.yaml").read_text())
    assert man["experiment"] == "E-0019" and man["hypothesis"] == "H-0007"
    assert [a["name"] for a in man["arms"]] == sweep.all_arms()
    c = man["constants"]
    assert c["prefix_steps"] == sweep.PREFIX_STEPS and c["fork_steps"] == sweep.FORK_STEPS
    assert tuple(c["betas"]) == sweep.ROW_BETAS and tuple(c["ks"]) == KS
    assert tuple(c["window"]) == sweep.WINDOW and tuple(c["dev_at"]) == sweep.DEV_AT
    assert c["replicate"] == {
        "beta1": sweep.REPLICATE_BETA,
        "fork_seed": sweep.REPLICATE_SEED,
        "cursor_offset_batches": sweep.REPLICATE_OFFSET,
    }
    assert c["spike"] == {"window": sweep.SPIKE_WINDOW, "exclude": sweep.SPIKE_EXCLUDE}


# --- the C1 rule on constructed rows -----------------------------------------------------------------
N = sweep.FORK_STEPS


def _fork(loss, outcome="finished", k=None, grad=None):
    return {
        "loss": list(loss),
        "grad_norm": list(grad or [1.0] * len(loss)),
        "outcome": outcome,
        "K": k,
        "dev": {},
        "steps_done": len(loss),
    }


def _base(n=N, seed=0):
    rng = random.Random(seed)
    return [3.0 + 0.2 * math.sin(t / 7.0) + 0.05 * rng.random() for t in range(n)]


def make_row(beta, dl, *, spikes=(), diverged=(), ref_outcome="finished", seed=0):
    """Reference loss = a wiggly base series; arm K = base + dl[K] (so dL over any window is dl[K]), plus
    ``spikes`` = (K, step, height) added at one fork step (1-based)."""
    base = _base(seed=seed)
    forks = {ref_name(beta): _fork(base, ref_outcome, 1)}
    for k in KS:
        loss = [x + dl[k] for x in base]
        for kk, step, h in spikes:
            if kk == k:
                loss[step - 1] += h
        forks[f_name(beta, k)] = _fork(loss, "diverged" if k in diverged else "finished", k)
    return {"beta1": beta, "forks": forks, "status": "complete", "problems": {}, "wall_seconds": 0}


def dl_of(*vals):
    return dict(zip(KS, vals, strict=True))


def test_excess_is_the_mean_paired_difference_over_the_window():
    row = make_row(0.9, dl_of(0.01, 0.02, -0.03, 0.0))
    got = sweep.row_excess(row, KS, sweep.window_steps(sweep.WINDOW))
    assert got == pytest.approx(dl_of(0.01, 0.02, -0.03, 0.0), abs=1e-12)
    assert len(sweep.window_steps(sweep.WINDOW)) == 611
    assert sweep.window_steps((1, 10), (3, 5)) == [1, 2, 6, 7, 8, 9, 10]


def test_peak_must_beat_every_larger_K_and_the_next_shorter():
    peaks = sweep.find_peaks(dl_of(0.01, 0.05, 0.01, 0.0), 0.01, KS)
    assert [p["K"] for p in peaks] == [16] and peaks[0]["margin"] == pytest.approx(0.03)
    # a larger K that is as bad removes it (staleness, not a band)
    assert sweep.find_peaks(dl_of(0.0, 0.05, 0.0, 0.05), 0.01, KS) == []
    # the next shorter K within tau removes it
    assert sweep.find_peaks(dl_of(0.045, 0.05, 0.0, 0.0), 0.01, KS) == []
    # K = 64 can never be a peak; monotone "staler is worse" has none
    assert sweep.find_peaks(dl_of(0.01, 0.03, 0.05, 0.07), 0.01, KS) == []
    assert sweep.curve_shape([0.0, 0.01, 0.03, 0.05, 0.07], 0.01) == "monotone_up"
    assert sweep.curve_shape([0.0, 0.004, -0.003, 0.002, 0.0], 0.01) == "flat"
    assert sweep.curve_shape([0.0, -0.02, -0.04, -0.05, -0.07], 0.01) == "monotone_down"


def test_smallest_K_is_compared_with_the_reference_and_exactly_tau_is_not_enough():
    assert [p["K"] for p in sweep.find_peaks(dl_of(0.05, 0.0, 0.0, 0.0), 0.01, KS)] == [8]
    assert (
        sweep.find_peaks(dl_of(0.005, 0.0, 0.0, 0.0), 0.01, KS) == []
    )  # within tau of the reference
    assert (
        sweep.find_peaks(dl_of(0.25, 0.0, 0.0, 0.0), 0.25, KS) == []
    )  # equal to tau: not more than tau


def test_diverged_arm_counts_as_infinite_excess():
    row = make_row(0.9, dl_of(0.0, 0.0, 0.0, 0.0), diverged={16})
    a = sweep.analyze_row(row, 0.01)
    assert a["dL"][16] == math.inf and a["k_star"] == 16 and a["margin"] == math.inf
    both = sweep.analyze_row(make_row(0.9, dl_of(0.0, 0.0, 0.0, 0.0), diverged={16, 64}), 0.01)
    assert both["k_star"] is None and 16 not in [
        p["K"] for p in both["peaks"]
    ]  # inf - inf is no peak


def test_a_single_spike_does_not_make_a_peak():
    # dL(16) = 40 / 611 = 0.065 from one step; removing +-50 steps around it leaves nothing
    row = make_row(0.9, dl_of(0.0, 0.0, 0.0, 0.0), spikes=[(16, 900, 40.0)])
    a = sweep.analyze_row(row, 0.01)
    assert [p["K"] for p in a["peaks"]] == [16] and not a["peaks"][0]["survives"]
    assert a["peaks"][0]["spike"]["step"] == 900 and a["peaks"][0]["excluded"] == [850, 950]
    assert a["shape"] == "spike_only" and a["k_star"] is None
    # a real band with an incidental spike survives
    real = sweep.analyze_row(
        make_row(0.9, dl_of(0.0, 0.05, 0.0, 0.0), spikes=[(16, 900, 5.0)]), 0.01
    )
    assert real["k_star"] == 16 and real["peaks"][0]["survives"]


def test_noise_tau_is_the_largest_replicate_disagreement():
    main = dl_of(0.01, 0.05, 0.01, 0.0)
    rep = dl_of(0.012, 0.046, 0.011, 0.0)
    n = sweep.noise_tau(main, rep)
    assert n["tau"] == pytest.approx(0.004) and n["n_finite"] == 4
    inf = sweep.noise_tau(main, {**rep, 16: math.inf, 32: None, 64: math.inf})
    assert inf["n_finite"] == 1 and inf["tau"] is None


def _rows(dls, **kw):
    return {b: make_row(b, dl, seed=i, **kw) for i, (b, dl) in enumerate(dls.items())}


def _rep(dl):
    return make_row(sweep.REPLICATE_BETA, dl, seed=9)


GOOD = {
    0.8: dl_of(0.05, 0.0, 0.0, 0.0),  # K* 8
    0.9: dl_of(0.0, 0.06, 0.0, 0.0),  # K* 16, margin 0.06 - tau
    0.95: dl_of(0.0, 0.03, 0.0, 0.0),  # K* 16
    0.98: dl_of(0.0, 0.0, 0.04, 0.0),  # K* 32
}


def test_c1_holds_when_the_peak_moves_monotonically_with_beta1():
    rep = _rep({**GOOD[0.9], 8: 0.005})  # tau = 0.005
    d = sweep.c1_decision(_rows(GOOD), rep)
    assert d["tau"] == pytest.approx(0.005)
    assert d["outcome"] == "holds" and d["k_star_by_beta"] == {0.8: 8, 0.9: 16, 0.95: 16, 0.98: 32}
    # bands: the largest margin (0.9, K 16), then the largest among rows with another K* (0.8, K 8)
    assert [(b["beta1"], b["K"]) for b in d["bands"]] == [(0.9, 16), (0.8, 8)]


@pytest.mark.parametrize("arm", ["row_b0.8", "rep_b0.9"])
@pytest.mark.parametrize("failure", ["missing", "unpaired"])
def test_analysis_withholds_bands_until_all_row_jobs_succeed(tmp_path, arm, failure):
    rows = {sweep.row_name(b): r for b, r in _rows(GOOD).items()}
    rows["rep_b0.9"] = _rep({**GOOD[0.9], 8: 0.005})
    if failure == "missing":
        del rows[arm]
    else:
        rows[arm].update(status="failed", problems={"unpaired": ["K=8"]})
    for name, result in rows.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "result.json").write_text(json.dumps(result))

    report = sweep.analyze(tmp_path)
    decision = report["c1"]
    assert decision["outcome"] == "not_evaluable" and decision["bands"] == []
    assert decision["tau"] is None and arm in decision["meaning"]
    assert arm not in report["secondary"]


def test_c1_outcomes_without_a_moving_fingerprint():
    rep = _rep({**GOOD[0.9], 8: 0.005})
    flat = {b: dl_of(0.0, 0.002, -0.001, 0.003) for b in GOOD}
    assert (
        sweep.c1_decision(_rows(flat), _rep(flat[0.9] | {8: 0.005}))["outcome"] == "no_fingerprint"
    )
    mono = {b: dl_of(0.01, 0.03, 0.05, 0.07) for b in GOOD}
    assert sweep.c1_decision(_rows(mono), rep)["outcome"] == "no_fingerprint"
    spiky = _rows(flat | {0.95: dl_of(0.0, 0.0, 0.0, 0.0)})
    spiky[0.95] = make_row(0.95, dl_of(0.0, 0.0, 0.0, 0.0), spikes=[(16, 900, 40.0)])
    out = sweep.c1_decision(spiky, _rep(flat[0.9] | {8: 0.005}))
    assert out["outcome"] == "no_fingerprint" and out["rows"][0.95]["shape"] == "spike_only"
    same = {b: dl_of(0.0, 0.05, 0.0, 0.0) for b in GOOD}  # a band that does not move
    assert (
        sweep.c1_decision(_rows(same), _rep(same[0.9] | {8: 0.005}))["outcome"]
        == "no_momentum_shift"
    )
    zigzag = GOOD | {0.8: dl_of(0.0, 0.0, 0.05, 0.0)}  # K* 32, 16, 16, 32: not monotone
    assert sweep.c1_decision(_rows(zigzag), rep)["outcome"] == "no_momentum_shift"
    single = flat | {0.98: GOOD[0.98]}
    assert (
        sweep.c1_decision(_rows(single), _rep(flat[0.9] | {8: 0.005}))["outcome"]
        == "no_momentum_shift"
    )


def test_c1_not_evaluable_without_noise_or_valid_rows():
    assert sweep.c1_decision(_rows(GOOD), None)["outcome"] == "not_evaluable"
    rep = make_row(0.9, GOOD[0.9], diverged={8, 16, 32}, seed=9)  # one finite d_K
    assert sweep.c1_decision(_rows(GOOD), rep)["outcome"] == "not_evaluable"
    rows = _rows(GOOD)
    for b in (0.8, 0.95, 0.98):
        rows[b] = make_row(b, GOOD[b], ref_outcome="diverged")
    d = sweep.c1_decision(rows, _rep({**GOOD[0.9], 8: 0.005}))
    assert d["outcome"] == "not_evaluable" and d["valid_rows"] == [0.9]
    rows[0.98] = make_row(0.98, GOOD[0.98])  # two valid rows, K* 16 and 32: holds
    assert sweep.c1_decision(rows, _rep({**GOOD[0.9], 8: 0.005}))["outcome"] == "holds"


def test_monotone():
    assert sweep.monotone([8, 16, 16, 32]) and sweep.monotone([32, 16, 8]) and sweep.monotone([16])
    assert not sweep.monotone([8, 32, 16])


# --- secondary quantities --------------------------------------------------------------------------------
def test_phase_profile_finds_the_age_of_the_excess():
    base = _base()
    k = 8
    arm = _fork([x + (0.1 if (t % k) == 0 else 0.0) for t, x in enumerate(base)], k=k)
    prof = sweep.phase_profile(arm, _fork(base), k, sweep.window_steps(sweep.WINDOW))
    assert prof["age_of_max"] == 0 and prof["amplitude"] == pytest.approx(0.1)


def test_gradnorm_line_power_sees_a_period_k_oscillation():
    rng = random.Random(1)
    k = 16
    ref = [1.0] * N
    noise = [math.exp(0.01 * rng.gauss(0, 1)) for _ in range(N)]
    osc = [noise[t] * math.exp(0.2 * math.cos(2 * math.pi * t / k)) for t in range(N)]
    steps = sweep.window_steps(sweep.WINDOW)
    assert sweep.gradnorm_line_power(_fork(ref, grad=osc), _fork(ref, grad=ref), k, steps) > 100
    assert sweep.gradnorm_line_power(_fork(ref, grad=noise), _fork(ref, grad=ref), k, steps) < 20


# --- the pipeline end to end on CPU (tiny model, synthetic data, stub evaluator) ---------------------------
TINY_PLAN = sweep.SweepPlan(
    config="src/physopt/configs/h02_p1/cpu_tiny_shampoo_refresh.yaml",
    overrides=(
        "protocol.steps=8",
        "protocol.checkpoint_steps=[8]",
        "protocol.final_checkpoint=false",
        "protocol.target_main_tokens=20000",
        "resources.max_main_tokens=1000000",
    ),
    prefix_steps=8,
    fork_steps=12,
    ks=(2, 4),
    replicate_offset=12,
    dev_at=(6, 12),
    dev_sequences=2,
    report_every=1,
    window=(7, 12),
)


def _stub(nll_of=lambda runner: 5.0):
    def factory(spec, n):
        return lambda runner: {"nll": nll_of(runner), "tokens": 64, "sequences": 2}

    return factory


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    out = tmp_path_factory.mktemp("e0019")
    pre = sweep.run_prefix(out / "prefix", TINY_PLAN, evaluator_factory=_stub())
    rows = {}
    for arm in sweep.all_arms()[2:]:
        rows[arm] = sweep.run_row(arm, out, TINY_PLAN, evaluator_factory=_stub())
    analysis = sweep.analyze(out, TINY_PLAN)
    return out, pre, rows, analysis


def _first_batch(fork):
    from physopt.experiments.evidence import read_jsonl

    steps = [
        r
        for r in read_jsonl(Path(fork["evidence_dir"]) / "metrics.jsonl")
        if r.get("metric") == "main_step"
    ]
    return steps[0]["sample_ids"]


def test_prefix_saves_one_checkpoint_that_carries_the_prefix_arm(pipeline):
    out, pre, _, _ = pipeline
    assert pre["status"] == "complete" and pre["clock"]["successful_steps"] == 8
    ckpt = Path(pre["checkpoint"])
    assert ckpt.name == "step-000008" and ckpt.is_dir()
    assert [p.name for p in ckpt.parent.iterdir()] == ["step-000008"]
    assert pre["checkpoint_arm"]["arm"] == "F" and pre["checkpoint_arm"]["K"] == 4
    assert pre["checkpoint_arm"]["momentum"] == 0.9 and pre["dev_nll"]["nll"] == 5.0
    man = json.loads((out / "prefix" / "manifest.json").read_text())
    assert man["status"] == "complete" and man["metrics"]["dev_nll"] == 5.0


def test_rows_fork_every_arm_on_the_same_batches_without_checkpoints(pipeline):
    out, _, rows, _ = pipeline
    for arm, row in rows.items():
        beta, replicate = sweep.parse_row(arm)
        assert row["status"] == "complete", (arm, row["problems"])
        assert list(row["forks"]) == [ref_name(beta), f_name(beta, 2), f_name(beta, 4)]
        for name, f in row["forks"].items():
            assert f["outcome"] == "finished" and f["steps_done"] == 12 and set(f["dev"]) == {6, 12}
            assert f["pairing"] in ("matched", "matched_prefix")
            eff = f["effective"]
            assert eff["momentum"] == beta and eff["K"] == (1 if name.startswith("ref") else f["K"])
            assert eff["arm"] == ("every" if name.startswith("ref") else "F")
            assert not (Path(f["evidence_dir"]) / "checkpoints").exists() or not any(
                (Path(f["evidence_dir"]) / "checkpoints").iterdir()
            )
            arm_rec = json.loads((Path(f["evidence_dir"]) / "h02_arm.json").read_text())
            assert arm_rec["cursor_offset_batches"] == (12 if replicate else 0)
        man = json.loads((out / arm / "manifest.json").read_text())
        assert man["status"] == "complete" and man["arm"] == arm
    # the main rows share one stretch of the stream; the replicate reads another
    b08, b09, rep = (rows[a]["forks"] for a in ("row_b0.8", "row_b0.9", "rep_b0.9"))
    assert _first_batch(b08[ref_name(0.8)]) == _first_batch(b09[f_name(0.9, 4)])
    assert _first_batch(rep[ref_name(0.9)]) != _first_batch(b09[ref_name(0.9)])
    assert _first_batch(rep[ref_name(0.9)]) == _first_batch(rep[f_name(0.9, 2)])


def test_analysis_runs_on_the_written_results(pipeline):
    out, _, _, analysis = pipeline
    c1 = analysis["c1"]
    assert c1["outcome"] in ("holds", "no_fingerprint", "no_momentum_shift", "not_evaluable")
    assert (
        c1["noise"]["n_finite"] == 2
        and c1["tau"] is not None
        and c1["valid_rows"] == list(sweep.ROW_BETAS)
    )
    assert (out / "analysis.json").exists() and "E-0019 analysis" in (
        out / "analysis.md"
    ).read_text()
    sec = analysis["secondary"]["row_b0.9"][f_name(0.9, 4)]
    assert sec["phase"]["mean_by_age"] and sec["dL_window"] is not None and sec["dev_minus_ref"]


def test_result_manifests_are_importable_by_rl(pipeline):
    """What rl run import-result compares: (arm, seed, split, config) equal the manifest arm's, and every artifact
    is a repository path under ARTIFACT_ROOT/<arm>/ whose blake2b digest is the file's."""
    out, _, _, _ = pipeline
    arms = {
        a["name"]: a
        for a in yaml.safe_load((REPO / "src/physopt/configs/h02_p1/sweep/arms.yaml").read_text())[
            "arms"
        ]
    }
    for arm in sweep.all_arms()[1:]:  # prefix and the rows (the smoke arm runs on the GH200 only)
        man = json.loads((out / arm / "manifest.json").read_text())
        a = arms[arm]
        assert man["arm"] == arm and man["status"] == "complete"
        assert str(man["seed"]) in {str(x) for x in a["seeds"]}
        assert (man["split"], man["config"]) == (a["split"], a.get("config") or {})
        assert sweep.arm_identity(arm) == {
            "seed": 0,
            "split": a["split"],
            "config": a.get("config") or {},
        }
        assert man["artifacts"]
        for art in man["artifacts"]:
            prefix = f"{sweep.ARTIFACT_ROOT}/{arm}/"
            assert art["path"].startswith(prefix) and not Path(art["path"]).is_absolute()
            assert art["digest"] == calib.file_digest(out / arm / art["path"].removeprefix(prefix))
    assert sweep.arm_identity("smoke")["split"] == arms["smoke"]["split"]
    assert sweep.SMOKE_PLAN.artifact_root == f"{sweep.ARTIFACT_ROOT}/smoke"


def test_an_instability_in_a_fork_is_a_diverged_arm(pipeline, tmp_path, monkeypatch):
    from physopt.methods.h02_refresh.shampoo import RefreshError, ScheduledShampoo

    out, _, _, _ = pipeline
    real = ScheduledShampoo.step
    calls = {"n": 0}

    def flaky(self, *a, **k):
        if self.param_groups[0]["K"] == 4:
            calls["n"] += 1
            if calls["n"] == 3:
                raise RefreshError("eigh failed", step=3, stage="eigh", param="x")
        return real(self, *a, **k)

    monkeypatch.setattr(ScheduledShampoo, "step", flaky)
    row = sweep.run_row(
        "row_b0.8", tmp_path, TINY_PLAN, prefix_dir=out / "prefix", evaluator_factory=_stub()
    )
    f = row["forks"]
    assert row["status"] == "complete"
    assert (
        f[f_name(0.8, 4)]["outcome"] == "diverged" and f[f_name(0.8, 4)]["failure"]["instability"]
    )
    assert "RefreshError" in f[f_name(0.8, 4)]["failure"]["cause"]
    assert f[ref_name(0.8)]["outcome"] == "finished" and f[f_name(0.8, 2)]["outcome"] == "finished"


@pytest.mark.parametrize(
    ("failure", "outcome", "attempts"),
    [(torch.OutOfMemoryError, "error", 1), (torch.linalg.LinAlgError, "diverged", 2)],
)
def test_eigensolver_failure_in_a_fork(pipeline, tmp_path, monkeypatch, failure, outcome, attempts):
    from physopt.methods.h02_refresh.shampoo import ScheduledShampoo

    out, _, _, _ = pipeline
    original = ScheduledShampoo._eigh_many
    dtypes = []

    def fail_eigh(matrix):
        dtypes.append(matrix.dtype)
        raise failure("injected solver failure")

    def solve(self, jobs):
        if self.param_groups[0]["K"] == 2:
            with monkeypatch.context() as patch:
                patch.setattr(torch.linalg, "eigh", fail_eigh)
                return original(self, jobs)
        return original(self, jobs)

    monkeypatch.setattr(ScheduledShampoo, "_eigh_many", solve)
    row = sweep.run_row(
        "row_b0.8", tmp_path, TINY_PLAN, prefix_dir=out / "prefix", evaluator_factory=_stub()
    )
    name = f_name(0.8, 2)
    assert row["forks"][name]["outcome"] == outcome
    assert dtypes == [torch.float32, torch.float64][:attempts]
    assert row["status"] == ("failed" if outcome == "error" else "complete")
    assert row["problems"]["errors"] == ([name] if outcome == "error" else [])


def test_a_non_finite_dev_nll_is_a_diverged_arm(pipeline, tmp_path):
    from physopt.methods.h02_refresh.diagnostics import find_optimizer

    out, _, _, _ = pipeline

    def nll(runner):
        return math.nan if find_optimizer(runner).param_groups[0]["K"] == 2 else 5.0

    row = sweep.run_row(
        "row_b0.8", tmp_path, TINY_PLAN, prefix_dir=out / "prefix", evaluator_factory=_stub(nll)
    )
    f = row["forks"][f_name(0.8, 2)]
    assert (
        row["status"] == "complete"
        and f["outcome"] == "diverged"
        and f["failure"]["cause"] == "dev"
    )
    # update 6 ran; its record is lost because the dev check fails inside the arm step (the event keeps it)
    assert f["failure"]["fork_step"] == 6 and f["steps_done"] == 5


@pytest.mark.parametrize("bug", [KeyError, TypeError])
def test_a_bug_in_a_fork_fails_the_row(pipeline, tmp_path, monkeypatch, bug):
    from physopt.methods.h02_refresh.shampoo import ScheduledShampoo

    out, _, _, _ = pipeline
    real = ScheduledShampoo.step

    def buggy(self, *a, **k):
        if self.param_groups[0]["K"] == 2:
            raise bug("a bug, not an instability")
        return real(self, *a, **k)

    monkeypatch.setattr(ScheduledShampoo, "step", buggy)
    row = sweep.run_row(
        "row_b0.8", tmp_path, TINY_PLAN, prefix_dir=out / "prefix", evaluator_factory=_stub()
    )
    assert row["status"] == "failed" and row["problems"]["errors"] == [f_name(0.8, 2)]
    assert row["forks"][f_name(0.8, 2)]["outcome"] == "error"
    assert json.loads((tmp_path / "row_b0.8" / "manifest.json").read_text())["status"] == "failed"


def test_a_row_refuses_a_changed_prefix_checkpoint(pipeline, tmp_path):
    _, pre, _, _ = pipeline
    fake = tmp_path / "prefix"
    fake.mkdir()
    (fake / "result.json").write_text(json.dumps({**pre, "checkpoint_manifest_digest": "0" * 16}))
    with pytest.raises(RuntimeError, match="differs"):
        sweep.run_row("row_b0.8", tmp_path, TINY_PLAN, prefix_dir=fake, evaluator_factory=_stub())


def test_prefix_arm_needs_a_complete_smoke(tmp_path):
    with pytest.raises(SystemExit, match="smoke"):
        sweep.run_arm("prefix", tmp_path)


# --- the same on CUDA (selected by -k cuda) ------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_prefix_and_replicate_row_on_cuda(tmp_path):
    plan = sweep.SweepPlan(
        **{**TINY_PLAN.__dict__, "overrides": (*TINY_PLAN.overrides, "runtime.device=cuda")}
    )
    pre = sweep.run_prefix(tmp_path / "prefix", plan, evaluator_factory=_stub())
    assert pre["status"] == "complete" and pre["environment"]["cuda_available"]
    row = sweep.run_row("rep_b0.9", tmp_path, plan, evaluator_factory=_stub())
    assert row["status"] == "complete", row["problems"]
    assert all(f["outcome"] == "finished" and f["steps_done"] == 12 for f in row["forks"].values())
