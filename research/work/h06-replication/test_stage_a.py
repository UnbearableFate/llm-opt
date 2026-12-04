import platform
from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import pytest

from physopt.experiments import h06_replication
from physopt.experiments.h06_p1 import R4, indexed_steps, read_json
from physopt.experiments.h06_persistence import (
    check_history_step,
    check_pair_step,
    check_replay_endpoint,
    check_step,
)
from physopt.experiments.h06_persistence_score import GUARD
from physopt.experiments.h06_replication import (
    PARENTS,
    PLANS,
    ROOT,
    first_receipt,
    gate_passes,
    known_answer,
    read_original,
    read_scores,
    specs,
    summarize,
    verify_known_answer,
    write_json,
)
from physopt.experiments.runspec import load_runspec
from physopt.runtime.checkpoint import file_digest


def test_seed_pairs_change_real_initial_weights_and_order():
    actual = [known_answer(parent) for parent in PARENTS]
    expected = read_json(ROOT / "known_answers.json")
    for got, want in zip(actual, expected, strict=True):
        verify_known_answer(got, want, run_arch=platform.machine())
    assert len({r["initial_parameter_digest"] for r in actual}) == 5
    assert len({tuple(r["first_batches"][0]) for r in actual}) == 5
    assert len({r["source_digest"] for r in actual}) == 5
    for parent, (init, data) in PARENTS.items():
        spec, forks = specs(parent, "formal")
        base = load_runspec(R4)
        assert (
            replace(
                spec,
                experiment=replace(spec.experiment, seed=base.experiment.seed),
                data=replace(spec.data, seed=base.data.seed),
            )
            == base
        )
        assert (spec.experiment.seed, spec.data_seed) == (init, data)
        assert [fork.width for fork in forks.values()] == [0.6, 0.1]
        for fork in forks.values():
            assert (fork.lr, fork.steps, fork.eval_every, fork.checkpoint_steps) == (
                0.0006,
                3051,
                305,
                [1344, 1525],
            )


def test_refuses_wrong_parent_or_out_of_order_original(tmp_path):
    observed = read_json(ROOT / "known_answers.json")
    spec, _ = specs(1, "formal")
    write_json(
        tmp_path / "inputs.json",
        {
            "parent": 2,
            "mode": "formal",
            "known_answer": observed[0],
            "r4": spec.to_dict(),
        },
    )
    with pytest.raises(ValueError, match="wrong parent"):
        read_original(tmp_path, 1, "formal", payloads=False)
    with pytest.raises(ValueError, match="known answer"):
        verify_known_answer(observed[0], observed[1], run_arch=platform.machine())
    with pytest.raises(ValueError, match="out-of-order"):
        indexed_steps([{"step": 1}, {"step": 3}, {"step": 2}])


def test_step_pairing_and_forged_replay_state(tmp_path):
    row = {
        "step": 1345,
        "seed": 700101,
        "sample_ids_digest": "ordered",
        "sample_ids": [1, 2],
        "main_domain_tokens": [8192, 8192],
        "probe_tokens": 0,
        "extra_updates": 0,
        "extra_tokens": 0,
        "refresh": None,
        "delta_norm": 0.0,
        "delta_norm_raw": 0.0,
        "lr": 0.0004,
        "lambda": 0.5,
        "ema": 0.12,
        "delta_lambda": 0.04,
        "accepted": True,
        "clock": {"param_version": 7448},
        "cursor": {"step": 7448},
        "rng": {"torch_cuda": "original"},
    }
    check_step(row, row, 1345, 0.5, seed=700101)
    with pytest.raises(ValueError, match="seed"):
        check_step(row, row, 1345, 0.5)
    check_history_step(row, row, 1345, replay=True)
    check_pair_step(row, {**row, "ema": 0.7}, 1345)
    with pytest.raises(ValueError, match="paired state differs"):
        check_pair_step(row, {**row, "sample_ids_digest": "wrong"}, 1345)
    with pytest.raises(ValueError, match="sample_ids"):
        check_history_step({**row, "sample_ids": [2, 1]}, row, 1345, replay=True)
    with pytest.raises(ValueError, match="rng"):
        check_history_step({**row, "rng": {"torch_cuda": "forged"}}, row, 1345, replay=True)
    with pytest.raises(ValueError, match="ema"):
        check_history_step({**row, "ema": 0.7}, row, 1345, replay=True)
    original = {"state_digest": "actual_original"}
    with pytest.raises(ValueError, match="state_digest"):
        check_replay_endpoint({"state_digest": "forged"}, original, tmp_path, tmp_path)


def test_token_ceiling_and_strict_interval_limits():
    for plan in PLANS.values():
        plan.validate()
        with pytest.raises(ValueError, match="budget"):
            replace(plan, total_tokens_cap=plan.train_tokens + plan.score_tokens - 1).validate()
        with pytest.raises(ValueError, match="budget"):
            replace(plan, replay=replace(plan.replay, train_cap=plan.train_tokens - 1)).validate()
        with pytest.raises(ValueError, match="budget"):
            replace(plan, replay=replace(plan.replay, score_cap=plan.score_tokens - 1)).validate()
    assert not gate_passes([GUARD, 2 * GUARD])
    assert gate_passes([GUARD + 1e-12, 2 * GUARD])
    with pytest.raises(ValueError, match="invalid"):
        gate_passes([float("nan"), GUARD])
    plan = PLANS["formal"]
    assert (plan.train_tokens, plan.score_tokens) == (172_670_976, 36_089_856)
    assert plan.original_scores == (0, 305, 610, 915, 1220, 1525)


def sample_audits():
    return [
        {
            "code": {"commit": "sealed", "dirty": False},
            "lock_hash": file_digest("uv.lock"),
            "parent": n,
            "mode": "formal",
            "status": "complete",
            "init_digest": str(n),
            "source_digest": str(n),
            "first_batches": [n],
            "prefix_state_digest": str(n),
            "history_digest": str(n),
            "files": {"result.json": str(n)},
            "train_tokens": PLANS["formal"].train_tokens,
            "score_tokens": PLANS["formal"].score_tokens,
            "contrasts": {
                "32": {"fast_minus_slow": n * GUARD},
                "256": {"fast_minus_slow": 3 * GUARD, "interval": [2 * GUARD, 4 * GUARD]},
            },
            "parent_passes": True,
        }
        for n in PARENTS
    ]


def test_all_five_equal_weight_and_direction_gate():
    audits = sample_audits()
    with pytest.raises(ValueError, match="all five"):
        summarize(audits[:-1])
    with pytest.raises(ValueError, match="sealed order"):
        summarize(audits[:3] + [audits[3], audits[3]])
    distinct = deepcopy(audits)
    distinct[-1]["init_digest"] = distinct[0]["init_digest"]
    with pytest.raises(ValueError, match="independent"):
        summarize(distinct)
    result = summarize(audits)
    assert result["stage_b_allowed"]
    assert result["stats"]["32"]["median"] == 3 * GUARD
    assert result["stats"]["256"]["one_sided_sign_p"] == 1 / 32
    audits[-1]["contrasts"]["256"] = {"fast_minus_slow": 0.0, "interval": [-GUARD, GUARD]}
    audits[-1]["parent_passes"] = False
    result = summarize(audits)
    assert result["decision"] == "insufficient_attribution_evidence"
    assert result["stats"]["256"]["one_sided_sign_p"] == 6 / 32
    for audit in audits:
        audit["contrasts"]["256"] = {
            "fast_minus_slow": -3 * GUARD,
            "interval": [-4 * GUARD, -2 * GUARD],
        }
        audit["parent_passes"] = False
    assert summarize(audits)["decision"] == "predicted_direction_challenged_attribution_unresolved"
    audits[0]["contrasts"]["256"]["interval"][-1] = -GUARD
    assert summarize(audits)["decision"] == "insufficient_attribution_evidence"


def test_first_parent_gate_is_technical_and_commit_bound(tmp_path):
    audit = sample_audits()[0]
    audit["parent_passes"] = False
    path = tmp_path / "audit.json"
    write_json(path, audit)
    seal = file_digest(path)
    assert first_receipt(path, seal, audit["code"]) == seal
    with pytest.raises(ValueError, match="digest"):
        first_receipt(path, "fabricated_digest", audit["code"])
    with pytest.raises(ValueError, match="commit"):
        first_receipt(path, seal, {"commit": "different", "dirty": False})


def test_recompute_l4_receipt_and_refuse_tampered_groups(tmp_path):
    smoke = ROOT / "smoke"
    audit = read_json(smoke / "audit.json")
    plan = PLANS["smoke-l4"]
    scores = read_scores(smoke / "scores.jsonl", plan.replay)
    assert audit["status"] == "complete" and audit["mode"] == "smoke-l4"
    assert not audit["parent_passes"]
    assert (audit["train_tokens"], audit["score_tokens"]) == (plan.train_tokens, plan.score_tokens)
    assert file_digest(smoke / "history.json") == audit["history_digest"]
    assert file_digest(smoke / "scores.jsonl") == audit["files"]["inheritance/scores.jsonl"]
    assert file_digest(smoke / "gate.json") == audit["files"]["inheritance/gate.json"]
    assert file_digest(smoke / "result.json") == audit["files"]["result.json"]
    for arm in ("slow", "fast"):
        recovered = [scores[arm, 6][domain]["mean_nll"] for domain in ("text", "code")]
        assert recovered == audit["nll_audit"][arm]["original"]

    for branch_step in (7, 10):
        point = 0.0
        draws = np.zeros(10_000)
        rng = np.random.Generator(np.random.PCG64(91))
        for domain, weight in (("text", 0.2), ("code", 0.8)):
            slow, fast = (scores[arm, branch_step][domain] for arm in ("slow", "fast"))
            point += weight * (fast["mean_nll"] - slow["mean_nll"])
            names = sorted(slow["groups"])
            slow_sums, counts = np.array([slow["groups"][name] for name in names]).T
            fast_sums = np.array([fast["groups"][name][0] for name in names])
            ids = rng.integers(len(names), size=(len(draws), len(names)))
            samples = (fast_sums[ids].sum(1) - slow_sums[ids].sum(1)) / counts[ids].sum(1)
            draws += weight * samples
        record = audit["contrasts"][str(branch_step - 6)]
        assert point == pytest.approx(record["fast_minus_slow"], abs=1e-12, rel=0)
        if branch_step == 10:
            assert np.quantile(draws, (0.025, 0.975)) == pytest.approx(
                record["interval"], abs=1e-12, rel=0
            )

    fake = tmp_path / "scores.jsonl"
    names = scores["slow", 6]["text"]["groups"]
    original = next(iter(names))
    fake.write_text((smoke / "scores.jsonl").read_text().replace(original, "false_group", 1))
    with pytest.raises(ValueError, match="invalid grouped score"):
        read_scores(fake, plan.replay)


def test_aarch64_archive_uses_its_recorded_initialization_architecture(tmp_path, monkeypatch):
    class ReachedPrefix(Exception):
        pass

    def read_prefix(*_args, **_kwargs):
        raise ReachedPrefix

    monkeypatch.setattr(h06_replication, "manifest_entry", read_prefix)
    spec, forks = specs(1, "formal")
    known = read_json(ROOT / "known_answers.json")[0]
    remote = {**known, "initial_parameter_digest": "ac" * 32}
    record = {
        "parent": 1,
        "mode": "formal",
        "root": str(tmp_path),
        "r4": spec.to_dict(),
        "forks": {arm: asdict(fork) for arm, fork in forks.items()},
        "lock_hash": file_digest("uv.lock"),
        "known_answer": remote,
        "provenance": {"env": {"cpu": {"arch": "aarch64"}}},
    }
    path = tmp_path / "inputs.json"
    write_json(path, record)
    with pytest.raises(ReachedPrefix):
        read_original(tmp_path, 1, "formal", payloads=True)
    record["provenance"]["env"]["cpu"]["arch"] = "x86_64"
    path.unlink()
    write_json(path, record)
    with pytest.raises(ValueError, match="initial_parameter_digest"):
        read_original(tmp_path, 1, "formal", payloads=True)
    record["provenance"]["env"]["cpu"]["arch"] = "aarch64"
    remote["first_batches"] = list(reversed(known["first_batches"]))
    path.unlink()
    write_json(path, record)
    with pytest.raises(ValueError, match="first_batches"):
        read_original(tmp_path, 1, "formal", payloads=True)
