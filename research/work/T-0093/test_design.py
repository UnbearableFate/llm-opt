from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import audit
from physopt.experiments import h06_persistence as impl


def test_sealed_manifest_matches_driver():
    entry = yaml.safe_load(Path(__file__).with_name("arms.yaml").read_text())
    (arm,) = entry["arms"]
    p = impl.PLANS["formal"]
    cfg = arm["config"]
    assert arm["seeds"] == [0] and arm["split"] == "dev"
    assert (p.start, p.replay_end, p.continuation_scores) == (
        cfg["replay_start"],
        cfg["replay_end"],
        tuple(cfg["replay_end"] + k for k in cfg["continuation_steps"]),
    )
    assert tuple(cfg["dev_rows"].values()) == p.dev_rows
    assert (p.train_cap, p.score_cap) == (
        entry["limits"]["train_tokens"],
        entry["limits"]["score_tokens"],
    )
    assert impl.GUARD == cfg["lower_bound_strictly_above"]
    assert impl.NLL_TOL == cfg["replay_nll_absolute_tolerance"]


@pytest.mark.parametrize("lower,advance", [(0.0000199, False), (0.00002, False), (0.0000201, True)])
def test_formal_gate_uses_256_lower_endpoint_only(tmp_path, monkeypatch, lower, advance):
    plan = impl.PLANS["formal"]
    donors = {a: SimpleNamespace(arm=a) for a in impl.ARMS}
    pairing = dict.fromkeys(
        ("sample_ids_digest", "main_domain_tokens", "lr", "clock", "cursor", "rng"), 1
    )

    def stage(donor, *, replay, peer=None):
        if replay:
            return {"steps": {1525: pairing}, "endpoint": {"state_digest": donor.arm}}
        return {
            "steps": {},
            "scores": {
                s: {d: {"mean_nll": 2.0} for d in audit.DOMAINS} for s in plan.continuation_scores
            },
        }

    monkeypatch.setattr(
        impl,
        "paired_interval",
        lambda *args, bootstrap: {
            "interval": [lower, 0.1] if bootstrap else [1.0, 2.0],
        },
    )
    result = impl.run_pair(donors, tmp_path, plan, "formal", stage)
    assert result["quote_rebuilds"] is advance


def test_raw_audit_accepts_pair_and_rejects_shifted_replay(tmp_path):
    import json

    rows = []
    summaries = {}
    for step in (1525, 1557, 1781):
        gap = 0
        for domain, (weight, n) in audit.DOMAINS.items():
            for arm in audit.HISTORY:
                mean = audit.HISTORY[arm][domain]
                tokens = n * 1024
                rows.append(
                    dict(
                        step=step,
                        arm=arm,
                        domain=domain,
                        rows=n,
                        tokens=tokens,
                        input_digest=domain,
                        mean_nll=mean,
                        nll_sum=mean * tokens,
                        groups={"a": [mean * tokens, tokens]},
                    )
                )
            gap += weight * (audit.HISTORY["fast"][domain] - audit.HISTORY["slow"][domain])
        summaries[str(step - 1525)] = dict(fast_minus_slow=gap, interval=[gap, gap])
    result = dict(
        mode="formal",
        status="complete",
        provenance={"code": {"commit": "a", "dirty": False}},
        train_tokens=14319616,
        score_tokens=12029952,
        scores_by_continuation_step=summaries,
        lower_bound_required=0.00002,
        quote_rebuilds=True,
    )
    (tmp_path / "result.json").write_text(json.dumps(result))
    (tmp_path / "gate.json").write_text(
        json.dumps(dict(continuation_allowed=True, accepted_arms=["slow", "fast"]))
    )

    def write_scores():
        (tmp_path / "scores.jsonl").write_text("\n".join(map(json.dumps, rows)))

    write_scores()
    assert audit.audit(tmp_path, "a")["quote_rebuilds"]
    row = rows[0]
    row["mean_nll"] += 2e-5
    row["nll_sum"] = row["groups"]["a"][0] = row["mean_nll"] * row["tokens"]
    write_scores()
    with pytest.raises(ValueError, match="historical NLL"):
        audit.audit(tmp_path, "a")
