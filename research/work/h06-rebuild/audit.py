"""Audit retained H06-C calibration, intervention, continuation and development records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from physopt.data.manifest import sha256_file
from physopt.experiments.evidence import read_jsonl
from physopt.experiments.h06_dev_groups import development_group_counts
from physopt.experiments.h06_p1 import indexed_steps, read_json
from physopt.experiments.h06_p1_runner import digest
from physopt.experiments.h06_persistence import (
    ADAM_STATES,
    BATCH_TOKENS,
    DOMAIN_TOKENS,
    INPUTS,
    check_pair_step,
    check_step,
)
from physopt.experiments.h06_persistence import (
    PLANS as INHERITED_PLANS,
)
from physopt.experiments.h06_rebuild import (
    ENDPOINTS,
    PLANS,
    TREATMENT_ARMS,
    configuration,
    pinned,
)
from physopt.experiments.h06_rebuild_moments import check_intervention
from physopt.experiments.h06_rebuild_scores import (
    ARMS,
    DOMAINS,
    INHERITED_SCORES,
    TREATMENTS,
    joint,
    read_scores,
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(mode: str, raw: Path, history: Path, inherited: Path, commit: str) -> dict:
    cfg, plan = configuration(mode), INHERITED_PLANS[mode]
    summary = read_json(raw / "result.json")
    require(summary["status"] == "complete" and summary["config"] == cfg, "run status/config")
    require(summary["provenance"]["code"] == {"commit": commit, "dirty": False}, "code identity")
    limits = ("calibration_tokens", "update_tokens", "score_tokens")
    require(all(summary[key] == cfg[f"max_{key}"] for key in limits), "token budget")

    old_score_path = inherited / "scores.jsonl"
    require(sha256_file(old_score_path) == INHERITED_SCORES[mode], "inherited score SHA-256")
    counts = development_group_counts(cfg["dev_rows"])
    old_scores = read_scores(
        old_score_path, ARMS, (plan.replay_end, *plan.continuation_scores), counts
    )
    new_scores = read_scores(raw / "scores.jsonl", TREATMENT_ARMS, plan.continuation_scores, counts)
    calibration = read_jsonl(raw / "calibration.jsonl")
    window = range(cfg["calibration_steps"][0], plan.replay_end + 1)
    require(
        [(r["arm"], r["step"]) for r in calibration] == [(a, s) for a in ARMS for s in window],
        "calibration arm and batch order",
    )

    for arm in ARMS:
        path = history / arm / "metrics.jsonl"
        pinned(path, INPUTS[mode][arm]["metrics.jsonl"])
        metrics = indexed_steps(read_jsonl(path))
        cal = read_json(raw / f"{arm}-m" / "calibration-audit.json")
        require(cal["before"] == cal["after"], f"{arm}: calibration isolation")
        require(cal["batches"] == len(window), f"{arm}: calibration batch count")
        require(len(cal["target"]) == ADAM_STATES, f"{arm}: Adam coverage")
        require(cal["adam_step"] == cfg["absolute_adam_step"], f"{arm}: Adam step")
        require(
            cal["fixed_model_dev_nll"]
            == {d: old_scores[plan.replay_end, arm, d]["mean_nll"] for d in DOMAINS},
            f"{arm}: inherited endpoint NLL",
        )
        sequence = []
        for row in (r for r in calibration if r["arm"] == arm):
            sample_digest = metrics[row["step"]]["sample_ids_digest"]
            norm, clip = row["grad_norm_before_clip"], row["clip_coefficient"]
            require(
                row["sample_ids_digest"] == sample_digest
                and row["domain_tokens"] == list(DOMAIN_TOKENS)
                and row["n_tokens"] == BATCH_TOKENS
                and norm >= 0
                and clip == min(1, 1 / (norm + 1e-6)),
                f"{arm}/{row['step']}: calibration gradient or batch trace",
            )
            sequence.append(sample_digest)
        require(digest(sequence) == cal["ordered_sample_digests"], f"{arm}: calibration digest")
        manifest_pin, state_pin, trace_pin = ENDPOINTS[mode][arm]
        trace = inherited / arm / "continue" / "metrics.jsonl"
        pinned(trace, trace_pin)
        baseline = read_jsonl(trace)
        for treatment in TREATMENTS:
            branch = raw / f"{arm}-{treatment}"
            restores = [
                r for r in read_jsonl(branch / "events.jsonl") if r["event"] == "restore_audit"
            ]
            require(len(restores) == 1, f"{branch.name}: expected one verified restore")
            restore = restores[0]
            require(
                restore["ok"]
                and restore["manifest_digest"] == manifest_pin
                and restore["state_digest"] == state_pin
                and restore["adam_states"] == ADAM_STATES,
                f"{branch.name}: unexpected restored checkpoint",
            )
            audit_row = read_json(branch / "intervention.json")
            require(audit_row["before"] == cal["before"], f"{branch.name}: parent state differs")
            check_intervention(audit_row["before"], audit_row["after"], cal["target"], treatment)
            for actual, expected in zip(
                read_jsonl(branch / "metrics.jsonl"), baseline, strict=True
            ):
                step = expected["step"]
                require(actual["accepted"], f"{branch.name}/{step}: rejected update")
                check_step(actual, metrics[step], step, 0.5)
                check_pair_step(actual, expected, step)

    return {
        "status": "passed",
        "mode": mode,
        "commit": commit,
        "source_result": cfg["source_result"],
        **{key: summary[key] for key in limits},
        "source_groups": {d: len(group_counts) for d, group_counts in counts.items()},
        "calibration_batches": len(calibration),
        "restores": len(TREATMENT_ARMS),
        "score_rows": len(new_scores),
        "comparison": joint(
            old_scores, new_scores, counts, plan.continuation_scores, plan.replay_end
        ),
        "scope": (
            "single fixed pair of parent trajectories, with development-group variation"
            if mode == "formal"
            else "reduced L4 smoke"
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--mode", choices=PLANS, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--inherited", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.mode, args.raw, args.history, args.inherited, args.commit),
            indent=2,
            allow_nan=False,
        )
    )
