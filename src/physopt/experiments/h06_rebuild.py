"""Re-estimate AdamW statistics at sealed H06-C endpoints and continue four branches."""

from __future__ import annotations

import argparse
import json
import math
import signal
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from physopt.data.manifest import sha256_file
from physopt.experiments.driver import SOURCE_FACTORIES
from physopt.experiments.evidence import RunDir, read_jsonl
from physopt.experiments.h06_dev_groups import development_group_counts
from physopt.experiments.h06_p1 import indexed_steps, log_eval, read_json
from physopt.experiments.h06_p1_evidence import verify_data
from physopt.experiments.h06_p1_runner import ForkRunner, ForkSpec, digest
from physopt.experiments.h06_persistence import (
    ADAM_STATES,
    BATCH_TOKENS,
    DOMAIN_TOKENS,
    INPUTS,
    LENGTH,
    Donor,
    check_adam_state,
    check_checkpoint,
    check_clock,
    check_pair_step,
    check_step,
    restore,
)
from physopt.experiments.h06_persistence import (
    PLANS as INHERITED_PLANS,
)
from physopt.experiments.h06_persistence_score import DevScorer
from physopt.experiments.h06_rebuild_moments import (
    BETAS,
    calibrate,
    check_intervention,
    describe,
    install,
    snapshot,
    training_state,
)
from physopt.experiments.h06_rebuild_scores import (
    ARMS,
    DOMAINS,
    INHERITED_SCORES,
    TREATMENTS,
    read_scores,
)
from physopt.experiments.runspec import RunSpec
from physopt.runtime.checkpoint import collect_provenance, file_digest, read_manifest


@dataclass(frozen=True)
class Plan:
    window: int
    calibration_tokens: int
    update_tokens: int
    score_tokens: int
    seconds: int
    source_result: str


PLANS = {
    "formal": Plan(128, 4_194_304, 16_777_216, 16_039_936, 480, "RES-0433"),
    "smoke-l4": Plan(2, 65_536, 65_536, 65_536, 180, "RES-0432"),
}
ENDPOINTS = {
    "formal": {
        "slow": (
            "bffd3eb30371833bb84dbc8c3b88746d",
            "0081a83aeab7fa54daff7689a8cd2fc5",
            "316ec192dd3b72b4e5b100d1b0fedc8e",
        ),
        "fast": (
            "7a02da1b8b311ba809a4715aba8140e6",
            "6ffc27be50947c658cd8cf4bd721ccb9",
            "29f914578d578e6762e48412b8335048",
        ),
    },
    "smoke-l4": {
        "slow": (
            "e352dfb3a64ab5d4f03f4625e739f8c9",
            "8a0729681edb06104bb654e384cc13e8",
            "bac32633b63081bc74c49875505d2bbd",
        ),
        "fast": (
            "e89c0f61a2969745bfb0a2c08e5f2cd4",
            "73cf011585539049833df692fa3040e0",
            "5074fa897d99593c0c202c7a32996fe7",
        ),
    },
}
TREATMENT_ARMS = tuple(f"{arm}-{kind}" for arm in ARMS for kind in TREATMENTS)


def configuration(mode: str) -> dict:
    plan, prior = PLANS[mode], INHERITED_PLANS[mode]
    last = prior.replay_end
    expected = (
        2 * plan.window * BATCH_TOKENS,
        len(TREATMENT_ARMS) * (prior.stop - last) * BATCH_TOKENS,
        len(TREATMENT_ARMS) * len(prior.continuation_scores) * sum(prior.dev_rows) * LENGTH,
    )
    if expected != (plan.calibration_tokens, plan.update_tokens, plan.score_tokens):
        raise ValueError("rebuild token envelope does not match its sealed plan")
    return {
        "mode": mode,
        "cards": 1,
        "device": "NVIDIA L4" if mode == "smoke-l4" else "NVIDIA GH200",
        "source_result": plan.source_result,
        "endpoint": last,
        "absolute_adam_step": prior.origin + last,
        "calibration_steps": [last - plan.window + 1, last],
        "treatments": list(TREATMENTS),
        "code_weight": 0.5,
        "betas": list(BETAS),
        "clip_norm": 1.0,
        "continuation_scores": [s - last for s in prior.continuation_scores],
        "dev_rows": dict(zip(DOMAINS, prior.dev_rows, strict=True)),
        "max_calibration_tokens": plan.calibration_tokens,
        "max_update_tokens": plan.update_tokens,
        "max_score_tokens": plan.score_tokens,
        "max_wall_seconds": plan.seconds,
    }


class Usage:
    def __init__(self, plan: Plan) -> None:
        self.limits = {
            key: getattr(plan, key)
            for key in ("calibration_tokens", "update_tokens", "score_tokens")
        }
        self.used = dict.fromkeys(self.limits, 0)

    def charge(self, key: str, n: int = BATCH_TOKENS) -> None:
        if not 0 < n <= self.limits[key] - self.used[key]:
            raise ValueError(f"{key} envelope exhausted")
        self.used[key] += n


def pinned(path: Path, expected: str) -> None:
    if file_digest(path) != expected:
        raise ValueError(f"input digest differs: {path}")


def read_inputs(mode: str, history: Path, inherited: Path) -> tuple:
    cfg = configuration(mode)
    prior = INHERITED_PLANS[mode]
    endpoint = prior.replay_end
    inherited_scores = inherited / "scores.jsonl"
    if sha256_file(inherited_scores) != INHERITED_SCORES[mode]:
        raise ValueError("inherited development scores differ from the registered result")
    counts = development_group_counts(cfg["dev_rows"])
    scores = read_scores(inherited_scores, ARMS, (endpoint, *prior.continuation_scores), counts)
    gate = read_json(inherited / "gate.json")
    if not gate["continuation_allowed"] or gate["accepted_arms"] != list(ARMS):
        raise ValueError("both inherited endpoints must have passed the replay gate")
    donors, traces = {}, {}
    for arm in ARMS:
        manifest_pin, state_pin, trace_pin = ENDPOINTS[mode][arm]
        checkpoint = inherited / arm / "replay" / "checkpoints" / f"step-{endpoint:06d}"
        pinned(checkpoint / "manifest.json", manifest_pin)
        manifest = read_manifest(checkpoint)
        accepted = gate["endpoints"][arm]
        if (
            manifest["state_digest"] != state_pin
            or accepted["state_digest"] != state_pin
            or accepted["manifest_digest"] != manifest_pin
        ):
            raise ValueError(f"{arm}: endpoint differs from the accepted replay")
        check_checkpoint(manifest, arm, prior, endpoint)
        for name, record in manifest["files"].items():
            path = checkpoint / name
            if path.stat().st_size != record["size"]:
                raise ValueError(f"{arm}: checkpoint payload size differs: {path}")
            pinned(path, record["blake2b"])
        spec = RunSpec.from_dict(manifest["runspec"])
        fork = ForkSpec(**manifest["extra"]["h06_p1"]["config"])
        if (
            manifest["extra"]["h06_persistence"]
            != {"origin": prior.origin, "branch_step": endpoint}
            or spec.data.kind != "mixed_fixed_tokens"
            or spec.data.manifest != "src/physopt/configs/data/v2.json"
            or spec.runtime.microbatch_size != 8
            or manifest["runner_config"]["clip_norm"] != 1.0
            or manifest["runner_config"]["clip_policy"] != "global"
        ):
            raise ValueError(f"{arm}: unexpected data, runtime or optimizer contract")

        historical = history / arm / "metrics.jsonl"
        trace = inherited / arm / "continue" / "metrics.jsonl"
        pinned(historical, INPUTS[mode][arm]["metrics.jsonl"])
        pinned(trace, trace_pin)
        metrics = indexed_steps(read_jsonl(historical))
        rows = read_jsonl(trace)
        if [r["step"] for r in rows] != list(range(endpoint + 1, prior.stop + 1)):
            raise ValueError(f"{arm}: inherited continuation step coverage differs")
        steps = {r["step"]: r for r in rows}
        for step, row in steps.items():
            check_step(row, metrics[step], step, 0.5)
            check_clock(row["clock"], row["cursor"], prior, step)
            if not row["accepted"]:
                raise ValueError(f"{arm}/{step}: inherited update was rejected")
        mean_nll = tuple(scores[endpoint, arm, domain]["mean_nll"] for domain in DOMAINS)
        donors[arm] = Donor(checkpoint, manifest, spec, fork, metrics, mean_nll)
        traces[arm] = steps

    slow, fast = (donors[a].manifest for a in ARMS)
    for key in ("clock", "rank_state", "runspec_digest", "data_fingerprint"):
        # The private module state differs by parent. The data cursor and RNG must agree.
        if key == "rank_state":
            for field in ("data_cursor", "rng"):
                if slow[key]["0"][field] != fast[key]["0"][field]:
                    raise ValueError(f"parent endpoint {field} differs")
        elif slow[key] != fast[key]:
            raise ValueError(f"parent endpoint {key} differs")
    if (
        slow["extra"]["h06_p1"]["parent_fingerprint"]
        != fast["extra"]["h06_p1"]["parent_fingerprint"]
    ):
        raise ValueError("endpoints have different R4 parents")
    for step in traces["slow"]:
        check_pair_step(traces["slow"][step], traces["fast"][step], step)

    spec = donors["slow"].spec
    if problems := verify_data(Path(spec.data.manifest)):
        raise ValueError(f"v2 data verification failed: {problems}")
    source = SOURCE_FACTORIES[spec.data.kind](spec, None)
    cursor = slow["rank_state"]["0"]["data_cursor"]
    source.load_state_dict(cursor)
    batches = []
    for step in range(cfg["calibration_steps"][0], endpoint + 1):
        ids = source.global_batch_at(cursor["step"] - (endpoint - step) - 1)
        sample_digest = digest(ids)
        if any(sample_digest != donors[arm].metrics[step]["sample_ids_digest"] for arm in ARMS):
            raise ValueError(f"step {step}: restored calibration batch differs from T-0053")
        batches.append((step, ids))
    if (
        source.state_dict() != cursor
        or digest(source.peek_global_batch()) != traces["slow"][endpoint + 1]["sample_ids_digest"]
    ):
        raise ValueError("history recovery left the train cursor out of position")
    return donors, traces, batches


def validate_runner(runner: ForkRunner, before: dict, donor: Donor, plan) -> None:
    rank = donor.manifest["rank_state"]["0"]
    if (
        before["clock"] != donor.manifest["clock"]
        or before["cursor"] != rank["data_cursor"]
        or before["rng"] != rank["rng"]
        or runner.config.domain_loss_weights != (0.5, 0.5)
        or runner.config.clip_policy != "global"
        or runner.config.clip_norm != 1.0
        or len(before["adam"]) != ADAM_STATES
        or runner.fork_step != plan.replay_end
        or runner._post_backward_hooks
    ):
        raise ValueError(f"{donor.fork.arm}: restored runner differs from the rebuild contract")


def run_parent(
    mode: str,
    donor: Donor,
    trace: dict,
    batches: list,
    out: Path,
    device: torch.device,
    usage: Usage,
    scorer: DevScorer,
) -> None:
    prior = INHERITED_PLANS[mode]
    arm, step0 = donor.fork.arm, prior.replay_end
    for treatment in TREATMENTS:
        branch = f"{arm}-{treatment}"
        run = RunDir(out / branch, writer=True)
        try:
            runner, method = restore(
                donor, donor.checkpoint, prior, step0, run, device, common_mix=True
            )
            before = snapshot(runner)
            validate_runner(runner, before, donor, prior)
            if treatment == TREATMENTS[0]:
                accepted = before

                def record(step, result):
                    sample_digest = digest(result.sample_ids)
                    if (
                        sample_digest != donor.metrics[step]["sample_ids_digest"]
                        or result.domain_tokens != DOMAIN_TOKENS
                        or result.n_tokens != BATCH_TOKENS
                        or result.microbatches != 2
                    ):
                        raise ValueError(f"{arm}/{step}: calibration batch contract failed")
                    log_eval(
                        out / "calibration.jsonl",
                        {
                            "arm": arm,
                            "step": step,
                            "sample_ids_digest": sample_digest,
                            "domain_tokens": list(result.domain_tokens),
                            "n_tokens": result.n_tokens,
                            "loss": result.loss,
                            "grad_norm_before_clip": result.grad_norm,
                            "clip_coefficient": result.clip_coef,
                            "times_s": result.times,
                        },
                    )

                moments = calibrate(
                    runner, batches, record, charge=lambda: usage.charge("calibration_tokens")
                )
                after_calibration = snapshot(runner)
                if after_calibration != before:
                    raise ValueError(f"{arm}: calibration leaked into the restored training state")
                rebuilt = describe(moments)
                run.write_json(
                    "calibration-audit.json",
                    {
                        "before": before,
                        "after": after_calibration,
                        "adam_step": before["clock"]["successful_steps"],
                        "batches": len(batches),
                        "ordered_sample_digests": digest([digest(ids) for _, ids in batches]),
                        "fixed_model_dev_nll": dict(
                            zip(DOMAINS, donor.historical_nll, strict=True)
                        ),
                        "target": rebuilt,
                    },
                )
            elif before != accepted:
                raise ValueError(f"{arm}: independently restored treatment starts differ")

            install(runner, moments, treatment)
            after = snapshot(runner)
            check_intervention(before, after, rebuilt, treatment)
            run.write_json("intervention.json", {"before": before, "after": after})
            if treatment == TREATMENTS[-1]:
                del moments
            for step, reference in trace.items():
                if digest(runner.source.peek_global_batch()) != reference["sample_ids_digest"]:
                    raise ValueError(f"{branch}/{step}: next batch differs before the update")
                if not math.isclose(runner.lr, reference["lr"], abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f"{branch}/{step}: next LR differs before the update")
                weight = runner.config.domain_loss_weights[1]
                usage.charge("update_tokens")
                result = runner.train_step()
                row = {
                    **method.record,
                    "step": runner.fork_step,
                    "lambda": weight,
                    "sample_ids_digest": digest(result.sample_ids),
                    "accepted": result.accepted,
                    "lr": result.lr,
                    "main_domain_tokens": list(result.domain_tokens),
                    **training_state(runner),
                    "times_s": result.times,
                }
                run.metric(row)
                if not result.accepted or result.n_tokens != BATCH_TOKENS:
                    raise ValueError(f"{branch}/{step}: invalid update")
                check_step(row, reference, step, 0.5)
                check_pair_step(row, reference, step)
                if step in prior.continuation_scores:
                    check_adam_state(runner)
                    scorer(runner, branch, step, lambda n: usage.charge("score_tokens", n))
                    if training_state(runner) != {k: row[k] for k in ("clock", "cursor", "rng")}:
                        raise ValueError(f"{branch}/{step}: scoring changed the training state")
        finally:
            run.step_getter = lambda: 0
            run.close()


def launch(mode: str, history: Path, inherited: Path, out: Path) -> dict:
    started = time.perf_counter()
    out = out.resolve()
    if any(out.is_relative_to(source.resolve()) for source in (history, inherited)):
        raise ValueError("output must be outside the input trees")
    out.mkdir(parents=True, exist_ok=False)
    cfg = configuration(mode)
    usage = Usage(PLANS[mode])
    summary = {"config": cfg, "status": "failed"}
    try:
        donors, traces, batches = read_inputs(mode, history, inherited)
        if torch.cuda.device_count() != 1:
            raise ValueError("expose exactly one CUDA device")
        device = torch.device("cuda:0")
        gpu = torch.cuda.get_device_name(device)
        if mode == "smoke-l4" and gpu != "NVIDIA L4" or mode == "formal" and "GH200" not in gpu:
            raise ValueError(f"unexpected GPU for {mode}: {gpu}")
        expected_torch = donors["slow"].manifest["provenance"]["env"]["torch"]["version"]
        if torch.__version__ != expected_torch:
            raise ValueError(f"expected torch {expected_torch}, got {torch.__version__}")
        torch.cuda.set_device(device)
        provenance = collect_provenance()
        if provenance["code"]["dirty"]:
            raise ValueError("the rebuild run requires a clean code snapshot")
        summary.update(gpu=gpu, provenance=provenance)
        prior = INHERITED_PLANS[mode]
        scorer = DevScorer(donors["slow"].spec, prior.dev_rows, out / "scores.jsonl")
        for arm in ARMS:
            run_parent(mode, donors[arm], traces[arm], batches, out, device, usage, scorer)
        if usage.used != usage.limits:
            raise ValueError("rebuild token totals differ from the sealed plan")
        summary["status"] = "complete"
    except BaseException as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        summary.update(**usage.used, wall_seconds=time.perf_counter() - started)
        log_eval(out / "result.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=PLANS, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--describe", action="store_true")
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--out", type=Path)
    parser.add_argument("--history", type=Path, help="read-only T-0053 metrics root")
    parser.add_argument("--inherited", type=Path, help="read-only RES-0432 or RES-0433 raw root")
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(configuration(args.mode)))
        return
    if args.history is None or args.inherited is None:
        parser.error("--history and --inherited are required")
    if args.preflight:
        donors, _, batches = read_inputs(args.mode, args.history, args.inherited)
        print(
            json.dumps(
                {
                    "endpoints": {arm: d.manifest["state_digest"] for arm, d in donors.items()},
                    "calibration_batches": len(batches),
                    "ordered_sample_digests": digest([digest(ids) for _, ids in batches]),
                }
            )
        )
        return

    def terminate(_signum, _frame) -> None:
        raise TimeoutError("wall-time wrapper sent SIGTERM")

    signal.signal(signal.SIGTERM, terminate)
    launch(args.mode, args.history, args.inherited, args.out)


if __name__ == "__main__":
    main()
