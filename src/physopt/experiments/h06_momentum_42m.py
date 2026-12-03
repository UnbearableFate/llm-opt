"""Single-parent Dense42M H06-A timing and step-level diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import signal
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor, nn

from physopt.data.dataset import SequenceDataset, iter_eval_batches
from physopt.data.splits import decode_sample_id
from physopt.experiments.h06_momentum import ACTIONS, TARGETS, WINDOW
from physopt.experiments.h06_p1 import R4, digest, make_runner
from physopt.experiments.h06_p1_runner import FixedLR
from physopt.experiments.runspec import RunSpec, load_runspec
from physopt.models.spec import ModelAdapter, ModelMode, model_mode
from physopt.optim.composite import CompositeOptimizer
from physopt.runtime.checkpoint import (
    collect_provenance,
    file_digest,
    load_checkpoint,
    read_manifest,
)
from physopt.runtime.clock import capture_rng, cuda_peaks, restore_rng, rng_digests
from physopt.runtime.data import collate
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner, StepContext, StepResult, masked_sum, token_nll

DOMAINS = ("text", "code")
MODES = ("ordinary", "equal_length")
LR = 3e-4
WEIGHTS_BEFORE = (0.8, 0.2)
WEIGHTS_AFTER = (0.1, 0.9)
BATCH_TOKENS = 16_384
PROBE_ROWS = 2
SMOKE_SCORE_ROWS = 8
PARENTS = {
    "smoke-l4": ("RES-0360", 100, "442573b62bbfdbc4d292fcb410b53720"),
    "formal-timing": ("RES-0384", 6103, "154fc2610d20a90927d28dd2aef7320d"),
}
Emit = Callable[[dict], None]
Layers = dict[str, list[tuple[str, nn.Parameter]]]


def layer_groups(adapter: ModelAdapter) -> Layers:
    groups: Layers = {}
    for spec, param in zip(adapter.specs, adapter.params, strict=True):
        if spec.layer is not None:
            key = f"layer_{spec.layer}"
        elif spec.name == "model.embed_tokens.weight" and "lm_head.weight" in spec.aliases:
            key = "shared_embedding"
        elif spec.name == "model.norm.weight":
            key = "final_norm"
        else:
            raise ValueError(f"unclassified Dense parameter {spec.name}")
        groups.setdefault(key, []).append((spec.name, param))
    return groups


def inherited_adamw(runner: Runner) -> torch.optim.AdamW:
    opt = runner.optimizer
    if isinstance(opt, CompositeOptimizer) and len(opt.parts) == 1:
        opt = opt.parts[0].opt
    if not isinstance(opt, torch.optim.AdamW):
        raise TypeError("the fork requires one project AdamW optimizer")
    return opt


def start_switch(runner: Runner) -> None:
    runner.schedule = FixedLR(LR)
    runner.config = replace(runner.config, domain_loss_weights=WEIGHTS_AFTER)


def optimizer_steps(opt: torch.optim.AdamW) -> list[int]:
    counts = [
        int(opt.state[p]["step"].item()) for group in opt.param_groups for p in group["params"]
    ]
    return [min(counts), max(counts)]


@torch.no_grad()
def scale_inherited_m(opt: torch.optim.AdamW, factor: float) -> None:
    for group in opt.param_groups:
        for param in group["params"]:
            if factor != 1.0:
                opt.state[param]["exp_avg"].mul_(factor)


def vector_norm(parts: Sequence[Tensor]) -> float:
    norms = torch.stack([torch.linalg.vector_norm(part) for part in parts])
    return float(torch.linalg.vector_norm(norms.double()))


def vector_dot(left: Sequence[Tensor], right: Sequence[Tensor]) -> float:
    dots = torch.stack([a.flatten().dot(b.flatten()) for a, b in zip(left, right, strict=True)])
    return float(dots.double().sum())


def norm_ratio(source: float, target: float) -> tuple[float, str]:
    if not (math.isfinite(source) and math.isfinite(target)):
        raise ValueError(f"non-finite adaptive norm ({source=}, {target=})")
    if source == 0.0:
        return 1.0, "both_zero" if target == 0.0 else "zero_source"
    return target / source, "zero_target" if target == 0.0 else "matched"


@torch.no_grad()
def decay_baseline(runner: Runner) -> tuple[dict[nn.Parameter, Tensor], dict[nn.Parameter, Tensor]]:
    """Use the same per-group multiply as native AdamW on Dense's participating parameters."""
    before, decayed = {}, {}
    lr = runner.lr
    for group in runner.optimizer.param_groups:
        scale = 1 - (lr * group.get("lr_scale", 1.0)) * group["weight_decay"]
        for p in group["params"]:
            before[p] = p.detach().clone()
            decayed[p] = before[p] if scale == 1 else before[p] * scale
    return before, decayed


@torch.no_grad()
def record_move(
    groups: Layers,
    before: Mapping[nn.Parameter, Tensor],
    decayed: Mapping[nn.Parameter, Tensor],
    reference: Mapping[str, float] | None,
) -> dict:
    report = {}
    for key, members in groups.items():
        params = [p for _, p in members]
        proposal = [p - decayed[p] for p in params]
        source = vector_norm(proposal)
        target = reference[key] if reference is not None else None
        ratio, status = (1.0, "ordinary") if target is None else norm_ratio(source, target)
        if ratio != 1.0:
            for p, delta in zip(params, proposal, strict=True):
                p.copy_(decayed[p] + ratio * delta)
            applied = [p - decayed[p] for p in params]
            actual = vector_norm(applied)
            cosine = (
                vector_dot(proposal, applied) / (source * actual) if actual and source else None
            )
        else:
            actual = source
            cosine = 1.0 if source else None
        report[key] = {
            "adaptive_proposal_norm": source,
            "adaptive_applied_norm": actual,
            "retain_adaptive_norm": target,
            "decay_norm": vector_norm([decayed[p] - before[p] for p in params]),
            "full_displacement_norm": vector_norm([p - before[p] for p in params]),
            "direction_cosine": max(-1.0, min(1.0, cosine)) if cosine is not None else None,
            "multiplier": ratio,
            "match": status,
        }
    return report


@contextmanager
def read_only_model(runner: Runner, mode: ModelMode) -> Iterator[nn.Module]:
    model = runner.adapter.model
    training = model.training
    rng = capture_rng(runner.env.device)
    model.eval()
    try:
        with model_mode(mode):
            yield runner.adapter.logits_module()
    finally:
        model.train(training)
        restore_rng(rng, runner.env.device)


def probe_gradient(runner: Runner, ids: list[int]) -> tuple[tuple[Tensor, ...], dict]:
    samples = [runner.source.get(i) for i in ids]
    batch = collate(samples, runner.source.sequence_length).to(runner.env.device)
    if not batch.n_tokens:
        raise ValueError("empty probe targets")
    with read_only_model(runner, ModelMode.PROBE) as model, torch.enable_grad():
        with runner._autocast():
            logits = model(batch.input_ids)
        nll = masked_sum(token_nll(logits, batch.targets), batch.loss_mask)
        grad = torch.autograd.grad(nll / batch.n_tokens, runner.adapter.params)
    return grad, {
        "sample_ids": ids,
        "samples": len(ids),
        "valid_tokens": batch.n_tokens,
        "nll_sum": float(nll.detach()),
    }


def paired_state(runner: Runner) -> dict:
    return {
        "cursor": runner.source.state_dict(),
        "rng": rng_digests(capture_rng(runner.env.device)),
        "clock": runner.clock.as_dict(),
    }


def probe_current(runner: Runner, arrived: list[int]) -> tuple[dict, dict]:
    state = paired_state(runner)
    gradients, details = {}, {}
    for index, name in enumerate(DOMAINS):
        ids = [i for i in arrived if decode_sample_id(i)[1] == index][:PROBE_ROWS]
        if len(ids) != PROBE_ROWS or any(decode_sample_id(i)[0] != "train" for i in ids):
            raise ValueError("the current training batch needs enough probe rows from both domains")
        gradients[name], details[name] = probe_gradient(runner, ids)
    if paired_state(runner) != state:
        raise RuntimeError("the decision probe advanced paired state")
    return gradients, details


def dataset_for(spec: RunSpec, name: str, split: str) -> SequenceDataset:
    return SequenceDataset.open(
        domain=name, split=split, seq_len=spec.data.sequence_length, manifest=spec.data.manifest
    )


def group_inventory(dataset: SequenceDataset, indices: Sequence[int]) -> tuple[set[str], dict]:
    groups = {group for i in indices for group in dataset.spanned_groups(i)}
    return groups, {
        "split": dataset.split,
        "manifest_fingerprint": dataset.fingerprint,
        "group_count": len(groups),
        "group_fingerprint": digest(sorted(groups)),
    }


class DevScorer:
    def __init__(self, spec: RunSpec, probe_groups: dict[str, set[str]], smoke: bool) -> None:
        self.datasets = {name: dataset_for(spec, name, "dev") for name in DOMAINS}
        self.inventory = {}
        self.batch_size = spec.runtime.microbatch_size
        for name, data in self.datasets.items():
            count = min(data.n_sequences, SMOKE_SCORE_ROWS) if smoke else data.n_sequences
            if not count:
                raise ValueError(f"empty {name} development split")
            groups, meta = group_inventory(data, range(count))
            if groups & probe_groups[name]:
                raise ValueError(f"{name} probe and dev groups overlap")
            ids = data.eval_ids(count).tolist()
            self.inventory[name] = {
                **meta,
                "sample_ids": ids,
                "sample_fingerprint": digest(ids),
                "samples": count,
            }

    @torch.no_grad()
    def __call__(self, runner: Runner) -> dict:
        domains = {}
        with read_only_model(runner, ModelMode.EVAL) as model:
            for name, data in self.datasets.items():
                inv = self.inventory[name]
                sums, tokens, samples = [], [], 0
                device = runner.env.device
                for batch in iter_eval_batches(data, inv["samples"], self.batch_size):
                    x = torch.from_numpy(batch["input_ids"]).to(device, dtype=torch.long)
                    y = torch.from_numpy(batch["targets"]).to(device, dtype=torch.long)
                    mask = torch.from_numpy(batch["loss_mask"]).to(device)
                    with runner._autocast():
                        logits = model(x)
                    sums.append(masked_sum(token_nll(logits, y), mask))
                    tokens.append(mask.count_nonzero())
                    samples += len(batch["sample_id"])
                    del logits
                loss = float(torch.stack(sums).double().sum())
                count = int(torch.stack(tokens).sum())
                domains[name] = {
                    "samples": samples,
                    "sample_fingerprint": inv["sample_fingerprint"],
                    "group_fingerprint": inv["group_fingerprint"],
                    "manifest_fingerprint": inv["manifest_fingerprint"],
                    "valid_tokens": count,
                    "nll_sum": loss,
                    "nll": loss / count,
                }
        return {"domains": domains, "q_nll": mix_targets({d: v["nll"] for d, v in domains.items()})}


def mix_targets(domains: Mapping[str, float]) -> dict[str, float]:
    return {str(q): (1 - q) * domains["text"] + q * domains["code"] for q in TARGETS}


def choose_actions(scores: Mapping[str, Mapping[str, float]]) -> dict:
    return {
        str(q): {
            "predicted_delta_nll": {
                action: mix_targets(scores[action])[str(q)] for action in ACTIONS
            },
            "chosen": min(ACTIONS, key=lambda action: mix_targets(scores[action])[str(q)]),
        }
        for q in TARGETS
    }


class Trace:
    def __init__(self, emit: Emit, device: torch.device) -> None:
        self.emit = emit
        self.device = device
        self.totals = dict.fromkeys(("load", "probe", "train", "match", "score"), 0.0)
        self.training_tokens = 0
        self.scored_steps: dict[str, int] = defaultdict(int)
        self.score_tokens = 0
        self.probe_tokens = 0

    @contextmanager
    def timed(self, phase: str, **fields) -> Iterator[None]:
        def now() -> float:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return time.perf_counter()

        self.emit({"kind": "phase_start", "phase": phase, **fields})
        start = now()
        failure = {}
        try:
            yield
        except BaseException as exc:
            failure["phase_error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            seconds = now() - start
            self.totals[phase] += seconds
            self.emit({"kind": "timing", "phase": phase, **fields, "seconds": seconds, **failure})


def check_dense_gradients(runner: Runner, _ctx: StepContext) -> None:
    if any(p.grad is None for p in runner.adapter.params):
        raise RuntimeError("Dense parameter missing a gradient; AdamW decay baseline is undefined")


def step_arm(
    runner: Runner,
    groups: Layers,
    opt: torch.optim.AdamW,
    trace: Trace,
    arm: str,
    step: int,
    reference: Mapping[str, float] | None,
    gradients: Mapping[str, Sequence[Tensor]] | None = None,
) -> tuple[dict, StepResult]:
    with trace.timed("match", arm=arm, step=step, operation="decay_baseline"):
        before, decayed = decay_baseline(runner)
    with trace.timed("train", arm=arm, step=step):
        train = runner.train_step()
        trace.training_tokens += train.n_tokens
        if not train.accepted:
            trace.emit(
                {
                    "kind": "rejected",
                    "arm": arm,
                    "step": step,
                    "reason": train.reason,
                    "sample_ids": train.sample_ids,
                    "valid_tokens": train.n_tokens,
                }
            )
            raise RuntimeError(f"{arm} step {step} rejected: {train.reason}")
    with trace.timed("match", arm=arm, step=step, operation="measure_or_match"):
        moves = record_move(groups, before, decayed, reference)
    row = {
        "kind": "step",
        "arm": arm,
        "step": step,
        "absolute_step": runner.clock.successful_steps,
        "adam_step_range": optimizer_steps(opt),
        "committed_main_tokens": runner.clock.committed_main_tokens,
        "sample_ids": train.sample_ids,
        "sample_fingerprint": digest(train.sample_ids),
        "train_valid_tokens": train.n_tokens,
        "train_domain_tokens": dict(zip(DOMAINS, train.domain_tokens, strict=True)),
        "train_domain_nll": dict(zip(DOMAINS, train.domain_mean_nll, strict=True)),
        "lr": train.lr,
        "grad_norm": train.grad_norm,
        "clip_coef": train.clip_coef,
        "runner_times_s": train.times,
        "layers": moves,
    }
    if gradients is not None:
        with trace.timed("probe", arm=arm, step=step, operation="candidate_projection"):
            delta = [p.detach() - before[p] for p in runner.adapter.params]
            row["probe_domain_delta_nll"] = {d: vector_dot(g, delta) for d, g in gradients.items()}
    trace.emit(row)
    return row, train


def run_branches(
    runner: Runner,
    spec: RunSpec,
    trace: Trace,
    steps: int,
    freeze: Callable[[dict], None],
    scorer_factory: Callable[[dict[str, set[str]]], DevScorer],
) -> None:
    opt = inherited_adamw(runner)
    groups = layer_groups(runner.adapter)
    runner.add_post_backward_hook(check_dense_gradients)
    start_switch(runner)
    trace.emit(
        {
            "kind": "switch",
            "code_weight_before": WEIGHTS_BEFORE[1],
            "code_weight_after": WEIGHTS_AFTER[1],
            "first_absolute_step": runner.clock.successful_steps + 1,
            "parent_paired_state": paired_state(runner),
            "lr": LR,
            "adam_step_range": optimizer_steps(opt),
            "layer_groups": {key: [name for name, _ in members] for key, members in groups.items()},
            "tied_aliases": runner.adapter.shared_map(),
        }
    )
    with trace.timed("load", operation="parent_snapshot"):
        parent = runner._snapshot()
    with trace.timed("probe", operation="current_batch"):
        arrived = runner.source.peek_global_batch()
        gradients, probe = probe_current(runner, arrived)
        probe_groups = {}
        for name, row in probe.items():
            dataset = dataset_for(spec, name, "train")
            indices = [decode_sample_id(i)[3] for i in row["sample_ids"]]
            probe_groups[name], meta = group_inventory(dataset, indices)
            row.update(meta)
            trace.probe_tokens += row["valid_tokens"]
        trace.emit({"kind": "probe", "domains": probe, "arrived_sample_ids": arrived})

    def begin(mode: str, action: str) -> str:
        arm = f"{mode}.{action}"
        with trace.timed("load", arm=arm, operation="clone_parent"):
            runner._restore(parent)
            scale_inherited_m(opt, ACTIONS[action])
        trace.emit(
            {
                "kind": "fork",
                "arm": arm,
                "initial_m_multiplier": ACTIONS[action],
                "adam_step_range": optimizer_steps(opt),
                "paired_state": paired_state(runner),
            }
        )
        return arm

    refs, paired = {}, {}
    counters = parent["clock"]["successful_steps"]

    def update(arm: str, step: int, mode: str, action: str, first: bool = False) -> dict:
        row, train = step_arm(
            runner,
            groups,
            opt,
            trace,
            arm,
            step,
            refs[step] if mode == "equal_length" else None,
            gradients if first else None,
        )
        state = paired_state(runner)
        state["sample_ids"] = train.sample_ids
        if train.lr != LR or row["adam_step_range"] != [counters + step] * 2:
            raise RuntimeError(f"{arm} step {step} has an incorrect Adam clock or learning rate")
        if (mode, action) == ("ordinary", "retain"):
            refs[step] = {key: v["adaptive_applied_norm"] for key, v in row["layers"].items()}
            paired[step] = state
        if state != paired[step] or (step == 1 and train.sample_ids != arrived):
            raise RuntimeError(f"{arm} step {step} diverged from the paired stream")
        return row

    saved, projections = {}, {}
    # Each candidate's first update counts as its committed step. Save it before any dev access.
    for action in ACTIONS:
        arm = begin("ordinary", action)
        row = update(arm, 1, "ordinary", action, first=True)
        projections[action] = row["probe_domain_delta_nll"]
        with trace.timed("load", arm=arm, operation="snapshot_first_step"):
            saved[action] = runner._snapshot()
    gradients.clear()
    decision = {
        "kind": "decision",
        "probe": probe,
        "arrived_sample_ids": arrived,
        "domain_predicted_delta_nll": projections,
        "targets": choose_actions(projections),
    }
    freeze(decision)
    trace.emit(decision)

    with trace.timed("score", operation="open_dev"):
        evaluate = scorer_factory(probe_groups)
    trace.emit({"kind": "dev_inventory", "domains": evaluate.inventory})

    def score(arm: str, step: int) -> None:
        state = paired_state(runner)
        with trace.timed("score", arm=arm, step=step, operation="dual_dev"):
            values = evaluate(runner)
        if paired_state(runner) != state:
            raise RuntimeError(f"{arm} step {step} scoring advanced paired state")
        trace.score_tokens += sum(v["valid_tokens"] for v in values["domains"].values())
        trace.scored_steps[arm] += 1
        trace.emit({"kind": "score", "arm": arm, "step": step, **values})

    for mode in MODES:
        for action in ACTIONS:
            if mode == "ordinary":
                arm = f"{mode}.{action}"
                with trace.timed("load", arm=arm, operation="restore_first_step"):
                    runner._restore(saved.pop(action))
                score(arm, 1)
                start = 2
            else:
                arm = begin(mode, action)
                start = 1
            for step in range(start, steps + 1):
                update(arm, step, mode, action)
                score(arm, step)


def write_json(path: Path, row: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def validate_parent(manifest: dict, mode: str) -> RunSpec:
    _, step, state_digest = PARENTS[mode]
    spec = RunSpec.from_dict(manifest["runspec"])
    clock = manifest["clock"]
    if (
        spec.digest() != load_runspec(R4).digest()
        or manifest["state_digest"] != state_digest
        or manifest["world_size"] != 1
        or spec.data.domain_loss_weights != WEIGHTS_BEFORE
        or spec.optimizer.lr != LR
        or clock["successful_steps"] != step
        or clock["committed_main_tokens"] != step * BATCH_TOKENS
    ):
        raise ValueError(f"{mode} requires its recorded v2 Dense42M R4 parent at step {step}")
    return spec


def launch(parent: Path, out: Path, mode: str, steps: int) -> None:
    started = time.perf_counter()
    device = torch.device("cuda:0")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "trace.jsonl").open("x", buffering=1) as log:

        def emit(row: dict) -> None:
            print(json.dumps(row, allow_nan=False), file=log, flush=True)

        trace = Trace(emit, device)
        report = {
            "mode": mode,
            "requested_steps_per_arm": steps,
            "main_window_steps": WINDOW,
            "parent_result": PARENTS[mode][0],
            "parent": str(parent.resolve()),
            "status": "failed",
            "main_window": "partial",
        }
        emit({"kind": "start", **report})
        try:
            with trace.timed("load", operation="restore_checkpoint"):
                if torch.cuda.device_count() != 1:
                    raise RuntimeError("expose exactly one CUDA device")
                torch.cuda.set_device(device)
                gpu = torch.cuda.get_device_name(device)
                if mode == "smoke-l4" and gpu != "NVIDIA L4":
                    raise RuntimeError(f"smoke-l4 requires NVIDIA L4, found {gpu}")
                manifest = read_manifest(parent)
                spec = validate_parent(manifest, mode)
                env = DistEnv(device=device)
                runner = make_runner(spec, env)
                restored = load_checkpoint(runner, parent, expected_runspec_digest=spec.digest())
                provenance = collect_provenance()
                report.update(
                    gpu=gpu,
                    parent_manifest_digest=file_digest(parent / "manifest.json"),
                    parent_state_digest=manifest["state_digest"],
                    data_fingerprint=manifest["data_fingerprint"],
                    manifest_fingerprint=runner.source.state_dict()["components"][0][
                        "manifest_fingerprint"
                    ],
                    lock_digest=file_digest(Path("uv.lock")),
                    torch_version=torch.__version__,
                    code=provenance["code"],
                    restored=restored,
                )
                emit({"kind": "loaded", **report})
            run_branches(
                runner,
                spec,
                trace,
                steps,
                lambda row: write_json(out / "decision.json", row),
                lambda groups: DevScorer(spec, groups, mode == "smoke-l4"),
            )
            if trace.training_tokens != len(MODES) * len(ACTIONS) * steps * BATCH_TOKENS:
                raise RuntimeError("training-token total does not match the requested paired steps")
            if len(trace.scored_steps) != len(MODES) * len(ACTIONS) or set(
                trace.scored_steps.values()
            ) != {steps}:
                raise RuntimeError("some requested steps lack dev scoring")
            report["status"] = "complete"
            if steps == WINDOW:
                report["main_window"] = "complete"
        except BaseException as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            report.update(
                scored_steps=dict(trace.scored_steps),
                train_valid_tokens=trace.training_tokens,
                dev_valid_tokens=trace.score_tokens,
                probe_valid_tokens=trace.probe_tokens,
                times_s={**trace.totals, "wall": time.perf_counter() - started},
            )
            if torch.cuda.is_initialized():
                report["peaks_bytes"] = cuda_peaks(device)
            write_json(out / "result.json", report)
            emit({"kind": "end", **report})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(PARENTS), required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    smoke = args.mode == "smoke-l4"
    steps = args.steps if args.steps is not None else 1 if smoke else WINDOW
    if not 1 <= steps <= (1 if smoke else WINDOW):
        parser.error("smoke-l4 requires one step; formal-timing allows one to 32 steps")

    def terminate(_signum, _frame) -> None:
        raise TimeoutError("timing process received SIGTERM")

    signal.signal(signal.SIGTERM, terminate)
    launch(args.parent, args.out, args.mode, steps)


if __name__ == "__main__":
    main()
