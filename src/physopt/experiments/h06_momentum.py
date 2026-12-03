"""Deterministic CPU known-answer calibration for DOC-0154 section A."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch.nn.functional import softplus

from physopt.optim.registry import ADAMW, construct

ADAMW_CONFIG = {"lr": 0.025, "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 0.2}
ACTIONS = {"retain": 1.0, "half": 0.5, "reset": 0.0}
TARGETS = (0.1, 0.9)
PREFIX_STEPS = 8
WINDOW = 32
INITIAL = ((0.21, -0.34), (0.37, 0.16, -0.24))
TEXT = ((2.0, 1.0), (1.0, 0.5, -0.25))
OPPOSING_CODE = ((-2.0, 1.0), (-1.0, -0.5, 0.25))
ALIGNED_CODE = ((1.0, 0.5), (2.0, 1.0, -0.5))
CASES = {
    "aligned": (0.1, 0.9, ALIGNED_CODE),
    "text_to_code": (0.1, 0.9, OPPOSING_CODE),
    "code_to_text": (0.9, 0.1, OPPOSING_CODE),
    "constant": (0.5, 0.5, OPPOSING_CODE),
}
Layers = tuple[torch.Tensor, ...]
Emit = Callable[[dict], None]


def tensors(values: tuple[tuple[float, ...], ...]) -> Layers:
    return tuple(torch.tensor(layer, dtype=torch.float64, device="cpu") for layer in values)


def values(layers: Layers) -> list[list[float]]:
    return [layer.tolist() for layer in layers]


def norm(layer: torch.Tensor) -> float:
    return math.hypot(*layer.tolist())


def match_length(direction: torch.Tensor, reference: torch.Tensor) -> tuple[torch.Tensor, str]:
    source, target = norm(direction), norm(reference)
    if target == 0.0:
        return torch.zeros_like(direction), "both_zero" if source == 0.0 else "zero_target"
    if source == 0.0:
        return torch.zeros_like(direction), "zero_source"
    return (direction / source) * target, "matched"


@dataclass(frozen=True)
class TrainSample:
    sample_id: str
    p: float
    draws: tuple[float, ...]
    gradient: Layers

    def row(self) -> dict:
        return {
            "id": self.sample_id,
            "p": self.p,
            "draws": self.draws,
            "gradient": values(self.gradient),
        }


def training_stream(
    p: float, code: Layers, rng: random.Random, split: str, count: int
) -> Iterator[TrainSample]:
    base = tuple((1 - p) * t + p * c for t, c in zip(tensors(TEXT), code, strict=True))
    for index in range(1, count + 1):
        draws = tuple(rng.uniform(0.9, 1.1) for _ in base)
        gradient = tuple(draw * layer for draw, layer in zip(draws, base, strict=True))
        yield TrainSample(f"{split}/{index}", p, draws, gradient)


@dataclass(frozen=True)
class Example:
    sample_id: str
    features: Layers
    offset: float

    def nll(self, theta: Layers) -> torch.Tensor:
        logit = self.offset + sum(
            torch.dot(weights, features)
            for weights, features in zip(theta, self.features, strict=True)
        )
        return softplus(logit)  # Bernoulli negative log likelihood for label zero.

    def row(self) -> dict:
        return {"id": self.sample_id, "features": values(self.features), "offset": self.offset}


def domain_examples(code: Layers, split: str) -> dict[str, Example]:
    scale, offset = {"probe": (0.75, -0.12), "score": (1.25, 0.17)}[split]
    return {
        name: Example(f"{split}/{name}", tuple(scale * v for v in direction), offset)
        for name, direction in (("text", tensors(TEXT)), ("code", code))
    }


@dataclass(frozen=True)
class Move:
    before: Layers
    delta: Layers
    decay: Layers
    adaptive_proposal: Layers
    adaptive_applied: Layers
    match: list[str] | None

    def row(self) -> dict:
        return {
            "theta_before": values(self.before),
            "delta": values(self.delta),
            "decay": values(self.decay),
            "adaptive_proposal": values(self.adaptive_proposal),
            "adaptive_applied": values(self.adaptive_applied),
            "adaptive_proposal_norm": [norm(layer) for layer in self.adaptive_proposal],
            "adaptive_applied_norm": [norm(layer) for layer in self.adaptive_applied],
            "match": self.match,
        }


class Branch:
    def __init__(self, theta: Layers) -> None:
        self.theta = tuple(layer.clone() for layer in theta)
        self.optimizer = construct(ADAMW, [{"params": self.theta}], ADAMW_CONFIG)

    def fork(self, multiplier: float) -> Branch:
        arm = Branch(self.theta)
        arm.optimizer.load_state_dict(copy.deepcopy(self.optimizer.state_dict()))
        for layer in arm.theta:
            arm.optimizer.state[layer]["exp_avg"].mul_(multiplier)
        return arm

    def state(self) -> dict:
        state = [self.optimizer.state[layer] for layer in self.theta]
        return {
            "theta": values(self.theta),
            "m": [item["exp_avg"].tolist() for item in state],
            "v": [item["exp_avg_sq"].tolist() for item in state],
            "count": [int(item["step"].item()) for item in state],
        }

    @torch.no_grad()
    def step(self, train: TrainSample, reference: Layers | None = None) -> Move:
        before = tuple(layer.clone() for layer in self.theta)
        group = self.optimizer.param_groups[0]
        decayed = tuple(layer * (1 - group["lr"] * group["weight_decay"]) for layer in before)
        for layer, grad in zip(self.theta, train.gradient, strict=True):
            layer.grad = grad
        self.optimizer.step()

        proposal = tuple(layer - base for layer, base in zip(self.theta, decayed, strict=True))
        match = None
        if reference is not None:
            match = []
            for layer, base, vec, ref in zip(self.theta, decayed, proposal, reference, strict=True):
                applied, status = match_length(vec, ref)
                layer.copy_(base + applied)
                match.append(status)

        return Move(
            before=before,
            delta=tuple(layer - old for layer, old in zip(self.theta, before, strict=True)),
            decay=tuple(base - old for base, old in zip(decayed, before, strict=True)),
            adaptive_proposal=proposal,
            adaptive_applied=tuple(
                layer - base for layer, base in zip(self.theta, decayed, strict=True)
            ),
            match=match,
        )


def decision(theta: Layers, probe: dict[str, Example], moves: dict[str, Move]) -> dict:
    params = tuple(layer.detach().clone().requires_grad_() for layer in theta)
    gradients = {
        domain: torch.autograd.grad(example.nll(params), params)
        for domain, example in probe.items()
    }

    targets = {}
    for q in TARGETS:
        combined = tuple(
            (1 - q) * t + q * c for t, c in zip(gradients["text"], gradients["code"], strict=True)
        )
        scores = {
            action: sum(
                torch.dot(g, d).item() for g, d in zip(combined, moves[action].delta, strict=True)
            )
            for action in ACTIONS
        }
        targets[str(q)] = {"scores": scores, "chosen": min(scores, key=scores.__getitem__)}

    return {
        "probe": {domain: example.row() for domain, example in probe.items()},
        "probe_gradient": {domain: values(gradient) for domain, gradient in gradients.items()},
        "moves": {action: values(moves[action].delta) for action in ACTIONS},
        "targets": targets,
    }


def score_losses(theta: Layers, score: dict[str, Example]) -> dict[str, float]:
    out = {domain: example.nll(theta).item() for domain, example in score.items()}
    out.update({f"q{q}": (1 - q) * out["text"] + q * out["code"] for q in TARGETS})
    return out


def run_pair(
    pair: str,
    prefix: Iterator[TrainSample],
    continuation: Iterator[TrainSample],
    probe: dict[str, Example],
    score_data: Callable[[], dict[str, Example]],
    emit: Emit,
) -> None:
    parent = Branch(tensors(INITIAL))
    history = []
    for train in prefix:
        move = parent.step(train)
        history.append({"train": train.row(), **move.row(), **parent.state()})

    arms = {
        mode: {action: parent.fork(multiplier) for action, multiplier in ACTIONS.items()}
        for mode in ("ordinary", "equal_length")
    }
    emit(
        {
            "kind": "fork",
            "pair": pair,
            "prefix": history,
            "parent": parent.state(),
            "arms": {
                mode: {action: branch.state() for action, branch in branches.items()}
                for mode, branches in arms.items()
            },
        }
    )

    first = next(continuation)
    ordinary = {action: branch.step(first) for action, branch in arms["ordinary"].items()}
    emit(
        {
            "kind": "decision",
            "pair": pair,
            "train": first.row(),
            **decision(parent.theta, probe, ordinary),
        }
    )

    # The caller opens the scoring split only after the decision record is emitted.
    score = score_data()
    emit(
        {
            "kind": "scoring_split",
            "pair": pair,
            "examples": {domain: example.row() for domain, example in score.items()},
        }
    )

    traces = {mode: {action: [] for action in ACTIONS} for mode in arms}
    for step in range(1, WINDOW + 1):
        train = first if step == 1 else next(continuation)
        if step > 1:
            ordinary = {action: branch.step(train) for action, branch in arms["ordinary"].items()}
        reference = ordinary["retain"].adaptive_proposal
        matched = {
            action: branch.step(train, reference) for action, branch in arms["equal_length"].items()
        }
        rows = {}
        for mode, moves in (("ordinary", ordinary), ("equal_length", matched)):
            rows[mode] = {}
            for action, move in moves.items():
                branch = arms[mode][action]
                losses = score_losses(branch.theta, score)
                traces[mode][action].append(losses)
                rows[mode][action] = {**move.row(), **branch.state(), "nll": losses}
        emit({"kind": "step", "pair": pair, "step": step, "train": train.row(), "arms": rows})

    means = {
        mode: {
            action: {key: math.fsum(row[key] for row in rows) / WINDOW for key in rows[0]}
            for action, rows in actions.items()
        }
        for mode, actions in traces.items()
    }
    contrasts = {
        mode: {key: value - actions["reset"][key] for key, value in actions["retain"].items()}
        for mode, actions in means.items()
    }
    emit(
        {
            "kind": "summary",
            "pair": pair,
            "steps": WINDOW,
            "means": means,
            "retain_minus_reset": contrasts,
        }
    )


def execute(seed: int, emit: Emit) -> None:
    emit(
        {
            "kind": "header",
            "schema": "h06-momentum-cpu-v1",
            "seed": seed,
            "dtype": "float64",
            "device": "cpu",
            "optimizer": ADAMW,
            "optimizer_config": ADAMW_CONFIG,
            "window": WINDOW,
            "actions": ACTIONS,
            "targets": TARGETS,
            "initial_theta": INITIAL,
            "layers": ["layer_1", "layer_2"],
        }
    )
    for case, (p_before, p_after, code_values) in CASES.items():
        code = tensors(code_values)
        rng = random.Random(seed)
        run_pair(
            f"{case}/{seed}",
            training_stream(p_before, code, rng, "prefix", PREFIX_STEPS),
            training_stream(p_after, code, rng, "continuation", WINDOW),
            domain_examples(code, "probe"),
            partial(domain_examples, code, "score"),
            emit,
        )
    emit({"kind": "complete", "pairs": len(CASES)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new JSONL output file")
    parser.add_argument("--seed", type=int, default=86)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with args.out.open("x", encoding="utf-8", newline="\n") as output:

        def emit(row: dict) -> None:
            print(json.dumps(row, allow_nan=False, sort_keys=True), file=output, flush=True)

        execute(args.seed, emit)


if __name__ == "__main__":
    main()
