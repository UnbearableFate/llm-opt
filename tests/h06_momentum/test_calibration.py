import json
import math
import random
import subprocess
import sys

import pytest
import torch

from physopt.experiments import h06_momentum as calibration

# The scalar reference has its own fixture and uses no project optimizer, Torch, or
# calibration helpers. Each coordinate carries (parameter, first moment, second moment).
START = [[0.21, -0.34], [0.37, 0.16, -0.24]]
TEXT = [[2, 1], [1, 0.5, -0.25]]
OPPOSITE = [[-2, 1], [-1, -0.5, 0.25]]
FIXTURES = {
    "aligned": (0.1, 0.9, [[1, 0.5], [2, 1, -0.5]], ("retain", "retain")),
    "text_to_code": (0.1, 0.9, OPPOSITE, ("retain", "reset")),
    "code_to_text": (0.9, 0.1, OPPOSITE, ("reset", "retain")),
    "constant": (0.5, 0.5, OPPOSITE, ("retain", "retain")),
}
MULTIPLIERS = {"retain": 1, "half": 0.5, "reset": 0}


def close(actual, expected):
    assert actual == pytest.approx(expected, abs=3e-13, rel=3e-13)


def advance(old, gradient, count, anchor=None):
    moments, decay, proposal = [], [], []
    for layer, grad in zip(old, gradient, strict=True):
        layer_moments, layer_decay, layer_proposal = [], [], []
        for (x, m, v), g in zip(layer, grad, strict=True):
            m = 0.9 * m + 0.1 * g
            v = 0.99 * v + 0.01 * g**2
            m_hat = m / (1 - 0.9**count)
            v_hat = v / (1 - 0.99**count)
            layer_moments.append((m, v))
            layer_decay.append(-0.025 * 0.2 * x)
            layer_proposal.append(-0.025 * m_hat / (math.sqrt(v_hat) + 1e-8))
        moments.append(layer_moments)
        decay.append(layer_decay)
        proposal.append(layer_proposal)
    applied = proposal
    if anchor is not None:
        applied = []
        for direction, target in zip(proposal, anchor, strict=True):
            source_norm = math.sqrt(sum(vec**2 for vec in direction))
            target_norm = math.sqrt(sum(vec**2 for vec in target))
            ratio = target_norm / source_norm if source_norm else 0
            applied.append([ratio * vec for vec in direction])
    new = [
        [
            (x + wd + adaptive, m, v)
            for (x, _, _), (m, v), wd, adaptive in zip(layer, mv, d, a, strict=True)
        ]
        for layer, mv, d, a in zip(old, moments, decay, applied, strict=True)
    ]
    return new, decay, proposal, applied


def check_state(row, state, count):
    for index, layer in enumerate(state):
        for coordinate, key in enumerate(("theta", "m", "v")):
            close(row[key][index], [item[coordinate] for item in layer])
    assert row["count"] == [count, count]


def check_update(row, old, new, decay, proposal, applied, count):
    check_state(row, new, count)
    for index, layer in enumerate(old):
        theta = [item[0] for item in layer]
        close(row["theta_before"][index], theta)
        close(row["delta"][index], [x[0] - y for x, y in zip(new[index], theta, strict=True)])
        close(row["decay"][index], decay[index])
        close(row["adaptive_proposal"][index], proposal[index])
        close(row["adaptive_applied"][index], applied[index])
    close(row["adaptive_proposal_norm"], [math.dist(vec, [0] * len(vec)) for vec in proposal])
    close(row["adaptive_applied_norm"], [math.dist(vec, [0] * len(vec)) for vec in applied])


def nll_and_derivative(state, direction, scale, offset):
    z = offset + sum(
        scale * vec * point[0]
        for layer, feature in zip(state, direction, strict=True)
        for point, vec in zip(layer, feature, strict=True)
    )
    return math.log1p(math.exp(z)), 1 / (1 + math.exp(-z))


def score(state, code):
    text = nll_and_derivative(state, TEXT, 1.25, 0.17)[0]
    code_nll = nll_and_derivative(state, code, 1.25, 0.17)[0]
    return {
        "text": text,
        "code": code_nll,
        "q0.1": 0.9 * text + 0.1 * code_nll,
        "q0.9": 0.1 * text + 0.9 * code_nll,
    }


def check_examples(examples, code, split, scale, offset):
    for domain, direction in {"text": TEXT, "code": code}.items():
        assert examples[domain]["id"] == f"{split}/{domain}"
        close(examples[domain]["offset"], offset)
        for actual, layer in zip(examples[domain]["features"], direction, strict=True):
            close(actual, [scale * vec for vec in layer])


def check_decision(row, state, code, old, expected, first_gradient):
    check_examples(row["probe"], code, "probe", 0.75, -0.12)
    gradients = {}
    for domain, direction in {"text": TEXT, "code": code}.items():
        _, derivative = nll_and_derivative(state, direction, 0.75, -0.12)
        gradients[domain] = [[0.75 * derivative * vec for vec in layer] for layer in direction]
        for actual, gradient in zip(row["probe_gradient"][domain], gradients[domain], strict=True):
            close(actual, gradient)
    expected_scores = {0.1: {}, 0.9: {}}
    for action, start in old.items():
        new, *_ = advance(start, first_gradient, 9)
        for i, (after, before) in enumerate(zip(new, state, strict=True)):
            delta = [y[0] - x[0] for y, x in zip(after, before, strict=True)]
            close(row["moves"][action][i], delta)
        for q, scores in expected_scores.items():
            scores[action] = sum(
                ((1 - q) * t + q * c) * (y[0] - x[0])
                for texts, codes, before, after in zip(
                    gradients["text"], gradients["code"], state, new, strict=True
                )
                for t, c, x, y in zip(texts, codes, before, after, strict=True)
            )
    for (q, scores), choice in zip(expected_scores.items(), expected, strict=True):
        target = row["targets"][str(q)]
        close(target["scores"], scores)
        assert target["chosen"] == min(scores, key=scores.__getitem__) == choice


def gradient_from_trace(train, sample_id, p, code, rng):
    assert train["id"] == sample_id
    assert train["p"] == p
    draws = [rng.uniform(0.9, 1.1) for _ in START]
    assert train["draws"] == draws
    gradient = [
        [draw * ((1 - p) * a + p * b) for a, b in zip(text, domain, strict=True)]
        for draw, text, domain in zip(draws, TEXT, code, strict=True)
    ]
    for actual, expected in zip(train["gradient"], gradient, strict=True):
        close(actual, expected)
    return gradient


@pytest.fixture(scope="module")
def raw_trace(tmp_path_factory):
    directory = tmp_path_factory.mktemp("calibration")
    command = [sys.executable, "-m", "physopt.experiments.h06_momentum", "--seed", "86", "--out"]
    first, second = directory / "first.jsonl", directory / "second.jsonl"
    for file in (first, second):
        subprocess.run([*command, str(file)], check=True)
    assert first.read_bytes() == second.read_bytes()

    return first


@pytest.fixture(scope="module")
def trace(raw_trace):
    return read_trace(raw_trace, 86)


def test_formal_report_on_engineering_seed(raw_trace, tmp_path):
    command = [sys.executable, "research/work/T-0087/check_trace.py", "--seed", "86"]
    result = subprocess.run([*command, str(raw_trace)], capture_output=True, text=True, check=True)
    summary = json.loads(result.stdout)
    assert summary["pass"] and summary["scalar_reference_passed"]
    assert summary["seed"] == 86 and set(summary["cases"]) == set(FIXTURES)
    corrupted = tmp_path / "corrupted.jsonl"
    rows = [json.loads(line) for line in raw_trace.read_text().splitlines()]
    row = next(r for r in rows if r["kind"] == "step")
    row["arms"]["equal_length"]["reset"]["v"][0][0] += 0.01
    corrupted.write_text("".join(json.dumps(r) + "\n" for r in rows))
    failed = subprocess.run([*command, str(corrupted)], capture_output=True, text=True)
    assert failed.returncode and "AssertionError" in failed.stderr



def read_trace(path, seed):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    header, *body, trailer = rows
    assert header["kind"] == "header"
    assert header["schema"] == "h06-momentum-cpu-v1"
    assert header["seed"] == seed and header["device"] == "cpu" and header["dtype"] == "float64"
    assert header["actions"] == MULTIPLIERS and header["targets"] == [0.1, 0.9]
    assert header["window"] == 32 and header["initial_theta"] == START
    assert trailer == {"kind": "complete", "pairs": 4}
    assert len(body) == 36 * 4
    assert header["optimizer_config"] == {
        "lr": 0.025, "betas": [0.9, 0.99], "eps": 1e-8, "weight_decay": 0.2
    }
    return body


@pytest.mark.parametrize("case", FIXTURES)
def test_scalar_reference_and_output_contract(trace, case):
    check_scalar_pair(trace, case, 86)
    summary = next(row for row in trace if row["pair"] == f"{case}/86" and row["kind"] == "summary")
    for contrast in summary["retain_minus_reset"].values():
        if case == "text_to_code":
            assert contrast["q0.1"] < -0.1 and contrast["q0.9"] > 0.001
        elif case == "code_to_text":
            assert contrast["q0.1"] > 0.1 and contrast["q0.9"] < -0.05


def check_scalar_pair(trace, case, seed):
    p_before, p_after, code, expected = FIXTURES[case]
    fork, decision, scoring, *steps, summary = [row for row in trace if row["pair"] == f"{case}/{seed}"]
    assert [row["kind"] for row in (fork, decision, scoring, *steps, summary)] == [
        "fork",
        "decision",
        "scoring_split",
        *["step"] * 32,
        "summary",
    ]
    assert decision["train"] == steps[0]["train"]
    check_examples(scoring["examples"], code, "score", 1.25, 0.17)

    rng = random.Random(seed)
    parent = [[(x, 0.0, 0.0) for x in layer] for layer in START]
    assert len(fork["prefix"]) == 8
    for count, row in enumerate(fork["prefix"], 1):
        g = gradient_from_trace(row["train"], f"prefix/{count}", p_before, code, rng)
        new, decay, proposal, applied = advance(parent, g, count)
        check_update(row, parent, new, decay, proposal, applied, count)
        parent = new
    check_state(fork["parent"], parent, 8)

    forks = {
        action: [[(x, factor * m, v) for x, m, v in layer] for layer in parent]
        for action, factor in MULTIPLIERS.items()
    }
    states = {"ordinary": dict(forks), "equal_length": dict(forks)}
    losses = {mode: {action: [] for action in MULTIPLIERS} for mode in states}
    for mode, actions in states.items():
        for action, old in actions.items():
            check_state(fork["arms"][mode][action], old, 8)

    for step, row in enumerate(steps, 1):
        assert row["step"] == step
        gradient = gradient_from_trace(row["train"], f"continuation/{step}", p_after, code, rng)
        if step == 1:
            check_decision(decision, parent, code, forks, expected, gradient)
        anchor = advance(states["ordinary"]["retain"], gradient, step + 8)[2]
        for mode, actions in states.items():
            for action, old in actions.items():
                ref = anchor if mode == "equal_length" else None
                new, decay, proposal, applied = advance(old, gradient, step + 8, ref)
                observed = row["arms"][mode][action]
                check_update(observed, old, new, decay, proposal, applied, step + 8)
                if ref is None:
                    assert observed["match"] is None
                else:
                    assert observed["match"] == [
                        "matched" if any(vec) else "both_zero" for vec in ref
                    ]
                    close(
                        observed["adaptive_applied_norm"],
                        row["arms"]["ordinary"]["retain"]["adaptive_applied_norm"],
                    )
                nll = score(new, code)
                close(observed["nll"], nll)
                losses[mode][action].append(nll)
                actions[action] = new

        if case in ("aligned", "constant"):
            length_matched = row["arms"]["equal_length"]
            for action in ("half", "reset"):
                close(length_matched[action]["nll"], length_matched["retain"]["nll"])
                for actual, expected_theta in zip(
                    length_matched[action]["theta"], length_matched["retain"]["theta"], strict=True
                ):
                    close(actual, expected_theta)

    assert summary["steps"] == 32
    expected_means = {}
    for mode, actions in losses.items():
        expected_means[mode] = {}
        for action, rows in actions.items():
            means = {key: sum(row[key] for row in rows) / 32 for key in rows[0]}
            expected_means[mode][action] = means
            close(summary["means"][mode][action], means)
        means = expected_means[mode]
        contrast = {key: val - means["reset"][key] for key, val in means["retain"].items()}
        close(summary["retain_minus_reset"][mode], contrast)
        if case in ("aligned", "constant") and mode == "equal_length":
            close(contrast, dict.fromkeys(contrast, 0.0))

    if case in ("text_to_code", "code_to_text"):
        first_arms = steps[0]["arms"]["equal_length"]
        a, b = first_arms["retain"]["adaptive_applied"][0]
        c, d = first_arms["reset"]["adaptive_applied"][0]
        assert abs(a * d - b * c) > 1e-4  # A true angular difference in one layer.


def test_probe_isolation_from_future_and_scoring():
    code = calibration.tensors(calibration.OPPOSING_CODE)

    def paired_run(*, alter_future=False, alter_scoring=False, alter_probe=False):
        emitted = []
        rng = random.Random(86)
        prefix = calibration.training_stream(0.1, code, rng, "prefix", 8)

        def continuation():
            yield next(calibration.training_stream(0.9, code, rng, "first", 1))
            assert emitted[1]["kind"] == "decision"
            yield from calibration.training_stream(
                0.4 if alter_future else 0.9, code, rng, "future", 31
            )

        def score_data():
            assert [row["kind"] for row in emitted] == ["fork", "decision"]
            samples = calibration.domain_examples(code, "score")
            if alter_scoring:
                samples["code"] = calibration.Example("score/shifted", samples["code"].features, 2)
            return samples

        probe = calibration.domain_examples(code, "probe")
        if alter_probe:
            probe = {"text": probe["code"], "code": probe["text"]}
        calibration.run_pair("trial", prefix, continuation(), probe, score_data, emitted.append)
        return emitted

    base = paired_run()
    future, scoring = paired_run(alter_future=True), paired_run(alter_scoring=True)
    assert base[1] == future[1] == scoring[1]
    assert base[3] == future[3]  # The same first training and scoring samples.
    assert base[4]["train"]["gradient"] != future[4]["train"]["gradient"]
    assert (
        base[3]["arms"]["ordinary"]["retain"]["theta"]
        == (scoring[3]["arms"]["ordinary"]["retain"]["theta"])
    )
    assert (
        base[3]["arms"]["ordinary"]["retain"]["nll"]
        != (scoring[3]["arms"]["ordinary"]["retain"]["nll"])
    )
    swapped = paired_run(alter_probe=True)
    for q, other in (("0.1", "0.9"), ("0.9", "0.1")):
        assert swapped[1]["targets"][q]["chosen"] == base[1]["targets"][other]["chosen"]
    assert swapped[2:] == base[2:]


@pytest.mark.parametrize(
    "direction,reference,expected,status",
    [
        ([0, 0], [3, 4], [0, 0], "zero_source"),
        ([3, 4], [0, 0], [0, 0], "zero_target"),
        ([0, 0], [0, 0], [0, 0], "both_zero"),
        ([3e-200, 4e-200], [5, 0], [3, 4], "matched"),
    ],
)
def test_zero_and_tiny_norms(direction, reference, expected, status):
    vector, observed = calibration.match_length(
        torch.tensor(direction, dtype=torch.float64), torch.tensor(reference, dtype=torch.float64)
    )
    close(vector.tolist(), expected)
    assert observed == status
