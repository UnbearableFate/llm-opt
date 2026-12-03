"""Grouped fit, tune and independent probe scoring for the CPU action gate."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from math import sqrt
from statistics import NormalDist

import numpy as np

from . import models
from .system import (
    ACTIONS,
    BASE_LOAD,
    BLOCK,
    FULL,
    ISSUE,
    PROBES,
    RESPONSE,
    STRATA,
    WARMUP,
    WHITE_SD,
    Launch,
    State,
    Step,
    System,
    analytic,
    prefix,
    projected,
    reference_response,
    rollout,
    system,
    warm,
    white_gate,
)

FLOOR = 1e-12
Z95 = 1.959963984540054
SPLITS = ("fit", "tune", "score")
STAGES = ("fixture", "development", "confirmation")
CONTROLS = ("full", "fixed", "current", "smoothing", "matched_norm")
CLASSES = (*CONTROLS, "history")
MAX_GROUPS = 1024
MAX_PROBES = 4096
MAX_INSTANCES = 512


@dataclass(frozen=True)
class Instance:
    id: str
    family: str
    setting: str
    seed: int


@dataclass(frozen=True)
class Config:
    stage: str
    instances: tuple[Instance, ...]
    groups: dict[str, int]
    probes: int = 16
    probe_sd: float = 0.1
    gap_tolerance: float = 0.005

    def __post_init__(self) -> None:
        if self.stage not in STAGES or set(self.groups) != set(SPLITS):
            raise ValueError(
                "require a valid stage and exactly the fit, tune and score group counts"
            )
        if any(type(n) is not int or not 2 <= n <= MAX_GROUPS for n in self.groups.values()):
            raise ValueError(f"need 2–{MAX_GROUPS} groups per split")
        if type(self.probes) is not int or not 2 <= self.probes <= MAX_PROBES:
            raise ValueError(f"need 2–{MAX_PROBES} draws per action-probe set")
        if (
            not np.isfinite((self.probe_sd, self.gap_tolerance)).all()
            or min(self.probe_sd, self.gap_tolerance) < 0
        ):
            raise ValueError("probe deviation and gap tolerance must be finite and nonnegative")
        if not 1 <= len(self.instances) <= MAX_INSTANCES:
            raise ValueError(f"need 1–{MAX_INSTANCES} independent systems")
        if len({i.id for i in self.instances}) != len(self.instances):
            raise ValueError("instance IDs must be unique")
        if len({i.seed for i in self.instances}) != len(self.instances):
            raise ValueError("instance seeds must be unique")
        for i in self.instances:
            if not re.fullmatch(rf"{self.stage}-[\w-]+", i.id) or i.setting not in STRATA.get(
                i.family, ()
            ):
                raise ValueError(
                    f"instance ID must begin with {self.stage}- and use a supported setting"
                )
            if type(i.seed) is not int or not 0 <= i.seed < 2**64:
                raise ValueError("instance seeds must be unsigned 64-bit integers")


def config(raw: dict) -> Config:
    return Config(**{**raw, "instances": tuple(Instance(**i) for i in raw["instances"])})


def fixture() -> Config:
    strata = [(family, setting) for family, settings in STRATA.items() for setting in settings]
    instances = tuple(
        Instance(f"fixture-{family}-{setting}", family, setting, 70101 + j)
        for j, (family, setting) in enumerate(strata)
    )
    return Config("fixture", instances, {"fit": 6, "tune": 4, "score": 4}, probes=8)


@dataclass
class Meter:
    counts: Counter = field(default_factory=Counter)

    def add(self, key: str, n: int = 1) -> None:
        self.counts[key] += n


@dataclass(frozen=True)
class Keys:
    stage: str
    instance: Instance

    def rng(self, *key: str) -> np.random.Generator:
        encoded = json.dumps(
            (
                "h07-a-v1",
                self.stage,
                self.instance.seed,
                self.instance.family,
                self.instance.setting,
                *key,
            ),
            separators=(",", ":"),
        )
        entropy = int.from_bytes(
            hashlib.blake2b(encoded.encode(), digest_size=16).digest(), "little"
        )
        return np.random.default_rng(entropy)

    def group(self, split: str, index: int, purpose: str) -> str:
        return f"{self.instance.id}/{split}/{index}/{purpose}"


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values) ** 2)))


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator > FLOOR else None


def _seeded_prefix(plant: System, keys: Keys, group: str, meter: Meter) -> tuple[State, float]:
    rng = keys.rng(group, "prefix")
    theta = (float(rng.uniform(-1.25, 1.25)), float(rng.uniform(-0.3, 0.3)))
    hidden = float(rng.choice((-1, 1)))
    meter.add("prefix_real_steps", WARMUP)
    return warm(plant, theta), hidden


def _launch(
    plant: System, start: State, hidden: float, meter: Meter, probe: str | None = None
) -> Launch:
    meter.add("prefix_real_steps", ISSUE - WARMUP)
    return prefix(plant, start, hidden, probe)


def _draws(keys: Keys, group: str, domain: str, horizon: int) -> np.ndarray:
    return keys.rng(group, domain).choice((-1, 1), size=(horizon, 2))


def _history(launch: Launch) -> list[dict]:
    return [asdict(obs) for obs in launch.history]


@dataclass(frozen=True)
class Pair:
    id: str
    probe: str
    twin: Launch
    perturbed: Launch
    draws: np.ndarray
    repeat_draws: np.ndarray
    target: np.ndarray
    repeat: np.ndarray
    replay: np.ndarray

    def delta(self) -> np.ndarray:
        return self.target[1] - self.target[0]


def response_pairs(plant: System, keys: Keys, split: str, count: int, meter: Meter) -> list[Pair]:
    pairs = []
    for j in range(count):
        for probe in PROBES:
            group = keys.group(split, j, probe)
            start, hidden = _seeded_prefix(plant, keys, group, meter)
            twin = _launch(plant, start, hidden, meter)
            perturb = _launch(plant, start, hidden, meter, probe)
            future = _draws(keys, group, "response", RESPONSE)
            repeat = _draws(keys, group, "response-repeat", RESPONSE)
            target = np.stack([projected(rollout(plant, one, future)) for one in (twin, perturb)])
            second = np.stack([projected(rollout(plant, one, repeat)) for one in (twin, perturb)])
            replay = projected(rollout(plant, twin, future))
            meter.add("response_real_steps", 5 * RESPONSE)
            pairs.append(Pair(group, probe, twin, perturb, future, repeat, target, second, replay))
    return pairs


def _fit_response(fitting: list[Pair], tuning: list[Pair], meter: Meter) -> dict[str, models.Fit]:
    def rows(pairs: list[Pair]):
        windows = tuple(one.history for pair in pairs for one in (pair.twin, pair.perturbed))
        return windows, np.concatenate([pair.target for pair in pairs])

    train, target = rows(fitting)
    tune, tune_target = rows(tuning)
    meter.add("response_candidate_fits", len(models.CORE) * len(models.RIDGES))
    meter.add("response_fit_rows_per_candidate", len(train))
    meter.add("response_tune_rows_per_candidate", len(tune))
    return {
        name: models.fit(name, train, target, tune, tune_target, action=False)
        for name in models.NAMES
    }


def _predicted_pair(fit: models.Fit, pair: Pair) -> np.ndarray:
    return np.stack(
        (fit.model.predict(pair.twin.history), fit.model.predict(pair.perturbed.history))
    )


def _response_rows(
    pairs: list[Pair], fits: dict[str, models.Fit], plant: System, meter: Meter
) -> list[dict]:
    rows = []
    for pair in pairs:
        meter.add("response_model_forecasts", 2 * len(fits))
        meter.add(
            "response_reference_real_steps",
            2 * RESPONSE * (2**RESPONSE if plant.setting == "white" else 1),
        )
        rows.append(
            {
                "id": pair.id,
                "probe": pair.probe,
                "branch_ids": [f"{pair.id}/{branch}" for branch in ("twin", "perturbed")],
                "draw_ids": [f"{pair.id}/{domain}" for domain in ("response", "response-repeat")],
                "histories": [_history(pair.twin), _history(pair.perturbed)],
                "draws": pair.draws,
                "repeat_draws": pair.repeat_draws,
                "targets": pair.target,
                "repeat_targets": pair.repeat,
                "exact_twin_replay": pair.replay,
                "predictions": {name: _predicted_pair(fit, pair) for name, fit in fits.items()},
                "analytic_prediction": np.stack(
                    [reference_response(plant, arm) for arm in (pair.twin, pair.perturbed)]
                ),
            }
        )
    return rows


def _response_metric(rows: list[dict], name: str) -> float:
    return rms(
        [
            np.diff(row["predictions"][name], axis=0)[0] - (row["targets"][1] - row["targets"][0])
            for row in rows
        ]
    )


def response_metrics(fitting: list[Pair], tuning: list[dict], scoring: list[dict]) -> dict:
    output = {}
    for probe in PROBES:
        fit_response = rms([pair.delta() for pair in fitting if pair.probe == probe])
        tune = [row for row in tuning if row["probe"] == probe]
        score = [row for row in scoring if row["probe"] == probe]
        current = min(models.CURRENT, key=lambda name: _response_metric(tune, name))
        control = min(
            (*models.CURRENT, *models.ORDINARY), key=lambda name: _response_metric(tune, name)
        )
        errors = {name: _response_metric(score, name) for name in models.NAMES}
        true = np.stack([row["targets"][1] - row["targets"][0] for row in score])
        conditional = np.stack([np.diff(row["analytic_prediction"], axis=0)[0] for row in score])
        numerical = rms([row["exact_twin_replay"] - row["targets"][0] for row in score])
        noise = rms(
            [np.diff(row["repeat_targets"], axis=0)[0] - y for row, y in zip(score, true)]
        ) / sqrt(2)
        signal = rms(conditional)
        identified = fit_response > FLOOR and signal > max(FLOOR, numerical, noise)
        output[probe] = {
            "fit_pairs": sum(pair.probe == probe for pair in fitting),
            "score_pairs": len(score),
            "fit_response_rms": fit_response,
            "score_response_rms": rms(true),
            "conditional_signal_rms": signal,
            "independent_draw_noise_rms": noise,
            "exact_replay_rms": numerical,
            "signal_to_noise": ratio(signal, max(numerical, noise)),
            "status": "identified" if identified else "unidentifiable_response",
            "analytic_rmse": rms(conditional - true),
            "current_reference": current,
            "current_or_smoothing_reference": control,
            "models": {
                name: {
                    "rmse": error,
                    "E5": ratio(error, fit_response) if identified else None,
                    "ratio_to_current": ratio(error, errors[current]) if identified else None,
                    "ratio_to_current_or_smoothing": ratio(error, errors[control])
                    if identified
                    else None,
                }
                for name, error in errors.items()
            },
        }
    return output


@dataclass(frozen=True)
class ActionGroup:
    id: str
    launch: Launch
    draws: np.ndarray
    traces: tuple[tuple[Step, ...], ...]

    @property
    def errors(self) -> np.ndarray:
        return np.asarray([trace[-1].state.error for trace in self.traces])


def action_group(plant: System, keys: Keys, split: str, j: int, meter: Meter) -> ActionGroup:
    group = keys.group(split, j, "action")
    start, hidden = _seeded_prefix(plant, keys, group, meter)
    launch = _launch(plant, start, hidden, meter)
    draws = _draws(keys, group, "action-dynamics", BLOCK)
    traces = tuple(rollout(plant, launch, draws, a) for a in ACTIONS)
    meter.add("action_real_steps", len(ACTIONS) * BLOCK)
    return ActionGroup(group, launch, draws, traces)


def action_probes(keys: Keys, group: str, domain: str, cfg: Config) -> np.ndarray:
    return keys.rng(group, domain).normal(0, cfg.probe_sd, size=cfg.probes)


def losses(errors: np.ndarray, shocks: np.ndarray) -> np.ndarray:
    return (np.asarray(errors)[..., None] - shocks) ** 2


def winners(values: np.ndarray) -> tuple[int, ...]:
    return tuple(int(i) for i in np.flatnonzero(values <= np.min(values) + FLOOR))


def probe_oracle(errors: np.ndarray, selection: np.ndarray) -> int:
    """Outcome-aware diagnostic. Scoring shocks are not available here."""
    return winners(losses(errors, selection).mean(axis=1))[-1]


def paired_interval(left: np.ndarray, right: np.ndarray, probe_sd: float, count: int) -> dict:
    """Exact normal measurement interval, conditional on the simulated terminal states."""
    delta = left - right
    # For (e1-z)^2 - (e2-z)^2, the z**2 terms cancel under common draws.
    se = 2 * probe_sd * rms(delta) / sqrt(count * len(delta))
    return {"measurement_se": se, "halfwidth95": Z95 * se}


def _fit_actions(
    ctrl: list[tuple[ActionGroup, np.ndarray]],
    tune: list[tuple[ActionGroup, np.ndarray]],
    meter: Meter,
):
    def rows(examples):
        windows = tuple(group.launch.history for group, _ in examples)
        values = np.stack([losses(group.errors, probes).mean(axis=1) for group, probes in examples])
        return windows, values - values[:, FULL, None]

    x, y = rows(ctrl)
    xt, yt = rows(tune)
    meter.add("action_candidate_fits", len(models.NAMES) * len(models.RIDGES))
    meter.add("action_fit_rows_per_candidate", len(x) * len(ACTIONS))
    meter.add("action_tune_rows_per_candidate", len(xt) * len(ACTIONS))
    return {name: models.fit(name, x, y, xt, yt, action=True) for name in models.NAMES}


def _decision_rows(fits: dict[str, models.Fit], window: models.Window, meter: Meter):
    meter.add("action_model_forecasts", len(fits))
    predictions = {name: fit.model.predict(window) for name, fit in fits.items()}
    return predictions, {
        name: fits[name].choose(prediction) for name, prediction in predictions.items()
    }


def _action_base(group: ActionGroup, probes: np.ndarray, probe_domain: str) -> dict:
    return {
        "id": group.id,
        "history": _history(group.launch),
        "dynamics_draw_id": f"{group.id}/action-dynamics",
        "dynamics_draws": group.draws,
        "probe_draw_id": f"{group.id}/{probe_domain}",
        "probe_draws": probes,
        "terminal_errors": group.errors,
        "proposal": [[row.proposal for row in trace] for trace in group.traces],
        "applied": [[row.applied for row in trace] for trace in group.traces],
        "loss_samples": losses(group.errors, probes),
    }


def _norm(plant: System, group: ActionGroup, action: int, meter: Meter) -> dict:
    trace = rollout(plant, group.launch, group.draws, ACTIONS[action], norm=True)
    meter.add("matched_norm_real_steps", BLOCK)
    return {
        "action": action,
        "terminal_error": trace[-1].state.error,
        "theta": [row.state.theta for row in trace],
        "m": [row.state.m for row in trace],
        "v": [row.state.v for row in trace],
        "proposal": [row.proposal for row in trace],
        "applied": [row.applied for row in trace],
        "own_projected_target_norm": [row.target_norm for row in trace],
    }


def _targets(cfg: Config, plant: System, group: ActionGroup, keys: Keys, meter: Meter) -> tuple:
    # The white null redraws the physical noise as well as the probes for independent selection.
    oracle_dynamics_id = f"{group.id}/action-dynamics"
    oracle_dynamics_draws = group.draws
    oracle_errors = group.errors
    if plant.setting == "white":
        oracle_dynamics_id = f"{group.id}/oracle-dynamics"
        oracle_dynamics_draws = _draws(keys, group.id, "oracle-dynamics", BLOCK)
        oracle_errors = np.asarray(
            [
                rollout(plant, group.launch, oracle_dynamics_draws, a)[-1].state.error
                for a in ACTIONS
            ]
        )
        meter.add("oracle_real_steps", len(ACTIONS) * BLOCK)
    selection = action_probes(keys, group.id, "oracle-probe", cfg)
    selected = probe_oracle(oracle_errors, selection)
    expected = analytic(plant, group.launch, cfg.probe_sd)
    meter.add("analytic_action_points", len(ACTIONS))
    meter.add(
        "analytic_action_reference_steps", BLOCK if plant.setting not in ("zero", "white") else 0
    )
    meter.add("oracle_probe_losses", cfg.probes * len(ACTIONS))
    scoring = action_probes(keys, group.id, "score-probe", cfg)
    return (
        selected,
        expected,
        scoring,
        {
            "oracle_dynamics_id": oracle_dynamics_id,
            "oracle_dynamics_draws": oracle_dynamics_draws,
            "oracle_terminal_errors": oracle_errors,
            "oracle_probe_draw_id": f"{group.id}/oracle-probe",
            "oracle_probe_draws": selection,
            "oracle_selection_loss_samples": losses(oracle_errors, selection),
        },
    )


def _evaluate(
    cfg: Config,
    plant: System,
    keys: Keys,
    group: ActionGroup,
    fits: dict[str, models.Fit],
    frozen: dict,
    meter: Meter,
) -> dict:
    predictions, choices = _decision_rows(fits, group.launch.history, meter)
    choices.update(
        full=FULL,
        fixed=frozen["fixed"],
        current=choices[frozen["current"]],
        smoothing=choices[frozen["smoothing"]],
        history=choices[frozen["history"]],
    )
    norm = _norm(plant, group, choices["history"], meter)
    selected, expected, scorer, oracle = _targets(cfg, plant, group, keys, meter)
    choices.update(oracle=selected, analytic=winners(expected)[-1])
    row = _action_base(group, scorer, "score-probe")
    actual = row["loss_samples"]
    norm_samples = losses(norm["terminal_error"], scorer)
    meter.add("score_probe_losses", actual.size + norm_samples.size)
    picked = {name: actual[index] for name, index in choices.items()}
    picked["matched_norm"] = norm_samples
    optima = winners(expected)
    contenders = [i for i in range(len(ACTIONS)) if i not in optima]
    gap = {"status": "analytic_tie", "comparisons": {}}
    if contenders:
        best = choices["analytic"]
        estimates = actual.mean(axis=1) - actual[best].mean()
        z = NormalDist().inv_cdf(1 - 0.025 / len(contenders))
        for competitor in contenders:
            error = group.errors[competitor] - group.errors[best]
            se = 2 * cfg.probe_sd * abs(error) / sqrt(cfg.probes)
            gap["comparisons"][competitor] = {
                "measured": float(estimates[competitor]),
                "expected": float(expected[competitor] - expected[best]),
                "measurement_se": se,
                "simultaneous_halfwidth95": z * se,
            }
        gap["status"] = (
            "resolved"
            if all(
                edge["measured"] - edge["simultaneous_halfwidth95"] > cfg.gap_tolerance
                for edge in gap["comparisons"].values()
            )
            else "unresolved"
        )
    if plant.setting == "white":
        row["white_action_noise"] = {
            "drift": -BLOCK * plant.lr * BASE_LOAD,
            "sd": plant.lr * WHITE_SD,
            "projected_signs": [
                [white_gate(plant, step.applied[0]) for step in trace] for trace in group.traces
            ],
            "norm_signs": [white_gate(plant, dx) for dx, _ in norm["applied"]],
        }
    return {
        **row,
        "predictions": predictions,
        "choices": choices,
        "matched_norm": norm,
        "matched_norm_loss_samples": norm_samples,
        **oracle,
        "analytic_expected_losses": expected,
        "analytic_norm_loss": float(expected[FULL])
        if plant.setting in ("white", "zero")
        else norm["terminal_error"] ** 2 + cfg.probe_sd**2,
        "analytic_optima": optima,
        "action_gap": gap,
        "loss_means": {name: float(samples.mean()) for name, samples in picked.items()},
        "gains": {
            name: {
                ref: float(np.mean(picked[ref] - values))
                for ref in (
                    "full",
                    "fixed",
                    "current",
                    "smoothing",
                    "matched_norm",
                    frozen["strongest_control"],
                )
            }
            for name, values in picked.items()
        },
    }


def _freeze(plant: System, tune: list[tuple[ActionGroup, np.ndarray]], fits: dict, meter: Meter):
    rows = []
    for group, probes in tune:
        predicted, choices = _decision_rows(fits, group.launch.history, meter)
        rows.append(
            {
                **_action_base(group, probes, "tune-probe"),
                "predictions": predicted,
                "choices": choices,
            }
        )
    fixed_points = np.stack([row["loss_samples"].mean(axis=1) for row in rows]).mean(axis=0)
    policy_losses = {
        name: float(np.mean([row["loss_samples"][row["choices"][name]] for row in rows]))
        for name in fits
    }
    fixed = winners(fixed_points)[-1]
    current = min(models.CURRENT, key=policy_losses.__getitem__)
    smoothing = min(models.ORDINARY, key=policy_losses.__getitem__)
    history = min(models.HISTORICAL, key=policy_losses.__getitem__)
    for row, (group, probes) in zip(rows, tune, strict=True):
        norm = _norm(plant, group, row["choices"][history], meter)
        row.update(
            matched_norm=norm, matched_norm_loss_samples=losses(norm["terminal_error"], probes)
        )
    action_error_reference = min(
        (*models.CURRENT, *models.ORDINARY), key=lambda name: fits[name].tune_mse[fits[name].ridge]
    )
    controls = {
        "current": policy_losses[current],
        "smoothing": policy_losses[smoothing],
        "matched_norm": float(np.mean([row["matched_norm_loss_samples"] for row in rows])),
    }
    return {
        "fixed": fixed,
        "current": current,
        "smoothing": smoothing,
        "history": history,
        "strongest_control": min(controls, key=controls.__getitem__),
        "action_error_reference": action_error_reference,
        "fixed_tune_losses": fixed_points,
        "policy_tune_losses": policy_losses,
        "control_tune_losses": controls,
    }, rows


def _score_errors(row: dict, name: str) -> float:
    if name == "matched_norm":
        return row["matched_norm"]["terminal_error"]
    return row["terminal_errors"][row["choices"][name]]


def _white_variance(row: dict, left: str, right: str, cfg: Config) -> float:
    noise = row["white_action_noise"]

    def signs(name: str) -> np.ndarray:
        vector = (
            noise["norm_signs"]
            if name == "matched_norm"
            else noise["projected_signs"][row["choices"][name]]
        )
        return np.asarray(vector)

    # Switching and shared signs involve disjoint independent impulses. The paired difference
    # factors as (e_left-e_right)(e_left+e_right-2*mean(probe)), so their variances separate.
    switched = np.count_nonzero(signs(left) != signs(right))
    variance = noise["sd"] ** 2
    return float(
        16
        * variance
        * switched
        * (noise["drift"] ** 2 + variance * (BLOCK - switched) + cfg.probe_sd**2 / cfg.probes)
    )


def _difference(rows: list[dict], cfg: Config, left: str, right: str) -> dict:
    estimate = float(np.mean([row["loss_means"][left] - row["loss_means"][right] for row in rows]))
    if "white_action_noise" in rows[0]:
        se = sqrt(sum(_white_variance(row, left, right, cfg) for row in rows)) / len(rows)
        interval = {
            "measurement_se": se,
            "halfwidth95": sqrt(20) * se,
            "interval_kind": "white_chebyshev",
        }
    else:
        le = np.asarray([_score_errors(row, left) for row in rows])
        ri = np.asarray([_score_errors(row, right) for row in rows])
        interval = {
            **paired_interval(le, ri, cfg.probe_sd, cfg.probes),
            "interval_kind": "probe_normal",
        }
    half = interval["halfwidth95"]
    return {
        "estimate": estimate,
        **interval,
        "lower95": estimate - half,
        "upper95": estimate + half,
    }


def simplest(comparisons: dict, tolerance: float) -> str:
    """Require equivalence to the ceiling and a resolved gap for each simpler class."""
    for name, comparison in comparisons.items():
        if comparison["upper95"] <= tolerance:
            return name
        if comparison["lower95"] <= tolerance:
            return "unresolved"
    return "unrecovered"


def empirical_decision(rows: list[dict], cfg: Config) -> tuple[str, bool, dict]:
    """Use only frozen policy score contrasts, without an analytic or oracle action."""
    all_pairs = {
        name: {other: _difference(rows, cfg, name, other) for other in CLASSES if other != name}
        for name in CLASSES
    }
    regrets = {
        name: {
            bound: max(0.0, *(row[bound] for row in comparisons.values()))
            for bound in ("estimate", "lower95", "upper95")
        }
        for name, comparisons in all_pairs.items()
    }
    history_claim = all(
        all_pairs[name]["history"]["lower95"] > cfg.gap_tolerance for name in CONTROLS
    )
    return simplest(regrets, cfg.gap_tolerance), history_claim, regrets


def _analytic_regrets(rows: list[dict]) -> dict[str, float]:
    regrets = {}
    ceiling = np.asarray([min(row["analytic_expected_losses"]) for row in rows])
    for name in CLASSES:
        expected = np.asarray(
            [
                row["analytic_norm_loss"]
                if name == "matched_norm"
                else row["analytic_expected_losses"][row["choices"][name]]
                for row in rows
            ]
        )
        regrets[name] = float(np.mean(expected - ceiling))
    return regrets


def _summarize_actions(rows: list[dict], cfg: Config, frozen: dict) -> dict:
    selected, history_claim, empirical_regrets = empirical_decision(rows, cfg)
    # The analytic ceiling assesses recovery only after making the empirical decision.
    shared_optima = sorted(set.intersection(*(set(row["analytic_optima"]) for row in rows)))
    analytic_regrets = _analytic_regrets(rows)
    recovered = next(
        (name for name in CLASSES if analytic_regrets[name] <= cfg.gap_tolerance), "unrecovered"
    )
    comparisons = (*CONTROLS, "oracle", "analytic")
    gains = {name: _difference(rows, cfg, name, "history") for name in comparisons}
    oracle = _difference(rows, cfg, "full", "oracle")
    has_oracle_gain = oracle["lower95"] > cfg.gap_tolerance
    action_rms = {
        name: rms(
            [
                row["predictions"][name][:FULL]
                - (row["loss_samples"][:FULL] - row["loss_samples"][FULL]).mean(axis=1)
                for row in rows
            ]
        )
        for name in models.NAMES
    }
    candidate = frozen["history"]
    strongest = frozen["action_error_reference"]
    policy_gains = {
        name: {ref: _difference(rows, cfg, ref, name) for ref in CONTROLS}
        for name in (*models.NAMES, "oracle", "analytic")
    }
    return {
        "common_analytic_optima": shared_optima,
        "empirical_class": selected,
        "history_claim": history_claim,
        "empirical_frozen_regrets": empirical_regrets,
        "analytic_frozen_class": recovered,
        "analytic_recovery_agreement": selected == recovered,
        "expected_regret_vs_analytic": analytic_regrets,
        "history_gains": gains,
        "policy_gains": policy_gains,
        "oracle_gain_vs_full": oracle,
        "oracle_gain_status": "identified" if has_oracle_gain else "unidentifiable_oracle_gain",
        "history_oracle_fraction": ratio(gains["full"]["estimate"], oracle["estimate"])
        if has_oracle_gain
        else None,
        "action_gaps": dict(Counter(row["action_gap"]["status"] for row in rows)),
        "action_value_rmse": action_rms,
        "action_value_error_reference": strongest,
        "history_action_value_error_ratio": ratio(action_rms[candidate], action_rms[strongest]),
    }


def _serialize_fits(fits: dict[str, models.Fit]) -> dict:
    return {name: asdict(fit) for name, fit in fits.items()}


def run_instance(cfg: Config, instance: Instance) -> dict:
    meter = Meter()
    keys = Keys(cfg.stage, instance)
    plant = system(instance.family, instance.setting, keys.rng("system"))
    pairs = {s: response_pairs(plant, keys, s, cfg.groups[s], meter) for s in SPLITS[:2]}
    forecasts = _fit_response(pairs["fit"], pairs["tune"], meter)

    actions = {}
    for split in SPLITS[:2]:
        action = []
        for j in range(cfg.groups[split]):
            group = action_group(plant, keys, split, j, meter)
            draws = action_probes(keys, group.id, f"{split}-probe", cfg)
            meter.add(
                f"{split}_probe_losses",
                len(ACTIONS) * len(draws) + (len(draws) if split == "tune" else 0),
            )
            action.append((group, draws))
        actions[split] = action
    values = _fit_actions(actions["fit"], actions["tune"], meter)
    frozen, tune_rows = _freeze(plant, actions["tune"], values, meter)
    fit_rows = []
    for group, draws in actions["fit"]:
        predictions, choices = _decision_rows(values, group.launch.history, meter)
        fit_rows.append(
            {
                **_action_base(group, draws, "fit-probe"),
                "predictions": predictions,
                "choices": choices,
            }
        )

    pairs["score"] = response_pairs(plant, keys, "score", cfg.groups["score"], meter)
    responses = {split: _response_rows(pairs[split], forecasts, plant, meter) for split in SPLITS}
    scores = [
        _evaluate(
            cfg, plant, keys, action_group(plant, keys, "score", j, meter), values, frozen, meter
        )
        for j in range(cfg.groups["score"])
    ]
    counts = dict(meter.counts)
    counts["gradient_calls"] = sum(
        counts.get(name, 0)
        for name in (
            "prefix_real_steps",
            "response_real_steps",
            "action_real_steps",
            "oracle_real_steps",
            "matched_norm_real_steps",
            "response_reference_real_steps",
        )
    )
    counts["gpu_hours"] = counts["llm_tokens"] = 0
    return {
        "instance": asdict(instance),
        "system": asdict(plant),
        "frozen": frozen,
        "counts": counts,
        "response_fits": _serialize_fits(forecasts),
        "action_fits": _serialize_fits(values),
        "response": responses,
        "action": {"fit": fit_rows, "tune": tune_rows, "score": scores},
        "response_summary": response_metrics(pairs["fit"], responses["tune"], responses["score"]),
        "action_summary": _summarize_actions(scores, cfg, frozen),
    }


def wilson(count: int, total: int) -> list[float]:
    p = count / total
    scale = 1 + Z95**2 / total
    center = (p + Z95**2 / (2 * total)) / scale
    half = Z95 * sqrt(p * (1 - p) / total + Z95**2 / (4 * total**2)) / scale
    return [max(0.0, center - half), min(1.0, center + half)]


def _system_summary(data: list[float | None], rng: np.random.Generator) -> dict:
    values = np.asarray([value for value in data if value is not None])
    result = {
        "systems": len(values),
        "unidentifiable": len(data) - len(values),
        "mean": None,
        "bootstrap95": None,
    }
    if len(values):
        result["mean"] = float(values.mean())
    if len(values) >= 2:
        means = rng.choice(values, (2000, len(values)), replace=True).mean(axis=1)
        result["bootstrap95"] = np.quantile(means, (0.025, 0.975)).tolist()
    return result


def aggregate(instances: list[dict]) -> dict:
    by_stratum = {}
    rng = np.random.default_rng(770005)
    for family, settings in STRATA.items():
        for setting in settings:
            rows = [
                row
                for row in instances
                if (row["instance"]["family"], row["instance"]["setting"]) == (family, setting)
            ]
            if not rows:
                continue
            # Stable instance ordering even if a manifest lists its systems in a different order.
            rows.sort(key=lambda row: row["instance"]["id"])
            act = [row["action_summary"] for row in rows]
            positives = sum(summary["history_claim"] for summary in act)
            by_stratum[f"{family}/{setting}"] = {
                "systems": len(rows),
                "classification_counts": dict(Counter(item["empirical_class"] for item in act)),
                "history_claims": positives,
                "history_claim_rate95": wilson(positives, len(rows)),
                "negative_control": (family, setting)
                not in (("hidden", "nominal"), ("hidden", "fast")),
                "analytic_class_agreements": sum(
                    item["analytic_recovery_agreement"] for item in act
                ),
                "analytic_frozen_classification_counts": dict(
                    Counter(item["analytic_frozen_class"] for item in act)
                ),
                "gains_history_vs": {
                    ref: _system_summary(
                        [item["history_gains"][ref]["estimate"] for item in act], rng
                    )
                    for ref in act[0]["history_gains"]
                },
                "oracle_gain_vs_full": _system_summary(
                    [item["oracle_gain_vs_full"]["estimate"] for item in act], rng
                ),
                "responses": {
                    probe: {
                        name: {
                            metric: _system_summary(
                                [
                                    row["response_summary"][probe]["models"][name][metric]
                                    for row in rows
                                ],
                                rng,
                            )
                            for metric in (
                                "rmse",
                                "E5",
                                "ratio_to_current",
                                "ratio_to_current_or_smoothing",
                            )
                        }
                        for name in models.NAMES
                    }
                    for probe in PROBES
                },
                "history_action_value_error_ratio": _system_summary(
                    [item["history_action_value_error_ratio"] for item in act], rng
                ),
                "history_oracle_fraction": _system_summary(
                    [item["history_oracle_fraction"] for item in act], rng
                ),
            }
    return by_stratum


def run(cfg: Config) -> dict:
    instances = [run_instance(cfg, instance) for instance in cfg.instances]
    counts = Counter()
    for result in instances:
        counts.update(result["counts"])
    return {
        "schema": 1,
        "timing": {
            "warmup_steps": WARMUP,
            "issue_step": ISSUE,
            "response_steps": RESPONSE,
            "action_steps": BLOCK,
        },
        "config": asdict(cfg),
        "actions": ACTIONS,
        "dynamics_draw_columns": ("projected_gradient_sign", "white_disturbance_sign"),
        "instances": instances,
        "counts": dict(counts),
        "summary": aggregate(instances),
    }
