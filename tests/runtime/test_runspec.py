"""RunSpec: layered YAML, strict validation, REQUIRED budgets, immutability."""

import copy
import dataclasses
from pathlib import Path

import pytest

from physopt import cli
from physopt.experiments import runspec as rs
from physopt.experiments.runspec import RunSpec, RunSpecError, load_runspec

CONFIGS = Path(rs.__file__).parents[1] / "configs"


@pytest.fixture
def doc():
    d, _ = rs.load_layers(CONFIGS / "smoke_tiny_cpu.yaml")
    return d


def errors_of(doc) -> str:
    with pytest.raises(RunSpecError) as exc:
        RunSpec.from_dict(doc)
    return "\n".join(exc.value.errors)


def test_shipped_configs_validate():
    for name in ("smoke_tiny_cpu.yaml", "smoke_dense42m_l4.yaml"):
        spec = load_runspec(CONFIGS / name)
        assert spec.experiment.matched_baseline and spec.resources.max_trials >= 1
    assert load_runspec(CONFIGS / "smoke_dense42m_l4.yaml").model.name == "dense_42m"


@pytest.mark.parametrize("key", rs.RESOURCE_LIMITS)
def test_a_missing_or_REQUIRED_resource_limit_fails_validation(doc, key):
    bad = copy.deepcopy(doc)
    bad["resources"][key] = "REQUIRED"
    assert f"resources.{key} is REQUIRED" in errors_of(bad)

    bad = copy.deepcopy(doc)
    del bad["resources"][key]
    assert f"resources.{key}: missing" in errors_of(bad)

    for value in (None, 0, -1, True):
        bad = copy.deepcopy(doc)
        bad["resources"][key] = value
        assert f"resources.{key}" in errors_of(bad)


def test_all_missing_resources_are_reported_together(doc):
    bad = copy.deepcopy(doc)
    bad["resources"] = {}
    text = errors_of(bad)
    assert all(f"resources.{k}" in text for k in rs.RESOURCE_LIMITS)


def test_matched_baseline_is_mandatory(doc):
    bad = copy.deepcopy(doc)
    del bad["experiment"]["matched_baseline"]
    assert "experiment.matched_baseline" in errors_of(bad)
    bad["experiment"]["matched_baseline"] = "REQUIRED"
    assert "experiment.matched_baseline" in errors_of(bad)
    bad["experiment"]["matched_baseline"] = ""
    assert "experiment.matched_baseline" in errors_of(bad)


def test_unknown_sections_and_keys_are_errors(doc):
    bad = copy.deepcopy(doc)
    bad["optimiser"] = {}
    bad["optimizer"]["learning_rate"] = 1
    text = errors_of(bad)
    assert "unknown top-level section 'optimiser'" in text and "optimizer.learning_rate" in text


def test_type_errors(doc):
    bad = copy.deepcopy(doc)
    bad["runtime"]["microbatch_size"] = "two"
    bad["optimizer"]["lr"] = "fast"
    bad["optimizer"]["betas"] = 0.9
    bad["data"]["sequence_length"] = 1.5
    text = errors_of(bad)
    for needle in ("microbatch_size", "optimizer.lr", "optimizer.betas", "data.sequence_length"):
        assert needle in text


def test_semantic_errors(doc):
    bad = copy.deepcopy(doc)
    bad["optimizer"]["lr"] = -1
    bad["data"]["sequence_length"] = 10_000  # longer than the tiny model's positions
    bad["runtime"]["accumulation_owner"] = "accelerate"
    bad["runtime"]["schedule_clock"] = "consumed_tokens"
    bad["optimizer"]["name"] = "muon"
    text = errors_of(bad)
    for needle in (
        "optimizer.lr",
        "exceeds the model",
        "accumulation_owner",
        "schedule_clock",
        "optimizer.name",
    ):
        assert needle in text


def test_yaml_number_and_boolean_quirks_are_handled(tmp_path, doc):
    # PyYAML reads 1e-3 / 1.0e30 as strings and a bare `off` as False
    (tmp_path / "q.yaml").write_text(
        "extends: smoke_tiny_cpu.yaml\n"
        "optimizer: {lr: 1e-3, eps: 1.0e-8}\n"
        "resources: {max_wall_hours: 2e-1}\n"
        "methods: {h03: {mode: off}, h04: {mode: 'off'}}\n"
    )
    import shutil

    shutil.copy(CONFIGS / "smoke_tiny_cpu.yaml", tmp_path / "smoke_tiny_cpu.yaml")
    spec = load_runspec(tmp_path / "q.yaml")
    assert spec.optimizer.lr == 1e-3 and spec.resources.max_wall_hours == 0.2
    assert spec.method_mode("h03") == "off" and spec.method_mode("h04") == "off"
    bad = copy.deepcopy(doc)
    bad["methods"] = {"h03": {"mode": True}}
    assert "must be a string" in errors_of(bad)
    bad = copy.deepcopy(doc)
    bad["optimizer"]["lr"] = "nan"
    assert "optimizer.lr" in errors_of(bad)


def test_unlisted_methods_are_off_and_active_ones_must_exist(doc):
    spec = RunSpec.from_dict(doc)
    assert spec.method_mode("h03") == "off" and spec.methods == {}
    ok = copy.deepcopy(doc)
    ok["methods"] = {"h03": {"mode": "off"}}
    assert RunSpec.from_dict(ok).method_mode("h03") == "off"
    active = copy.deepcopy(doc)
    active["methods"] = {"h03": {"mode": "active", "variant": "spectral_clusters"}}
    assert "no method module 'h03'" in errors_of(active)


def test_the_lr_horizon_must_be_explicit_and_is_never_derived_from_the_cap(doc):
    bad = copy.deepcopy(doc)
    del bad["protocol"]["target_main_tokens"]
    text = errors_of(bad)
    assert "protocol.target_main_tokens is required" in text and "never derived" in text
    bad["protocol"]["target_main_tokens"] = "REQUIRED"
    assert "protocol.target_main_tokens is REQUIRED" in errors_of(bad)
    bad["protocol"]["target_main_tokens"] = 0
    assert "must be >= 1" in errors_of(bad)
    # two arms with the same horizon but different budget caps share one schedule
    a = RunSpec.from_dict(doc)
    capped = copy.deepcopy(doc)
    capped["resources"]["max_main_tokens"] = 5_000
    assert RunSpec.from_dict(capped).target_main_tokens == a.target_main_tokens == 2000
    # steps alone is not an end point definition any more: the horizon is still required
    steps_only = copy.deepcopy(doc)
    del steps_only["protocol"]["target_main_tokens"]
    steps_only["protocol"]["steps"] = 5
    assert "target_main_tokens" in errors_of(steps_only)


def test_layers_extend_in_order_and_the_file_wins(tmp_path):
    (tmp_path / "a.yaml").write_text(
        "optimizer: {lr: 0.1, weight_decay: 0.5}\nmodel: {name: tiny}\n"
    )
    (tmp_path / "b.yaml").write_text("extends: a.yaml\noptimizer: {lr: 0.2}\n")
    (tmp_path / "c.yaml").write_text(
        "extends: [base/synthetic_adamw.yaml, b.yaml]\n"
        "experiment: {matched_baseline: base_run}\noptimizer: {lr: 0.3}\n"
    )
    spec = load_runspec(tmp_path / "c.yaml")
    assert spec.optimizer.lr == 0.3 and spec.optimizer.weight_decay == 0.5  # c > b > a
    assert spec.data.sequence_length == 32  # from the package base layer
    assert [Path(f).name for f in spec.source_files] == [
        "synthetic_adamw.yaml",
        "a.yaml",
        "b.yaml",
        "c.yaml",
    ]


def test_layer_cycles_and_missing_layers_are_errors(tmp_path):
    (tmp_path / "x.yaml").write_text("extends: y.yaml\n")
    (tmp_path / "y.yaml").write_text("extends: x.yaml\n")
    with pytest.raises(RunSpecError, match="cycle"):
        load_runspec(tmp_path / "x.yaml")
    (tmp_path / "z.yaml").write_text("extends: nope.yaml\n")
    with pytest.raises(FileNotFoundError):
        load_runspec(tmp_path / "z.yaml")


def test_overrides_apply_on_top():
    spec = load_runspec(
        CONFIGS / "smoke_tiny_cpu.yaml",
        ["optimizer.lr=0.5", "protocol.steps=3", "methods.h03.mode=off"],
    )
    assert (
        spec.optimizer.lr == 0.5 and spec.protocol.steps == 3 and spec.method_mode("h03") == "off"
    )
    with pytest.raises(RunSpecError):
        load_runspec(CONFIGS / "smoke_tiny_cpu.yaml", ["no_equals_sign"])


def test_runspec_is_immutable_and_digested():
    spec = load_runspec(CONFIGS / "smoke_tiny_cpu.yaml")
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.optimizer.lr = 1.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.resources.max_trials = 99  # type: ignore[misc]
    spec2 = load_runspec(CONFIGS / "smoke_tiny_cpu.yaml", ["methods.h03.mode=off"])
    with pytest.raises(TypeError):
        spec2.methods["h03"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        spec2.methods["h03"]["mode"] = "active"  # nested mappings are frozen too
    assert spec.digest() == load_runspec(CONFIGS / "smoke_tiny_cpu.yaml").digest()
    assert (
        spec.digest()
        != load_runspec(CONFIGS / "smoke_tiny_cpu.yaml", ["optimizer.lr=0.5"]).digest()
    )
    # the archived form round-trips to the same digest
    assert RunSpec.from_dict(spec.to_dict()).digest() == spec.digest()
    assert spec.to_dict()["resources"]["max_gpus"] == 1


def test_cli_validate_exit_codes(tmp_path, capsys):
    cfg = str(CONFIGS / "smoke_tiny_cpu.yaml")
    assert cli.main(["validate", "--config", cfg]) == 0
    assert "RunSpec digest" in capsys.readouterr().out
    assert cli.main(["validate", "--config", cfg, "--set", "resources.max_trials=REQUIRED"]) == 1
    assert "resources.max_trials is REQUIRED" in capsys.readouterr().err
    assert cli.main(["validate", "--config", cfg, "--set", "experiment.matched_baseline=''"]) == 1


def test_cli_params_prints_the_exact_count(capsys):
    assert cli.main(["params", "--model", "dense_42m"]) == 0
    assert "41,689,600" in capsys.readouterr().out
