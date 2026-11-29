"""RunSpec / driver integration: registered optimizer names in ``optimizer.name``, complete
configuration or refusal, the owner table in the manifest, ranks resuming through the driver."""

import copy
from pathlib import Path

import opt_helpers as H
import pytest
import yaml
from opt_helpers import run_ranks

from physopt.configs import __file__ as cfg_init
from physopt.experiments.runspec import RunSpecError, load_layers, load_runspec

CONFIGS = Path(cfg_init).parent


def _doc(name="smoke_tiny_muon_cpu.yaml"):
    doc, _ = load_layers(CONFIGS / name)
    return doc


def _errors(doc) -> str:
    from physopt.experiments.runspec import RunSpec

    with pytest.raises(RunSpecError) as exc:
        RunSpec.from_dict(doc)
    return str(exc.value)


@pytest.mark.parametrize(
    "name", ["smoke_tiny_muon_cpu.yaml", "smoke_tiny_shampoo_cpu.yaml", "smoke_tiny_soap_cpu.yaml"]
)
def test_matrix_optimizer_configs_validate(name):
    spec = load_runspec(CONFIGS / name)
    assert spec.optimizer.name.endswith("_eo_stock")
    assert spec.optimizer.matrix["lr"] > 0
    assert set(spec.to_dict()["optimizer"]["matrix"]) == set(spec.optimizer.matrix)
    # the expanded configuration is archived in the spec (and so in the digest)
    base = load_runspec(CONFIGS / "smoke_tiny_cpu.yaml")
    assert spec.digest() != base.digest()


def test_adamw_only_specs_keep_their_digest_layout():
    """Specs that do not use a matrix optimizer serialise exactly as before the new fields."""
    d = load_runspec(CONFIGS / "smoke_tiny_cpu.yaml").to_dict()["optimizer"]
    assert sorted(d) == sorted(
        ["name", "lr", "betas", "eps", "weight_decay", "decay_rule", "no_decay_names",
         "warmup_fraction", "min_lr_ratio", "clip_policy", "clip_norm"]
    )  # fmt: skip


def test_missing_unknown_and_misplaced_configuration_is_refused():
    doc = _doc()
    bad = copy.deepcopy(doc)
    del bad["optimizer"]["matrix"]["momentum"]
    assert "missing constructor argument" in _errors(bad) and "momentum" in _errors(bad)

    bad = copy.deepcopy(doc)
    bad["optimizer"]["matrix"]["block_size"] = 1024
    assert "block_size" in _errors(bad)

    bad = copy.deepcopy(doc)
    bad["optimizer"]["name"] = "muon"  # not a registered name
    assert "optimizer.name" in _errors(bad)

    bad = copy.deepcopy(doc)
    bad["optimizer"]["name"] = "adamw"  # the Runner's own AdamW has no matrix optimizer
    assert "need a matrix optimizer" in _errors(bad)

    bad = copy.deepcopy(doc)
    bad["optimizer"]["owner_rule"] = "random"
    assert "owner_rule" in _errors(bad)

    # a matrix optimizer without its configuration
    bad = copy.deepcopy(doc)
    del bad["optimizer"]["matrix"]
    assert "missing constructor argument" in _errors(bad)


def test_yaml_string_numbers_in_the_matrix_section_become_floats():
    doc = _doc("smoke_tiny_soap_cpu.yaml")
    doc["optimizer"]["matrix"]["eps"] = "1e-8"  # what PyYAML hands over for a bare 1e-8
    from physopt.experiments.runspec import RunSpec

    spec = RunSpec.from_dict(doc)
    assert spec.optimizer.matrix["eps"] == 1e-8
    assert isinstance(spec.optimizer.matrix["eps"], float)
    assert yaml  # (the same file loaded through YAML in test_matrix_optimizer_configs_validate)


@pytest.mark.parametrize("backend,world", [("single", 1), ("ddp", 2)])
def test_driver_runs_saves_and_resumes_with_owner_state(backend, world, tmp_path):
    out = run_ranks(
        H.job_driver,
        world,
        config="smoke_tiny_muon_cpu.yaml",
        root=str(tmp_path / f"runs-{world}"),
        backend=backend,
    )
    for r in out:
        assert r["ok"] and r["first"] == "stop_after_steps" and r["second"] == "steps_reached"
        assert r["steps"] == 8
    opt = out[0]["optimizer"]  # what the run manifest records about the optimizer layer
    assert [p["name"] for p in opt["parts"]] == ["muon_eo_stock", "adamw_torch"]
    assert opt["owners"]["world_size"] == world and opt["owners"]["rule"] == "round_robin"
    assert [g["name"] for g in opt["groups"]] == ["matrix", "decay", "no_decay"]
    if world == 2:
        assert set(opt["owners"]["table"].values()) == {0, 1}
        assert sum(opt["owner_loads"]) > 0
        assert out[0]["time_s"].get("communication", 0.0) > 0.0  # booked as its own segment
    else:
        assert "communication" not in out[0]["time_s"]


@pytest.mark.parametrize(
    "key",
    ["lr", "betas", "eps", "weight_decay", "decay_rule", "warmup_fraction", "min_lr_ratio",
     "clip_policy", "clip_norm"],
)  # fmt: skip
def test_registered_optimizers_need_every_hyper_parameter_written_out(key):
    from physopt.experiments.runspec import RunSpec

    doc = _doc()  # merged over the base layer: all keys present
    assert key in doc["optimizer"]
    del doc["optimizer"][key]
    with pytest.raises(RunSpecError) as exc:
        RunSpec.from_dict(doc)
    assert f"optimizer.{key}: must be written explicitly" in str(exc.value)

    legacy = copy.deepcopy(_doc("smoke_tiny_cpu.yaml"))
    del legacy["optimizer"][key]
    RunSpec.from_dict(legacy)  # the legacy `adamw` contract (dataclass defaults) is unchanged
