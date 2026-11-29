"""RunSpec / `physopt validate` for the E-2 ready configs: what passes, what must fail, what enters the digest."""

import copy
import glob
from pathlib import Path

import pytest

from physopt import cli
from physopt.experiments import models as model_registry
from physopt.experiments import runspec as rs
from physopt.experiments.runspec import RunSpec, RunSpecError, load_runspec

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "src" / "physopt" / "configs"
E2 = CONFIGS / "e2_ready"
ARMS = sorted(
    Path(p).name for p in glob.glob(str(E2 / "l4_*.yaml")) + glob.glob(str(E2 / "cpu_*.yaml"))
)
CPU_ARMS = [a for a in ARMS if a.startswith("cpu_")]


def doc(name: str) -> dict:
    d, _ = rs.load_layers(E2 / name)
    return copy.deepcopy(d)


def errors_of(d: dict) -> str:
    with pytest.raises(RunSpecError) as exc:
        RunSpec.from_dict(d)
    return "\n".join(exc.value.errors)


def with_(d: dict, **sections) -> dict:
    """``with_(d, model={"name": "x"})`` merges into sections; a ``None`` value deletes the key."""
    d = copy.deepcopy(d)
    for sec, upd in sections.items():
        d.setdefault(sec, {})
        for k, v in upd.items():
            if v is None and k != "clip_norm":
                d[sec].pop(k, None)
            else:
                d[sec][k] = v
    return d


# ---------------------------------------------------------------------------------------------
# the shipped configs
# ---------------------------------------------------------------------------------------------
def test_the_example_set_is_complete():
    names = set(ARMS)
    for size in ("42m", "110m"):  # Dense 42M / 110M x {adamw_torch, muon, soap}
        for opt in ("adamw_torch", "muon_eo_stock", "soap_eo_stock"):
            assert f"l4_dense{size}_{opt}.yaml" in names
    for pol in ("hash", "top2"):  # M67 hash / learned top-2 x {adamw_torch, muon}
        for opt in ("adamw_torch", "muon_eo_stock"):
            assert f"l4_moe_m67_{pol}_{opt}.yaml" in names
    assert "l4_ref_kaggle_t4_adamw.yaml" in names
    assert len([n for n in names if n.startswith("l4_")]) == 11
    assert {"cpu_dense_tiny32k_muon_eo_stock.yaml", "cpu_ref_tiny_adamw.yaml"} <= names


@pytest.mark.parametrize("name", ARMS)
def test_every_example_validates_and_has_real_limits(name):
    spec = load_runspec(E2 / name)
    r = spec.resources
    assert all(v > 0 for v in (r.max_gpus, r.max_wall_hours, r.max_gpu_hours, r.max_main_tokens))
    assert spec.experiment.matched_baseline and spec.target_main_tokens <= r.max_main_tokens
    info = model_registry.model_info(spec.model.name)
    assert info is not None and spec.experiment.recipe in info.recipes
    assert (spec.runtime.device == "cuda") == name.startswith("l4_")


@pytest.mark.parametrize("name", ARMS)
def test_physopt_validate_passes_on_every_example(name, capsys):
    assert cli.main(["validate", "--config", str(E2 / name)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("ok: RunSpec digest ") and "unique parameters" in out


def test_l4_examples_have_the_stated_shape():
    for name in ARMS:
        if not name.startswith("l4_") or "ref" in name:
            continue
        s = load_runspec(E2 / name)
        assert (s.data.sequence_length, s.data.global_batch_sequences) == (1024, 16), name
    ref = load_runspec(E2 / "l4_ref_kaggle_t4_adamw.yaml")
    assert ref.data.kind == "tfg_shards" and ref.reference.partition == "adamw"


def test_e1_configs_are_untouched_and_keep_their_digests():
    """configs/e1 is sealed: the optional fields of this task must not move a single digest."""
    pinned = {
        "e1/cpu_tiny32k.yaml": "b2205213a11be4227bbe71136ca47287",
        "e1/cpu_tiny32k_w2.yaml": "df9660faf5024a617762b715d6969118",
        "e1/l4_dense42m.yaml": "da51c3e05b9403f2a17c528c32bd42c5",
        "e1/l4_dense42m_det.yaml": "56b12be9135195bb2ca7f251bdd2bfa5",
        "smoke_dense42m_l4.yaml": "50357d0d25fabd61070178b962fa61f8",
        "smoke_tiny_cpu.yaml": "c5aac957c31093c5e0413f0d8d6b3b65",
        "smoke_tiny_muon_cpu.yaml": "d115a78aebfa88423b80c7f9d929c5c1",
        "smoke_tiny_shampoo_cpu.yaml": "b49a4d991fd07685935933a2f1ba1f8d",
        "smoke_tiny_soap_cpu.yaml": "3d7d2774ffe31fe20c1f2f3b73b66c8d",
    }
    for rel, digest in pinned.items():
        assert load_runspec(CONFIGS / rel).digest() == digest, rel


# ---------------------------------------------------------------------------------------------
# recipe / model consistency
# ---------------------------------------------------------------------------------------------
def test_recipe_and_model_kind_must_agree():
    moe = doc("cpu_moe_tiny32k_hash_muon_eo_stock.yaml")
    assert "common_hypotheses" in errors_of(
        with_(moe, experiment={"recipe": "reference_reproduction"})
    )
    assert "recipe" in errors_of(with_(moe, experiment={"recipe": None}))  # a MoE names its recipe
    dense = doc("cpu_dense_tiny32k_adamw_torch.yaml")
    assert "model 'tiny32k' is a dense model" in errors_of(
        with_(dense, experiment={"recipe": "reference_reproduction"})
    )
    ref = doc("cpu_ref_tiny_adamw.yaml")
    assert "reference_reproduction" in errors_of(
        with_(ref, experiment={"recipe": "common_hypotheses"})
    )
    assert "recipe" in errors_of(with_(ref, experiment={"recipe": None}))
    # and a model of another kind under the right recipe name
    assert "is a moe model" in errors_of(with_(ref, model={"name": "moe_tiny32k"}))
    # Dense keeps E-1's spelling (recipe common_hypotheses) and the absent recipe
    RunSpec.from_dict(with_(dense, experiment={"recipe": None}))
    RunSpec.from_dict(dense)


def test_unknown_model_name_fails_and_lists_the_known_ones():
    text = errors_of(
        with_(doc("cpu_moe_tiny32k_hash_muon_eo_stock.yaml"), model={"name": "moe_m9"})
    )
    assert "model.name 'moe_m9' unknown" in text and "moe_m67" in text and "kaggle_t4" in text


def test_every_model_family_is_known():
    names = {
        "dense_42m", "dense_110m", "tiny", "tiny32k", "moe_m67", "moe_m195", "moe_m653", "moe_m1182",
        "moe_tiny", "moe_tiny32k", "laptop", "kaggle_t4", "mechanism", "confirmation", "ref_tiny",
    }  # fmt: skip
    assert all(model_registry.model_info(n) is not None for n in names)
    assert model_registry.model_info("moe_m67").vocab == 32000
    assert model_registry.model_info("kaggle_t4").vocab == 16384


# ---------------------------------------------------------------------------------------------
# MoE routing parameters: explicit, in the digest, no silent fallback
# ---------------------------------------------------------------------------------------------
def test_hash_routing_without_document_boundaries_fails():
    hashed = doc("cpu_moe_tiny32k_hash_muon_eo_stock.yaml")
    text = errors_of(
        with_(hashed, data={"kind": "synthetic", "manifest": None}, model={"name": "moe_tiny"})
    )
    assert "document" in text and "fixed_tokens" in text and "sequence-level" in text
    on_shards = with_(
        hashed,
        data={
            "kind": "tfg_shards",
            "manifest": None,
            "shard_dir": "/x",
            "revision": rs.TFG_SHARD_REVISION,
        },
    )
    assert "needs data.kind fixed_tokens" in errors_of(on_shards)


def test_routing_parameters_are_required_and_exclusive():
    hashed = doc("cpu_moe_tiny32k_hash_muon_eo_stock.yaml")
    top2 = doc("cpu_moe_tiny32k_top2_adamw_torch.yaml")
    assert "model.routing_policy must be one of" in errors_of(
        with_(hashed, model={"routing_policy": None})
    )
    assert "hash_seed must be written explicitly" in errors_of(
        with_(hashed, model={"hash_seed": None})
    )
    assert "belongs to learned_top2" in errors_of(with_(hashed, model={"aux_loss_coef": 0.01}))
    for key in ("aux_loss_coef", "z_loss_coef", "aux_microbatch_size"):
        assert f"model.{key} must be written explicitly" in errors_of(
            with_(top2, model={key: None})
        )
    assert "belongs to hash routing" in errors_of(with_(top2, model={"hash_seed": 1}))
    assert "microbatch-local" in errors_of(with_(top2, model={"aux_microbatch_size": 4}))
    assert "model.routing_policy must be one of" in errors_of(
        with_(top2, model={"routing_policy": "top1"})
    )


def test_moe_options_do_not_belong_to_other_models():
    for name in ("cpu_dense_tiny32k_adamw_torch.yaml", "cpu_ref_tiny_adamw.yaml"):
        text = errors_of(with_(doc(name), model={"routing_policy": "hash", "hash_seed": 0}))
        assert "only applies to common MoE models" in text, name
    text = errors_of(
        with_(doc("cpu_dense_tiny32k_adamw_torch.yaml"), reference={"partition": "adamw"})
    )
    assert "reference.partition only applies to reference models" in text


def test_moe_recipe_rules_are_enforced():
    hashed = doc("cpu_moe_tiny32k_hash_muon_eo_stock.yaml")
    assert "find_unused_parameters must be true" in errors_of(
        with_(hashed, runtime={"find_unused_parameters": False})
    )
    assert "clips once over all unique parameters" in errors_of(
        with_(hashed, optimizer={"clip_norm": 0.5})
    )
    assert "clips once over all unique parameters" in errors_of(
        with_(hashed, optimizer={"clip_policy": "per_group"})
    )


def test_routing_and_recipe_options_enter_the_digest():
    spec = load_runspec(E2 / "cpu_moe_tiny32k_top2_adamw_torch.yaml")
    d = spec.to_dict()
    assert d["model"]["routing_policy"] == "learned_top2" and d["model"]["aux_microbatch_size"] == 2
    base = spec.digest()
    for section, key, value in (
        ("model", "aux_loss_coef", 0.02),
        ("model", "z_loss_coef", 0.002),
    ):
        changed = with_(doc("cpu_moe_tiny32k_top2_adamw_torch.yaml"), **{section: {key: value}})
        assert RunSpec.from_dict(changed).digest() != base, key
    hashed = load_runspec(E2 / "cpu_moe_tiny32k_hash_adamw_torch.yaml")
    other_seed = RunSpec.from_dict(
        with_(doc("cpu_moe_tiny32k_hash_adamw_torch.yaml"), model={"hash_seed": 1})
    )
    assert other_seed.digest() != hashed.digest()
    assert "reference" not in hashed.to_dict()  # an empty optional section stays out of the digest
    ref = load_runspec(E2 / "cpu_ref_tiny_adamw.yaml")
    assert ref.to_dict()["reference"]["partition"] == "adamw"
    moved = RunSpec.from_dict(with_(doc("cpu_ref_tiny_adamw.yaml"), reference={"adamw_clip": 0.5}))
    assert moved.digest() != ref.digest()
    # telemetry switch (recorded, not part of the model) also moves the digest only when changed
    off = RunSpec.from_dict(
        with_(doc("cpu_moe_tiny32k_hash_adamw_torch.yaml"), runtime={"routing_telemetry": False})
    )
    assert off.digest() != hashed.digest()


# ---------------------------------------------------------------------------------------------
# optimizer names
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name",
    [
        "cpu_dense_tiny32k_muon_eo_stock.yaml",
        "cpu_moe_tiny32k_hash_muon_eo_stock.yaml",
        "cpu_ref_tiny_muon_eo_stock.yaml",
    ],
)
def test_unknown_optimizer_name_fails_for_every_recipe(name):
    text = errors_of(with_(doc(name), optimizer={"name": "muon_tfg"}))
    assert "optimizer.name 'muon_tfg' is not available" in text
    assert "muon_eo_stock" in text  # the known names are listed


def test_a_registered_name_needs_its_complete_configuration():
    d = doc("cpu_moe_tiny32k_hash_muon_eo_stock.yaml")
    del d["optimizer"]["matrix"]["use_syrk"]
    assert "use_syrk" in errors_of(d)


# ---------------------------------------------------------------------------------------------
# reference recipe
# ---------------------------------------------------------------------------------------------
def test_reference_options_are_explicit_and_consistent():
    ref = doc("cpu_ref_tiny_adamw.yaml")
    for key in (
        "partition",
        "adamw_clip",
        "router_lr_multiplier",
        "balanced",
        "balancer_multiplier",
    ):
        assert f"reference.{key} must be written explicitly" in errors_of(
            with_(ref, reference={key: None})
        )
    assert "reference.partition" in errors_of(with_(ref, reference={"partition": "nope"}))
    assert "momentum control" in errors_of(
        with_(ref, reference={"partition": "momentum", "muon_clip": 1.0})
    )
    assert "muon_clip is not read" in errors_of(with_(ref, reference={"muon_clip": 1.0}))
    assert "must be a finite number > 0" in errors_of(
        with_(ref, reference={"balancer_multiplier": 0})
    )


def test_reference_clipping_belongs_to_the_recipe():
    ref = doc("cpu_ref_tiny_adamw.yaml")
    assert "clip_norm: null" in errors_of(with_(ref, optimizer={"clip_norm": 1.0}))
    assert "FP32 parameters only" in errors_of(with_(ref, model={"precision": "fp64"}))
    assert "find_unused_parameters" in errors_of(
        with_(ref, runtime={"find_unused_parameters": False})
    )


def test_reference_partition_and_optimizer_must_fit_together():
    ref = doc("cpu_ref_tiny_adamw.yaml")
    assert "gives groups to a matrix optimizer" in errors_of(
        with_(ref, reference={"partition": "muon", "muon_clip": 1.0})
    )
    muon = doc("cpu_ref_tiny_muon_eo_stock.yaml")
    assert "gives it none" in errors_of(
        with_(muon, reference={"partition": "adamw", "muon_clip": None})
    )
    assert "muon_clip must be written explicitly" in errors_of(
        with_(muon, reference={"muon_clip": None})
    )
    assert "derives roles" in errors_of(with_(muon, optimizer={"roles": {"experts": "adamw"}}))
    assert "router_lr_multiplier != 1" in errors_of(
        with_(muon, reference={"router_lr_multiplier": 2.0})
    )
    legacy = doc("cpu_ref_tiny_adamw.yaml")  # optimizer.name is the legacy 'adamw'
    assert legacy["optimizer"]["name"] == "adamw"
    text = errors_of(with_(legacy, reference={"partition": "muon_except_router", "muon_clip": 1.0}))
    assert "gives groups to a matrix optimizer" in text
    assert "needs reference.partition 'adamw'" in text
    # the Runner's AdamW over tfg's groups honours the router LR multiplier
    RunSpec.from_dict(with_(legacy, reference={"router_lr_multiplier": 2.0}))


def test_tfg_shards_are_pinned_and_recipe_only():
    ref = doc("cpu_ref_tiny_adamw.yaml")
    assert "data.shard_dir is required" in errors_of(with_(ref, data={"shard_dir": None}))
    assert "data.revision must be" in errors_of(with_(ref, data={"revision": "deadbeef"}))
    assert "data.revision must be" in errors_of(with_(ref, data={"revision": None}))
    text = errors_of(with_(doc("cpu_dense_tiny32k_adamw_torch.yaml"), data={"kind": "tfg_shards"}))
    assert "only serves reference models" in text
    text = errors_of(with_(doc("cpu_dense_tiny32k_adamw_torch.yaml"), data={"shard_dir": "/x"}))
    assert "only apply to data.kind tfg_shards" in text
    text = errors_of(with_(ref, data={"kind": "fixed_tokens", "manifest": "x"}))
    assert "not the 32k fixed_tokens" in text
    # directory and revision are part of the digest
    a = RunSpec.from_dict(ref)
    b = RunSpec.from_dict(with_(ref, data={"shard_dir": "/elsewhere"}))
    assert a.digest() != b.digest() and a.data.revision == rs.TFG_SHARD_REVISION


def test_the_pinned_revision_is_the_recorded_download():
    assert rs.TFG_SHARD_REVISION.startswith("62fe597")


def test_hash_weights_need_one_weight_per_active_expert():
    hashed = doc("cpu_moe_tiny32k_hash_adamw_torch.yaml")
    assert "one weight per active expert (2)" in errors_of(
        with_(hashed, model={"hash_weights": [1.0]})
    )
    RunSpec.from_dict(with_(hashed, model={"hash_weights": [0.5, 0.5]}))


def test_tfg_split_is_one_of_the_two_shard_names():
    """The split is spliced into a file glob: ``*`` would read the validation shard into the training source."""
    ref = doc("cpu_ref_tiny_adamw.yaml")
    for bad in ("*", "train*", "test", "../x", ""):
        assert "data.split must be one of" in errors_of(with_(ref, data={"split": bad})), bad
    RunSpec.from_dict(with_(ref, data={"split": "validation"}))
    from physopt.recipes.reference_data import DEFAULT_DATA_DIR, TfgShardSource

    with pytest.raises(ValueError, match="'train' or 'validation'"):
        TfgShardSource(DEFAULT_DATA_DIR, "*", sequence_length=64, global_batch_sequences=8)


def test_model_vocabulary_must_cover_the_data():
    ref = doc("cpu_ref_tiny_adamw.yaml")
    assert "16384-token ids" in errors_of(with_(ref, model={"name": "ref_tiny"}))
    hashed = doc("cpu_moe_tiny32k_hash_adamw_torch.yaml")
    assert "32000-token tokenizer" in errors_of(with_(hashed, model={"name": "moe_tiny"}))
    dense = doc("cpu_dense_tiny32k_adamw_torch.yaml")
    assert "32000-token tokenizer" in errors_of(with_(dense, model={"name": "tiny"}))
    # the small-vocabulary models stay valid on synthetic data
    top2 = doc("cpu_moe_tiny32k_top2_adamw_torch.yaml")
    synth = {"kind": "synthetic", "manifest": None}
    RunSpec.from_dict(with_(top2, data=synth, model={"name": "moe_tiny"}))
    RunSpec.from_dict(with_(dense, data=synth, model={"name": "tiny"}))
    RunSpec.from_dict(
        with_(
            ref,
            data={"kind": "synthetic", "shard_dir": None, "revision": None},
            model={"name": "ref_tiny"},
        )
    )


@pytest.mark.parametrize("bad", ["bad", float("nan"), float("inf"), True, None, -0.5])
def test_hash_weights_are_finite_numbers(bad):
    hashed = doc("cpu_moe_tiny32k_hash_adamw_torch.yaml")
    assert "hash_weights must be finite numbers >= 0" in errors_of(
        with_(hashed, model={"hash_weights": [bad, 1.0]})
    )


def test_numeric_routing_and_reference_controls_must_be_finite():
    top2 = doc("cpu_moe_tiny32k_top2_adamw_torch.yaml")
    for key in ("aux_loss_coef", "z_loss_coef"):
        for bad in (float("nan"), float("inf"), -1.0):
            assert f"model.{key} must be a finite number >= 0" in errors_of(
                with_(top2, model={key: bad})
            )
    ref = doc("cpu_ref_tiny_adamw.yaml")
    for key in ("adamw_clip", "router_lr_multiplier", "balancer_multiplier"):
        for bad in (float("nan"), float("inf"), 0.0, -1.0):
            assert f"reference.{key} must be a finite number > 0" in errors_of(
                with_(ref, reference={key: bad})
            )
    # numeric strings of YAML 1.1 (5e-1 has no dot) still become numbers
    hashed = doc("cpu_moe_tiny32k_hash_adamw_torch.yaml")
    spec = RunSpec.from_dict(with_(hashed, model={"hash_weights": ["5e-1", "5e-1"]}))
    assert spec.model.hash_weights == (0.5, 0.5)
