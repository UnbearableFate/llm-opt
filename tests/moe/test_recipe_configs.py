"""The YAML files of the two recipes agree with the code that implements them."""

from pathlib import Path

import yaml

from physopt.models.moe import MOE_SPECS
from physopt.models.reference_moe import VENDOR_COMMIT
from physopt.recipes import common_hypotheses as ch
from physopt.recipes import reference_reproduction as rr

CONFIGS = Path(__file__).resolve().parents[2] / "src" / "physopt" / "configs" / "model"


def test_common_model_yaml_equals_specs():
    for name, spec in MOE_SPECS.items():
        if name == "tiny":
            continue
        cfg = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
        assert cfg["recipe"] == ch.RECIPE_NAME and cfg["name"] == name
        for key in (
            "layers",
            "hidden",
            "ffn",
            "expert_ffn",
            "heads",
            "head_dim",
            "vocab",
            "experts",
            "top_k",
        ):
            assert cfg[key] == getattr(spec, key), (name, key)
        assert cfg["moe_layers"] == spec.moe_layers()
        assert cfg["clip"] == {
            "policy": ch.CLIP_RULE["policy"],
            "clip_norm": ch.CLIP_RULE["clip_norm"],
        }
        assert (
            cfg["shared_experts"] == 0
            and cfg["token_dropping"] is False
            and cfg["tie_word_embeddings"] is True
        )


def test_reference_yaml_states_its_own_clip_rule_and_vendor_commit():
    cfg = yaml.safe_load((CONFIGS / "reference_tfg.yaml").read_text())
    assert cfg["recipe"] == rr.RECIPE_NAME
    assert cfg["vendor"]["commit"] == VENDOR_COMMIT
    assert cfg["clip"]["policy"] == rr.CLIP_RULE["policy"] != ch.CLIP_RULE["policy"]
    assert cfg["data"]["recipe_only"] is True
