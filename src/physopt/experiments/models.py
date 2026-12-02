"""Which model names a RunSpec can name, the kind each one is, and the recipe that belongs to it (T-0008).

Three kinds, three name families:

``dense``      ``dense_42m`` ... (``physopt.models.dense.DENSE_SPECS``), ``tiny`` (vocab 512), ``tiny32k``.
               ``experiment.recipe`` is ``common_hypotheses`` (the E-1 configs write it) or absent.
``moe``        the common MoE models ``moe_m67 / moe_m195 / moe_m653 / moe_m1182`` and the CPU tests
               ``moe_tiny`` (vocab 512, synthetic data) and ``moe_tiny32k`` (the pinned 32k vocabulary, for
               ``fixed_tokens``). ``MOE_SPECS`` calls its test model ``tiny``; that name is Dense's, so the tiny
               MoEs carry the ``moe_`` prefix here. ``experiment.recipe`` must be ``common_hypotheses``.
``reference``  the tfg tiers (``laptop``, ``kaggle_t4``, ``mechanism``, ``confirmation``; vendored
               ``tfg/tier.py``) and the CPU tests ``ref_tiny`` (vocab 512) / ``ref_tiny16k`` (the shards'
               16,384-token vocabulary). ``experiment.recipe`` must be ``reference_reproduction``.

Nothing here builds a model; ``physopt.experiments.assemble`` does. Reference tiers need the vendored ``tfg``
(``git submodule update --init``), imported only when one is looked up.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

from physopt.models.dense import DENSE_SPECS, count_dense_params
from physopt.models.moe import MOE_SPECS, MoESpec, count_moe_params

RECIPE_COMMON = "common_hypotheses"
RECIPE_REFERENCE = "reference_reproduction"

DENSE, MOE, REFERENCE = "dense", "moe", "reference"

MOE_MODELS: dict[str, MoESpec] = {
    **{name: spec for name, spec in MOE_SPECS.items() if name != "tiny"},
    "moe_tiny": MOE_SPECS["tiny"],
    # the tiny body with the full 32k vocabulary of the pinned data (the MoE counterpart of Dense tiny32k)
    "moe_tiny32k": dataclasses.replace(
        MOE_SPECS["tiny"], name="moe_tiny32k", vocab=32000, max_positions=1024
    ),
}
TFG_TIER_NAMES = ("laptop", "kaggle_t4", "mechanism", "confirmation")
REFERENCE_TEST_TIERS = ("ref_tiny", "ref_tiny16k")
REFERENCE_MODELS = (*TFG_TIER_NAMES, *REFERENCE_TEST_TIERS)
TFG_VOCAB = 16_384  # tfg.data.VOCAB_SIZE: the pre-tokenised shards


@dataclass(frozen=True)
class ModelInfo:
    name: str
    kind: str  # dense | moe | reference
    recipes: tuple[str | None, ...]  # the experiment.recipe values this model accepts
    vocab: int
    max_positions: int

    @property
    def default_recipe(self) -> str:
        return RECIPE_REFERENCE if self.kind == REFERENCE else RECIPE_COMMON


def reference_tier(name: str) -> Any:
    """The ``tfg.tier.Tier`` of a reference model name (the tfg tiers, or a CPU-test tier)."""
    from physopt.models.reference_moe import tfg

    pkg = tfg()
    if name in TFG_TIER_NAMES:
        return pkg.tier.TIERS[name]
    if name in REFERENCE_TEST_TIERS:
        return dataclasses.replace(
            pkg.tier.LAPTOP,
            name=name,
            d_model=64,
            num_blocks=3,
            num_heads=4,
            context_len=128,
            num_experts=8,
            num_active_experts=2,
            d_expert=32,
            d_shared=32,
            batch_size=8,
        )
    raise KeyError(f"unknown reference model {name!r}; known: {list(REFERENCE_MODELS)}")


def known_models() -> list[str]:
    return [*sorted(DENSE_SPECS), *sorted(MOE_MODELS), *REFERENCE_MODELS]


def model_info(name: str) -> ModelInfo | None:
    """``None`` for a name no recipe knows."""
    if name in DENSE_SPECS:
        d = DENSE_SPECS[name]
        return ModelInfo(name, DENSE, (None, RECIPE_COMMON), d.vocab, d.max_positions)
    if name in MOE_MODELS:
        m = MOE_MODELS[name]
        return ModelInfo(name, MOE, (RECIPE_COMMON,), m.vocab, m.max_positions)
    if name in REFERENCE_MODELS:
        tier = reference_tier(name)
        vocab = 512 if name == "ref_tiny" else TFG_VOCAB
        return ModelInfo(name, REFERENCE, (RECIPE_REFERENCE,), vocab, int(tier.context_len))
    return None


def reference_param_counts(name: str) -> dict[str, int]:
    """Unique and per-token active parameters of a reference model, counted on the meta device.

    Active = everything but the routed experts that a token does not visit (the shared expert, routers,
    attention, dense block, tables and norms always count; each mixture block contributes ``top-k`` of its
    ``E`` routed experts), the same convention as ``count_moe_params``.
    """
    import torch

    from physopt.models.reference_moe import tfg

    tier, info = reference_tier(name), model_info(name)
    assert info is not None
    with torch.device("meta"):
        model = tfg().model.LanguageModel(info.vocab, tier, recompute=0, balance_loss=False)
    total = expert = 0
    for n, p in model.named_parameters():
        total += p.numel()
        if ".experts." in n:
            expert += p.numel()
    active = total - expert + expert * tier.num_active_experts // tier.num_experts
    return {"total": total, "active": active, "expert": expert}


def parameter_counts(name: str) -> dict[str, int]:
    """``{"total": unique parameters, "active": parameters a token uses}`` without building the weights."""
    info = model_info(name)
    if info is None:
        raise KeyError(f"unknown model {name!r}; known: {known_models()}")
    if info.kind == DENSE:
        n = count_dense_params(name)
        return {"total": n, "active": n}
    if info.kind == MOE:
        c = count_moe_params(MOE_MODELS[name])
        return {"total": c["total"], "active": c["active"]}
    c = reference_param_counts(name)
    return {"total": c["total"], "active": c["active"]}
