"""``common_hypotheses`` recipe (H01 / H04 shared MoE): model, routing counts, global clipping.

* Model: :func:`physopt.models.moe.build_moe` (M67 ``moe_m67`` and friends, ``tiny`` for CPU tests).
* Clipping rule (explicit): **one global norm over all unique parameters, threshold 1.0**
  (``RunnerConfig(clip_policy="global", clip_norm=1.0)``). The reference recipe clips per optimizer instead.
* DDP: ``find_unused_parameters=True``; the routing graph is not static (an expert with no token on a rank,
  and the router under ``hash`` routing, receive no gradient there).
* Optimizer: the Runner's AdamW (decay on matrices incl. embedding and routers, none on norm gains).

``build_common_runner`` wires the model, the :class:`~physopt.recipes.routing.RoutingStatsModule` and the
auxiliary-loss scale to one Runner; use it instead of constructing the pieces by hand.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from typing import Any

import torch

from physopt.models.moe import MoEAdapter, routing_keys
from physopt.models.spec import ModelMode, model_mode
from physopt.recipes.routing import RoutingStatsModule, RunnerRecorder
from physopt.runtime.data import MicroBatch, SequenceSource
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import (
    EvalResult,
    Runner,
    RunnerConfig,
    masked_sum,
    token_nll,
)

RECIPE_NAME = "common_hypotheses"
CLIP_RULE = {"policy": "global", "clip_norm": 1.0, "scope": "all unique parameters, one norm"}

DocKeyFn = Callable[[MicroBatch], torch.Tensor]
SpanFn = Callable[[int], Sequence[int]]


# ---------------------------------------------------------------------------------------------
# per-token document keys for hash routing
# ---------------------------------------------------------------------------------------------
class DocumentKeyError(ValueError):
    """Per-document keys cannot be built exactly (span lookup disagrees with the tokens)."""


def sequence_group_keys(input_ids: torch.Tensor, group_ids: Sequence[Any]) -> torch.Tensor:
    """Every token of sequence ``b`` gets ``group_ids[b]`` (the group of the sequence's first token).

    Exact **only** when each sequence lies inside one document / group (synthetic data, unpacked data). Packed
    sequences cut documents: use :func:`document_keys` for them. A scheduled empty microbatch gets key 0.
    """
    b, length = input_ids.shape
    if not group_ids:
        return torch.zeros(b, length, dtype=torch.int64, device=input_ids.device)
    base = torch.tensor([int(g) for g in group_ids], dtype=torch.int64, device=input_ids.device)
    return base[:, None].expand(b, length).contiguous()


def document_keys(
    input_ids: torch.Tensor,
    group_ids: Sequence[Any],
    *,
    eos_id: int,
    sample_ids: Sequence[int],
    spanned: SpanFn,
) -> torch.Tensor:
    """Exact per-token document key ``[B, L]`` (int64) of a packed microbatch.

    The document of position ``t`` is the number of EOS tokens strictly before ``t`` (the EOS token belongs to
    the document it ends); document ``j`` of sequence ``b`` gets ``spanned(sample_ids[b])[j]`` (the group hashes of
    ``SequenceDataset.spanned_groups`` in document order, i.e. ``dataset_spans``), whatever sequence cut it
    appears in. There is no fallback: a sequence with more documents than spanned groups, or whose first span
    is not its ``group_id``, raises :class:`DocumentKeyError`. A scheduled empty microbatch (no ``group_ids``)
    gets key 0. The result depends only on the sequence itself, never on the other sequences of the batch, the
    microbatch layout or the rank count.
    """
    b, length = input_ids.shape
    if not group_ids:
        return torch.zeros(b, length, dtype=torch.int64, device=input_ids.device)
    is_eos = (input_ids == eos_id).to(torch.int64)
    doc = torch.cumsum(is_eos, dim=1) - is_eos  # [B, L] EOS tokens strictly before t
    n_docs = [int(x) + 1 for x in doc.max(dim=1).values.tolist()]
    table = torch.zeros(b, max(n_docs), dtype=torch.int64)
    for i in range(b):
        known = [int(k) for k in spanned(int(sample_ids[i]))]
        if n_docs[i] > len(known):
            raise DocumentKeyError(
                f"sample {sample_ids[i]}: tokens show {n_docs[i]} documents (EOS id {eos_id}) but the span lookup"
                f" gives {len(known)}; refusing to guess keys"
            )
        if known[0] != int(group_ids[i]):
            raise DocumentKeyError(
                f"sample {sample_ids[i]}: first spanned group {known[0]} is not its group_id {int(group_ids[i])}"
            )
        table[i, : len(known)] = torch.tensor(known[: table.shape[1]], dtype=torch.int64)
    return table.to(input_ids.device).gather(1, doc)


def make_doc_key_fn(*, eos_id: int, spanned: SpanFn) -> DocKeyFn:
    """Exact per-document keys of a Runner microbatch (:func:`document_keys`); what hash routing on packed data needs."""

    def fn(mb: MicroBatch) -> torch.Tensor:
        return document_keys(
            mb.input_ids, mb.group_ids, eos_id=eos_id, sample_ids=mb.sample_ids, spanned=spanned
        )

    return fn


def sequence_group_key_fn() -> DocKeyFn:
    """Sequence-level keys (:func:`sequence_group_keys`): synthetic / unpacked data only. Explicit by design."""

    def fn(mb: MicroBatch) -> torch.Tensor:
        return sequence_group_keys(mb.input_ids, mb.group_ids)

    return fn


def dataset_spans(*datasets: Any) -> SpanFn:
    """``spanned(sample_id)`` from ``physopt.data.SequenceDataset`` objects: the int63 group hashes of every
    document the sequence touches, in order (what ``group_id`` already is for the first document). Pass **every**
    dataset whose sample ids will be looked up (train and dev for evaluation): ids are matched on
    ``(split, domain, seq_len)`` and an unknown one raises ``KeyError`` naming the missing dataset."""
    from physopt.data.splits import decode_sample_id, hash63

    by_key = {(d.split, d.domain_id, d.seq_len): d for d in datasets}

    def spans(sample_id: int) -> list[int]:
        split, domain, seq_len, index = decode_sample_id(sample_id)
        try:
            ds = by_key[(split, domain, seq_len)]
        except KeyError:
            raise KeyError(
                f"dataset_spans has no dataset for sample {sample_id} (split {split!r}, domain {domain}, "
                f"seq_len {seq_len}): pass every dataset whose sample ids are used, e.g. train and dev"
            ) from None
        return [hash63(g) for g in ds.spanned_groups(index)]

    return spans


# ---------------------------------------------------------------------------------------------
# runner configuration and construction
# ---------------------------------------------------------------------------------------------
def common_runner_config(**overrides: Any) -> RunnerConfig:
    """``RunnerConfig`` of the common recipe: global clip 1.0, ``find_unused_parameters``, AdamW (0.9, 0.95), wd 0.1."""
    base: dict[str, Any] = {
        "clip_policy": CLIP_RULE["policy"],
        "clip_norm": CLIP_RULE["clip_norm"],
        "find_unused_parameters": True,
        "betas": (0.9, 0.95),
        "weight_decay": 0.1,
    }
    base.update(overrides)
    cfg = RunnerConfig(**base)
    check_common_config(cfg)
    return cfg


def check_common_config(cfg: RunnerConfig) -> None:
    """The common recipe's explicit rules; a deviation is a different recipe and must be named as one."""
    if cfg.clip_policy != "global":
        raise ValueError(
            "common_hypotheses clips once over all unique parameters (clip_policy='global')"
        )
    if not cfg.find_unused_parameters:
        raise ValueError(
            "common_hypotheses needs find_unused_parameters=True (routing graph is not static)"
        )


def recipe_identity(adapter: MoEAdapter, config: RunnerConfig) -> dict[str, Any]:
    """What makes two runs of this recipe comparable. ``aux_microbatch_size`` is part of it for ``learned_top2``
    with an auxiliary term: that objective is microbatch-local (invariant to ``W``, not to ``microbatch_size``)."""
    cfg = adapter.config
    ident: dict[str, Any] = {
        "recipe": RECIPE_NAME,
        "routing_policy": cfg.routing_policy,
        "moe_layers": list(cfg.moe_layers),
        "clip": dict(CLIP_RULE),
        "find_unused_parameters": config.find_unused_parameters,
    }
    if cfg.routing_policy == "hash":
        ident.update(hash_seed=cfg.hash_seed, hash_weights=cfg.hash_weights)
    elif cfg.aux_loss_coef > 0 or cfg.z_loss_coef > 0:
        ident.update(
            aux_loss_coef=cfg.aux_loss_coef,
            z_loss_coef=cfg.z_loss_coef,
            aux_microbatch_size=config.microbatch_size,
        )
    return ident


def build_common_runner(
    adapter: MoEAdapter,
    source: SequenceSource,
    config: RunnerConfig,
    env: DistEnv | None = None,
    *,
    telemetry: bool = True,
    telemetry_every: int = 1,
    doc_key_fn: DocKeyFn | None = None,
    expect_aux_microbatch_size: int | None = None,
    event_sink: Callable[[str, dict[str, Any]], None] | None = None,
    extra_modules: Sequence[Any] = (),
) -> tuple[Runner, RoutingStatsModule]:
    """Runner + routing module + recorder + aux-loss scale, wired. Returns ``(runner, routing_module)``.

    ``hash`` routing **requires** ``doc_key_fn``: ``make_doc_key_fn(eos_id=..., spanned=dataset_spans(...))`` for
    packed data (exact per-document keys), or ``sequence_group_key_fn()`` only where a sequence cannot span
    documents (synthetic data). ``expect_aux_microbatch_size`` (from the run's recipe identity) is checked
    against ``config.microbatch_size`` for ``learned_top2`` with an auxiliary term. The recipe identity is
    emitted as a ``recipe_identity`` event and kept as ``runner.recipe_identity``.
    """
    check_common_config(config)
    cfg = adapter.config
    if cfg.routing_policy == "hash" and doc_key_fn is None:
        raise ValueError(
            "routing_policy='hash' needs doc_key_fn: make_doc_key_fn(eos_id=..., spanned=dataset_spans(ds)) for "
            "packed data, or sequence_group_key_fn() where no sequence spans documents"
        )
    ident = recipe_identity(adapter, config)
    if (
        expect_aux_microbatch_size is not None
        and ident.get("aux_microbatch_size", expect_aux_microbatch_size)
        != expect_aux_microbatch_size
    ):
        raise ValueError(
            f"learned_top2 auxiliary loss is microbatch-local: microbatch_size {config.microbatch_size} != "
            f"the recipe's {expect_aux_microbatch_size}; arms are not comparable"
        )
    module = RoutingStatsModule(
        cfg.moe_layers,
        cfg.num_experts,
        cfg.num_experts_per_tok,
        telemetry=telemetry,
        telemetry_every=telemetry_every,
    )
    runner = Runner(
        adapter,
        source,
        config,
        env,
        modules=[module, *extra_modules],
        event_sink=event_sink,
    )
    adapter.model.set_recorder(RunnerRecorder(runner, telemetry=telemetry, doc_key_fn=doc_key_fn))

    def aux_scale(
        valid: torch.Tensor | None, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if valid is None:
            raise RuntimeError("the auxiliary loss needs a Runner training microbatch")
        n = module.step_tokens(runner)
        return valid.sum().to(dtype) * (runner.env.world_size / n)

    adapter.logits_module().bind_aux_scale(aux_scale)  # type: ignore[attr-defined]
    runner.recipe_identity = ident  # type: ignore[attr-defined]
    runner.emit("recipe_identity", **ident)
    return runner, module


@torch.no_grad()
def evaluate(runner: Runner, sample_ids: Sequence[int]) -> EvalResult:
    """``Runner.evaluate`` that also works for a **hash**-routed model.

    The Runner does not bind the microbatch during evaluation, so a hash model has no document keys there. This
    helper uses the very same rank / microbatch split, EVAL mode and reduction as ``Runner.evaluate`` and sets the
    keys of each microbatch from the recipe's ``doc_key_fn`` around its forward. For ``learned_top2`` it equals
    ``Runner.evaluate`` (tested); no clock, cursor or optimizer state changes.
    """
    adapter = runner.adapter
    recorder = adapter.model._recorder
    key_fn = getattr(recorder, "doc_key_fn", None)
    needs_keys = adapter.model.config.routing_policy == "hash"
    if needs_keys and key_fn is None:
        raise ValueError(
            "hash-routed evaluation needs the recipe's doc_key_fn (build_common_runner)"
        )
    _, slots = runner._local_slots(list(sample_ids))
    was_training = adapter.model.training
    adapter.model.eval()
    s_local, n_local = 0.0, 0
    try:
        with model_mode(ModelMode.EVAL):
            for mb in runner._load_microbatches(slots):
                if mb.n_tokens == 0:
                    continue
                keys = routing_keys(key_fn(mb)) if needs_keys else contextlib.nullcontext()
                with keys, runner._autocast():
                    logits = runner._raw_fwd(mb.input_ids)
                s_local += float(masked_sum(token_nll(logits, mb.targets), mb.loss_mask))
                n_local += mb.n_tokens
    finally:
        adapter.model.train(was_training)
    s, n = runner.env.sum_floats([s_local, float(n_local)])
    return EvalResult(s / n if n else float("nan"), int(n), s)


__all__ = [
    "CLIP_RULE",
    "RECIPE_NAME",
    "DocumentKeyError",
    "build_common_runner",
    "check_common_config",
    "common_runner_config",
    "dataset_spans",
    "document_keys",
    "evaluate",
    "make_doc_key_fn",
    "recipe_identity",
    "sequence_group_key_fn",
    "sequence_group_keys",
]
