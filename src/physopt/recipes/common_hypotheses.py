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

from collections.abc import Callable, Sequence
from typing import Any

import torch

from physopt.models.moe import MoEAdapter
from physopt.recipes.routing import RoutingStatsModule, RunnerRecorder
from physopt.runtime.data import MicroBatch, SequenceSource
from physopt.runtime.dist import DistEnv
from physopt.runtime.runner import Runner, RunnerConfig

RECIPE_NAME = "common_hypotheses"
CLIP_RULE = {"policy": "global", "clip_norm": 1.0, "scope": "all unique parameters, one norm"}

DocKeyFn = Callable[[MicroBatch], torch.Tensor]
SpanFn = Callable[[int], Sequence[int]]


# ---------------------------------------------------------------------------------------------
# per-token document keys for hash routing
# ---------------------------------------------------------------------------------------------
def _mix63(group_id: int, ordinal: int) -> int:
    from physopt.models.moe import splitmix64

    return splitmix64((int(group_id) & ((1 << 64) - 1)) ^ splitmix64(0x5EED0000 + ordinal)) & (
        (1 << 63) - 1
    )


def document_keys(
    input_ids: torch.Tensor,
    group_ids: Sequence[Any],
    *,
    eos_id: int | None = None,
    sample_ids: Sequence[int] | None = None,
    spanned: SpanFn | None = None,
) -> torch.Tensor:
    """Per-token document key ``[B, L]`` (int64) of a (possibly packed) microbatch.

    * ``eos_id is None``: every token of sequence ``b`` gets ``group_ids[b]`` (the group of the sequence's
      first token: exact when a sequence lies inside one document or when groups are the routing unit).
    * ``eos_id`` given: the document of position ``t`` is the number of EOS tokens strictly before ``t``
      (the EOS token belongs to the document it ends). Document ``j`` of sequence ``b`` gets
      ``spanned(sample_ids[b])[j]`` when ``spanned`` is supplied (the group hashes of
      ``SequenceDataset.spanned_groups`` in document order: exact and independent of where the sequence
      starts), otherwise ``group_ids[b]`` for ``j = 0`` and a hash of ``(group_ids[b], j)`` for ``j > 0``
      (stable inside a sequence, but a document cut by a sequence boundary gets different keys in the two
      sequences).

    A scheduled empty microbatch (no ``group_ids``) gets key 0 everywhere. The result depends only on the
    sequence itself, never on the other sequences of the batch, the microbatch layout or the rank count.
    """
    b, length = input_ids.shape
    if not group_ids:
        return torch.zeros(b, length, dtype=torch.int64, device=input_ids.device)
    base = torch.tensor([int(g) for g in group_ids], dtype=torch.int64, device=input_ids.device)
    if eos_id is None:
        return base[:, None].expand(b, length).contiguous()
    is_eos = (input_ids == eos_id).to(torch.int64)
    doc = torch.cumsum(is_eos, dim=1) - is_eos  # [B, L] EOS tokens strictly before t
    n_docs = int(doc.max().item()) + 1
    table = torch.empty(b, n_docs, dtype=torch.int64)
    for i in range(b):
        known = (
            list(spanned(int(sample_ids[i])))
            if spanned is not None and sample_ids is not None
            else []
        )
        for j in range(n_docs):
            if j < len(known):
                table[i, j] = int(known[j])
            elif known:
                table[i, j] = int(known[-1])
            else:
                table[i, j] = int(group_ids[i]) if j == 0 else _mix63(int(group_ids[i]), j)
    return table.to(input_ids.device).gather(1, doc)


def make_doc_key_fn(*, eos_id: int | None = None, spanned: SpanFn | None = None) -> DocKeyFn:
    def fn(mb: MicroBatch) -> torch.Tensor:
        return document_keys(
            mb.input_ids, mb.group_ids, eos_id=eos_id, sample_ids=mb.sample_ids, spanned=spanned
        )

    return fn


def dataset_spans(*datasets: Any) -> SpanFn:
    """``spanned(sample_id)`` from ``physopt.data.SequenceDataset`` objects: the int63 group hashes of every
    document the sequence touches, in order (what ``group_id`` already is for the first document)."""
    from physopt.data.splits import decode_sample_id, hash63

    by_key = {(d.split, d.domain_id, d.seq_len): d for d in datasets}

    def spans(sample_id: int) -> list[int]:
        split, domain, seq_len, index = decode_sample_id(sample_id)
        return [hash63(g) for g in by_key[(split, domain, seq_len)].spanned_groups(index)]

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


def build_common_runner(
    adapter: MoEAdapter,
    source: SequenceSource,
    config: RunnerConfig,
    env: DistEnv | None = None,
    *,
    telemetry: bool = True,
    telemetry_every: int = 1,
    doc_key_fn: DocKeyFn | None = None,
    event_sink: Callable[[str, dict[str, Any]], None] | None = None,
    extra_modules: Sequence[Any] = (),
) -> tuple[Runner, RoutingStatsModule]:
    """Runner + routing module + recorder + aux-loss scale, wired. Returns ``(runner, routing_module)``."""
    check_common_config(config)
    cfg = adapter.config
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
    key_fn = doc_key_fn or make_doc_key_fn()
    adapter.model.set_recorder(RunnerRecorder(runner, telemetry=telemetry, doc_key_fn=key_fn))

    def aux_scale(
        valid: torch.Tensor | None, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if valid is None:
            raise RuntimeError("the auxiliary loss needs a Runner training microbatch")
        n = module.step_tokens(runner)
        return valid.sum().to(dtype) * (runner.env.world_size / n)

    adapter.logits_module().bind_aux_scale(aux_scale)  # type: ignore[attr-defined]
    return runner, module


__all__ = [
    "CLIP_RULE",
    "RECIPE_NAME",
    "build_common_runner",
    "check_common_config",
    "common_runner_config",
    "dataset_spans",
    "document_keys",
    "make_doc_key_fn",
]
