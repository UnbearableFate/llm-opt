# physopt.recipes — the two MoE recipes (T-0006)

`common_hypotheses` (H01 / H04 shared MoE) and `reference_reproduction` (port of the vendored
muon-moe-routing recipe, tfg commit `7c5c66a`, MIT) are separate on purpose (H00 section 2.3). Neither changes
`physopt.runtime` or `physopt.optim`; both attach through `runner.stats.add`, `runner.current_microbatch`,
`model_mode` / `current_mode`, the `ResearchModule` protocol (`after_backward` / `after_commit`),
`ModelAdapter.logits_module()`, `find_unused_parameters` and `ParamGroupSpec`.

| | `common_hypotheses` | `reference_reproduction` |
| --- | --- | --- |
| code | `models/moe.py`, `recipes/common_hypotheses.py`, `recipes/routing.py` | `models/reference_moe.py`, `recipes/reference_reproduction.py`, `recipes/reference_data.py` |
| model | own HF `PreTrainedModel` (`MoEForCausalLM`, `save_pretrained` round-trips bitwise) | vendored `tfg.model.LanguageModel`, unchanged, wrapped by `ReferenceAdapter` |
| sizes | M67 8 L / 512 / dense FFN 1376 / expert FFN 688 (also M195, M653, M1182; `tiny` for tests) | `tfg.tier`: laptop, kaggle_t4, **mechanism** (512, 8 blocks), confirmation |
| layers | 0-based odd layers are MoE (1,3,5,7 of M67), layer 0 Dense | block 0 Dense only, all later blocks MoE |
| experts / top-k | 8 / 2, no shared expert, no token dropping | 32 / 4 (mechanism), one shared expert per MoE block, no dropping |
| expert parameters | independent 2-D `gate/up/down` per expert, router separate | independent per-expert `FeedForward`; router, shared expert separate |
| embeddings | tied, vocab 32000 | **untied** `lm_head`, vocab 16384 |
| attention | MHA, RoPE, no QK norm, no gate | MHA, RoPE, **QK norm**, **sigmoid output gate** |
| FFN / norms | SwiGLU, RMSNorm, no bias, no dropout | same family; dense FFN width 4·d |
| routing | `hash` (fixed pair from document key, weights 1/2+1/2, router not evaluated) or `learned_top2` (softmax top-2, renormalised) | sigmoid scores, top-k of `score + bias`, weights = renormalised scores |
| balancing | `learned_top2`: load-balance loss 0.01 + router z-loss 0.001 (definition below); `hash`: none | **loss-free bias** (`LossFreeBiasModule`, tfg `update_biases`, rate 1e-3); sequence balance loss not supported |
| dataset | `physopt.data` fixed-token stream (32k TinyLlama tokenizer) | tfg pre-tokenised shards (16,384 BPE) via `TfgShardSource`; **only for this recipe** |
| optimizer (built-in) | Runner AdamW (0.9, 0.95), wd 0.1 on matrices incl. embedding and routers, none on norm gains | same AdamW; tfg groups (`reference_param_groups`) incl. router LR multiplier; Muon / momentum partitions need the optimizer layer |
| **clipping** | **one global norm over all unique parameters, threshold 1.0** (`clip_policy="global"`) | **per optimizer** (`clip_norms[kind]`): every optimizer's parameters clipped at its own threshold (default 1.0) by `ReferenceClipHook`; Runner clipping off |
| DDP | `find_unused_parameters=True` | `find_unused_parameters=True` |
| LR schedule | Runner token clock (first step LR 0, cosine to 0.1·base) | same Runner clock here (tfg: step-based `(step+1)/warmup`, cosine floor 0.1): a known difference, not emulated |
| precision | FP32 or FP64 params, bf16 autocast on CUDA | FP32 params only (tfg casts router inputs to FP32), bf16 autocast on CUDA |

## Definitions

**Routing counts.** Every formal TRAIN forward adds, per MoE layer, the per-expert slot counts `n_e` with
`runner.stats.add("moe/L<layer>/n_e", ...)`; the Runner sums them over microbatches and ranks (`ctx.stats`).
*Padding rule*: only positions with `loss_mask == 1` are counted (right padding, masked prefixes, the scheduled
empty microbatch contribute zero); masked positions are still routed. Hence
`sum_e n_e = k · N` per layer with `N` = the step's global valid-token count (`ctx.n_tokens`), asserted every step
in `RoutingStatsModule.after_backward` (`RoutingCountError`). `probe` / `eval` / `recompute` forwards never add;
activation-checkpoint re-forwards run in `RECOMPUTE` mode (common model) or are skipped by a per-forward epoch
(tfg's own `recompute`). No layer writes an ordinary Python attribute in a forward; tfg's cache attributes are kept
unwritten by a forward pre-hook that clears `training` on every `MixtureOfExperts` / `DecoderBlock` call, including
tfg's own recompute inside backward (outputs are bit-identical; asserted after a `recompute=2` step). Committed exposure (`module.exposure`, `[layers, E]`) grows only on accepted steps and
is part of the checkpoint / shadow snapshot.

**Loss-free bias update.** After each *successful* step: for every mixture `expert_load := n_e` (global sum) and
the vendor `update_biases(rate)`: `bias += rate · sign(mean_load − n_e)`. Rejected, shadow (rolled back with the
model buffers), probe and eval forwards do not update. `router_bias` is a persistent model buffer: it goes into
the checkpoint with the buffers and is replicated.

**Auxiliary loss (`learned_top2` only).** Per microbatch and MoE layer, over its `n_mb` valid tokens:
`balance = E · Σ_e f_e P_e` (`f_e` slot fraction of expert e, no gradient; `P_e` mean softmax probability),
`z = mean_t logsumexp(logits_t)²`; `aux_mb = Σ_layers (0.01·balance + 0.001·z)`. Objective of a step:
`J = Σ_mb S_mb / N + Σ_mb (n_mb / N) · aux_mb` — the denominator is `N`, the same global valid-token count as the CE
(an empty microbatch contributes nothing); the statistics inside each term are microbatch-local, so `J` is
invariant to the number of ranks `W` but **not** to `microbatch_size`. Implemented by `MoELogitsModule`
(identity on the logits, gradient `W·n_mb/N` into `aux_mb`); the logged loss is the CE alone. `N` is derived from
`clock.consumed_tokens` (see limits) and checked against `ctx.n_tokens` every step. Because the objective is
microbatch-local, `aux_microbatch_size` is part of the recipe identity (`runner.recipe_identity`, emitted as a
`recipe_identity` event); `build_common_runner(..., expect_aux_microbatch_size=...)` refuses a different
`microbatch_size`, so `learned_top2` arms stay comparable.

**Hash routing.** `key → pair`: `splitmix64(key ⊕ splitmix64(seed·2²⁰ ⊕ (layer+1))) mod C(E,k)` indexes the
lexicographic list of expert subsets; the weight of the j-th smallest chosen expert is `hash_weights[j]` (default
1/k). The key of a token is its **document** key, and `build_common_runner` **refuses** a hash model without a
`doc_key_fn`: `make_doc_key_fn(eos_id=..., spanned=dataset_spans(ds))` for packed data (the document of position t is
the number of EOS tokens before t, keyed by `spanned(sample_id)[j]` = the int63 hashes of
`SequenceDataset.spanned_groups`, exact whatever the sequence cut; a span / token mismatch raises
`DocumentKeyError`, there is no fallback), or `sequence_group_key_fn()` only where no sequence can span documents
(synthetic data). Inside a Runner training microbatch the recorder supplies the keys. **Evaluation**: `Runner.evaluate`
binds no microbatch, so use `physopt.recipes.common_hypotheses.evaluate(runner, sample_ids)`: the same rank /
microbatch split and reduction as `Runner.evaluate`, with each microbatch's keys set around its forward (equals a
W=1 single-batch evaluation and is layout independent, tested; for `learned_top2` it equals `Runner.evaluate`).
Probes outside the Runner loop: `with routing_keys(keys): ...`.

**Clipping.** *common*: `RunnerConfig(clip_policy="global", clip_norm=1.0)`. *reference*: tfg clips each
optimizer's whole parameter set at its own threshold, and every optimizer holds both decayed and non-decayed
groups (AdamW: tables vs norm gains), so the Runner's `per_group` (one clip per optimizer parameter group) cannot
express it; `ReferenceClipHook` calls `torch.nn.utils.clip_grad_norm_` per `ClipUnit` in tfg's parameter order (bit-
identical to tfg, tested for six partitions). The hook runs as the **last** module's `after_backward`
(`ReferenceClipModule`), so every other module (`extra_modules`) sees pre-clip gradients, as in the common recipe where
the Runner clips after all modules. The Runner's `grad_norm` metric is post-clip here; pre-clip unit norms and
coefficients are in `module.metrics()` (`clip/<kind>/grad_norm`, `clip/<kind>/coef`).

**Telemetry** (`module.metrics()`, and a `moe_routing` event every `telemetry_every` committed steps; off with
`telemetry=False`, counts stay on): per layer load max/mean, min/mean, max/min, experts active, load perplexity,
router entropy (`bias_span` for the reference). The last committed step's metrics are module state: a shadow exit or a
resume restores them, and a shadow step emits no event.

## Use

```python
from physopt.models.moe import build_moe, describe_moe
from physopt.recipes.common_hypotheses import build_common_runner, common_runner_config

from physopt.recipes.common_hypotheses import dataset_spans, evaluate, make_doc_key_fn

adapter = build_moe("moe_m67", routing_policy="hash", device="cuda")
runner, routing = build_common_runner(
    adapter,
    source,
    common_runner_config(microbatch_size=4, lr=3e-4, target_tokens=T),
    env,
    doc_key_fn=make_doc_key_fn(
        eos_id=2, spanned=dataset_spans(train_ds, dev_ds)
    ),  # required for hash; pass EVERY dataset whose sample ids are used (train and dev)
)
dev = evaluate(runner, dev_ids)  # not runner.evaluate: it has no document keys

from physopt.models.reference_moe import build_reference, tfg
from physopt.recipes.reference_reproduction import build_reference_runner, reference_runner_config

adapter = build_reference("mechanism", device="cuda")  # tfg tier name or a tfg.tier.Tier
runner, bias_module, clip = build_reference_runner(
    adapter,
    source,
    reference_runner_config(...),
    env,
    partition="adamw",
    muon_lr=None,  # muon_lr: Muon's own peak rate
)
```

## Limits and what the runtime would have to offer (reported, not worked around silently)

1. `Runner` does not hand `N` to the model: the aux-loss scale derives it from `clock.consumed_tokens` (checked each
   step). `runner.step_tokens` would replace the derivation.
2. `Runner.evaluate` leaves `current_microbatch` unset, so a **hash**-routed model cannot use it (it raises); the
   recipe's `evaluate` helper replaces it and mirrors its split with the Runner's private `_local_slots` /
   `_load_microbatches` / `_raw_fwd` (a runtime that bound the microbatch in `evaluate` would make the helper
   unnecessary). Probes outside the Runner loop need `routing_keys(...)`.
3. `RunSpec.model.name` / `driver.run_training` only know Dense models: running a MoE recipe through `run_training`
   needs a model builder and a recipe hook (module, hooks, clip) in the driver (experiment E-2).
4. Muon / momentum partitions of the reference recipe need the optimizer layer's optimizer (`optimizer=`); only the
   `adamw` partition builds with the Runner's AdamW.
5. Dispatch is a per-expert loop with one host sync per MoE layer (exact, FP64-capable, no packed weights); tfg's
   grouped GEMM is not used.
