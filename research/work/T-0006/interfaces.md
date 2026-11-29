# T-0006 · MoE 两个 recipe：公开接口与交付说明

代码：`src/physopt/models/moe.py`、`src/physopt/models/reference_moe.py`、`src/physopt/recipes/`（含 `README.md`：两个 recipe 的配置差异表、计数 / 辅助损失 / 哈希路由 / 裁剪的定义）、`src/physopt/configs/model/`（MoE 部分）、`tests/moe/`。
没有改 `src/physopt/runtime/`、`src/physopt/optim/`、pyproject/uv.lock、`models/spec.py`、`models/__init__.py`、`experiments/`。vendor 子模块只初始化到已锁定的 `7c5c66a`，未改任何文件。
完成判据：`uv run --frozen pytest -q tests/moe tests/runtime`（结果见 `done_check.md`）。

## 1. M67 的精确数字（`describe_moe("moe_m67")` / `count_moe_params`）

| | 总参数（唯一） | 每 token 激活参数 | 其中专家 | 其中 router |
| --- | --- | --- | --- | --- |
| M67 (8 / 512 / 1376 / 688) | **67,068,416** | **41,705,984** | 33,816,576 | 16,384 |
| M195 (12 / 768 / 2048 / 1024) | 194,501,376 | 109,566,720 | 113,246,208 | 36,864 |
| M653 (24 / 1024 / 2816 / 1408) | 652,624,896 | 341,197,824 | 415,236,096 | 98,304 |
| M1182 (20 / 1536 / 4096 / 2048) | 1,181,799,936 | 615,568,896 | 754,974,720 | 122,880 |

- 总参数：按 `Parameter` 身份去重（tied embedding 只计一次，16,384,000）；闭式 `MoESpec.formula_params()` 与真实模块（meta 设备）逐一相等（测试 `test_closed_forms_match_structure`）。
- 激活参数计数约定：完整 tied embedding + 全部 attention / norm / Dense FFN 参数 + 每个 MoE 层的 router 与 **top-k 个专家**；这是参数计数，不是 token FLOPs。
- 前向 FLOPs（`torch.utils.flop_counter.FlopCounterMode`，只计 matmul 类算子，attention 用 MATH 后端、按完整 S×S 计）：
  1×1024 tokens，`hash` **102,542,344,192**（100.14 MFLOP/token，router 不参与），`learned_top2` **102,575,898,624**（100.17 MFLOP/token）。与闭式 `closed_form_forward_flops` 逐位相等（tiny 两种形状、M67 两种策略）。top-k 且不丢 token，专家 FLOPs 与路由结果无关。
- 本机 L4（bf16 autocast，microbatch 4×1024，累积 2，合成数据，5 步）：M67 hash 约 0.18 s/步、峰值 3.8 GiB；learned_top2 约 0.19 s/步、4.7 GiB。仅作能跑的确认，不是计时证据（计时臂在 E-2）。
- 层位置：0 起编号奇数层为 MoE（M67：1,3,5,7），`MoEAdapter.layout()` 打印，写入 `MoEConfig.moe_layers`。

## 2. 公共 API

- `physopt.models.moe`：`MoEConfig`、`MoEForCausalLM`（HF，`save_pretrained/from_pretrained` 逐位往返，含 `hash_weights/hash_seed/routing_policy`）、`build_moe(name, seed, dtype, device, **config_overrides) -> MoEAdapter`、`MOE_SPECS`、`count_moe_params`、`measure_forward_flops`、`describe_moe`、`routing_keys(keys)`（评估 / 探针用的显式文档键）、`balance_and_z`。
- `physopt.recipes.common_hypotheses`：`common_runner_config()`（global clip 1.0、`find_unused_parameters=True`）、`build_common_runner(adapter, source, config, env, telemetry=, telemetry_every=, doc_key_fn=, expect_aux_microbatch_size=, event_sink=) -> (runner, RoutingStatsModule)`（hash 路由**必须**给 `doc_key_fn`；`runner.recipe_identity` 与 `recipe_identity` 事件含 `aux_microbatch_size`）、`make_doc_key_fn(eos_id=, spanned=)`（精确按文档，对不上就 `DocumentKeyError`，无回退）/ `dataset_spans` / `sequence_group_key_fn()`（仅合成或不跨文档的数据）、`evaluate(runner, sample_ids)`（hash 路由可用的评估：同 `Runner.evaluate` 的切分与归约，按 microbatch 设文档键；与 W=1 单批评估一致）。
- `physopt.recipes.routing`：`RoutingStatsModule`（`ResearchModule`：计数断言、已提交暴露量 `exposure[layers, E]`、遥测 `metrics()`、`moe_routing` 事件）、`RunnerRecorder`、`RoutingCountError`。
- `physopt.models.reference_moe`：`build_reference(tier, vocab_size, seed, recompute)`、`ReferenceAdapter`（角色 router/experts/shared/attention/dense/tables/norms，`logits_module()`、路由计数钩子）、`reference_param_groups(adapter, partition, ...) -> list[ParamGroupSpec]`、`clip_units`、`ReferenceClipHook` / `ReferenceClipModule`（裁剪作为**最后一个** module 的 `after_backward`，其它 module 看到的是裁剪前梯度，与 common 一致）。
- `physopt.recipes.reference_reproduction`：`reference_runner_config()`、`build_reference_runner(adapter, source, config, env, partition=, optimizer=, muon_lr=, ...) -> (runner, LossFreeBiasModule, ReferenceClipHook)`；`physopt.recipes.reference_data.TfgShardSource`（bb-muon 分片，只读，与 `tfg.data.Batches` 逐位一致）。

## 3. 计数、模式、遥测（定义）

- 每个 MoE 层在 TRAIN 前向里 `runner.stats.add("moe/L<layer>/n_e", ·)`；Runner 跨 microbatch、跨 rank 求和。**只计 `loss_mask == 1` 的位置**（padding、被遮蔽前缀、预定空批贡献 0；被遮蔽位置照常被路由）。每步每层断言 `Σ_e n_e = k·N`（`N = ctx.n_tokens`）。
- `probe/eval/recompute` 不提交计数、不更新 bias：common 模型的激活重算在 `RECOMPUTE` 模式运行；tfg 自带 `recompute` 用“每次前向的 epoch”去重；层前向不写任何普通 Python 属性，tfg 的缓存属性靠前向 pre-hook 在每次调用（含 tfg 自带 recompute 的反向重算）时清掉 `MixtureOfExperts/DecoderBlock.training` 保持不被写（输出逐位相同；`recompute=2` 一步后断言缓存均为 None）。
- 提交：`after_commit` 把计数加进暴露量表（只记成功步；影子步随模块状态回滚且不发事件；`exposure`、`consumed_prev` 进 checkpoint，上一已提交步的遥测 `last_metrics` 在 rank 私有状态里，影子退出 / 恢复后与已提交步一致）。
- 遥测（可关，`telemetry=False`）：每层 load max/mean、min/mean、max/min、活跃专家数、load perplexity、router 熵（reference 另有 `bias_span`），以 `module.metrics()` 与 `moe_routing` 事件给出。

## 4. 裁剪规则（两种都写进 recipe 配置并标注）

- `common_hypotheses`：`clip_policy="global"`，阈值 1.0，对全部唯一参数一次全局范数。
- `reference_reproduction`：按优化器分别裁剪（tfg `train.py` 的 `clip_norms[kind]`）。tfg 的每个优化器都同时含“有衰减 / 无衰减”两组（AdamW：tables 与 norm gains），而 Runner 的 `per_group` 是“每个优化器参数组一次裁剪”，表达不了，所以用 `ReferenceClipHook`（对每个裁剪单元按 tfg 的参数顺序调用同一个 `torch.nn.utils.clip_grad_norm_`），Runner 自身裁剪关闭。测试对 6 个 partition × router LR 倍率逐位等于 tfg 的裁剪；`adamw` partition 另与真实 `tfg.train.train_step` 逐步对照（范数、更新、bias）。该钩子使 Runner 的 `grad_norm` 指标为裁剪后范数；裁剪前范数与系数在 `module.metrics()` 的 `clip/<kind>/…`。
- `reference_param_groups` 给出 tfg 的优化器参数组（衰减划分、router 组及 LR 倍率、LR 比例相对 `adamw_lr`），`clip_norm` 为其所属优化器的阈值（`extra["clip_unit"]`）。

## 5. 辅助损失（`learned_top2`）的分母定义

`J = Σ_mb S_mb/N + Σ_mb (n_mb/N)·aux_mb`，`aux_mb = Σ_layers (0.01·balance + 0.001·z)`；`balance = E·Σ_e f_e P_e`（f 为槽位占比、无梯度，P 为 softmax 概率均值），`z = mean_t logsumexp²`，均在该 microbatch 的有效 token 上算。分母是与 CE 相同的全局有效 token 数 `N`；对 rank 数 W 不变，对 `microbatch_size` 不变性**不成立**（定义如此，测试确认）。记录的 loss 只含 CE。`aux_microbatch_size` 是 recipe 身份的一部分（`runner.recipe_identity`），`expect_aux_microbatch_size` 不符即拒绝，保证 learned_top2 各臂可比。

## 6. 边界与需要 runtime 提供的东西（如实报告，均未绕过）

1. Runner 没把 `N` 交给模型：辅助损失的缩放用 `clock.consumed_tokens` 的差推出 `N`，每步与 `ctx.n_tokens` 核对（不符即报错）。若 runtime 暴露 `runner.step_tokens` 可换掉推导。
2. `Runner.evaluate` 不设 `current_microbatch`：hash 路由的模型不能用它（会报错）；用 recipe 的 `evaluate(runner, sample_ids)`（镜像其切分，用到 Runner 的 `_local_slots/_load_microbatches/_raw_fwd` 私有方法）。Runner 若在 evaluate 里绑定 microbatch，这个 helper 就不需要了。runner 循环之外的探针仍需 `with routing_keys(keys)`。
3. `RunSpec.model.name` 与 `driver.run_training` 只认 Dense：把 MoE recipe 接进 `run_training` 需要驱动层加模型构造与 recipe 钩子（E-2 的接线工作）。
4. reference 的 Muon / momentum partition 需要优化器层（T-D）给出优化器（`optimizer=`）；只有 `adamw` partition 能用 Runner 内置 AdamW 直接建。
5. reference 不支持 tfg 的 `balance_loss`（Runner 无第二个 loss 的接口；tfg 默认 0）。tfg 只支持 FP32 参数。reference 的 LR 日程沿用 Runner 的 token 时钟（tfg 为按步线性 warmup），不模拟。
6. 分发是逐专家循环（每层一次主机同步），精确且 FP64 可用；未用 tfg 的 grouped GEMM，E-2 计时臂若需要再评估。
7. 测试里为导入 `tfg.train` / `tfg.data` 临时桩住 `tyro` / `tiktoken`（锁里没有；只用 `train_step` 与 `Batches`），导入后移除并还原环境变量。
