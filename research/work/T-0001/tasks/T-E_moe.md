# 任务书：MoE 两个 recipe（common_hypotheses M67 与 reference_reproduction）、路由计数与裁剪规则

上级：H-0001 / T-0001（scientist-H1）。总计划（只读）：/home/yu/workspace/llm-opt-worktrees/T-0001/research/work/T-0001/plan.md（§4 的 MoE 层位置约定照做）。
规范来源：docs/start/H00 §2.3、§4.1、§6.2 末段（train/probe/recompute/eval）、§6.3（MoE 的 DDP 与全局计数）；docs/start/H01_moe_dual_clock.md「模型」节。
依赖：T-0004（运行时核心）已合入。先读 `research/work/T-0004/interfaces.md`：只通过 `runner.stats.add`、`runner.current_microbatch`、`model_mode/current_mode`、`ResearchModule.after_commit`、`ModelAdapter`（可子类化，`logits_module()` 可覆盖）、`find_unused_parameters`、`ParamGroupSpec(clip_norm, lr_scale, extra)` 与 `clip_policy: per_group` 接入。
参考：vendor/muon-moe-routing/code/tfg（`model.py`、`optim.py`、`train.py`、`telemetry.py`、`tier.py`；MIT，复用时保留来源与许可说明）；/home/yu/workspace/bb-muon 中对 tfg 的使用方式。
与 T-D（优化器层）并行：本任务**不改** `src/physopt/runtime/`、`src/physopt/optim/`、pyproject/uv.lock。拥有 `src/physopt/models/moe.py`、`src/physopt/models/reference_moe.py`、`src/physopt/recipes/`、`src/physopt/configs/model/`（MoE 部分）、`tests/moe/`。需要 runtime 改动时作为 blocker 报告。

## 1. common_hypotheses MoE（供 H01/H04 共用）

- HF-compatible `PretrainedConfig` / `PreTrainedModel` 子类（`save_pretrained/from_pretrained` 可往返），与 Dense 相同的约定：RMSNorm、RoPE、SwiGLU、无 bias、MHA、head dim 64、vocab 32000、tied embeddings、无 dropout。规模 M67 = 8 层 / hidden 512 / Dense FFN 1376 / 每专家 FFN 688（M195/M653/M1182 按 H00 §4.1 也给出配置，测试只需 M67 与 tiny）。
- MoE 层：按 plan.md §4，0 起编号的奇数层（1,3,5,7）为 MoE，其余 Dense；8 专家、top-2、无共享专家、不丢 token（无容量上限）。每个专家的 gate/up/down 是独立二维 Parameter（不打包）；router 为独立线性层。
- `routing_policy`：
  - `hash`（H01 P1 的受控路由）：专家对由 (group_id/document 哈希, 层) 确定性决定，权重固定为 1/2+1/2（或配置给定）；router 不参与前向；需要每个 token 的文档/组标识——从 batch 的 `group_id` 与 `SequenceDataset.spanned_groups` 语义出发设计接口，若打包序列跨文档，规定按 token 所属文档取哈希（需要逐 token 文档 ID 时，在 recipe 内由数据边界计算，不改 runtime）。
  - `learned_top2`（P2 用）：softmax router，负载辅助损失 0.01、router z-loss 0.001，不丢 token。辅助损失的分母单独定义并写入文档（H00 §6.2）。
- 打印精确的总参数、每 token 激活参数（计数约定写明）、以及实测前向 FLOPs（可用 `torch.utils.flop_counter`）。

## 2. reference_reproduction（原仓库配方的移植）

- 适配 vendored tfg 模型（`vendor/muon-moe-routing/code`，commit 7c5c66a）：尽量直接复用其 `LanguageModel` 与 `tier.py` 的配置（32 专家、top-4、共享专家、仅首块 Dense、untied head、vocab 16384、QK norm、attention output gate、sigmoid 打分 + loss-free bias）。不改 vendor 文件。
- `ModelAdapter` 子类：按 tfg `optim.py` 的 `group_of` 语义生成 ParameterSpec 角色（router/experts/shared/attention/dense/tables/norms），按 Parameter identity 去重。
- loss-free bias：用一个 recipe 组件（实现 `ResearchModule` 协议的 `after_commit`，不是研究方法）在每个成功提交步后，用本步**跨全部 microbatch 与 rank 求和**的专家计数调用与 tfg `update_biases` 等价的更新；拒绝步、影子步、probe/eval 前向不更新。bias 作为复制状态进入 checkpoint。
- 裁剪：原仓库按优化器分别裁剪（tfg `train.py` 的 `clip_norms[kind]`）；提供 `reference_param_groups(adapter) -> list[ParamGroupSpec]`，组划分、每组 clip_norm 与 LR 比例与 tfg 一致（Runner `clip_policy: per_group`）；common recipe 用 `global` 一次全局裁剪（阈值 1.0）。两种规则都写进 recipe 配置并显式标注。
- 原仓库 tokenizer/预分词数据只服务该 recipe：数据适配读取 bb-muon 已下载的分片（`/home/yu/workspace/bb-muon/.local-data/timing`，revision 62fe597…，只读），实现 runtime 的 `SequenceSource` 协议；测试用合成 token 即可。
- 写一张两个 recipe 的配置差异表（`src/physopt/recipes/README.md`）。

## 3. 计数、模式与遥测

- 每个 MoE 层每步记录每专家的 token 数 n_e：在 TRAIN 模式前向里用 `runner.stats.add`，得到跨 microbatch、跨 rank 的全局和；断言 Σ_e n_e = k·N_layer（N 为该步有效 token 数；空批贡献 0）。只按 loss_mask 有效位置计数（写明 padding 规则）。
- `probe/eval/recompute` 模式不提交计数、不更新 bias（activation checkpoint 重算不重复计数）。普通 Python 属性的缓存也要受模式上下文保护（H00 §6.2）。
- 低成本遥测（复用 tfg `telemetry.py` 的定义，但不复制参数）：每层负载比例、router 熵、最大/最小负载比；作为指标写入 metrics（经 `ResearchModule`/post-backward 钩子），可关闭。

## 4. 测试 `tests/moe/`（CPU；gloo 2-rank；CUDA 可用时加一个 GPU smoke）

1. 唯一分组/角色：M67、tiny MoE、reference tiny 的 ParameterSpec 无重复、tied 只出现一次、每个专家参数角色正确。
2. 计数：同一全局 batch，W=1×microbatch 1/2/4 与 gloo W=2 得到的全局 n_e 逐项相等，且 Σn_e=kN；含一个全空 microbatch。
3. 模式：probe/eval/recompute 前向后计数与 bias 不变。
4. reference 适配：同一权重与输入，适配器 logits 与直接调用 tfg `LanguageModel` 逐位相等；bias 更新与 tfg `update_biases` 在相同计数下逐位相等；每组裁剪与 tfg `train_step` 的裁剪结果一致。
5. hash 路由：同一文档的 token 在同层总是去同一对专家，与 batch 组成、W、microbatch 无关。
6. Runner 集成：tiny MoE + AdamW（Runner 内置）在 W=1 与 W=2（`find_unused_parameters=True`）各训练 5 步，loss 有限；W=2 与 W=1 的参数差在 FP64 下 ≤ 1e-12。
7. `save_pretrained/from_pretrained` 往返逐位一致。

## 完成判据

`uv run --frozen pytest -q tests/moe tests/runtime` 全部通过。交付说明给出：M67 精确参数量/激活参数/FLOPs、两个 recipe 的差异表位置、计数与裁剪规则的定义。
