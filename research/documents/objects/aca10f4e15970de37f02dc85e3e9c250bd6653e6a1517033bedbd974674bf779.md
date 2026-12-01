# 任务书：驱动层接入 MoE recipe 与优化器注册表（E-2 前置）

上级：H-0001 / T-0001（scientist-H1）。总计划（只读）：/home/yu/workspace/llm-opt-worktrees/T-0001/research/work/T-0001/plan.md。
依赖：T-0005（优化器层）已合入；T-0004（运行时）、T-0006（MoE）、E-1（T-0007：`fixed_tokens` 数据接入、`tiny32k`、`data.domain/split`）均已在主线。
先读：`research/work/T-0004/interfaces.md`、`research/work/T-0006/interfaces.md`（特别是 §6 “边界与需要 runtime 提供的东西”）、T-0005 的交付说明（`research/work/T-0005/` 下）、`src/physopt/recipes/README.md`。
目的：让 E-2 能用 `physopt run --config …`（单进程与 torchrun/mpirun 多 rank）运行 Dense 与 MoE 两个 recipe、任一注册优化器，并得到与 E-1 相同的证据包、checkpoint 与恢复语义。
可改：`src/physopt/experiments/`（driver、runspec）、`src/physopt/runtime/runner.py`（仅下面 §2 两项）、`src/physopt/recipes/`、`src/physopt/configs/`（新增 `e2_ready/` 示例配置）、`tests/driver/`。不改 pyproject/uv.lock、vendor、`src/physopt/configs/e1/`（E-1 已封存）。现有测试（tests/env、data、runtime、optim、moe、e1）必须全部继续通过。

## 1. RunSpec 与 run_training

- `model.name` 接受 Dense（`dense_*`、`tiny`、`tiny32k`）、common MoE（`moe_m67/m195/m653/m1182` 及 tiny MoE）与 reference tier（tfg `tier.py` 名称）；`experiment.recipe: common_hypotheses | reference_reproduction` 与模型类别一致，否则校验失败。MoE 的 `routing_policy: hash | learned_top2` 与其相关参数（aux 系数、`aux_microbatch_size` 等）在 RunSpec 中显式给出并进入 digest。
- `run_training` 按 recipe 构造：Dense → 现状；common MoE → `build_moe` + `build_common_runner`（`RoutingStatsModule`；hash 路由用基于数据边界的精确 `doc_key_fn`，`fixed_tokens` 数据由 `dataset_spans` 得到；不允许回退到序列级键）；reference → `build_reference` + `build_reference_runner`（`LossFreeBiasModule`、`ReferenceClipHook`；partition 与 `muon_lr` 等来自 RunSpec）。
- 优化器：`optimizer.name` 走 T-0005 的注册表与复合优化器（Dense 与两个 MoE recipe 都要能用 `adamw_torch`、`muon_eo_stock`、`soap_eo_stock`、`shampoo_eo_stock`；reference 的 tfg 原 partition 若需要 tfg 自己的 `Muon`/`Momentum`，以单独注册名接入并在交付说明中写明与 EO Muon 的差异，不要混名）。
- 数据：新增 `data.kind: tfg_shards` → `physopt.recipes.reference_data.TfgShardSource`（只读 `/home/yu/workspace/bb-muon/.local-data/timing`，revision 62fe597…，路径进 RunSpec 与指纹）。
- MoE 的模块状态（暴露量、bias 等）照 T-0004 机制进入 checkpoint；完整恢复与影子快照对 MoE recipe 同样成立。
- 证据包：MoE 运行的 metrics 每步含路由遥测（可关）与 Σn_e=kN 检查结果；manifest 记录 recipe 身份（`runner.recipe_identity`）、总/激活参数量。

## 2. Runner 的两处小改（T-0006 §6 第 1、2 条）

1. Runner 把本步全局有效 token 数 `N` 暴露给模块/模型（如 `runner.step_tokens`，只在 train_step 内有效），T-0006 的辅助损失缩放改用它（保留与旧推导一致的核对测试）。
2. `Runner.evaluate` 在每个 microbatch 前向期间绑定 `current_microbatch`（`is_dummy`、mask 等与训练一致），使 hash 路由模型可直接用 `Runner.evaluate`；`recipes.common_hypotheses.evaluate` 改为委托或保留为薄包装，二者在 W=1/W=2 上结果一致（测试）。不得改变 Dense 的评估结果（测试：改动前后 Dense evaluate 逐位相同）。

## 3. 示例配置 `src/physopt/configs/e2_ready/`

只为“能跑”而写，资源字段填真实上限（不得 REQUIRED）：Dense 42M 与 110M（L4，seq 1024，16 序列/步）× {adamw_torch, muon_eo_stock, soap_eo_stock}；M67 hash 与 learned_top2（L4，同 batch）× {adamw_torch, muon_eo_stock}；reference 的一个能放进 L4 的 tier（tfg_shards）× adamw partition；以及对应的 CPU tiny 版本（tiny32k / tiny MoE，fixed_tokens）供测试用。LR 等超参数沿用 docs/plan.md §2.4 的 AdamW 起点；Muon/SOAP/Shampoo 用 EO 官方 nanoGPT 工厂或 bb-muon 中已用过的合理量级，并在配置注释中写明来源（这些只是 smoke 值，不是调好的配方）。

## 4. 测试 `tests/driver/`（CPU；gloo；CUDA 可用时加 GPU smoke）

1. 每个示例 CPU 配置 `physopt validate` 通过；recipe/模型类别不一致、hash 路由缺数据边界、未知优化器名 → 校验失败。
2. 经 CLI（子进程）：tiny MoE（hash，fixed_tokens）+ `muon_eo_stock`，W=1 与 torchrun W=2：4 步连续 vs 2+2 恢复逐位一致（参数、优化器含 owner 私有状态、MoE 模块状态、计数、RNG、游标）；Σn_e=kN 每步成立。learned_top2 + `soap_eo_stock` 同样做 W=1 的 4 vs 2+2。
3. 经 CLI：Dense tiny32k + 每个 EO 注册优化器，W=2（owner 路径）4 步 vs W=1 4 步：FP64 下参数相对差 ≤ 1e-10（只来自 all-reduce 求和顺序）。
4. reference recipe（tiny tier，合成或 tfg 分片的小切片）经 CLI 跑 3 步，bias 只在成功步更新、裁剪按单元执行。
5. §2 两项的测试。
6. GPU smoke（本机必须实际运行）：M67 hash + muon_eo_stock、Dense 42M + soap_eo_stock 各 5 步，证据包齐全。

## 完成判据

`git submodule update --init && OMP_NUM_THREADS=2 uv run --frozen pytest -q tests/env tests/data tests/runtime tests/optim tests/moe tests/e1 tests/driver` 全部通过，无 skip。交付说明：RunSpec 新字段、每个示例配置的用途与超参数来源、L4 smoke 的 s/步与峰值显存（仅供 E-2 估算，不是计时证据）。
