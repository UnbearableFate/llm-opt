# T-0001 测试计划：H-0001（公共框架，原生 torch.distributed）

scientist-H1 · 2026-11-29 · 参考：docs/start/H00 § 10（M0–M2）、docs/constraints.md

## 1. 判定规则（照 H-0001 原文使用）

- 支持 = M0、M1、M2 全部验收通过（含 Miyabi aarch64/GH200 部分）。
- 受挑战 = 任一项在不改变基线算法语义的前提下无法满足；记录阻塞项，由用户决定替代方案。
- 首段用本机 L4 + CPU。2026-12-01 的 RQ-0002 / D-0033 已授权 H00 Miyabi 段，所有 GH200 尝试合计最多 10 GPU·h。

因此本计划分两段：
- **本地段（已验收）**：M0 的 x86 部分、M1 全部、M2 中除 GH200/NCCL 之外的全部。记录见 EV-0001、EV-0014。
- **Miyabi 段（已启动）**：aarch64 锁导入并训练、GH200 doctor（HBM/驱动/CUDA/NCCL）、同一封存提交的 100–200 稳定步吞吐与内存、2 节点 NCCL 单卡对 2-rank 配对。E-0014 完成后结合本地两项证据作裁决。

## 2. 验收项 → 在哪里检验

| 验收项 | 检验位置 | 本地/Miyabi |
| --- | --- | --- |
| M0 锁定 EO v0.5.0（78d0548）与 muon-moe-routing（7c5c66a）；x86/L4 可导入并训练；doctor 记录 | T-A（环境）+ E-1 | 本地 |
| M0 aarch64/GH200 锁可导入并训练；HBM/驱动/CUDA/NCCL | Miyabi 段 | Miyabi |
| M1 Dense 42M + 固定 token 数据 + AdamW 跑通 | T-B + T-C → E-1 | 本地 L4 |
| M1 变长有效 token 多 microbatch 累积（W×S/N）= 单个全量 batch | T-C 测试 → E-1 | 本地 CPU（gloo W=1/2） |
| M1 宏步、拒绝步、影子 step 不推进 LR 时钟 | T-C 测试 → E-1 | 本地 CPU |
| M1 连续 100 步 vs 50+50 恢复（下一批样本 ID、参数、状态 dtype、计数）；CPU 紧容差，GPU 容差由无方法重复运行校准；完整证据包 | T-C → E-1 | 本地 CPU + L4 |
| M2 EO Muon/SOAP/Shampoo stock 与 adapter 逐步等价；参数唯一分组 | T-D → E-2 | 本地 CPU + L4 |
| M2 common MoE 与 reference_reproduction 两个 recipe 分开；路由计数/裁剪核验 | T-E → E-2 | 本地 CPU + L4 |
| M2 gloo 2-rank：参数更新、按层 owner 更新+广播、跨 rank 一致决策、rank 私有状态保存/恢复 = 单进程 | T-D（+T-C）→ E-2 | 本地 CPU |
| M2 GH200 100–200 稳定步吞吐/内存；2 节点 NCCL 配对 | Miyabi 段 | Miyabi |
| 用途：本机 L4 实测吞吐/内存（Dense 42M/110M、M67） | E-2 计时臂 | 本地 L4 |

## 3. 任务图（本地段）

```
T-A 环境与包骨架 (prep)
 ├─ T-B 固定数据流 (prep)           ─┐
 └─ T-C 运行时核心 (prep)            ├─ E-1 M1 验收 (execute)
     ├─ T-D 优化器层 + 按层 owner    ─┐
     └─ T-E MoE 两个 recipe          ─┴─ E-2 M2 验收 + L4 计时 (execute)
```

- T-B 与 T-C 并行：两者只通过 §4 的数据接口相接；T-C 用合成数据测试。
- T-D 与 T-E 并行：文件所有权分开（见各任务书）；T-C 先提供“步内统计归约”接口与裁剪策略 `global | per_group`，T-E 只用接口不改 runtime。
- E-1、E-2 在依赖合入后由我开实验（manifest、保护符号、语义测试），再派给研究者执行。
- pyproject/uv.lock 只由 T-A 修改；之后任务需要新依赖时作为 blocker 提出，由我统一处理。

## 4. 固定的约定（各任务共享）

- 包：`src/physopt/`（uv_build `module-name = "physopt"`，CLI `physopt`）。测试在 `tests/<area>/`。配置在 `src/physopt/configs/`。
- 数据根目录：环境变量 `PHYSOPT_DATA_ROOT`，默认 `/home/yu/workspace/llm-opt-data`（不进 git）；数据清单（revision、文件列表、过滤规则、校验和、种子）作为 JSON 进 git：`src/physopt/configs/data/`。
- 精度：FP32 主参数与优化器状态；CUDA 上 BF16 autocast 前后向。CPU 契约测试用 FP32，需要紧容差的数学参照用 FP64。
- 数据接口（T-B 实现、T-C 消费）：`SequenceSource` 给出第 t 步全局 batch 的序列 ID 列表（与 W、microbatch 数无关）；rank r、microbatch j 取固定切片；每个样本字段 `input_ids`、`targets`（已做一次 causal shift）、`loss_mask`、`domain_id`、`group_id`、`sample_id`；`state_dict()/load_state_dict()` 保存游标（epoch、位置）。
- 损失：模型外部算 CE（不用模型内置 labels 的 shift），按 loss_mask 求和 S；全局有效 token 数 N 在 backward 前归约；microbatch 用 `W × S / N` 反传。
- 时钟：Runner 唯一拥有 LR/scheduler；按已提交的主训练 token（`committed_main_tokens`）推进；拒绝步、影子 step、宏步不推进。
- MoE 层位置约定：common_hypotheses 的“偶数层”按 1 起计数，即 0 起编号的奇数层（1,3,5,7）为 MoE，第 0 层为 Dense。写入配置并在参数清单中打印。

## 5. E-1 / E-2 预设（到时写成 manifest）

- E-1（M1）：臂 = CPU 累积等价（FP64，W=1/2，变长 mask）、CPU 时钟不变量、CPU 100 vs 50+50（W=1/2）、L4 42M 无方法重复运行×2（校准容差）、L4 42M 100 vs 50+50。判据预先写死：CPU 逐位相等（或 FP64 ≤1e-12 相对）；GPU 恢复差 ≤ 重复运行差的上界（若重复运行逐位一致则要求逐位一致）。
- E-2（M2）：臂 = EO stock vs adapter（Muon/SOAP/Shampoo，CPU + L4，各 20 步）、唯一分组检查（Dense/M67/reference）、gloo 2-rank owner 更新 vs 单进程（10 步 + 5+5 恢复）、MoE 路由计数（microbatch×rank 求和 = 单进程；Σn_e=kN）、两种裁剪规则、L4 计时（Dense 42M/110M、M67，AdamW 与一个矩阵优化器，200 步，丢弃前 20 步）。

## 6. 成本

本地段使用 CPU 与本机 L4，费用写入 RunLedger。Miyabi 段获批上限 10 GH200·h，包含环境试跑、正式运行、校准和失败。每次提交前，从上限扣除已用量和在途作业最坏占用，再检查新作业的节点数 × PBS 墙钟是否在余量内。

## 7. 进展记录

- 2026-11-29 T-0002（环境）、T-0003（数据 v1）、T-0004（运行时核心）已合入。
- 2026-11-29 E-1（T-0007，设计 5aaa1fe，RV-0004 通过）全部通过 → EV-0001：CPU W=1/2 的 100 vs 50+50 逐位一致（含绝对游标/下一批 ID）；L4 确定性模式逐位一致；L4 默认模式恢复差（模型 max_abs 0.0165）在重复运行噪声（0.0229）之内；证据包与 provenance 齐全；L4 Dense 42M 约 51.3–52.0k tok/s，峰值 allocated 6.36 GB。M1 本地部分完成。
- 进行中：T-0005（优化器层）、T-0006（MoE）→ 之后 E-2（M2 + L4 计时）。
- 2026-11-29 T-0006（MoE recipes）已合入。新增 T-0008（驱动层接入 MoE recipe 与优化器注册表、Runner step_tokens/evaluate 绑定 microbatch、E-2 示例配置），依赖 T-0005；E-2 在 T-0008 合入后设计（M2 验收 + L4 计时：Dense 42M/110M、M67 hash/learned × AdamW/Muon/SOAP）。
- 2026-11-29 T-0005（优化器层）已合入：stock vs adapter 在 CPU 与 L4 上 20 步逐位一致；owner 更新+广播在相同已归约梯度下与单进程逐位一致；2-rank FP64 与单进程差 ~8e-17；2-rank 5+5 恢复逐位一致。重要边界（影响 E-2 与 Miyabi 配对检查的容差设计）：EO stock SOAP/KL-SOAP/KL-Shampoo 在 FP32 下对梯度 1 ulp 的差异就产生 O(0.1–1) 的参数差（单进程、无分布式代码即如此），Muon 默认 fp32_matmul_prec="medium"（BF16 Newton–Schulz）把 all-reduce 顺序差放大到 ~2e-3。因此单卡 vs 2-rank 的 FP32 配对不能对这些优化器用参数紧容差：E-2 中按“同量级梯度扰动下的重复运行”校准，或比较 loss 轨迹；Muon 配对用 highest 精度或同样校准。T-0008（驱动层接入）已开始。
- 2026-11-29 评审轮次新规则（constraints.md）：一轮结束仍有 medium+ 时可追加一轮。T-0005（RV-0006 F9–F11）与 T-0003（RV-0002 F7/F8）在规则到达前已验收，修复均在交付提交中且有测试。待办：T-0008 交付时，其设计评审须显式核对 RV-0006 F9–F11 的修复（通信计时含 owner 等待、恢复核对事件为汇总结论、旧 checkpoint 字面 key）；若 T-0008 的评审未覆盖，由我对 T-0008 再请求一轮并写明。
- 2026-11-29 T-0008 首次交付（9f0d726）：完成判据我方复跑 661 passed / 0 skip。RV-0022 结束时 F8 未关 → 按新规则追加一轮 RV-0025：RV-0006 F9–F11 在驱动 W=2 owner 路径上**已核实**（F9 慢 owner 计时、F10 W=2 SOAP 经 run_training 篡改 rank-1 私有 digest 两 rank 均报错且 ok=false 落盘、F11 用 95f9f27 的真实写出器做旧 checkpoint 探针）；Dense/E-1 语义与 hash 精确文档键核实。新开 2 条（F1 medium：fail_run 下最后一个被拒绝步的计数检查未写入 metrics；F2 low：attempt_check 在影子退出/加载后残留）→ 已退回 T-0008，修后 `--recheck-of RV-0025` 复查再交付。
- E-2 设计补充（H00 §10 M2 原文）：单卡短运行须覆盖 100–200 步**且至少两个刷新事件**（SOAP/Shampoo 预条件器刷新）；L4 臂的配置须让 200 步内至少两次刷新并在证据中计数。
- 2026-11-29 T-0008 已合入（ee58e4c）：RV-0025 复查通过（F1 fail_run 下被拒绝步的计数行在运行结束前写出；F2 attempt_check 用后即清、恢复时清除）；我方在交付提交 86246ed 上复跑完成判据 666 passed / 0 skip；合并提交上 accept 测试通过。下一步：设计 E-2。
- 2026-11-29 E-2 设计完成（E-0009，sr/T-0023 @ 6105673，RV-0026 设计评审进行中）：12 个臂、判据 C0–C10（契约测试；stock vs adapter CPU 逐位、L4 ≤ 2× stock 自身底噪；参数唯一分组对照独立规则；common/reference recipe 分开；gloo 2-rank owner 与 W1 一致及恢复；路由计数；全局/分单元裁剪；L4 恢复；L4 14 个 200 步计时运行，SOAP 刷新计数）。设计中发现：L4 确定性模式下 SOAP 的跨进程 50+50 恢复不一定逐位（4 步探针 max_abs 5e-3）——恢复后的状态与第一步梯度逐位相同，差异来自新进程中 FP32 GEMM 的 1 ulp 差（与进程历史有关：先跑两步训练的进程可逐位复现），再被 SOAP 放大。C9 因此改为：确定性重复逐位；第一恢复步 loss 逐位；跨进程恢复逐位或每部分 ≤ 2× 两次默认核重复的 max_abs；同进程保存/加载/续跑逐位。缩短版 L4 冒烟（20 步/拆分 10）两个臂全部通过（此次 SOAP 跨进程也逐位；默认核底噪 SOAP 0.49、M67 Muon 3.5e-3）。Miyabi 配对须同样考虑这一进程历史效应。
- 2026-11-29 RV-0026（E-2 设计评审）未通过，13 条（F1/F2 high）。已在 540b109 全部修复并各有对照测试（tests/e2 180 passed）：C9 改为只主张“在拆分点精确恢复”——拆分 checkpoint 与连续运行第 50 步状态逐位一致、新进程冷加载后原样再保存逐位一致、第一恢复步 loss 逐位、同进程在第 50 步（同一 100 步视野）保存/恢复/续跑逐位；跨进程第 100 步的数值差只报告，结构（含 owner 私有张量布局与计数器、RNG、游标）须精确（F1/F2）。其余：SOAP 计数按独立规则逐矩阵核对、tfg 模块路径与 vendor 干净、路由计数按尺寸表绑定 k/层数/N 且覆盖所有进程与区间、C5 键集与 exposure 形状、C2 字节相等与逐张量底噪及非有限拒绝、内存标为进程生命周期峰值、nvidia-smi 每 2 s 采样且查询失败记为未知、每次尝试独立目录、裁剪有限性/梯度存在性/紧单元必须触发；受保护范围扩大到 e1_m1.py、compare.py、契约测试全部文件、数据清单、uv.lock、pyproject.toml。L4 缩短冒烟（20 步/拆分 10）两个臂全部判据通过。已请求复查（RV-0026 第 2 次）。
- 2026-11-29 RV-0026 复查：F1、F3–F13 已修复，F2 以收窄主张（拆分点精确恢复，之后的跨进程漂移只报告）受限关闭；新开 F14（最后一次更新写入的 NaN 可漏过）、F15（重复对未比较 rank 私有模块状态）、F16（重新汇总时 vendor 路径按汇总方检出判定）。已在 405d56e / 02c59f5 修复并各加对照（tests/e2 193 passed）。按评审轮次规则追加一轮新评审 RV-0027（不带 --recheck-of）。
- 2026-11-29 RV-0027（追加轮）5 条（F1–F4 medium，F5 low）：探针在自身所用 vendor 根上核对 HEAD/干净并记录 physopt 来源，C4 要求其等于本仓库 vendor 目录；W2 逐步 loss 差遇非有限即无穷；模块私有状态用保类型、按位的精确比较；参考 recipe 裁剪遥测须为有限数值；中位数按常规定义。已在 014bb3e 修复并加对照（tests/e2 204 passed），已请求复查（本轮第 2 次，也是追加轮的最后一次）。
- 2026-11-29 RV-0027 复查通过 → T-0023 已派给 researcher-T-0023，E-0009 设计封存于 014bb3e（按 BRIEF.md 运行，约 1.2 L4·h + 1.5 CPU·h）。RV-0026 F14–F16 在该轮结束后修复，已由 RV-0027 核实（在 RV-0026 上留有说明）。下一步：等 E-2 结果；通过后向用户提出 Miyabi 迁移请求。
- 2026-11-30 E-0009@1（T-0023，EV-0009，014bb3e）结果：C0、C2–C9 通过，总体 pass=false（C1、C10 失败），均为设计缺陷，不是框架缺陷。已验收 T-0023（合并 f06fce8；accept 临时检出缺 vendor 子模块，tests/e2 收集即报错，经用户批准 --force；交付提交 ad170bd 上语义测试 204 passed 已登记）。
  - 通过项数值：CPU/L4 stock = adapter 240/240 步逐位；W2 vs W1 相对 L2 ≤ 2.5e-7（Muon FP32-highest），其余 ≤ 1.2e-16；W2 5+5 恢复逐位；L4 两个恢复臂的拆分点精确恢复全部成立，且跨进程第 100 步漂移为 0（设计中预期的 1-ulp 冷进程效应这次未出现；默认核重复差 0.988 / 1.4e-2）。
  - C1 失败（2/550）：① e2_m2.py 直接 import emerging_optimizers，违反 T-0005 契约“只有 eo_adapter.py 导入 EO”。② ddp-2 驱动测试的辅助函数在各 rank 上读取 rank 0 的 cost.json，读之前没有屏障：TMPDIR 在 NFS 上 4/4 失败，在本地 /tmp 上 4/4 通过（我已复现）。TMPDIR 放 NFS 是我在 T-0023 的回答中允许的。
  - C10 失败：m67_top2 SOAP 有 93/140 个专家矩阵计数为 172–199。原因已核实：学习路由下某步没分到 token 的专家没有梯度，stock SOAP 跳过它。逐层计数缺口 = 路由遥测中的空闲（步, 专家）对（L1/3/5/7：90/132/130/143）。空闲专家只出现在训练早期（SOAP 第 4–62 步，AdamW 至第 72 步，Muon 第 14–21 步）；hash 路由无空闲。M2 条目“至少两个刷新事件”成立（最小 172）。
  - L4 计时（第 21–200 步，tok/s）：Dense42M AdamW/Muon/SOAP 51.4k/49.7k/22.0k；110M 25.7k/24.5k/8.8k；M67 hash 48.5k/45.3k/14.1k；M67 top2 47.8k/44.4k/14.4k；ref kaggle_t4 AdamW/Muon 44.2k/32.3k。全程无争用。
- 2026-11-30 E-0009@2（T-0024，设计提交 2337e06）：全部臂在同一提交上重跑。
  - stock 侧改为从 eo_adapter.EO_CLASSES 取类，并按上游定义模块与类名核对来源（记录在结果中，C2 判定）。
  - 测试辅助函数加屏障。
  - C10 写明学习路由下的计数规则：非专家矩阵 = 200；每个专家一个计数器；逐层缺口 = 空闲（步, 专家）对；每个 ≥ 2。
  - 新增 CPU 臂 expert_refresh_cpu（C11）：tiny top-2 SOAP，W1 与 W2，每步 checkpoint，逐专家逐步核对“计数器 +1 当且仅当该专家本步有 token”。设计时探针 W1/W2 均 0 处不符，空闲矩阵-步分别为 39 / 45。
  - 语义测试命令先初始化 vendor 子模块。
  - 待：在设计提交上跑完整 cpu_contracts（TMPDIR 在 NFS），然后设计评审、派发。
- 2026-11-30 RV-0028（E-0009@2 设计评审）第一次 7 条（F1–F6 medium，F7 low），均已修复；复查通过：
  - F1：契约测试在去掉 PYTEST_* 变量的环境下先收集再运行，C1 要求收集数 = 运行数 = 608，且两条 rev1 回归测试在列。
  - F2：C2 每个用例绑定计划的优化器键，含完整覆盖序列。
  - F3：C10 每条记录绑定计划的运行，按计划要求测量项。
  - F4：C11 核对各变体的进程数与 microbatch。
  - F5：L4 上的 SOAP 结论限定为“逐层一致 + 每矩阵至少 2 次刷新”，逐专家规则只由 CPU 的 C11 支持；报告与结论须用同一措辞。
  - F6：SOAP 计数严格读取（每个矩阵恰有一个 owner rank、整数计数）。
  - F7：routing.py 纳入受保护范围（86 项）。
  - 设计期检查：de633d3 上完整 cpu_contracts（故意设了 PYTEST_ADDOPTS 干扰，TMPDIR 在 NFS）608/608 通过；37ed04e 上语义测试通过。
  - T-0024 已派给 researcher-T-0024，设计封存于 37ed04e（约 1.2 L4·h + 1.6 CPU·h）。
  - 插件问题记录 006–008（派发标记不清除、派发前不检查测试臂、rl task test 在活动工作区运行）。
  - 下一步：等 E-2 重跑结果；通过后向用户提出 Miyabi 迁移请求。
- 2026-11-30 E-0009@2（T-0024，EV-0014，37ed04e）**通过**：C0–C11 全部成立，13 个臂各跑一次、无重试，全部 `dirty: false`。我用封存代码对交付的原始结果重新汇总，summary 与交付件完全相同。
  - C1：收集 608 = 运行 608，0 失败 / 0 跳过；两条 rev1 回归测试（EO 只经 adapter 导入、ddp-2 屏障）在列并通过。
  - C2：CPU 与 L4 各 6 个用例逐步逐位一致，stock 类按上游定义模块核对（Muon、legacy SOAP、Shampoo、KL-Shampoo、KL-SOAP v3）。
  - C5：W2 vs W1 相对 L2，FP64 ≤ 1.2e-16，Muon FP32-highest ≤ 2.6e-7。
  - C9：两个 L4 恢复臂在拆分点精确恢复，跨进程第 100 步漂移为 0（默认核重复差：dense SOAP 模型 1.198，M67 Muon 1.4e-2）。
  - C10（L4 上的范围：逐层一致 + 每矩阵至少 2 次刷新，不识别具体是哪个专家空闲）：m67_top2 SOAP 计数最小 184，逐层缺口 = 空闲（步, 专家）对 36/68/57/61（L1/3/5/7），计数无异常；Dense 与 hash 全部 200。
  - C11（只对这些 CPU 配置）：tiny top-2 SOAP 逐专家逐步核对，W1 空闲/活跃 13/307、W2 15/305，0 处不符、0 计数问题，拓扑与计划一致。
  - L4 计时（第 21–200 步 tok/s，无争用）：Dense42M AdamW/Muon/SOAP 51.4k/49.3k/21.9k；110M 25.6k/24.4k/8.8k；M67 hash 48.5k/45.4k/14.1k；M67 top2 47.8k/44.2k/14.1k；ref 44.4k/32.2k。最大 reserved 7.97 GiB（110M SOAP）。主机 CPU 负载未受控（约 23/32 核），计时带此说明。
  - 报告限制：默认核重复只记录 owner 私有状态“不等”，没有 max_abs 数值（设计未记录）。
  - 插件问题：研究员记录 012（串行臂的排队 attempt 被判 overdue）。
  - T-0024 已验收并合并（2d98c99，accept 合并测试通过）。worktree 含子模块，`git worktree remove` 拒绝，已按 bug-report 009 的绕过办法清理：确认干净后 `rm -rf` + `git worktree prune`，分支 sr/T-0024 保留。
  - M0/M1/M2 本地段全部完成。下一步：向用户提出 Miyabi 迁移请求（H-0001 的“支持”需要 Miyabi 段）。
- 2026-11-30 已提出 RQ-0002（经协调者转用户）：是否现在迁移 Miyabi 做 M0/M2 的 Miyabi 段（≤10 GPU·h），以及接入信息。选项：A 现在迁移（推荐）；B 暂缓，H-0001 先给“证据不足”，Miyabi 检查改为 P2 的前置关卡；C 暂停 T-0001。等待用户决定。

## 8. Miyabi 验收与本机公共准备（2026-12-01，RQ-0002 / D-0033）

| 工作 | 执行与验收 |
|---|---|
| E-0014（EH1/3），T-0033 准备代码 | 本地先做缩短的 CPU/gloo 与 L4 端到端检查。验收工程交付后由科学家冻结精确的输入、臂、阈值和停止条件，执行任务在设计测试和独立评审后封存派发。单卡测 Dense 42M/110M AdamW、M67 hash EO Muon，各 20 预热 + 100 稳定实步。另用相同初值、样本顺序和全局 batch 对照 W1 与两个不同节点的 NCCL W2，同时覆盖 AdamW、分层 owner Muon。先在 W1 估计同平台重复及浮点归约顺序误差，再判 W2。保留数值、精确项、分 rank 来源和参数/状态检查。 |
| T-0034，R1/R4 | 在本机准备配方、测试、恢复入口。随后从封存提交顺次占用本机 L4 生成 checkpoint。R1 保留 50/100/150M 分叉点及重放分叉前基底和 256 步窗口所需的起点。R4 每批 A/B 各半，按两域有效 token 均值以 0.8/0.2 加权。实际提交 token、重复曝光、优化器状态、游标、校验和与前缀一次性成本随产物登记。 |
| T-0035，低秩和 HVP/Krylov | 两类探针供 H06/H07/H08 的后续任务使用。检查数值参照、主状态无副作用、随机性和实际 matvec 成本。 |
| T-0036，分叉网格 | 可从相同父 checkpoint 和种子运行微型配对，分别按梯度调用、墙钟、持久状态字节匹配。每对报告实际差额。 |

本轮 R2 的具体变体/分叉点由 H02 设计确定，R5 的两条种子归 H08。公共工程验收与这些后续方法的科学终点分别登记。

首个锁定环境试跑 RUN-0329 / ATT-0329-1 使用已在私有 origin 上的 288491f。对 tests/env 的导入、四个优化器短训练和 doctor 的 14 项本机检查全部通过，0 跳过。Miyabi 私有镜像取回同一提交与固定子模块，PBS 试跑最多一节点 20 分钟。E-3 的五个 text.train 文件已在源端和 Miyabi 端分别核对 v1 清单的 SHA256，PHYSOPT_DATA_ROOT=/work/xg24i002/x10041/llm-opt/data/4285c08cfa03。
