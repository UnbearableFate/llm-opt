# T-0047 · H07-P1 Gate 1 暂停交接

状态快照为 **2026-12-02 06:18 UTC**。暂停由协调者记录在 `MSG-0178`，执行方回执为 `MSG-0179`。

## 1. 当前状态

- T-0047 的分支为 `sr/T-0047`。`scientist-H1.7.2.1` 于 06:15 UTC 将任务重新派给 `researcher-T-0047`，授权范围为验证试跑。用户的暂停仍有效，等待协调者的恢复通知。
- 已接受的 T-0043 提供 L4 上的 R1 参考运行。T-0054 提供 SHA-256 核验过的 Miyabi 输入、PBS 启动脚本、GH200 冒烟结果和 50M 跨平台回放测量。T-0054 的接受提交 `c3a230b` 已合入任务分支，合并提交为 `cfa1c00`。该合并快照的 H07 测试通过 67 项。
- E-0016 第 3 版将 Gate 1 迁到 GH200。RV-0069 对初稿 `9dd901a2d7c8` 给出 fail，3 项方法发现待复审。修订版 `995cf3f799b4` 已封存并派发验证试跑，该提交于 06:16 UTC 通过 79 项本地任务测试。正式实验需等冒烟通过、RV-0069 复审和 scientist 确认。已完成的正式实验臂为 0，尚无 Gate 1 结果。

## 2. 在途作业

任务记录中没有已提交或运行中的 PBS 作业。下表记录唯一已登记但尚未提交的尝试。

| 尝试与作业号 | 队列 | 预计开始 | 谁记录结果 |
| --- | --- | --- | --- |
| `ATT-0388-1` / `RUN-0388`，状态 `prepared`，待提交 GH200 `smoke-full` 验证，无 PBS 作业号。 | 计划 `debug-g` | 等待恢复，PBS 开始时间未定。记录中的 06:30 UTC 是登记时生成的超时提醒。 | `researcher-T-0047` 核对 PBS 结束状态和用量、导入验证结果，并将六主臂、延长、分析、回放漂移及全量臂检查数值交给 scientist。 |

此前 T-0047 的 `ATT-0374-1` 在本机 L4 运行，无 PBS 作业号。它在 50M 回放第 2865/3052 步取消，发生在实验臂启动前。取消和用量分别记在该尝试和 `U-0032`。固定基已保留。

T-0054 的两个已完成试验供复核。冒烟作业 `4361655.opbs` 对应 `ATT-0383-1` / `RES-0358`，回放作业 `4361676.opbs` 对应 `ATT-0385-1` / `RES-0359`，均在 `debug-g` 执行，由 T-0054 执行人导入。

## 3. 恢复后的第一步与下一步

1. 收到协调者的恢复通知后运行本文件列出的 `rl pack`、`rl inbox` 和 `rl run show ATT-0388-1`，核对派发范围和验证尝试的提交状态。如果仍为 `prepared`，按 `rl compute steps --attempt ATT-0388-1` 暂存注册提交 `995cf3f799b4`，并按验证派发在 `debug-g` 提交 `smoke-full`。
2. 记录 F3 验证后按派发要求提交数值并阻塞任务，等 scientist 完成 RV-0069 复审并确认正式派发。设计若变更，核对新注册提交和验证要求，并在相应提交上运行 `rl task test T-0047`。
3. 正式派发后按封存清单核对 R1 提交、数据指纹、checkpoint 和校验和，再从干净的注册提交暂存到 Miyabi。按清单顺序执行 50M、100M、150M 主分叉。保留回放、日志比对和配对检查结果。需要延长的分叉由主运行分析的 `needs_extension` 状态触发。仅在适用的完整性检查通过后进入下一阶段。
4. 记录每个 PBS 作业的状态和用量，导入逐分叉结果与最终分析。核对 `gate1.final`、所有主分叉和适用的延长结果，再提交交付物、合入最新主线、运行任务测试并交付。

## 4. 未解决的评审发现与决策

| 发现 | 需要解决的事项 |
| --- | --- |
| RV-0069#F1（高） | 50M 的 RES-0359 测得参数相对 L2 0.002131、AdamW 一阶矩 `exp_avg` 0.019888、二阶矩 0.006129。D-0052 把 0.01 停止限值明确修订为仅适用于参数，并要求逐分叉保留包含矩估计的原规则判定。50M 按原规则超限，仍需在复审和交付中报告。50M 最大单步 loss 相对差为 0.0001322，rank-8 和 rank-16 固定基最大夹角为 0.980° 和 0.988°。 |
| RV-0069#F2（中） | `995cf3f799b4` 新增了全量更新臂规则，要求所有分叉步骤都在 R1 日志中，学习率相对差 ≤ 1e-12，loss 相对差 ≤ 回放上限 0.01。现待在复审中验证窗口、覆盖率及停止行为。 |
| RV-0069#F3（中） | `995cf3f799b4` 加入了 `smoke-full` 验证配置。执行后需报告全部六个主实验臂、三个延长臂、分析和修订后漂移及全量臂检查的实际覆盖。75 项本地测试对应初稿，此前五臂冒烟及单独回放仅覆盖试验配置。 |

D-0051 决定保留 L4 R1，所有配对实验臂从 R1 保存的 fork checkpoint 在 GH200 上运行。跨平台回放的原限值为逐步 loss 相对差 0.01、fork-state 相对 L2 0.01、50M 固定基最大夹角 10°。试验后的 D-0052 修订及原规则判定见 F1。

## 5. 路径、提交与环境

| 用途 | 位置与版本 |
| --- | --- |
| 任务工作树与清单 | `/home/yu/workspace/llm-opt-worktrees/T-0047`，分支 `sr/T-0047`。清单为该工作树内的 `src/physopt/configs/h07_p1/e16_arms.yaml`，配置为同目录的 `gate1.yaml`。旧 L4 封存提交 `19efcdaae0e35fa370b109610c094398e4e876d1`，Miyabi 封存及验证注册提交 `995cf3f799b43158abf358bdcfb27a4da83defae`。正式运行以复审后的派发为准。 |
| 本地 R1 | `/home/yu/workspace/llm-opt-runs/p1-shared/R1/20261202T035859-p1-prefix-r1-18a50f4a-3834`，运行提交 `04b620e6ecb2ebb2a87f9680701c1456d8447fe3`，RunSpec 摘要 `18a50f4a49818f28244ca0a6c9105d6f`。early/fork 步数为 2731/3052、5783/6104、8834/9155。 |
| Miyabi R1 和固定基 | `/work/xg24i002/x10041/llm-opt/runs/p1-shared/R1/20261202T035859-p1-prefix-r1-18a50f4a-3834`。50M 的 L4 固定基在 `/work/xg24i002/x10041/llm-opt/runs/T-0047/l4-ref/50M`，本地副本在 `/home/yu/workspace/llm-opt-runs/T-0047/e16/50M/replay/bases`。 |
| 启动、输出和试验报告 | `/home/yu/workspace/llm-opt-worktrees/T-0047/ops/miyabi_h07_gate1.pbs`。Miyabi 输出根为 `/work/xg24i002/x10041/llm-opt/runs/T-0047/e16`。T-0054 校验和与试验报告在 `/home/yu/workspace/llm-opt-worktrees/T-0047/research/work/T-0054/BRIEF.md`，已导入的 50M 回放报告在 `/home/yu/workspace/llm-opt/research/artifacts/ATT-0385-1/50M/replay/replay.json`。 |
| 已验证的 GH200 环境 | `ssh miyabi-g`，PBS 组 `xg24i002`，单节点、单 GH200、单进程。模块 `nvidia/25.9`、`nv-hpcx/25.9`。锁定环境 `/work/xg24i002/x10041/llm-opt/envs/0c24bf4b58d2-cu130`（Python 3.13.13，Torch 2.12.1+cu130，CUDA 13.0），恢复时核对封存提交的 `uv.lock`。使用 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、`OMP_NUM_THREADS=2`。数据 v2 指纹 `59c327ffc4cf`，`PHYSOPT_DATA_ROOT=/work/xg24i002/x10041/llm-opt/data/59c327ffc4cf`。 |
| Smooth Research CLI | `/home/yu/.claude/plugins/cache/smooth-research/smooth-research/0.8.0/bin/rl`。 |

## 6. 需用户或协调者决定的事项

- 是否及何时解除暂停。协调者会转达恢复通知。
- 如需再次修改漂移标准，或因 50M 超限而改变 Gate 1 的研究范围，由协调者确认处理路径，并视情况提交用户决定。获准规则及适用范围写入研究记录后再用于正式运行。
- 恢复后由协调者确认 GH200 的执行安排。第 3 版清单列出 0.5 GH200·h 上限，任务卡仍显示旧 L4 估算。正式提交以重新派发时确认的额度为准，如需增加额度则按项目规则提交决定。
