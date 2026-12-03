# Constraints

## Goal and claims in scope

- 首先建设 docs/start/H00 所述的公共 LLM 优化器研究框架（单卡 + 完整参数 DDP；FSDP2、张量/专家并行、特殊加速核不在首期范围），然后在其上检验 H01–H08 及第二批 N1、N2、N3、N9。与 H00 原文的一处偏离（用户 2026-11-29 决定）：分布式与训练循环底座用原生 torch.distributed 代替 HF Accelerate。
- 每个方向 Hxx 按 P0（CPU 机制）→ P1（单卡 42M/110M 或 M67）→ P2（110M/350M、2–4 卡、3 种子）→ P3（350M/1.3B、最多 8 卡、3 种子）四个父子假设推进，后一阶段只在前一阶段被支持后开始。
- 第二批以 H00（H-0001）为已有公共根。N1/N2/N9 的 P0 包含 CPU 玩具和小网络，N3 的 P0 包含 CPU 玩具和已有 42M checkpoint 的门槛测量。各自过门后才投入后续阶段。N9-K 是独立 CPU 问题。共用前缀是准备工作，其余方向能否使用由配置匹配决定。
- 四个新方向在 P1–P3 保留 AdamW 和逐矩阵初始半径的 MuonH。可按计划先测 AdamW，单一优化器的发现只归于该优化器。数据只换顺序、步长重分配、权重外推和冷却形状分别保留各计划的强对照。沿用 2026-11-30 已有查新，不再检索。
- AD-0001 修订拟适用于 N1、N3、N2 的后续封存。N1 主比较固定学习率、标定三档噪声并对齐总计算；N3 时间谱主比较固定批次成员、只排列批次；N2 以单输入留出干预对总响应的预测为首门，物理分量另作可识别性检验。三路线各自报告机制、训练与完整资源结论，旧版记录和已封存证据按原版解释。
- 结论按 plan.md § 3.1 分三类单独记录：机制成立、训练有效、资源有效，三者不互相推出。H02 的周期效应、H03 的基底问题、H05 的慢模态消除、H08 的相变不能仅凭“最终 loss 更低”成立。
- 结论措辞使用“支持 / 未支持 / 证据不足”；“代码跑通”不等于“假设成立”。P0 不支持物理机制时停止该理论主张，可转为解释更普通原因的工程结论（plan.md § 6）。
- 默认每次运行只启用一个主动模块；模块组合（如 H02 P/J + H03）须在单项通过后另行提出。
- 评审轮次（用户 2026-11-29）：一轮评审仍最多两次；若一轮结束时仍有 medium 或 high 的问题未解决，作者修复后可对同一目标再开一轮新评审（`rl review request <target>`，不带 --recheck-of），新一轮同样最多两次，请求时在 --question 中注明前一轮编号与未解决的问题。最多只追加这一轮；之后仍未解决的问题留作标记，由验收方判断。
- 插件问题记录（用户 2026-11-30，对所有角色生效）：运行中遇到与 smooth-research 插件（rl CLI、watcher、钩子、验收/合并流程、session 管理等）有关的问题，在 docs/bug-report/ 下新建一个 issue 文件（`NNN-<简短英文slug>.md`，编号顺延），写明：现象、复现/触发条件、相关记录 ID（T-x/RV-x/D-x 等）、影响、已采取的绕过办法。不修改插件本身；记录后照常继续工作。
- 合并后清理 worktree（用户 2026-11-30，对科学家与协调者生效）：任务验收并合并（`rl task accept` 显示 merged）后，验收者清理该任务的 worktree：`git worktree remove /home/yu/workspace/llm-opt-worktrees/T-x`（不加 --force）；若因未提交/未跟踪文件被拒，先确认这些文件无需保留或已另存，再处理，并在给用户或科学家的说明中写明。保留分支 sr/T-x（记录引用它）。仍在进行或被退回的任务、被取消但未合并的任务不清理；hypothesis 任务的 worktree 在其所有子任务结束、该任务被接受后清理。
- 临时目录（用户 2026-12-02，对所有角色生效）：本机 `/` 是多人共用的 393 GB 本地盘，不得把测试、评审、编译缓存的临时文件放在 `/tmp`。测试与评审的临时目录建在 `/home/yu/workspace/llm-opt-runs/tmp/` 下，并在 shell 与测试命令里设 `TMPDIR`、`TORCHINDUCTOR_CACHE_DIR` 指向它；`pytest` 用 `--basetemp` 或同一个 `TMPDIR`。插件暂存产生的只读 worktree 删除前先 `chmod -R u+w`。评审、任务或测试结束后，由建目录的一方删除自己的临时目录；检查点和运行输出仍按“重的运行放 llm-opt-runs”。

## Data and compute: what may be used, and for what

(the compute resources themselves are in smooth-research.yaml, compute)

- 数据：FineWeb-Edu（文本域 A）与 codeparrot/codeparrot-clean（代码域 B），固定 revision、文件清单、过滤规则、校验和与抽样种子；按 plan.md § 2.2 先分组去重、再按 `SHA256(group_id + "|split-v1") mod 10000` 切分（0–49 开发、50–99 最终测试、其余训练）。tokenizer 只读取 TinyLlama-1.1B-Chat-v1.0 的 tokenizer 文件，不加载其权重。
- 开发集用于选参数和冻结门槛；最终测试集只在方法冻结后使用，不参与触发器拟合、调参或阈值选择。机制探针 token 与评估集分开。
- 分布式底座：原生 torch.distributed——Runner 自管梯度累积（按全局有效 token 数归一化）、DDP no_sync、scheduler/LR 时钟；DeviceMesh 组织数据并行；矩阵优化器按层 owner 更新整块矩阵后广播，不对矩阵分片；checkpoint 用 torch.distributed.checkpoint，复制状态与 rank 私有状态分开；跨 rank 决策由 rank 0 决定后广播。不使用 HF Accelerate、DeepSpeed、Megatron-LM；NeMo Automodel 只作参考（FSDP2/专家并行），引入为依赖需用户先批准。本机多 rank 语义测试用 gloo（CPU），NCCL 与性能在 Miyabi 多节点上验证。
- 上游代码：Emerging-Optimizers v0.5.0（`78d0548380adb01fcb62455dff0586c5b7a4a32e`）、muon-moe-routing（`7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d`）；保留 MIT / Apache-2.0 归属。/home/yu/workspace/bb-muon 可作为参考实现（EO/MoE 适配、Miyabi PBS 脚本与预算台账），复用时注明来源。
- 本机：1 × NVIDIA L4 24GB（x86_64，32 核，251GB 内存）。用途：编码、单元/契约测试、CPU P0、单卡 smoke 与恢复验收；已有获准 L4 运行的结果可计入结论（用户 2026-11-29 决定），L4 与 GH200 分别计时，配对比较须在同一平台内完成。
- Miyabi-G：GH200（aarch64，每节点 1 张 GPU，PBS 调度，多卡即多节点）。用途：平台依赖锁与计时、DDP 配对验收、P1（可选）、P2 与 P3。已接入（用户 2026-12-01）：smooth-research.yaml 的 compute 资源 `miyabi`（pi-env-mcp 主机 miyabi-g、作业服务 miyabi-pbs，组 xg24i002，工作目录 /work/xg24i002/x10041/llm-opt），代码经 GitHub 私有仓库 UnbearableFate/llm-opt（code: git）暂存为只读 detached worktree。规则：新增代码先在本机测试（单元/契约/冒烟），通过后再上 Miyabi 测试；正式实验只用已封存的提交。Miyabi 访问规则（用户 2026-12-02）：每个项目共用一条 Pi-Env MCP 连接。本项目各角色复用现有的 `miyabi-g` 连接访问远端、提交和查询 PBS 作业。连接在项目级注册和管理。本机 L4 只做测试与冒烟：预计运行超过 5 分钟的 GPU 任务一律在 Miyabi 上跑（用户 2026-12-02，修订此前“本机 L4 无上限”的用法；R1 的 200M 前缀已在本机跑完，不追溯）；已开始的超限运行在本机不得再续，需中止并改在 Miyabi 重封存。不在 Miyabi 上做 CPU 测试（单元/契约/CPU 冒烟、CPU P0 都在本机做）；Miyabi 只跑涉及 GPU 的测试（平台依赖、CUDA/NCCL、GH200 冒烟与计时、DDP 配对验收）和正式实验（用户 2026-12-02）。
- 第二批首轮使用已封存 v2、同一 tokenizer 和固定 packing，FineWeb-Edu 作单域主比较。每条单遍轨迹（含前缀和冷却）须有足够未用训练样本，报告实际唯一 token、处理 token 和重复率。复用前缀只计一次，配对臂允许读同一批数据。增量数据、后续规模与替代协议见交给用户决定的事项。
- 所有 GPU 作业只从已记录的 commit 与解析后的配置启动；带 dirty diff 的开发试跑须标记，不能混入确认结果。

## Resource ceiling

(the total, in units such as GPU·h, MIG·h or node·h; the hypotheses' `cost` uses the same units)

- 单位：GPU·h，按 GH200 计（Miyabi-G 上 1 GPU·h = 1 node·h；MIG 实例小时保守按 1 node·h 计）。`GPUh = Σ(占用卡数 × 作业实际秒数) / 3600`，失败、调参、公共前缀、评估都计入总账。
- 并发上限：同时最多 8 × GH200（plan.md § 4）。8 卡是并发上限，不是总预算。
- 总预算：暂不设定（用户 2026-11-29）。
- 分节点上限（用户 2026-11-29）：H00 100 GPU·h；H01–H08 每个方向的 P0 节点 100 GPU·h、P1 节点 100 GPU·h（P0 预计主要用 CPU）。P2、P3 节点暂无预算，开始前由用户给定。草稿粗估（未实测吞吐，可能偏差 2–3 倍）：H00 约 25；P1 各 2–15；P2 各 40–190；P3 各 350–1,200 GPU·h。
- 第二批沿用每方向 P0、P1 各 100 GPU·h 的最大额度。拆分的 N2、N9 P1 两段共用同一方向的 P1 上限；N9-K 归入 N9-P0。用户已授权协调者开启第二批 P0，新增 GPU 投入按 N1、N3、N2、N9 排序，N9-K 在本机 CPU 执行。N3 先按原秩与跨度补历史位移并测 JVP，小试以 4 GPU·h 为限；超出时停在证据不足。每项先做最低成本门槛，逐项在实测速率上确定任务额度；共享运行标明唯一的记账节点与各复用者。
- 三路线拟采用更小的执行停止上限。N1、N3、N2 各自从 GPU 前筛至完整 P1 累计最多 25、20、30 GH200·h（含所有开销）；P0 与 P1 分账，同一前缀按唯一产物记一次。N1 的 11M 首筛沿用 2h，N3 原秩原跨度的 42M 门槛仍限 4h，N2 的首轮辨识筛查拟限 3h。每阶段以必需对照和计时结果判定能否继续。
- H07 后续 A 路线（用户 2026-12-03）：首批启动本机 S0 审计与 S1 动作校准，分别至多 2、12 CPU 核时，合计 0 GPU·h。42M 先在同一动作集合检验相对最佳固定规则的动态收益；增强当前状态作为对照，只有出现可辨增量才检验历史。S2 完整状态预测实验与 B 坐标支线本轮暂缓。42M 动作筛查、拟合及短闭环合计最多 6 GH200·h，独立种子复验最多 16 GH200·h；各项按真实剩余额度和完整周期计时核定。S5/S6 启动前另定预算和卡数。
- low: up to 100 GPU·h
- mid: 由用户在对应节点启动前给定。
- high: 由用户在对应节点启动前给定。
- 本机 L4 的测试与冒烟不占 Miyabi 预算，仍记入 RunLedger；预计超过 5 分钟的 GPU 任务依 2026-12-02 规则在 Miyabi 运行。
- 每个任务在启动前必须填写最大 GPU 数、墙钟、token、试跑次数和 GPU·h 上限（H00 § 8 的 `REQUIRED` 字段），不得以无限制默认值替代。

## Actions that need the user's decision first

- Miyabi 已于 2026-12-01 接入，按上述测试、封存与作业额度规则使用；新方向的启动顺序及暂停工作的恢复由协调者依用户决定办理。
- H01–H08 的投入优先顺序：H00 完成后由用户决定。例外（用户 2026-11-29）：H02-P0 与 H03-P0 为纯 CPU 实验、不依赖 H00 框架，提前与 H00 并行启动（“先开启 H02 和 H03”）；H04-P0、H05-P0、H07-P0 同样提前启动（用户 2026-11-29：“开放 H04 + H05 + H07 的P0阶段”）；H01-P0、H06-P0、H08-P0 也提前启动（用户 2026-11-30：“放行最后几种假设路径的P0”）；各方向 P1 起仍待用户决定。H00 完成前，任何 P1 出现档次未定（tier-undecided）时，协调者直接 `rl hypothesis defer`，不逐个询问（用户 2026-11-30：“以后所有 P1 都自动暂缓”），H00 完成后统一排序定档。H00 完成后（用户 2026-12-02）：P0 结论为通过（支持）的路径，其 P1 节点直接放行，不再逐个询问；受挑战或停止的路径不放行。P1 的执行方式：新增代码先在本机测试（单元/契约/CPU 冒烟，及本机 L4 上的 GPU 冒烟），通过后再在 Miyabi 上做 GPU 测试与正式实验。需要改挂或改写的 P1（如 H06、H07，见 docs/plans/p1-merge-plan.md）仍先经树构建器与用户确认。
- 第二批已确认采用 v2 内的较短单遍协议；若用户选原 0.6B 前缀/0.55B 排序比较，或批准 P2/P3 的长程单遍实验，先确认扩充训练清单和容量。保留原组划分、去重、tokenizer 和冻结的留出组，单列新增数据与重建的预算。仅在混合数据通过 N3 门槛时，另定混合比例与范围。
- 任何会超出节点已批准预算的提交，或在节点之间调剂预算。
- 开始任一 P2 或 P3 节点（需先给定其预算）；任何 8 卡作业。
- 提高总预算或某假设的 GPU·h 上限。
- 修改已冻结的科学终点、判定门槛、主要指标或停止规则；事后切换主要终点。
- 使用最终测试集（方法冻结之前）。
- 启用尚未验证的模块组合。
- 引入 FSDP2/参数分片、张量或专家并行，或把 NeMo Automodel、Accelerate、DeepSpeed、Megatron-LM 引入为依赖。
- 更换上游锁定版本（EO、muon-moe-routing）、tokenizer 或数据 revision。
- 将代码或数据推送/发布到外部服务；删除公共参考前缀、checkpoint 或原始日志。
