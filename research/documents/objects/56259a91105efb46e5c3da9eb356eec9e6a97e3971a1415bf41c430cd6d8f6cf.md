# 任务书：优化器层（EO 适配、唯一分组、按层 owner 更新 + 广播、rank 私有状态恢复）

上级：H-0001 / T-0001（scientist-H1）。总计划（只读）：/home/yu/workspace/llm-opt-worktrees/T-0001/research/work/T-0001/plan.md。
规范来源：docs/start/H00 §2.2、§5.2、§6.1 第 5 步、§6.3；docs/constraints.md「分布式底座」（矩阵优化器按层 owner 更新整块矩阵后广播，不对矩阵分片；复制状态与 rank 私有状态分开保存；跨 rank 决策由 rank 0 决定后广播）。
依赖：T-0004（运行时核心）已合入。先读 `research/work/T-0004/interfaces.md`（Runner、ParameterSpec/ParamGroupSpec、`check_param_partition`、checkpoint 布局）。
参考（只读，复用注明来源）：/home/yu/workspace/bb-muon/experiments/ddp_training.py 的 `ExpertBankOwners`（owner 分配、非 owner 置 grad=None、按 owner 广播、按 owner 过滤加载的状态、整合 state_dict）；EO 官方 nanoGPT 优化器工厂（H00 S2）。
与 T-E（MoE）并行：T-E 不改 `runtime/` 与 `optim/`。本任务拥有 `src/physopt/optim/`、`tests/optim/`，并可对 `src/physopt/runtime/{runner,checkpoint}.py` 做**最小**改动（只为复合优化器与 rank 私有优化器状态；不得改变已有 `tests/runtime` 的语义，它们必须继续全部通过）。不改 pyproject/uv.lock。

## 1. 注册表与适配文件

- 只有 `src/physopt/optim/eo_adapter.py` 导入 `emerging_optimizers`（H00 §2.2 的五条要点照做：AdamW 来自 `torch.optim`；FP32 参数与状态；不传未被读取的配置项——构造参数按目标类签名白名单校验，未知键报错；EO 矩阵优化器拒绝非 None closure，永不传 closure；不 monkey-patch 上游）。
- 注册名：`adamw_torch`、`muon_eo_stock`、`soap_eo_stock`、`shampoo_eo_stock`（若 v0.5.0 的 KlShampoo/KlSoapV3 构造简单，可加 `kl_shampoo_eo_stock`、`kl_soap_v3_eo_stock`，非必需）。名字写进 checkpoint 与 RunSpec（`optimizer.name`），加载时核对。
- 超参数：各优化器的 LR、betas/momentum、eps、weight decay、Nesterov、NS 步数/系数、缩放方式等全部来自配置；缺失即拒绝（不偷偷用默认值），在 RunSpec 中展开并存档。

## 2. 参数分组（每个参数恰好一个 owner）

- 由 `ParameterSpec` 的角色决定：默认二维隐藏矩阵（attention q/k/v/o、MLP gate/up/down、专家矩阵）→ 矩阵优化器；embedding（与 tied lm_head 同一参数）、norm、所有一维参数、router → `torch.optim.AdamW`。映射可在配置里按角色覆盖。
- 构造后调用 `check_param_partition`；另写测试：Dense tiny/42M 的分组并集 = 全部唯一参数、无重复；tied 参数只出现一次。

## 3. 复合优化器（Runner 看到的一个优化器）

- `CompositeOptimizer`：持有若干子优化器，对 Runner 暴露 `param_groups`（拼接；每组 `lr_scale = 该组基准 LR / RunnerConfig.lr`，使 Runner 的 `_set_lr` 得到正确的每组 LR）、`step()`、`zero_grad()`、`state_dict()/load_state_dict()`。所有子优化器都只在统一的非有限检查之后才提交（H00 §6.1 第 5 步）。weight decay 只执行一次（AdamW 的 decoupled decay 与 EO 自己的 decay 不重复）。
- checkpoint：子优化器状态里非 tensor/标量的值（例如 SOAP/Shampoo 的张量列表、嵌套 dict）必须能无损保存与恢复；在 checkpoint 层做显式、可逆的扁平化，保存组顺序、dtype 与注册名。

## 4. 按层 owner 更新 + 广播（DDP，矩阵不分片）

- owner 分配：对矩阵优化器管理的参数，按 ParameterSpec 顺序确定性分配（默认轮转；可选按 `numel` 贪心均衡），分配表写入 checkpoint 与 manifest；由 rank 0 计算后广播（各 rank 一致）。
- 每步（Runner 第 5 步内）：DDP all-reduce 与裁剪之后，owner rank 对自己拥有的矩阵执行矩阵优化器更新（非 owner 把这些参数的 grad 置 None，不持有它们的状态）；然后每个矩阵从其 owner `broadcast`；AdamW 管理的参数在各 rank 复制更新。广播与等待时间单独计时（`cost` 的 communication 段）。
- 单进程 W=1 时 owner 路径退化为普通路径，必须与 stock 逐位一致。
- 跨 rank 一致决策：提供 `decide_on_rank0` 用法的示例与测试（例如“本步是否刷新”这类布尔/整数决策由 rank 0 决定后广播，所有 rank 的 collective 顺序与 shape 一致）。

## 5. rank 私有状态的保存与恢复

- owner 私有的优化器状态写入 `rank-xxxx/`（复制的 AdamW 状态仍走 DCP）；manifest 记录 owner 分配表；恢复要求同 W 与同分配表，否则拒绝完整恢复。
- 可选：`consolidate()` 把全部 owner 状态汇总成单进程等价的 state_dict（供 W 改变时的“仅权重/受控分叉”使用；本期不要求跨 W 完整恢复）。

## 6. 测试 `tests/optim/`（CPU 全部必跑；CUDA 可用时 GPU 版也必跑）

1. stock vs adapter 逐步等价：对 Muon、SOAP、Shampoo（以及 AdamW），同一 tiny 模型、同一梯度序列，直接用 EO 类构造 vs 经注册表/复合优化器构造，各 20 步后参数与全部状态逐位一致（CPU；CUDA 上同样比较并报告是否逐位一致，不一致时给出最大差并说明原因）。
2. 唯一分组：见 §2。
3. gloo 2-rank owner 更新 vs 单进程：同一全局 batch（FP64 tiny 模型，每个矩阵优化器各一次），10 步后参数与单进程参照的相对差 ≤ 1e-12（差异只能来自梯度 all-reduce 的求和顺序；FP32 版 ≤ 1e-5）；非 owner 不持有对应状态；广播后各 rank 参数逐位相同。
4. 2-rank 恢复：连续 10 步 vs 5 步保存 + 新进程恢复 5 步，逐位一致（参数、owner 私有状态、AdamW 状态、计数、RNG）；分配表或 W 不同 → 拒绝。
5. 非有限：注入 NaN 的一步，所有子优化器都不提交，所有 rank 一致。
6. `tests/runtime` 全部仍通过。

## 完成判据

`uv run --frozen pytest -q tests/optim tests/runtime` 全部通过（本机 CUDA 测试必须实际运行）。交付说明写明：每个 EO 类实际可用的构造参数、哪些 stock 配置无法匹配及原因、owner 分配规则、checkpoint 新增布局。
