# T-0005 · 优化器层：公开接口与交付说明

代码：`src/physopt/optim/`（新）；对 runtime 的最小改动：`runtime/checkpoint.py`（rank 私有优化器状态、容器状态扁平化、复合优化器身份核对）、`runtime/opt_state.py`（新，扁平化）、`runtime/runner.py`（只多一个 `communication` 计时段，7 行）；对 experiments 的最小改动：`experiments/runspec.py`（`optimizer` 节新增 3 个可选字段）、`experiments/driver.py`（非 `adamw` 的名字走优化器层）、`experiments/compare.py`（`compare_states` 的等价判定含优化器身份与 owner 私有状态）；三个冒烟配置 `configs/smoke_tiny_{muon,shampoo,soap}_cpu.yaml`。
测试：`tests/optim/`。完成判据：`uv run --frozen pytest -q tests/optim tests/runtime`（结果见 §7）。

## 1. 注册表与适配（`optim/registry.py`、`optim/eo_adapter.py`）

- 只有 `optim/eo_adapter.py` 导入 `emerging_optimizers`（测试用 AST 扫描 `src/physopt` 固定这一点）；`registry.py` 不导入它，名字列表在 `registry.EO_REGISTRY_NAMES`，测试保证与适配器的类表一致。
- 注册名：`adamw_torch`（`torch.optim.AdamW`，**不是** EO）；`muon_eo_stock`、`soap_eo_stock`（`legacy_soap.SOAP`）、`shampoo_eo_stock`、`kl_shampoo_eo_stock`、`kl_soap_v3_eo_stock`（v0.5.0 的构造都很简单，所以全部加了）。名字写进 RunSpec（`optimizer.name`）、checkpoint 的 `manifest["optimizer"]["composite"]`、run manifest 的 `optimizer`；加载时核对（名字、逐项展开的构造参数、owner 表、角色覆盖），不符 → `CheckpointMismatchError`。
- 构造参数按目标类的签名白名单校验：**未知键报错，缺失键也报错**（没有默认值被悄悄补上）。`params`、`weight_update_hook`、`stream_list` 不是配置项，不能给。永不传 closure（复合优化器与 EO 类都拒绝非 `None` 的 closure）。不 monkey-patch 上游。
- FP32 参数与状态：矩阵优化器拒绝 BF16 参数。**Muon 的 Newton–Schulz 只接受 FP32 输入**（`muon_utils.newton_schulz` 对 FP64 抛 `TypeError`），所以 Muon 没有 FP64 参照；SOAP/Shampoo 家族内部把梯度转成 FP32、状态是 FP32，FP64 模型上它们是“FP64 模型 + FP32 优化器算术”。

### 每个 EO 类实际可用的构造参数（`eo_adapter.config_keys(name)`，全部必填）

| 注册名 | 构造参数 |
| --- | --- |
| `muon_eo_stock` | `lr, momentum, weight_decay, nesterov, weight_decay_method, fp32_matmul_prec, coefficient_type, num_ns_steps, scale_mode, extra_scale_factor, use_syrk` |
| `soap_eo_stock` | `lr, betas, shampoo_beta, eps, weight_decay, weight_decay_method, nesterov, correct_bias, fp32_matmul_prec, use_eigh, qr_fp32_matmul_prec, power_iter_steps, max_update_rms, use_kl_shampoo, correct_shampoo_beta_bias` |
| `shampoo_eo_stock` / `kl_shampoo_eo_stock` | `lr, momentum, shampoo_beta, eps, weight_decay, p_root_inv, scale_mode` |
| `kl_soap_v3_eo_stock` | `lr, betas, shampoo_beta, eps, weight_decay` |
| `adamw_torch` | `lr, betas, eps, weight_decay`（per-group 的 weight decay 来自 decay / no_decay 分组） |

上游**没有** `block_size`、`max_precond_dim`、`precondition_frequency`（H00 §2.2 第 3 点）：给出即报错（测试覆盖）。H02/H03 的分块、刷新由后续研究实现负责。

### 哪些 stock 配置无法匹配，及原因

- **Muon FP64**：EO 的 Newton–Schulz 要求 FP32 输入 → 没有 FP64 Muon；FP64 的数学参照只对 SOAP/Shampoo 家族存在（且是 FP32 内部算术）。
- **Muon 默认 `fp32_matmul_prec="medium"`**：Newton–Schulz 在 BF16 里迭代（`muon_utils.newton_schulz`）。W=2 与 W=1 的梯度只差 all-reduce 求和顺序（~1e-7），BF16 量化把它放大到 ~2e-3（相对，10 步后）。所以 owner-vs-单进程用 `highest`（FP32 路径）比较；默认值由 stock-vs-adapter 逐位测试覆盖。
- **SOAP / KL-SOAP / KL-Shampoo 的 FP32 参数轨迹**：这三个**单进程 stock**对梯度的 1 ulp 差异就是 O(0.1–1) 敏感（LR=0 的第一步建立的特征基 + 内部 Adam 对近零方向归一化）。对照实验（无任何分布式代码，stock 类，梯度加相对 6e-8 的噪声）：SOAP/KL-SOAP 第 2 步起相差 ~0.9，KL-Shampoo ~0.07，Shampoo ~1e-7。因此“FP32 ≤1e-5”对这三者不可能成立，与 owner 实现无关；这些情形改为：FP64 参数下 ≤1e-12（见 §7），FP32 下比较 loss（10 步最大差 SOAP/KL-SOAP 6.3e-3，KL-Shampoo 1.3e-4），并在“相同已归约梯度”的条件下逐位等价（见 §7）。对照测试 `test_fp32_second_order_is_sensitive_to_gradient_rounding` 把这个前提固定下来：若上游修复了它，测试会失败，提示可以收紧容差。

## 2. 分组（`optim/grouping.py`）

每个唯一参数（按 Parameter identity：tied embedding / lm_head 只一个）恰好一个优化器。

- 矩阵优化器：二维且角色 ∈ {attn_q, attn_k, attn_v, attn_o, mlp_gate, mlp_up, mlp_down}，或有 `expert` 下标 / 角色以 `expert`、`shared_expert` 开头的二维参数。
- AdamW：embedding（含 tied head）、norm、所有一维参数、router、未识别的一切。
- `optimizer.roles: {角色: matrix|adamw}` 覆盖；把一维参数指给矩阵优化器、或引用模型没有的角色 → 报错。
- 构造后 `check_param_partition`；另外 `_check_weight_decay_once` 拒绝一个参数落在两个子优化器里（会被衰减两次）。Dense tiny / 42M（meta 设备）的分组并集 = 全部唯一参数、无重复，42M 的矩阵数 = 8×7，AdamW 元素数 = 嵌入 + norm。
- 组名：`matrix`、`decay`、`no_decay`（AdamW 部分沿用 T-0004 的 decay 规则，`decay_rule` / `no_decay_names` 只作用于 AdamW 的参数）。

## 3. 复合优化器（`optim/composite.py`、`optim/build.py`）

`build_optimizer(adapter, plan, env) -> CompositeOptimizer`（集体调用：owner 表由 rank 0 决定后广播）。`OptimizerPlan` 由 `plan_from_spec(spec.optimizer, clip_norm=...)` 从 RunSpec 展开。

- Runner 看到的接口：`param_groups`（子优化器自己的 group 字典，拼接；`g["lr"]=lr*lr_scale` 直达子优化器）、`step()`、`zero_grad()`、`state_dict()/load_state_dict()`、`group_specs`。
- `lr_scale = 该组基准 LR / RunnerConfig.lr`（= RunSpec `optimizer.lr`）；基准 LR 相等的组得到恰好 `1.0`，逐位跟随调度。
- `step()`：①统一非有限闸门（所有梯度、所有 rank；任一 rank 非有限 → 所有 rank 在写任何参数/状态之前抛 `NonFiniteUpdateError`）；②非 owner 把矩阵的 grad 置 None（EO 优化器跳过它们，所以不建状态），各子优化器 step；③还原 grad，按 spec 顺序对每个矩阵从 owner `broadcast`。W=1 没有任何通信，路径与 stock 逐位一致。
- 子优化器在某个 rank 上抛异常：本地结果先经一次 `any_flag` 共享（在第一个 broadcast 之前），所有 rank 都抛 `OptimizerStepError`（失败的那个 rank 链上原异常），梯度已还原，不会有 rank 卡在 broadcast；参数/状态可能已部分写入，按 H00 §6.1 从完整 checkpoint 重启。
- `load_state_dict` 直接赋值状态，**不经 torch 的 dtype 策略**（torch 会把 FP32 的 EO 状态转成 FP64 参数的 dtype，改变轨迹）。
- 权重衰减各参数只由其所属的优化器执行一次（测试：零梯度下一步，每组恰好 `1 - lr·wd`）。
- `communication` 段 = 本地更新结束到最后一个 broadcast 结束（含“更新结果共享”这次 `any_flag` 里等最慢 owner 的时间，CUDA 在边界同步）；
- 广播与等待时间写入 `cost.time_s["communication"]`（Runner 用 `pop_comm_seconds()` 取，CUDA 在边界同步）；`optimizer` 段扣掉这一部分，各段之和仍是步时间。
- `consolidated_state_dict()`（集体调用）：把各 owner 的矩阵状态汇总成单进程等价的 state_dict（W 改变时受控分叉用；本期不要求跨 W 完整恢复）。

## 4. owner 分配（`optim/owners.py`）

- 只对矩阵优化器管理的参数，按 ParameterSpec 顺序、确定性：`round_robin`（默认，第 i 个矩阵 → rank `i % W`）；`greedy_numel`（按 `numel` 递减、稳定排序，每个给当前元素数最少的 rank，平局取小 rank）。RunSpec：`optimizer.owner_rule`。
- 表由 rank 0 计算后 `decide_on_rank0` 广播；写入 `ParameterSpec.owner`、checkpoint（`manifest["optimizer"]["composite"]["owners"]`）与 run manifest（`optimizer.owners`、`owner_loads`、`owner_digest`）。
- 跨 rank 一致决策（`optim/decisions.py`）：`decide_int_on_rank0 / decide_flag_on_rank0`（一次固定 `int64[2]` 的 broadcast，rank 0 上失败 → 所有 rank 抛 `RankZeroError`，collective 序列与 shape 不变）；`RefreshGate` 是“本步是否刷新”的示例（rank 0 的私有 RNG 决定，所有 rank 照做）。

## 5. checkpoint 新增布局

- `dcp/`：AdamW 状态（复制的）仍在 DCP，key 不变（`opt/<参数名>/<状态名>`）；状态值若是 list / tuple / 嵌套 dict，则扁平化为 `opt/<参数名>/<状态名>/<路径>` 张量，容器结构（类型、dict 键、容器内的标量）记在 `manifest["optimizer"]["structure"]`（`runtime/opt_state.py`，可逆，空容器、int/str 键、tuple/list 区别都保留；其它类型 → `StateTypeError`）。
- `rank-xxxx/state.pt["optimizer"]`：owner 私有状态 `{"tensors": {key: tensor}, "scalars": ..., "structure": ...}`（只含该 rank 拥有的矩阵）；`manifest["rank_state"][r]["optimizer"]` 记录每个张量的 dtype / shape / device / blake2b。
- `manifest["optimizer"]["composite"]`：`parts`（注册名、种类、逐项展开的构造参数、组名）、`roles`、`owners`（规则、W、表）。进入 `state_digest`，所以保存时跨 rank 一致性检查也覆盖它。
- 加载：身份检查先于一切读取：注册名 / 构造参数 / owner 表 / W / 角色覆盖任一不同 → 拒绝完整恢复（消息指出是哪一项）；再 DCP 加载复制状态 → `load_state_dict`（清空并设置）→ 私有状态 `load_private_state`；最后逐张量核对（含私有）与标量，结果进 `resume_verification` 事件。
- 恢复的错误与核对结果是集体的：rank 私有状态的应用、逐张量核对的结论经 `all_gather_object` 共享，任一 rank 有问题则**所有 rank** 抛 `CheckpointMismatchError`（消息给出出问题的 rank 与条目）；不再靠 barrier。核对时同一参数内的 key 按规范顺序比较（状态的构建顺序不是状态的一部分）。
- 扁平化的 key 路径对 `/`、`%` 转义；manifest 的 `optimizer.key_encoding = "percent-v1"` 标记这种拼写，**没有该标记的 checkpoint（T-0004 写的）按字面 key 读取与核对**（测试：`factor%2F0`、`a/b`）。
- 恢复的 `resume_verification` 事件（写入 `events.jsonl`、进入 summary）是各 rank 汇总后的结论：`ok` 与 `mismatches`（带 `rank r:` 前缀）。
- （顶层键 `"history/0"` 与列表 `history` 的第 0 项互不覆盖。）
- 一个 rank 没有私有状态时，`rank_state[r]` 不写 `optimizer` 项（与 T-0004 的 manifest 一致，纯 AdamW 的 checkpoint 在 `compare-states` 下新旧写法等价）。
- `physopt compare-states` 的 `identical` 现在还包含：优化器类、各组超参数、复合优化器身份（注册名 / 构造参数 / 角色 / owner 表）、复制状态的容器结构、各 rank 的私有状态摘要。
- 状态按参数序号排序后收集（不再依赖状态创建的先后；首步无梯度的参数后来才有状态时，续跑的顺序检查不会误报）。

## 6. RunSpec

`optimizer.name` ∈ {`adamw`（旧名：Runner 自建的 AdamW，不变）, `adamw_torch`, 上面五个 EO 名}。新增可选字段（缺省不进 digest，所以只用 AdamW 的 spec digest 不变）：`matrix`（该类全部构造参数）、`roles`、`owner_rule`。其余 AdamW 部分仍用 `lr, betas, eps, weight_decay, decay_rule, no_decay_names`。YAML 里 `matrix` 内的 `1e-8`（PyYAML 读成字符串）会转成浮点。校验在 `physopt validate` 就会报缺失/未知/名字错误。对注册名（非旧名 `adamw`），合并 YAML 继承后 `lr, betas, eps, weight_decay, decay_rule, warmup_fraction, min_lr_ratio, clip_policy, clip_norm` 必须显式写出，缺一个即拒绝（数据类默认值不能顶替）；旧名 `adamw` 保持原有默认值行为。

## 7. 结果与边界（如实）

完成判据 `uv run --frozen pytest -q tests/optim tests/runtime`：通过（optim 与 runtime 合计的数字见 `rl task test` 记录；本机 L4 上的 CUDA 测试实际运行）。测得的数字（微型 Dense，10 步，2 rank gloo vs 单进程，相对参数差的最大值）：

| 情形 | 相对差 | 判据 |
| --- | --- | --- |
| SOAP / Shampoo / KL-Shampoo / KL-SOAP，FP64 参数 | 8.3e-17 / 8.1e-17 / 8.4e-17 / 8.3e-17 | ≤1e-12 |
| Muon，FP32，`fp32_matmul_prec="highest"` | 3.9e-6 | ≤1e-5 |
| Shampoo，FP32 | 7.9e-7 | ≤1e-5 |
| Muon，FP32，EO 默认 `"medium"`（BF16 的 Newton–Schulz） | 2.3e-3 | 不测（见 §1） |
| SOAP / KL-SOAP / KL-Shampoo，FP32 | 参数 O(0.1–1)；loss 最大差 6.3e-3 / 6.3e-3 / 1.3e-4 | 不可达（见 §1），改测 loss 与逐位的“相同梯度”条件 |

- stock vs adapter 20 步（参数与全部状态逐位）：CPU 六个（含 AdamW）全部逐位一致；**CUDA（L4）六个也全部逐位一致**（测试只在不逐位时才走容差并 `warnings.warn` 最大差，运行中没有出现该警告）。CUDA 上 Runner + 复合优化器 3 步保存 / 加载 / 3 步，Muon、Shampoo、KL-SOAP 均逐位一致。
- 相同已归约梯度（无模型、无 all-reduce）下 owner 更新 + 广播 = 单进程组合优化器：五个类 FP32、四个类 FP64，逐位一致；`consolidated_state_dict()` 与单进程状态逐位一致。
- 2-rank 5+5 恢复 vs 连续 10 步：Muon、SOAP、Shampoo 逐位一致（参数、owner 私有状态、AdamW 状态、计数、RNG、数据游标）；五个类的单进程恢复逐位一致。分配表 / W / 优化器名 / 构造参数不同 → 拒绝。
- 边界：
  - 多 GPU NCCL 路径没有测（本机一张 L4，owner 广播在 CUDA 多卡上未跑）；`dist.broadcast` 对每个矩阵一次，没有合并成大缓冲（小模型无所谓，42M 以上请按 `communication` 段估计）。
  - owner 状态在 W 改变时不能恢复（拒绝）；`consolidated_state_dict()` 只提供汇总，未接入 `branch`。
  - 步内部（优化器已开始写参数后）的失败不回滚，所有 rank 一致报错后须从完整 checkpoint 重启。
  - `cumulative_decay`（Clock）仍是 `lr × RunnerConfig.weight_decay`（AdamW 的衰减），矩阵优化器自己的衰减不在其中。
  - SOAP 在 CPU 上第一步有 ~12 s 的一次性编译开销（EO 内部的 `torch.compile`），所以 SOAP 相关测试用 micro 模型（1 层，hidden 16）。
