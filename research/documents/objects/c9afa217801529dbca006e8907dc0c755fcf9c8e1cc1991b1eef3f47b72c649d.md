# 任务书：运行时核心（Dense 模型 + Runner + 原生 torch.distributed + DCP checkpoint + RunSpec/RunLedger + 证据包）

上级：H-0001 / T-0001（scientist-H1）。总计划：research/work/T-0001/plan.md（§4 的共享约定必须照做）。
规范来源：docs/start/H00 §3.2、§6、§7；docs/constraints.md「分布式底座」。偏离 H00 的一处：**不用 HF Accelerate**，训练循环、累积、no_sync、LR 时钟都由 Runner 自管。
依赖：T-A 已合入。数据流 T-B 并行开发：本任务用实现同一接口（plan.md §4）的合成 `SequenceSource` 做测试；真实数据接入在之后的实验 E-1 里完成。
参考（只读，复用注明来源）：/home/yu/workspace/bb-muon/experiments/ddp_training.py、train_ddp.py、ops/miyabi_ddp.py、ops/miyabi_ddp.pbs（torchrun/mpirun 环境、单写者操作、原子 checkpoint）。
只改：`src/physopt/runtime/`、`src/physopt/models/`（Dense 与 ParameterSpec）、`src/physopt/experiments/`（RunSpec/Ledger/证据包）、`src/physopt/configs/`（非 data 部分）、`src/physopt/cli.py`、`tests/runtime/`。不改 pyproject/uv.lock。

## 1. 模型与参数规格

- `models/dense.py`：用 transformers `LlamaConfig`/`LlamaForCausalLM` 随机初始化 Dense 42M/110M/350M/1.3B（层/宽/FFN/头：8/512/1376/8、12/768/2048/12、24/1024/2816/16、24/2048/5504/32），RMSNorm、RoPE、SwiGLU、无 bias、MHA（kv 头 = 头数）、head dim 64、vocab 32000、`tie_word_embeddings=True`。打印精确参数量；测试断言 42M = 41,689,600（按唯一参数计）。另提供 tiny 配置（如 2 层、d=64、vocab 512）供 CPU 测试。
- `models/spec.py`：`ParameterSpec`（逻辑名、共享别名、层号、角色、形状、是否二维矩阵、owner 字段留给优化器层填）与 `ModelAdapter`（列出唯一参数、按 Parameter identity 去重，tied embedding/lm_head 只出现一次）。提供模式上下文 `train / probe / recompute / eval`（首版只需在上下文中可读，MoE 计数将来用）。
- 损失：模型只出 logits；Runner 外部算 CE，`S = Σ loss_mask · token_nll`（FP32）。不使用模型内置 labels。

## 2. 分布式

- `runtime/dist.py`：从三类环境初始化——单进程；torchrun（RANK/WORLD_SIZE/LOCAL_RANK/MASTER_ADDR/PORT）；OpenMPI `mpirun`（OMPI_COMM_WORLD_RANK/SIZE/LOCAL_RANK，MASTER_ADDR/PORT 由外部给出，见 bb-muon ops/miyabi_ddp.pbs）。CPU 用 gloo，CUDA 用 nccl。用 `init_device_mesh(device_type, (W,), mesh_dim_names=("dp",))` 组织数据并行，DDP 通过 `device_mesh` 构造；`find_unused_parameters` 可配置（MoE 要用）。
- 跨 rank 决策：`decide_on_rank0(fn)`（rank 0 计算后广播，异常也广播，见 bb-muon `on_primary`）；非有限检查用 all_reduce 标志，全部 rank 一致拒绝/终止。
- 复制参数上的范数不跨 rank 重复相加（梯度 all-reduce 后各 rank 本地计算即为全局范数）。

## 3. Runner（一次真实训练步，H00 §6.1 的 1、2、5、7；3/4/6 留扩展点）

1. 冻结本步样本 ID 与 LR；
2. backward 前先算出本步所有 microbatch、所有 rank 的有效 token 数，all_reduce 得全局 N（尾部不足整窗时用实际分母）；N=0 时全 rank 统一拒绝本步；本地为空的 rank 仍走预定空批与通信路径；
3. 每个 microbatch 用 `W × S / N` backward；除最后一个外都在 `ddp.no_sync()` 内；
4. 全局一致的非有限检查；按 recipe 裁剪：`clip_policy: global`（全部唯一参数一次全局裁剪，阈值默认 1.0）或 `per_group`（按优化器组分别裁剪，为原仓库 recipe 预留）；
5. 优化器 step（本任务只需 `torch.optim.AdamW`，weight decay 只执行一次，衰减/不衰减分组由配置决定）；每个参数恰好一个 owner 的检查留接口；
6. 扩展点：`ResearchModule` 协议的空实现（off 模式不分配状态）；
7. 清梯度，按本步新增已提交 token 推进时钟；记录指标；此后才允许 checkpoint。
- 时钟与计数：`successful_steps`、`consumed_tokens`、`committed_main_tokens`、`rejected_steps`、`shadow_steps`、`macro_steps`、`param_version`。LR = warmup（默认前 2% 的目标 token）+ cosine 到初值 10%，是 `committed_main_tokens` 的函数。Runner 是 scheduler 的唯一拥有者。
- 拒绝步：不调用优化器、不推进 LR 时钟与 committed；consumed 照计；数据游标前进。
- 影子 step：`with runner.shadow():` 内允许一次试验性 optimizer step，退出时恢复参数、优化器状态、模块状态、时钟、数据游标与 RNG；只增加 `shadow_steps` 与成本计数。
- 宏步：`runner.commit_macro_step(delta)` 只加位移、增加 `macro_steps` 与 `param_version`；不读 batch、不 backward、不调优化器、不推进 LR 与 m/v/decay。
- 精度：FP32 参数与状态；CUDA 上 BF16 autocast；可选确定性模式（`torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG`），状态写入 manifest。

## 4. Checkpoint（torch.distributed.checkpoint）

- 复制状态（模型、复制的优化器状态、时钟、scheduler 参数）用 DCP 保存；rank 私有状态（各 rank 的 RNG：python/numpy/torch CPU/CUDA；各 rank 数据游标；将来 owner 私有的优化器状态）存到 `rank-xxxx/` 文件。
- 先写临时目录并校验，全部 rank barrier 后 rank 0 最后写 `manifest.json` 完成标记，再原子改名；没有完成标记的目录不得被加载。
- 内容（H00 §7.1）：模型与 buffer、config、共享参数映射；优化器状态、组顺序、dtype；时钟/计数；RNG；数据游标；完整 RunSpec；代码 commit 与 dirty 标记；上游 SHA（EO、vendor）；数据指纹；环境信息（doctor 摘要）。
- 加载：先核对参数身份（逻辑名）、形状、顺序，再 `load_state_dict`；加载后、继续训练前逐项核对所有持久 tensor 与标量（含 dtype）并把结果写入事件。拓扑（W）不同则拒绝完整恢复（本期只支持同 W 恢复）。
- 三种启动方式（H00 §7.1）：`resume`（完整恢复）、`branch`（显式继承列表）、`weights_only`；首版完整实现 resume 与 weights_only，branch 留接口并拒绝未声明的继承。

## 5. RunSpec / RunLedger / 证据包

- 分层 YAML（model/data/optimizer/methods/runtime/protocol/resources），展开为不可变 RunSpec 并存档。`resources` 的 `max_gpus/max_wall_hours/max_gpu_hours/max_main_tokens/max_trials` 缺失或为 `REQUIRED` 时校验失败；`matched_baseline` 必填；未列出的方法为 off。运行中超出 `max_main_tokens` 或墙钟上限即正常停止并记录。
- RunLedger：追加写 JSONL（路径可配置，默认 `$PHYSOPT_RUNS_ROOT/ledger.jsonl`，默认 runs 根 `/home/yu/workspace/llm-opt-runs`，不进 git）：run_id、commit、dirty、RunSpec 摘要、资源、开始/结束、退出原因、GPU 秒（按 `占用卡数 × 实际秒`）、平台（L4/GH200）、证据目录。
- 每个 run 目录：`manifest.json`、`metrics.jsonl`（步、各计数、loss、lr、grad_norm、update_norm、clip 比例、各段时间、峰值 allocated/reserved、CPU 峰值）、`events.jsonl`（拒绝、恢复核对、checkpoint）、`cost.json`、checkpoint、自动 `summary.md`。计时在区间边界同步 CUDA。
- CLI：`physopt validate --config`、`physopt smoke --config`（几步 + 一次保存/恢复）、`physopt run --config [--resume DIR]`、`physopt compare-states A B`（逐项比较两个 checkpoint，输出最大绝对/相对差与 dtype 是否一致，供 E-1 用）。

## 6. 测试 `tests/runtime/`（全部 CPU；2-rank 用 gloo）

1. 累积等价：tiny 模型、FP64、合成变长 loss_mask（各 microbatch/rank 有效 token 数不同，含一个本地全空的 microbatch），W=1 与 W=2，microbatch 数 1/2/4 → 梯度与“单进程一次全量 batch、对全部有效 token 取均值”一致（相对误差 ≤ 1e-12）；另做 FP32 版（≤ 1e-5）。
2. 时钟：注入非有限梯度的一步被全部 rank 拒绝，LR 时钟/committed/优化器状态不变；影子 step 前后全部状态逐位一致；宏步不改优化器状态与 LR。
3. 恢复：tiny 模型 + AdamW，W=1 与 W=2，“连续 100 步”与“50 步保存 + 新进程恢复 50 步”比较：第 101 步的样本 ID、全部参数、优化器状态值与 dtype、全部计数、RNG 状态——逐位一致。
4. 加载核对：改名/改形状/改顺序的参数使加载拒绝；没有完成标记的 checkpoint 被拒绝。
5. 启动器：同一 2-rank 小训练分别用 `torchrun --nproc-per-node 2` 与 `mpirun -np 2`（本机有 /usr/bin/mpirun，gloo）启动，结果一致。
6. RunSpec：缺 `REQUIRED` 字段校验失败。
7. 一个 L4 上的 Dense 42M 合成数据 smoke（10 步 + 保存/恢复，CUDA 可用时运行），只验证能跑和证据包齐全；正式 GPU 验收在 E-1。

## 完成判据

`uv run --frozen pytest -q tests/runtime` 全部通过（CUDA smoke 在本机必须实际运行）。交付说明列出公开接口（Runner、SequenceSource 协议、ParameterSpec、checkpoint API、RunSpec 字段），供后续优化器层与 MoE 任务使用。
