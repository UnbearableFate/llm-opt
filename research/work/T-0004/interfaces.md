# T-0004 · 运行时核心：公开接口与交付说明

代码：`src/physopt/{models,runtime,experiments,configs,cli.py}`，测试：`tests/runtime/`（107 个，全部 CPU，除 L4 smoke）。
完成判据：`uv run --frozen pytest -q tests/runtime` → 107 passed，无 skip；L4 smoke 实际运行（证据：`smoke-l4/`，真实 runs 根目录 `/home/yu/workspace/llm-opt-runs/` 中也有同样两个运行与 `ledger.jsonl` 记录）。

## 1. 数据接口：`physopt.runtime.data.SequenceSource`（T-B 实现，T-C 消费）

```python
class SequenceSource(Protocol):
    sequence_length: int
    def next_global_batch(self) -> list[int]      # 下一步全局 batch 的序列 ID，并推进游标（epoch, position）
    def get(self, sample_id: int) -> Sample       # ID 的纯函数
    def state_dict(self) -> dict ; def load_state_dict(self, state) -> None
# Sample: input_ids, targets（已做一次 causal shift）, loss_mask（0/1）, domain_id, group_id, sample_id
# 可选: fingerprint() -> str（写入 checkpoint 的数据指纹）
```

- 每个 rank 持有自己的 source 副本、每步各调用一次 `next_global_batch()`，游标因确定性而同步；游标存进各 rank 的 `rank-xxxx/` 文件。
- 切片由 Runner 负责：全局 batch 的第 `k = j·W + r` 段（长度 = `microbatch_size`）归 rank `r`、microbatch `j`，超出末尾的段为空（该 rank 仍跑一个预定的空批：1×L、mask 全 0）。`loss_mask` 必须是 0/1。
- 接入真实数据（E-1）：`physopt.experiments.driver.register_source("fixed_tokens", factory)`，`factory(spec, vocab_size) -> SequenceSource`；T-B 的方法名若与上不同，在这个工厂里写薄适配器。合成实现：`SyntheticSource`。

## 2. Runner（`physopt.runtime.runner`）

- `Runner(adapter, source, RunnerConfig, env=None, *, optimizer=None, group_specs=None, modules=(), event_sink=None)`；`RunnerConfig`：`microbatch_size, lr, target_tokens, warmup_fraction=0.02, min_lr_ratio=0.1, betas, eps, weight_decay, decay_rule, no_decay_names, clip_policy ('global'|'per_group'), clip_norm (None=不裁), nonfinite_policy ('fail_run'|'reject'), find_unused_parameters, broadcast_buffers, autocast ('auto'|'bf16'|'none'), track_update_norm, timing`。
- `train_step() -> StepResult`：顺序 = 冻结 ID/LR → 全局 N（all_reduce，N=0 全 rank 拒绝）→ 各 microbatch `W·S/N` backward（末个之外 `ddp.no_sync()`）→ 归约 S 与步内统计 → post-backward 钩子 → 全 rank 一致的非有限检查 → 裁剪 → AdamW → 清梯度、按 N 推进时钟。S 与 CE 用 ≥FP32；模型只出 logits。
- 时钟 `runner.clock`（`Clock`）：`successful_steps, consumed_tokens, committed_main_tokens, rejected_steps, shadow_steps, macro_steps, param_version, cumulative_decay`。`runner.lr = schedule.lr(committed_main_tokens)`；warmup 线性 0→base（第一步 LR=0），之后 cosine 到 `min_lr_ratio·base`。拒绝步：consumed 照计、游标前进、其余不动。
- `with runner.shadow():` 内可跑试验步；退出恢复参数、buffer、优化器状态、模块状态、时钟、数据游标、RNG；只增加 `shadow_steps`（按内部实跑步数）与 `runner.cost`。不可嵌套，内部禁止 checkpoint。
- `runner.commit_macro_step(delta: {逻辑名: tensor}) -> bool`：只加位移，`macro_steps+1, param_version+1`。`delta` 必须在各 rank 相同（参数是复制的），Runner 会核对：先比各 rank 的 key 集合，再比每个张量的 FP64 校验和（和、位置加权和、平方和；不是密码学哈希）。非有限/形状不符/未知名/rank 间不一致都在所有 rank 一致拒绝并返回 False，不改任何东西。
- `runner.evaluate(sample_ids) -> EvalResult(mean_nll, n_tokens, loss_sum)`：EVAL 模式、无梯度、跨 rank 求和；不改任何状态。
- 扩展点（T-D/T-E 只用接口，不改 runtime）：
  - `runner.stats.add(key, tensor)`（在 TRAIN 前向里调用）→ 步末按 key 跨 microbatch、跨 rank 求和，出现在 `StepContext.stats`；各 rank 每步 key 与形状必须一致（空批走同一代码，天然满足）。`runner.current_microbatch`（`MicroBatch`: mask、`is_dummy`、`n_tokens`）在前向期间可读。
  - `runner.add_post_backward_hook(fn(runner, ctx))`；`ResearchModule` 协议（`state_dict/load_state_dict`、`rank_state_dict/load_rank_state_dict`、`after_backward/after_commit`），`NullResearchModule` 为 off（不分配状态）；其状态自动进入 checkpoint 与影子快照（replicated 张量 → DCP，rank 私有 → `rank-xxxx/`）。
  - 自带优化器：`Runner(..., optimizer=opt, group_specs=[ParamGroupSpec...])`；`check_param_partition(adapter, [opt...])` 是“每个参数恰好一个 owner”的检查接口（Runner 构造时已调用）。checkpoint 目前支持的优化器状态值类型为 tensor 与 Python 标量，其它类型会显式报错。
  - `ModelAdapter.logits_module()` 可由 MoE 适配器覆盖；`find_unused_parameters` 已接到 DDP（已测）。

## 3. 参数规格（`physopt.models`）

`ParameterSpec(name, aliases, layer, role, shape, is_matrix, expert, owner)`；`ModelAdapter(model)`：按 Parameter identity 去重（tied embedding/lm_head 只出现一次，别名记入 `aliases`），`specs/params/names()/spec()/parameter()/shared_map()/schema()/set_owners()/named_buffers()/logits_module()`。`model_mode("train"|"probe"|"recompute"|"eval")` / `current_mode()`（默认 EVAL）。`build_dense("dense_42m"|…|"tiny", seed, dtype, device)`；`count_dense_params()`（meta 设备上数 4 个规模：41,689,600 / 109,529,856 / 341,099,520 / 1,279,887,360，均与闭式一致）。`decay_groups(adapter, wd, rule, no_decay_names)` 给出精确划分。

## 4. Checkpoint（`physopt.runtime.checkpoint`）

- `save_checkpoint(runner, dir, *, runspec=None, runspec_digest=None, provenance=None, extra=None)`（集体调用，目录必须不存在）；`load_checkpoint(runner, dir, *, mode='resume'|'weights_only'|'branch', inherit=None, expected_runspec_digest=None, verify_files=True) -> report`；`read_manifest / is_complete / find_latest / load_tensors / load_rank_state`；`physopt.experiments.compare.compare_states(a, b)`。
- 布局：`manifest.json`（完成标记，最后写）+ `dcp/`（模型、buffer、优化器、时钟、scheduler 参数，均为张量）+ `rank-xxxx/state.pt`（python/numpy/torch CPU/CUDA RNG、数据游标、模块私有状态）。写临时目录 → 校验 DCP 元数据 → 全 rank barrier → rank 0 写 manifest → 原子改名。无完成标记 / `.tmp-` 目录 / 哈希或大小不符一律拒绝。
- 加载：先核对参数逻辑名、形状、dtype、顺序、模型 config（忽略 transformers 版本号）、buffer、优化器组、W、数据指纹（完整恢复；source 无 `fingerprint()` 也算不一致）、RunSpec digest（调用方传入时；driver 总是传；不符 → `CheckpointMismatchError`），再 DCP 加载，再逐个核对所有持久张量（dtype、shape、blake2b）与标量，结果以 `resume_verification` 事件写入 `events.jsonl`；有差异则抛错。
- `branch`：必须显式 `inherit` 且只接受已知项；本期只实现 `model / buffers / optimizer`，其它项 `NotImplementedError`。

## 5. RunSpec / RunLedger / 证据包

- RunSpec（`physopt.experiments.runspec`，分层 YAML，`extends:` 与 `--set a.b=v`）：`experiment{matched_baseline*, seed, tag, hypothesis, stage, recipe}`、`model{name, precision}`、`data{kind, sequence_length, global_batch_sequences, num_sequences, seed, min_valid_fraction, manifest}`、`optimizer{name='adamw', lr, betas, eps, weight_decay, decay_rule, no_decay_names, warmup_fraction, min_lr_ratio, clip_policy, clip_norm}`、`methods{名: {mode}}`（未列出 = off；非 off 且无对应模块 → 校验失败）、`runtime{device, backend, microbatch_size, find_unused_parameters, deterministic, nonfinite_policy, accumulation_owner='runner', schedule_clock='committed_main_tokens', resume_mode, parent_run, autocast, track_update_norm, timing}`、`protocol{target_main_tokens*（必填：LR 水平线与 target_reached 终点，绝不从 resources.max_main_tokens 推出；manifest 的 `lr_horizon` 记录来源与是否被预算上限截断）, steps, checkpoint_every, final_checkpoint, log_every, max_consecutive_rejections, ...}`、`resources{max_gpus, max_wall_hours, max_gpu_hours, max_main_tokens, max_trials}`（五项缺失/`REQUIRED`/非正 → 校验失败；`max_trials` 只记录，运行时不强制）。不可变，`digest()` 写入 checkpoint 与账本。YAML 陷阱已处理：裸 `off` 读成 False、`1e-3`/`1.0e30` 读成字符串。
- 预算按逻辑运行累计：每次调用从进入 `run_training` 起计时（模型构建、DDP 构造、checkpoint 加载都计入），checkpoint 的 `extra.usage` 带着累计 wall/GPU 秒，续跑时在其上继续，`max_wall_hours / max_gpu_hours` 比较的是累计值（`cost.json` 与账本 `end` 记录有 `prior_*`/`cumulative_*`；`gpu_seconds` 仍是本次调用的 卡数×实际秒）。进程启动与 import 的时间不计；checkpoint 里的累计值取于写盘之前，所以续跑的“已花费”少算了最后一次写盘本身的时间（42M 实测约 6 s）。每次调用的精确值以账本 `end` 记录为准。
- 运行：`run_training(spec, env, *, root, ledger, resume, stop_after_steps, run_id)`；正常停止原因 `steps_reached / target_reached / max_main_tokens / max_wall_hours / max_gpu_hours / stop_after_steps`，其余 `nonfinite_fail_run / too_many_rejections / error: …`，都写入 manifest 与账本。
- RunLedger：`$PHYSOPT_LEDGER` 或 `$PHYSOPT_RUNS_ROOT/ledger.jsonl`（默认根 `/home/yu/workspace/llm-opt-runs`），每个 run 一条 `start`、一条 `end`（同 run_id）：commit、dirty、spec_digest、resources、platform(L4/GH200/cpu)、世界大小、`gpu_seconds = 卡数 × 实际秒`、退出原因、证据目录。
- 证据目录：`manifest.json, metrics.jsonl, events.jsonl, cost.json, summary.md, checkpoints/`；metrics 每步含各计数、loss、lr、grad_norm、update_norm、clip_coef/clipped、各段时间（CUDA 在边界同步）、峰值 allocated/reserved、CPU 峰值。
- CLI：`physopt validate|smoke|run --config … [--set k=v] [--runs-root] [--ledger]`，`run` 另有 `--resume DIR --stop-after-steps N`；`physopt compare-states A B [--out f.json] [--require-equal]`；`physopt params --model dense_42m`。

## 6. 结果与边界（如实）

- 通过：累积等价（FP64 ≤1e-12、FP32 ≤1e-5；W=1/2；microbatch 数 1/2/4；含全空 microbatch 与 W=2 的预定空批；梯度范数不重复计）；拒绝/影子/宏步不变量；100 步 vs 50+50（新进程）在 W=1/2 逐位一致（参数、优化器状态值与 dtype、计数、RNG、数据游标、第 101 步 ID）；torchrun 与 mpirun（Open MPI 4.1.6，gloo）2-rank 结果逐位一致；改名/改形状/改顺序/改 dtype/无完成标记/文件损坏均拒绝；L4 Dense 42M 合成数据 10 步 + 保存/恢复（默认与确定性两种设置）。
- 未覆盖：多 GPU NCCL 路径（本机只有 1 张 L4，`DDP(device_mesh=…, device_ids=…)` 在 CUDA 多卡上未跑，留给 Miyabi 段/E-1）；GPU 上的恢复容差（E-1 用 `compare-states` 校准）；真实数据与评估协议（E-1）；`branch` 只做了 model/optimizer；EO 优化器的状态读写（T-D）。
- 注意：CPU 逐位一致依赖固定线程数（测试固定 `OMP_NUM_THREADS=2`）；`mpirun` 路径必须由外部给出 `MASTER_ADDR/MASTER_PORT`；第一步 LR 恒为 0（token 线性 warmup 的定义）；checkpoint 的成本（本机实测，写入 `/home/yu/workspace/llm-opt-runs`）：Dense 42M（500 MB：参数 + AdamW m/v）一次保存 6.2 s，其中 DCP 写盘占大头（1 GB 单张量实测约 10 s，约 0.1 GB/s），张量与文件哈希各约 1 GB/s；耗时随字节数线性增长，大模型请按此估计。`verify_files=False` 只关闭加载时的文件哈希（不关闭逐张量核对）。
