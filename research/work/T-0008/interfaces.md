# T-0008 · 驱动层接入：MoE 两个 recipe 与优化器注册表：公开接口与交付说明

代码：`src/physopt/experiments/{models,assemble}.py`（新）、`experiments/{runspec,driver}.py`、`runtime/runner.py`（仅 §2 两项）、`recipes/`、`configs/e2_ready/`（新，39 个文件）、`cli.py`（`validate` 的参数量统计，见“范围说明”）；测试：`tests/driver/`。
完成判据：`git submodule update --init && OMP_NUM_THREADS=2 uv run --frozen pytest -q tests/env tests/data tests/runtime tests/optim tests/moe tests/e1 tests/driver`（结果见 §7）。没有改 pyproject/uv.lock、vendor、`src/physopt/configs/e1/`；E-1 与既有冒烟配置的 RunSpec digest 全部不变（`tests/driver/test_driver_validate.py::test_e1_configs_are_untouched_and_keep_their_digests` 钉死 9 个）。

## 1. RunSpec 新字段（全部可选；缺省不进 digest，所以旧配置 digest 不变）

| 位置 | 字段 | 含义 |
| --- | --- | --- |
| `model.name` | 扩展 | Dense：`dense_*`、`tiny`、`tiny32k`；common MoE：`moe_m67/m195/m653/m1182`、`moe_tiny`（vocab 512，合成数据）、`moe_tiny32k`（32k 词表，供 `fixed_tokens`）；reference：tfg tier 名 `laptop/kaggle_t4/mechanism/confirmation`、`ref_tiny`（vocab 512）、`ref_tiny16k`（16,384，供 `tfg_shards`）。MoE 的 tiny 叫 `moe_tiny*`，因为 `MOE_SPECS["tiny"]` 与 Dense 的 `tiny` 同名。 |
| `experiment.recipe` | 校验 | Dense：`common_hypotheses` 或缺省（E-1 的写法）；common MoE：必须 `common_hypotheses`；reference：必须 `reference_reproduction`。与模型类别不符 → 校验失败。 |
| `model.routing_policy / hash_seed / hash_weights / aux_loss_coef / z_loss_coef / aux_microbatch_size` | 仅 common MoE | 显式给出并进 digest。hash：必须 `hash_seed`，不得给 aux 项；learned_top2：必须给 `aux_loss_coef, z_loss_coef, aux_microbatch_size`，且 `aux_microbatch_size == runtime.microbatch_size`（辅助损失是 microbatch 局部的），不得给 hash 项。给 Dense / reference 模型 → 报错（否则会被悄悄忽略）。 |
| `runtime.routing_telemetry / telemetry_every` | MoE 两个 recipe | 路由遥测开关（缺省开，每步）；关掉后计数与 Σn_e=kN 检查仍在。 |
| `data.kind: tfg_shards` + `data.shard_dir / data.revision` | 仅 reference | `shard_dir`（只读，`/home/yu/workspace/bb-muon/.local-data/timing`）与 `revision`（必须是 `62fe597243365627a3b944216454926a86022833`）进 RunSpec digest，也进 `TfgShardSource.fingerprint()`（checkpoint 的数据指纹）。词表 16,384，只配 reference 模型。 |
| 新可选节 `reference` | 仅 reference | `partition`（tfg `PARTITIONS` 名）、`adamw_clip`、`muon_clip`（仅当 partition 有矩阵优化器时给）、`router_lr_multiplier`、`balanced`、`balancer_multiplier`，全部显式；节为空时不进 digest。 |

校验规则（均在 `physopt validate` 就会报；RV-0022 之后补全）：`data.split`（tfg_shards）只能是 `train` / `validation`（`TfgShardSource` 也拒绝其它值：split 会拼进文件 glob）；模型词表须覆盖数据（MoE / reference 模型：`fixed_tokens` 要求词表 ≥ 32,000，`tfg_shards` 要求 16,384；Dense 保持 T-0004 的行为——由 `open_fixed_tokens` 在打开数据源时核对最大 token id，`tests/runtime/test_evidence.py` 用 Dense `tiny` + `fixed_tokens` 钉着这条路径，所以没有对 Dense 加这条校验；合成数据不限，所以 `tiny` / `moe_tiny` / `ref_tiny` 仍可配合成数据）；`hash_weights` 逐项为有限的非负数，`aux_loss_coef` / `z_loss_coef` / `reference.*` 的数值项为有限数（NaN、inf 不能通过比较大小的检查）；hash 路由要求 `data.kind: fixed_tokens`（有文档边界；没有回退到序列级键的路径）；MoE 要求 `runtime.find_unused_parameters: true`、`clip_policy: global` 且 `clip_norm: 1.0`；reference 要求 `optimizer.clip_norm: null`（Runner 自己不裁剪，按优化器单元裁剪的阈值是 `reference.adamw_clip / muon_clip`）、FP32 参数、`find_unused_parameters: true`；未知优化器名、缺失/多余的构造参数照 T-0005 报错。`physopt validate` 现在对三类模型都给出总参数与每 token 激活参数（meta 设备上数，不分配权重）。

## 2. `run_training` 的装配（`experiments/assemble.py`）

- Dense：现状。
- common MoE：`build_moe`（路由参数来自 `model.*`）+ `build_common_runner`（`RoutingStatsModule`；hash 路由的 `doc_key_fn = make_doc_key_fn(eos_id=EOS_ID, spanned=dataset_spans(source.dataset))`，即数据集自己的文档边界，`DocumentKeyError` 不回退；`expect_aux_microbatch_size=model.aux_microbatch_size`）。
- reference：`build_reference` + `build_reference_runner`（`LossFreeBiasModule`、`ReferenceClipHook`）。
- 优化器：`optimizer.name == adamw`（旧名）→ Runner 自己的 AdamW（reference 上是 tfg 的参数组，router LR 倍率有效）；其余注册名 → T-0005 的复合优化器。reference 上的 EO 矩阵优化器按 `reference.partition` 取 tfg 分到 `muon` 的那些组（角色 `experts/shared/attention/dense/router` → matrix/adamw），裁剪单元为 `adamw` 与 `matrix` 两个（阈值 `adamw_clip`、`muon_clip`）。`build_common_runner` 与 `build_reference_runner` 新增 `optimizer=/group_specs=`（及 reference 的 `units=`）参数。
- **tfg 自己的 Muon / momentum 没有接入**（`optim/` 不在本任务可改范围，注册表入口要写在那里）：partition 含 momentum 对照 → 校验失败；EO Muon 以 `muon_eo_stock` 的名字训练 partition 里归 `muon` 的组，不冒充 tfg 的 Muon。与 tfg 原 Muon 的差异（供 E-2 读）：tfg Muon 为 `torch.optim.Muon` 的逐形状批量版本，`match_rms_adamw`（`lr·0.2·√max(M,N)`），5 步 Newton–Schulz 且在 BF16 里迭代；EO Muon 用 `scale_mode=spectral` 与 `extra_scale_factor=0.2`、`polar_express` 系数；两者不逐位对应，E-2 若要复现 tfg 的 Muon 臂，需另行注册 `tfg_muon`（建议由有权改 `optim/` 的任务做）。

证据包：`manifest.json` 新增 `recipe`（`runner.recipe_identity`：common 为路由策略/层/裁剪/hash 种子或 aux 系数与 `aux_microbatch_size`；reference 为 tier/partition/裁剪单元与阈值/平衡器/vendor commit）、`model.total_parameters / active_parameters / kind`、`data.fingerprint`；`metrics.jsonl` 的 MoE 运行**每个已执行的步**都有一行（不受 `protocol.log_every` 抽样影响：被抽中的步是完整行并带 `sampled: true`，其余是只含 `step/accepted/reason/n_tokens/sampled: false` 加路由证据的紧凑行，`summary.md` 只读完整行），含 `routing_check`（`{ok, k, n_tokens, k_times_n, layer_sums}`，Σn_e=kN 每层逐步断言，失败会抛 `RoutingCountError`）与（遥测开时）`routing`（`routing_check` 是该步自己尝试的计数检查：因梯度非有限而被拒绝的步也有（它被数过、检查过），没有有效 token 的步未走到检查，为 null；在默认的 `fail_run` 下，非有限梯度的错误在 `train_step` 里就抛出，驱动在结束运行前先写下这一步被拒绝的行（检查保留、遥测 null，`reason: nonfinite`），运行照样以 `nonfinite_fail_run` 失败；该检查经 `RoutingStatsModule.pop_attempt_check()` 一次性读取（读过即清；影子退出与 checkpoint 加载会丢弃未读的一条，所以不会读到别的尝试的检查）；`routing` 遥测只属于已提交步，被拒绝的步为 null，不会带上一步的数。已提交步的检查与遥测同属模块的 rank 私有状态，影子退出/恢复后回到最后一个已提交步；每层 load 比值、活跃专家数、perplexity、router 熵；reference 另有 `bias_span` 与 `clip/<单元>/{grad_norm,coef}`）；`events.jsonl` 有 `recipe_identity` 与 `moe_routing`。MoE 模块状态（暴露量、`consumed_prev`、reference 的 `bias_updates`，`router_bias` 缓冲）走 T-0004 机制进 checkpoint，完整恢复与影子快照照旧成立（4 vs 2+2 逐位，见 §7）。

## 3. Runner 的两处改动（T-0006 §6 第 1、2 条）

1. `runner.step_tokens`：本步全局有效 token 数 N，只在 `train_step` 内有效（之外访问抛 `RuntimeError`，步内异常 / 拒绝步后也已清除）。`build_common_runner` 的辅助损失缩放改用它；`RoutingStatsModule.step_tokens(runner)`（时钟推导）保留，`after_backward` 每步核对 推导值 = `runner.step_tokens` = `ctx.n_tokens`（测试：1 与 2 个 rank、mb 2/3；并证明把推导函数弄坏后训练数字不变）。
2. `Runner.evaluate` 在每个 microbatch 前向期间绑定 `current_microbatch`（与训练同一对象：mask、`is_dummy`、sample_ids），退出即还原（含前向抛错）。hash 路由模型可直接 `runner.evaluate`；`recipes.common_hypotheses.evaluate` 现在是对它的薄包装（保留“hash 模型没有 `doc_key_fn` 就拒绝”）。测试：`Runner.evaluate` = 新包装 = T-0006 旧 helper 的逐字拷贝 = 单批定义（W=1/2，mb 2/3/5，hash 与 learned_top2；前三者逐位相等）；Dense 评估与改动前（测试里放一份旧 `evaluate` 的逐字拷贝）在 W=1/2、FP32/FP64、mb 2/3/5 下逐位相同。
   - 这使 `tests/moe/test_runner_integration.py::test_runner_evaluate_cannot_run_hash_but_the_helper_can` 里“`Runner.evaluate` 对 hash 报错”的断言失效（那正是本改动要去掉的限制）：该测试改名为 `test_runner_evaluate_runs_hash_and_the_helper_is_a_thin_wrapper`，断言改为两条路径给同一结果；另两处：`test_runner_integration.py` 一个 docstring；`tests/moe/test_modes.py::test_common_non_train_forwards_do_not_count` 手工模拟“Runner 在前向前把 N 加进 `consumed_tokens`”来触发一次 TRAIN 前向，现在还要同时设 `runner._step_tokens`（`learned_top2` 的辅助损失缩放读 `runner.step_tokens`，它只在 `train_step` 内有定义；首次完整跑完成判据时这三个 `learned_top2` 参数化用例因此失败，已改）。其余 tests/moe 未动。

## 4. 示例配置 `configs/e2_ready/`（只为“能跑”；资源字段是真实上限；每个 `extends` 若干层）

分层：`base_adamw.yaml`（plan.md §2.4 的 AdamW 起点：lr 1e-3、betas (0.9,0.95)、eps 1e-8、wd 0.1、全局裁剪 1.0、2% warmup、cosine 到 10%）；`data_text.yaml`（E-1 的 v1 文本数据）/`data_tfg_shards.yaml`；`shape_*.yaml`（模型、batch、microbatch、资源）；`optim_*.yaml`（优化器）。

| 配置（`l4_*` 在 L4 上跑，100 步，seq 1024 × 16 序列 = 16,384 token/步；reference 为 512 × 16） | 用途 |
| --- | --- |
| `l4_dense{42m,110m}_{adamw_torch,muon_eo_stock,soap_eo_stock}`（6 个） | E-2 的 Dense 基线臂 / 矩阵优化器臂（42M microbatch 8，110M microbatch 4；wall 上限 0.5 / 1.0 h） |
| `l4_moe_m67_{hash,top2}_{adamw_torch,muon_eo_stock}`（4 个） | common MoE：hash 与 learned top-2（aux 0.01 / z 0.001，`aux_microbatch_size` 4）；microbatch 4 |
| `l4_ref_kaggle_t4_adamw` | reference tier `kaggle_t4`（d384、6 块、16 专家 top-4），tfg 分片，AdamW partition（tfg 参数组，lr 1e-3 = tfg `ADAMW_LR`）；8,192 token/步 |
| `cpu_dense_tiny32k_{adamw_torch,muon_eo_stock,soap_eo_stock,shampoo_eo_stock}` | CPU 测试：Dense tiny32k × 全部矩阵优化器，真实文本数据，4 步 |
| `cpu_moe_tiny32k_hash_{adamw_torch,muon_eo_stock}`、`cpu_moe_tiny32k_top2_{adamw_torch,soap_eo_stock}` | CPU 测试：tiny MoE（4 层、hidden 64、8 专家 top-2、32k 词表），真实文本，hash 用精确文档键 |
| `cpu_ref_tiny_{adamw,adamw_torch,muon_eo_stock}` | CPU 测试：reference 的 tiny tier（3 块、d64、8 专家 top-2），tfg 分片的小切片；`muon_eo_stock` 用 `muon_except_router` partition |

超参数来源（均为 smoke 值，不是调好的配方）：AdamW 见上；EO Muon（lr 0.002、momentum 0.95、Nesterov、wd 0.1、`polar_express`、5 步、`spectral` + `extra_scale_factor 0.2`）= EO v0.5.0 `Muon` 类默认的配方（其 docstring 引用 arXiv:2607.20548，0.2 使更新 RMS 与 AdamW 相当，故 LR 与 AdamW 同量级）加 bb-muon 的 tfg Muon 的 momentum/步数/wd；EO SOAP（lr 0.003，betas 0.9/0.95，shampoo_beta 0.95，`fp32_matmul_prec: highest` 关 TF32，见 plan.md §2.4）= `legacy_soap.SOAP` 类默认；Shampoo（lr 0.01，momentum 0.9，`p_root_inv` 4，spectral）= T-0005 的冒烟值。**说明**：任务书写的“EO 官方 nanoGPT 工厂”在本机没有可读的副本（已装的 `emerging_optimizers` 只有类与默认值），故没有逐项引用该工厂；上述来源都是可核对的。

## 5. 范围说明（超出任务书列出路径的改动，原因）

- `src/physopt/cli.py`：`physopt validate` 原来用 `build_dense(spec.model.name)` 数参数，MoE / reference 模型名会直接报 KeyError，而任务书要求每个示例 `physopt validate` 通过；改为调用 `experiments.models.parameter_counts`（meta 设备计数）。输出格式在 Dense 上不变。
- `tests/moe/test_runner_integration.py`：见 §3.2（一处断言随改动而变，一处 docstring）。
- `recipes/reference_data.py`：`TfgShardSource` 新增可选 `revision`（给了才把目录与 revision 写入指纹；不给时指纹与 T-0006 逐位相同）。

## 6. L4 smoke（本机 L4 24 GB，仅供 E-2 估算；不是计时证据）

必须的两个：`l4_moe_m67_hash_muon_eo_stock`、`l4_dense42m_soap_eo_stock`，各 5 步，经 `physopt run --set protocol.steps=5`，在**已提交的干净 commit `51b921f`** 上跑（`dirty: false`），写入真实 runs 根目录 `/home/yu/workspace/llm-opt-runs/` 与其 `ledger.jsonl`；证据包齐全（manifest / metrics / events / cost / summary / 完整 checkpoint），拷贝在 `research/work/T-0008/smoke-l4/`。另有 9 个 L4 示例各跑 3 步（临时目录，只证明能跑；数字在 `smoke-l4/all-l4-examples.json`）。全部 `exit_reason = steps_reached`，loss 有限；MoE 运行每步 Σn_e=kN 通过。

| 配置 | 步数 | s/步（稳态，去掉第 1 步） | tokens/s | 峰值显存 allocated / reserved |
| --- | --- | --- | --- | --- |
| `l4_moe_m67_hash_muon_eo_stock` | 5 | 0.354 | 46,100 | 3.69 / 4.18 GiB |
| `l4_dense42m_soap_eo_stock` | 5 | 0.770 | 21,900 | 6.45 / 6.86 GiB |
| `l4_dense42m_adamw_torch` / `muon_eo_stock` | 3 | 0.312 / 0.322 | 52,500 / 50,700 | 5.92 / 5.83 GiB（allocated） |
| `l4_dense110m_adamw_torch` / `muon_eo_stock` / `soap_eo_stock` | 3 | 0.622 / 0.652 / 1.905 | 26,100 / 25,000 / 8,700 | 5.60 / 5.28 / 7.29 GiB |
| `l4_moe_m67_hash_adamw_torch`、`top2_adamw_torch`、`top2_muon_eo_stock` | 3 | 0.334、0.342、0.366 | 49,100、48,100、44,900 | 3.87、3.97、3.78 GiB |
| `l4_ref_kaggle_t4_adamw`（8,192 token/步） | 3 | 0.189 | 43,000 | 2.16 / 2.91 GiB |

（Dense 42M 峰值比 M67 高，是因为 microbatch 8 对 4。步数很少，s/步的第一位有效数字之后的数字不要当真；SOAP 在 110M 上的 1.9 s/步含每步的预条件器更新，E-2 估算用 100 步以上的实测。）pytest 里的 GPU smoke（`tests/driver/test_driver_gpu.py`）在同一机器上另跑一遍同样两个配置并检查证据包。

## 7. 测试与完成判据

- `tests/driver/`：校验（22 个示例配置的 `validate`、recipe/模型类别不符、hash 缺文档边界、未知优化器名、MoE / reference 选项的必填与互斥、tfg 分片的目录与 revision 进 digest、E-1 与冒烟配置 digest 钉死）；CLI 子进程（tiny MoE hash + `muon_eo_stock`：W=1 与 torchrun W=2 的 4 步连续 vs 2+2 恢复逐位一致——参数、复合优化器与 owner 私有状态、MoE 模块状态与 rank 私有遥测、计数、RNG、游标；`learned_top2` + `soap_eo_stock` W=1 同样；每步 Σn_e=kN 与遥测写入 metrics；遥测可关且不改任何数字）；Dense tiny32k × {adamw_torch, muon, soap, shampoo, kl_shampoo, kl_soap_v3}：W=2 owner 路径对 W=1 的 4 步参数相对差（FP64：≤1e-10；Muon 无 FP64，用 FP32 + `highest`：≤1e-5，同 T-0005）；reference 经 CLI（tfg 分片，3 步：bias 更新数 = 成功步数、驱动层里一个被拒绝步不动 bias 与暴露量、裁剪按 adamw / matrix 两个单元分别执行、EO Muon 按 partition 的组分配、W=1 与 W=2 的 4 步 vs 2+2 逐位恢复）；Runner 两处改动（§3）；影子步在装配出的 Runner 上恢复一切（W=1，W=2 含 owner 私有状态）；GPU smoke。
- 手动确认：`mpirun -np 2 python -m physopt.cli run`（Open MPI，gloo）在 MoE 配置上跑通（`topology.launcher = mpirun`）；没有写成测试（`tests/runtime/test_launchers.py` 已覆盖启动器本身）。
- 完成判据（`rl task test T-0008`）：在 `41f3f10` 通过。此前的完整跑：`c7e8fec` 3 failed / 643 passed / 0 skipped（`tests/moe/test_modes.py` 里 `learned_top2` 的三个手工 TRAIN 前向用例，见 §3.2，已修）；`6e72ade` 1 failed / 660 passed（`tests/runtime/test_evidence.py::test_fixed_tokens_data_is_wired_to_the_data_stream`：RV-0022#F4 的词表校验一度也加到了 Dense 的 `tiny` + `fixed_tokens` 上，而这个 T-0004 测试正用这个组合走“数据层报 FileNotFoundError”的路径；校验改为只对 MoE / reference 模型生效，Dense 保持原行为，测试未改）。

## 8. 边界与没做的（如实）

- tfg 自己的 Muon / momentum 优化器没有注册（需改 `optim/`，不在可改范围）：reference 的 `momentum` partition 校验失败；`muon*` partition 用 EO Muon，名字不混。想复现 tfg 原 Muon 臂的人需要另一个任务注册 `tfg_muon`。
- hash 路由经驱动只配 `fixed_tokens`；`dataset_spans` 只含训练集，所以 `run_training` 不做评估；E-2 若在训练过程中对 dev 集做 `Runner.evaluate`，需把 dev 数据集也交给 `dataset_spans(train_ds, dev_ds)`（现在 `assemble` 只传训练集）。
- reference 的 router LR 倍率只在旧名 `adamw`（Runner 的 AdamW over tfg 组）下有效；复合优化器各子优化器一个 LR，校验会拒绝 `router_lr_multiplier != 1`。reference 沿用 Runner 的 token 时钟 LR 日程（与 tfg 的按步 warmup 不同，T-0006 已记录），不支持 `balance_loss`、不支持 `recompute`（没有进 RunSpec）。
- 多 GPU NCCL 路径仍未测（本机一张 L4）；W=2 的测试都是 gloo CPU。
- SOAP 在 CPU 上第一步有 ~12 s 的一次性编译；`learned_top2 + soap` 与 Dense 的 SOAP 测试因此较慢（整套 `tests/driver` 约 8 分钟）。
- E-2 的评估协议与节点、计时臂与 NCCL 通信量都不在本任务内。

## 9. 审查 RV-0022（`T-0008` 设计审查，2 轮）

第一轮 7 条意见全部按意见修改（`tfg_shards` 的 split 限定、每步路由证据不受 `log_every` 抽样影响、被拒绝步不带上一步的遥测、模型词表与数据的校验、数值项的有限性校验、`last_check` 进入 rank 私有状态使影子步不外泄、用真实的两文档打包序列测驱动绑定的文档键回调），无一驳回；复查关闭了这 7 条并新提 F8（因梯度非有限被拒绝的步其计数检查被置 null）。F8 在轮次结束后修了（`6e72ade`：`RoutingStatsModule` 记录进行中那一步的检查，驱动每步读取；没有有效 token 的步仍为 null，遥测对被拒绝步仍为 null），测试 `test_a_step_rejected_for_a_nonfinite_gradient_keeps_its_own_count_check`，说明已记在 RV-0022#F8（MSG-0014）；该轮已结束，没有对 F8 的复查，所以它在记录上仍是 open（flag）。F4 的后续调整见 §7。

## 10. 审查 RV-0025（`T-0008` 的补充一轮，2 轮中的第 1 轮）

两条意见都成立，都已修（见下一次提交）：**F1** 默认的 `nonfinite_policy: fail_run` 下，非有限梯度的 `NonFiniteStepError` 在驱动写行之前就离开 `train_step`，被拒绝那一步的（已测得的）计数检查没有进 `metrics.jsonl`：驱动现在在结束运行前先写这一行（`routing_check` 保留，`routing` 为 null，`reason: nonfinite`），运行仍失败；Dense（没有路由模块）的行为不变（测试钉着）。**F2** 临时的“尝试检查”在复用的 Runner 上可能比它所属的尝试活得更久（影子退出后、checkpoint 加载后仍可见，没有走到检查的零 token 步也会读到上一次的）：改为一次性读取的 `pop_attempt_check()`（读过即清），`load_state_dict` / `load_rank_state_dict`（影子退出与 checkpoint 加载都经过它们）丢弃未读的一条，驱动在每步前后各读一次；测试直接覆盖：新建 → null、读后再读 → null、影子退出后 → null 且 `last_check` 仍是真实步的、checkpoint 加载后 → null 且 `last_check` 回到保存时的、零 token 步 → null。

RV-0025 的其余项审查者逐项核对后没有异议：B（MoE / reference 的 36 种模型 × 数据种类组合，声明的词表与 recipe 规则一致，Dense 仍走 T-0004 的源级检查）；C（RV-0006 的 F9 `communication` 段含 owner 等待、F10 `resume_verification` 是各 rank 汇总的结论、F11 旧 checkpoint 按字面 key 读取，三条在驱动的 W=2 owner 路径上都核实了，回归测试通过）；D（Dense / E-1 语义不变，hash 路由绑定的是分词器的 EOS 与 `dataset_spans`，没有回退到序列键）。
