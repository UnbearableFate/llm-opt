# T-0034 · R1/R4 前缀与重放

配置沿用单卡 Dense42M（41,689,600 个参数）、`adamw_torch`、FP32 参数与 BF16 autocast、seed s0（0），每步 16 × 1,024 个有效目标 token，按 8 × 2 累积。峰值 LR 固定为 H06/H07 候选中间值 3e-4，首 5% 已提交 token 线性 warmup，随后 cosine 衰减，日程终点为峰值的 10%。本任务没有调参。按整步向下取整守住主 token 预算，日程仍以原定 token 预算为周期。

数据固定使用 `src/physopt/configs/data/v1.json`。R1 使用 FineWeb-Edu `text.train`。R4 使用 FineWeb-Edu A 与 codeparrot-clean B 的 train split。每个全局批次交错放入 8 条 A 和 8 条 B 序列。分别将各域 NLL 和除以各域有效 token 数，再计算 0.8 × A 均值 + 0.2 × B 均值。v1 的定长 train 序列每轮洗牌一次，各域独立续接下一轮。

## 封存执行入口

在对应封存提交的仓库根目录运行。先将 `PHYSOPT_DATA_ROOT` 指到已同步的 v1 数据的父目录，用 `physopt data verify` 核对数据校验和。单卡运行使用同一已锁定的包版本。重放须匹配硬件与软件环境、精度、确定性设置和微批布局。

```bash
uv run --frozen physopt data verify --manifest src/physopt/configs/data/v1.json
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 uv run --frozen physopt run \
  --config src/physopt/configs/p1_prefix/r1.yaml --runs-root "$runs" --ledger "$runs/ledger.jsonl"
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 uv run --frozen physopt run \
  --config src/physopt/configs/p1_prefix/r4.yaml --runs-root "$runs" --ledger "$runs/ledger.jsonl"
```

`runs` 指向执行任务的输出目录。正式执行应核对退出原因为 `steps_reached`、最终时钟与下表一致、R1 六个调度 checkpoint 齐备。训练 checkpoint 的目录名为 `checkpoints/step-NNNNNN`，含展开后的 RunSpec、digest、模型、优化器、LR 日程、RNG 和数据游标。

| 前缀 | 整步与实际有效 token | 持久 checkpoint | 按 L4 短测估时 | 建议预留输出磁盘 | 配置上限（墙钟与单卡） |
| --- | --- | --- | --- | --- | --- |
| R1 | 12,207 步，199,999,488 token | 7 份，约 3.51 GB | 约 1.12 小时，建议预留 2 小时 | 5 GB | 12 小时 |
| R4 | 6,103 步，99,991,552 token | 1 份，约 0.50 GB | 约 0.56 小时，建议预留 1 小时 | 1 GB | 6 小时 |

估时使用短测中约 49.5k–49.9k token/s 和每份约 501 MB 的 checkpoint，正式运行以 ledger 实测为准。磁盘预留含写入中的临时 checkpoint 与日志。两个前缀均采用同一份约 60 MB 的 train token 和索引数据。

## H07 的分叉前窗口

表中 checkpoint 状态位于所列真步**提交后**。从早期 checkpoint 加载后，先回放 64 个真实更新建基并固定基，再回放连续 256 个真实更新供拟合与留出检验。分叉点前最后一个更新仅用于到达分叉状态。三段采集均在 warmup 之后，复用原 R1 日程。

| 标称点 | 早期 checkpoint 步 | 建基真步 | 256 真步窗口 | 分叉 checkpoint 步 | 分叉实际 token |
| --- | ---: | --- | --- | ---: | ---: |
| 50M | 2731 | 2732–2795 | 2796–3051 | 3052 | 50,003,968 |
| 100M | 5783 | 5784–5847 | 5848–6103 | 6104 | 100,007,936 |
| 150M | 8834 | 8835–8898 | 8899–9154 | 9155 | 149,995,520 |

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 uv run --frozen physopt run \
  --config src/physopt/configs/p1_prefix/r1.yaml --runs-root "$replay_runs" \
  --ledger "$replay_runs/ledger.jsonl" --resume "$r1_run/checkpoints/step-002731" \
  --stop-after-steps 3052
```

在 H07 Python 驱动中，可用 `RunSpec.from_dict(read_manifest(start)["runspec"])` 恢复展开配置，复用 `driver.SOURCE_FACTORIES`、`driver.runner_config` 和 `assemble` 的模型、优化器、Runner 构建函数。设置相同确定性选项后用 `load_checkpoint(..., expected_runspec_digest=spec.digest())` 完整恢复。逐次调用 `Runner.train_step()` 可采集每个真实更新，区间以 `runner.clock.successful_steps` 标识。CLI 重放也可用 `physopt compare-states --require-equal` 核对分叉状态。

## 曝光记录

`domain_exposure` 出现在训练指标、最终 run manifest 和 checkpoint 的 `extra`。ID 0 为 A，ID 1 为 B。曝光量和重复量从各域数据游标恢复。重复量统计一个位置自首次曝光后的每次再访问。累计权重为系数乘已提交步数，加权 token 量为系数乘已提交域 token。R4 指标另含每步各域有效 token 和未加权域均值。名义与实际有效 token 差、R4 的 A/B 已提交有效 token 差预期均为零。

按 v1 序列数和正式整步预算计算，R1 的 199,999,488 个目标中预计重复曝光 174,996,480 个。R4 每域预计曝光 49,995,776 个，A 与 B 分别重复曝光 24,992,768 与 44,989,440 个。后者来自 B 较小的固化语料。

## 本地验证

- Tiny CPU 覆盖不等长 mask 的手算梯度、原有合并 token 均值、缺失域拒绝、R4 恢复下一批及回绕后计数一致、R1 完整 64 + 256 + 1 步的训练轨迹和最终状态逐位一致。
- 单张 L4 共四次开发短试，基线提交为 `288491f1d594f3baddcffb58bd9bc97cd25e3c88`，运行时包含本任务的未提交 diff。R1 连跑 24 步，独立跑 12 步，再恢复至 24 步。两个 24 步 checkpoint 的 310 个张量、优化器元数据、时钟、日程、RNG 与游标完全一致。R4 跑 12 步，每域累计 98,304 个有效 token，采样指标的目标是记录的两域均值按 0.8/0.2 加权。
- 实际处理 983,040 个 L4 主 token，41.42 GPU 秒（0.0115 L4·h），最高 CUDA 保留内存 7.44 GB。四次短试保留在 `/tmp/p1-T-0034-smoke.q4z6Co`，其中 `compare.json` 为 R1 逐项比对报告。
- 本任务覆盖训练入口与 checkpoint 语义。正式 200M/100M 前缀及其分叉产物由后续封存执行任务生成。
