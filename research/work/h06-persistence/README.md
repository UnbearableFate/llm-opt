# H06-C 双臂重放与继承续训

任务 T-0092。判定依据为 DOC-0171@1 和 D-0089。入口从仓库根目录运行，使用与原轨迹同一 `uv.lock` 的 Python 环境。CPU 契约由 `bash research/work/h06-persistence/test.sh` 执行。已有锁定环境时可将其 Python 路径传入 `H06_PYTHON`。

## 输入与执行

- `--mode formal --source SOURCE` 读取 Miyabi 上的 T-0053/formal。SOURCE 包含 slow 和 fast 各自的运行清单、metrics/eval/events JSONL 和完整的 step-001344 检查点。使用原 `0c24bf4b58d2-cu130` 环境。设置 `PHYSOPT_DATA_ROOT` 指向 v2 所在的数据根目录。
- `--mode smoke-l4 --source SOURCE` 读取 RES-0411 的 T-0053/smoke_l4。复用两份 step-000032 状态及旧步 33/34 输入记录。每臂重放一步、续训一步，在两步末各评分每域前 8 条。步 33 没有旧开发评分，冒烟以历史逐步输入、完整复载和分组评分对账验收。
- `--preflight` 在 CPU 上验证输入清单、载荷和 v2 训练/开发文件。可在占卡前执行。实际启动时传入 `--out OUT`，OUT 必须是源目录树之外的新目录。
- 正式模式的作业限时由后续派发的 PBS 资源请求实施，计入启动与收尾。冒烟用 `timeout --kill-after=3s 175s` 包住整个 Python 进程。两个模式均要求只暴露一张 GPU。

```bash
export PYTHONPATH="$PWD/src"
CUDA_VISIBLE_DEVICES= "$LOCKED_PYTHON" -m physopt.experiments.h06_persistence \
  --mode formal --source "$SOURCE" --preflight

"$LOCKED_PYTHON" -m physopt.experiments.h06_persistence \
  --mode formal --source "$SOURCE" --out "$OUT"
```

## 输出与判定

- `{slow,fast}/replay/` 和 `{slow,fast}/continue/` 保存实际逐步样本摘要、权重、LR、域计数、时钟、游标、RNG 及恢复事件。记录中原分支的 `delta_lambda` 来自 H06-P1 诊断，`lambda` 是实际生效的训练权重。
- `{slow,fast}/replay/checkpoints/` 保存两份可复载的重放末端状态。 `gate.json` 保存已验收臂、末端清单摘要和放行状态。两臂都通过，且配对输入状态一致，才开始共同续训。
- `scores.jsonl` 每行对应一臂、一个分支步和一个域。使用原评分器同一前向结果、掩码及 FP32 微批求和。按移位后各目标所在文档的去重组，另用 FP64 累计组 NLL。两类求和的差额以每有效目标 1e-6 做对账，正式重放的历史域均值容差为 1e-5。
- `result.json` 保存状态、资源计数、q=0.8 快减慢和主点区间。分域按组名排序后用 PCG64 seed 91 各抽原组数。每次两臂共用抽样索引，先算域内损失和与 token 数的比，再加权作差。主点区间下端严格大于 0.00002 时，`quote_rebuilds` 才为真。第 32 步报告点估计。区间描述固定父轨迹的开发组敏感性。
