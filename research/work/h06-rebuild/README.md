# H06-C 同父 AdamW 重建

T-0094 实现 D-0091 / DOC-0174@1。两份父端点各标定一次，在原参数处读回已见历史批次。共享训练路径按域归一、分微批反传和全局裁剪，记录交给 AdamW 前的梯度。标定计算保持模型与恢复状态，按原 AdamW 计数换算有限窗矩。每种处理独立恢复父端点并写入相应缓冲，再以 p=0.5 续训。每步与对应继承臂对账。

## 入口

从封存代码根目录使用与原任务相同的 `uv.lock` 环境。设置 `PHYSOPT_DATA_ROOT` 为 v2 数据根目录，并设置 `PYTHONPATH=src`。

- `bash research/work/h06-rebuild/test.sh` 执行 CPU 已知答案、状态隔离和联合分组判据。用 `H06_PYTHON` 指定已有锁定环境。
- `python -B -m physopt.experiments.h06_rebuild --mode formal --describe` 输出可封存的运行配置。正式输入为 T-0053 的历史日志和 RES-0433 的端点、评分、继承续训迹。
- 有本地输入时使用 `--mode MODE --history HISTORY --inherited INHERITED --preflight` 做 CPU 核验。L4 模式为 `smoke-l4`，使用 T-0053 的 `smoke_l4` 历史日志和 RES-0432 的原始输出根目录。
- `rebuild.pbs` 是正式单 GH200 入口，限时 480 秒、一作业、禁止重跑。它在锁定代码上校验输入、运行并写独立审计。派发时将 `SR_COMMIT` 设为封存提交。归档时收集最终 PBS 记账记录，核对实际作业 ID、GPU 数、运行次数、退出状态和占用墙钟秒数。按该实耗登记整个作业（含失败），保留 `provenance.txt`、`time.txt`、驱动日志和审计。
- 独立审计入口为 `python -B research/work/h06-rebuild/audit.py RAW --mode MODE --history HISTORY --inherited INHERITED --commit COMMIT`。记录四条续训的恢复、干预前后摘要、逐步迹和实际分组，在档案中可重算。

## 输出

- `calibration.jsonl` 记录父臂、历史步、样本摘要、域目标、裁剪前范数和裁剪系数。每个父臂的 `calibration-audit.json` 记录前后完整状态摘要、有效窗、Adam 计数和目标矩摘要。
- 每臂 `intervention.json` 记录模型、缓冲、全部 Adam 槽位、调度、模块和训练输入状态的前后摘要。四臂各自的 `metrics.jsonl` 记录每次真实更新。
- `scores.jsonl` 保存逐组原始 NLL 和目标数。独立审计按封存 v2 元数据重建目标组名与计数，联合对比共用同一域的 10,000 次 PCG64 种子 91 组索引。输出文本、代码和 q=0.8 的 G、I、G/I、两条半差及百分位区间，以及相同步联抽下的 +256 减 +32 变化。比例仅在点值及各次样本的 I 符号一致且绝对值大于 0.00002 时计算。
- 正式判定只针对本配对父轨迹的开发分组。L4 冒烟用两个已见批次、每处理一步及每域 8 条评分验收路径。
