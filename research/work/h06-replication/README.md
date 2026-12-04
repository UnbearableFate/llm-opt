# H06-C 独立父轨迹复验 A

T-0097 实现 D-0094 和 DOC-0180@1 的阶段 A。在仓库根目录运行入口，使用 `uv.lock` 对应的 Python 环境，`PHYSOPT_DATA_ROOT` 指向封存 v2。五对种子的位置固定为父编号 1–5，依次对应初始化 700101–700105 和训练流 710101–710105。`test.sh` 用本机实际生成的 Dense42M 参数和首三批有序 ID 验证五对已知答案，同时运行旧 H06 契约。GH200 上复核同一数据指纹和首批，初始化则用同机 CPU 生成的参考核对实际前缀权重。

每父生成一次 6103 步 R4 前缀。快慢两臂用相同前缀和批次，按 E-0021 的 3051 步时钟运行至 1781，评分步为 0、305、610、915、1220、1525。两臂在 1344、1525、1781 保存完整状态。独立原跑的逐步记录、事件、评分和检查点清单在重放前封存。重放从各臂的 1344 载荷恢复，逐步核验原跑的批次、权重、LR、时钟、游标和 RNG，核对 1525 完整状态及每域 NLL（绝对容差 1e-5）。两臂都通过并重载所保存的端点后，以 p=0.5 从各自产生的 1525 端点续训，在 +32/+256 保存分域、分组评分。重放端点留待后续检查和可能的重建。

## 正式阶段 A 调用

执行任务注册正式作业时，封存父编号、两个种子、提交、PBS 入口、锁和对应环境、v2 开发组以及下述首父验收门。每父一次，0 远端试跑、0 重试。将审核的提交按 `rl compute steps --attempt` 给出的步骤铺到 Miyabi 的干净快照，从该快照根目录执行。以下参数可原样供执行任务封存，`GH200_QUEUE` 由执行任务指定为支持 35 分钟单 GH200 的队列。

```bash
pbs=research/work/h06-replication/stage_a.pbs
sealed_commit=$(git rev-parse HEAD)
qsub -A xg24i002 -q "$GH200_QUEUE" \
  -v "SR_COMMIT=$sealed_commit,PARENT_INDEX=1" "$pbs"
```

首父的 PBS 原始目录为 `/work/xg24i002/x10041/llm-opt/runs/h06-replication-A1-<PBS_JOBID>`。确认调度器成功结束及 `audit.json` 完整，记录首父技术验收及该文件的 BLAKE2b-128。科学区间单父未过门时仍按原计划做余下四父。技术失败、超时或余额不足时停止未派发作业并保留实际文件。首父验收后，使用同一提交和已确认的摘要派发余下四父。

```bash
first_audit="/work/xg24i002/x10041/llm-opt/runs/h06-replication-A1-${FIRST_JOB_ID:?}/audit.json"
first_digest=$(b2sum -l 128 "$first_audit" | cut -d ' ' -f 1)
submit_later_parent() {
  local parent=$1
  qsub -A xg24i002 -q "$GH200_QUEUE" \
    -v "SR_COMMIT=$sealed_commit,PARENT_INDEX=$parent,FIRST_AUDIT=$first_audit,FIRST_DIGEST=$first_digest" "$pbs"
}

# 分次执行。核对上一个作业的技术状态、审计回执和剩余预算后提交下一父。
submit_later_parent 2
# submit_later_parent 3
# submit_later_parent 4
# submit_later_parent 5
```

先将首父实际作业 ID 赋给 `FIRST_JOB_ID`。后四父入口校验首父正式审计的状态、版本和摘要。每个作业限定 2100 PBS 秒，包含启动、v2 输入验证、更新、评分、检查点、复载、原始产物落盘和审计。内部 2040 秒计时覆盖训练与归档审计，PBS 最终计账覆盖作业全程。每父完整上限为 172,670,976 更新 token 和 36,089,856 评分目标。归档 `driver.log`、`provenance.txt`、`time.txt`、`audit.json`、`raw/` 及最终 PBS 作业记录。按 PBS 实际 node·h 分账，包括失败，以 job ID 作唯一计账键。成功作业的运行结果需登记原始产物和完整载荷位置。

## 复算

设置 `PYTHONPATH="$PWD/src"` 再调用下列入口。`audit` 也可在本机复制了完整原始目录及 v2 后执行。它验证载荷字节、逐步日志、恢复及保存事件、配对评分和预算，并从分组损失和与目标数复算继承差及区间。

```bash
CUDA_VISIBLE_DEVICES= "$LOCKED_PYTHON" -B -m physopt.experiments.h06_replication audit \
  --mode formal --parent 1 --root "$first_dir/raw" --out "$fresh_receipt"

CUDA_VISIBLE_DEVICES= "$LOCKED_PYTHON" -B -m physopt.experiments.h06_replication summarize \
  --root "$first_dir/raw" "$second_dir/raw" "$third_dir/raw" "$fourth_dir/raw" "$fifth_dir/raw" \
  --first-audit "$first_dir/audit.json" --out "$fresh_summary"
```

汇总要求五父完整且顺序固定，并重新审计每父。以等权父报告 +32/+256 的均值、中位数、范围和符号数。主点给出五父单侧符号检验，零计为未成功。每父 +256 快减慢的区间下端严格大于 0.00002 才过门。只有五父均过门才允许 B。若五父区间上端均严格小于 −0.00002，记预言方向受挑战且重建归因未判。其余情况记复验归因证据不足。汇总命令生成 JSON 报告。
