# T-0097 本机 L4 复算记录

`a85dd1c3621ae5938b2bde64e4c7f531551f0748` 的干净快照在一张 NVIDIA L4、PyTorch 2.12.1+cu130、锁环境 `0c24bf4b58d2-cu130` 上执行一次，退出码为 0。计入独立 CPU 审计的实耗为 132.32 秒（按占用窗口上界计 0.036756 L4·h），训练驱动用时 95.29 秒。首对种子为 700101 和 710101。训练 557,056 个目标、评分 294,912 个目标，共 851,968 个处理目标。完整原始目录保存在 `/home/yu/workspace/llm-opt-runs/T-0097-L4/raw`。

缩小版保留 Dense42M、1024 长度、两域 8+8 批次及 BF16 前向。R4 前缀截取前 4 步，分支时钟缩至 16 步，原跑两臂各做 10 步并各评分 6 次，每次取每域前 8 条。两臂从实际第 5 步检查点重放到第 6 步。两臂各域的原跑与重放 NLL 绝对差均为 0，1525 对应的缩小时钟端点完整复载。共同续训在 +1 和 +4 评分。这里的区间用于验收计算和分组配对。阶段 B 放行取决于五个正式父的主点区间。

`scores.jsonl` 保存所有分组损失和及目标数，`test.sh` 从这 12 行复算两个对比和主点区间。`history.json` 列出独立原跑日志及检查点清单摘要，`gate.json` 给出两臂验收后的重放状态。完整载荷在原始目录内，可再次执行 CPU 审计。隔离副本的负例验证拒绝了重新封存的错序原跑日志、伪造 RNG 的重放日志和同尺寸却被篡改的检查点载荷。

```bash
export PYTHONPATH="$PWD/src" PHYSOPT_DATA_ROOT=/home/yu/workspace/llm-opt-data
CUDA_VISIBLE_DEVICES= /home/yu/workspace/llm-opt/.venv/bin/python -B \
  -m physopt.experiments.h06_replication audit --mode smoke-l4 --parent 1 \
  --root /home/yu/workspace/llm-opt-runs/T-0097-L4/raw --out "$fresh_receipt"
```
