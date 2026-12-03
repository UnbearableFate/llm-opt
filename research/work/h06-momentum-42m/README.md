# H06-A Dense42M 单父计时

从 v2 的 Dense42M R4 检查点完整恢复。正式计时入口绑定 RES-0384 的 step-006103。本机冒烟绑定 RES-0360 的 step-000100。使用项目 AdamW、梯度裁剪及 16,384 有效目标 token 的原续训批次。在父检查点之后的第一步把训练代码权重从 0.2 切到 0.9，六臂统一固定学习率 0.0003。

每臂恢复同一个父状态和 RNG。在第一次更新之前，将继承的一阶矩乘以 1、0.5 或 0 一次。普通保留臂提供每步各层 AdamW 的实际自适应位移范数。匹配从各臂的当步原生 AdamW 位移中扣除逐参数组的解耦衰减，再在共享嵌入、各 Transformer 层和末端归一化内分别缩放自适应部分。共享嵌入和输出头只计一个参数。记录缩放前后的实际范数、方向余弦、衰减范数和零向量状态。零源向量保持为零，零目标范数将自适应位移设为零。

探针取当前首批已到达训练样本中各域最先出现的两条序列。在父权重处各做一次有效 token 平均 NLL 梯度。三条普通臂各执行一次实际首步，用完整参数位移（含衰减）投影到探针梯度，然后将两种 q 的分数和动作写入 `decision.json`。首步状态接着用于各自轨迹的续训，计入每臂步数。冻结动作后才打开开发集、评估首步并读取后续训练批次。两种 q 对同一评估结果作线性组合。

正式计时在每个已提交步使用 v2 两域完整开发集，以有效目标 token 汇总 NLL。L4 冒烟每域使用固定前八条开发序列。日志列出每域全部使用的样本 ID、涉及组的指纹和数据清单指纹。CPU 契约使用小型 Dense 和带掩码的独立开发数据校验相同入口。

```bash
bash research/work/h06-momentum-42m/test.sh
bash research/work/h06-momentum-42m/smoke.sh "$RES_0360_CHECKPOINT" "$NEW_RAW_DIR"
```

在另行封存的单卡正式计时中，从仓库根目录用对应锁定环境执行。缩短计时可显式指定 1–31 步，保留完整双域评分覆盖。

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src \
  "$PYTHON" -m physopt.experiments.h06_momentum_42m --mode formal-timing \
  --parent "$RES_0384_CHECKPOINT" --steps 32 --out "$NEW_RAW_DIR"
```

`trace.jsonl` 即时记录分臂、逐步状态和分段计时。加载时间含检查点校验与分叉存取，探针含两域梯度和三个首步投影，匹配含衰减基准和位移统计，评分含开发集打开和逐步全量评估。各段边界同步 CUDA。`result.json` 汇总进程内墙钟、各段耗时、已评分步数和各类有效 token。`main_window=partial` 表示尚无完整 32 步窗口。冒烟外层另保留进程启动至退出的墙钟、退出码和标准输出日志，硬上限 300 秒。
