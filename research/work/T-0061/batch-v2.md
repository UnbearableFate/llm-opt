# H-0042 v2 固定学习率 batch 外推

D-0061 / DOC-0109 的 CPU 准备实现沿用河谷势能、显式梯度和 Hessian。原 `plan`、`run` 命令保留学习率阶梯，供离散化对照。新版由 `batch-plan` 展开配置与预算，由 `batch-run` 执行。两个命令从仓库根目录以项目 Python 调用 `-m physopt.experiments.n1_valley`，并显式选择 `--split development` 或 `--split holdout`。

## 预设实例和随机流

每个机制族有 1 个开发结构和 20 个新留出结构，共 100 个留出结构。各结构经不同固定种子的 QR 分解构造，各自运行共享和独立噪声两种配对方式。20 个同族结构交叉设置三次项符号、窗口、噪声强度和各向异性。各向异性快噪声的对角方差权重为 `geomspace(0.25, 4, 64)` 后归一到均值 1。正例预选三次幅度 0.45 和 1.2，固定同一冷极限四次系数 \(q=0.8\)。零偏置负例使用谐振势。错误方向负例从冷均值出发，反转外推位移。不可识别负例把加性噪声设为零，用于检验 \(c\) 的拒绝。

结构种子与采样根种子分离。固定状态标定、两种子预测、独立损失标签、机制拟合、第三档的温度测量与轨迹验证分别使用不同的 SeedSequence 域。重采样也使用独立随机流。同一实例的结果按配对方式单列。

## 三档 batch、标定与成本

冷、热、第三档分别为 \(B=4,B/2=2,B/4=1\)，均用 \(\eta=0.2\)、\(N\) 步、同一分叉点和后半窗。共享时，热 batch 均值包含第三档子样本，冷 batch 均值包含整个热子批。代码用等价高斯子批均值生成。对 \(B/2\) 热支，共享条件下与冷支的噪声交叉协方差等于冷边际协方差。独立方式用同方差的独立流。第三档验证使用单独重复，保持相同边际分布。

在固定分叉状态抽取各 \(M\) 个冷、热实际 SGD 更新。取不重叠独立更新对之差除以 \(\sqrt2\)，其外积均值估计协方差，其平方范数均值估计迹。实测 \(c\) 为热迹除冷迹，报告独立比值的 delta 法标准误、区间和缩放后的协方差 Frobenius 相对残差。冷迹区间下端不大于零、\(c\) 区间下端不大于 1、或形状残差大于显式上限时拒绝系数。其余情况下冻结 \(w_H=-1/(c-1),w_C=c/(c-1)\)。第三档的实测噪声系数在所有预测和标签之后生成，只用于检验前两点直线在第三档噪声强度的预测。

部署按合成样本梯度计算匹配。独立标定收取 \(M(B+B/2)\)，两个分支收取 \(N(B+B/2)\)。每个长单温轨迹和线性冷却花费总计 \((M+N)(B+B/2)\) 个合成梯度样本。两种可部署 batch 各产生尾平均、EMA、WSM 式合并与冷却，按期望损失选最强。第三档留作验证。等位移随机和单轨迹方向与候选共用两支，保持外推位移范数。独立的同温不同步长对照使用 \((\eta/2,B/2,2N)\)，与 \((\eta,B,N)\) 匹配名义 \(\eta/B\)、连续尾窗和样本数。

研究运行把短支作为长路径前缀复用，按唯一的状态梯度轨迹记录实际研究成本。一份标定为同一实例的两种配对方式和各重复共用，逐法成本匹配仍向每个外推候选完整收取。无噪声参考、机制拟合、第三档额外标定与验证均单列。高斯批均值直接抽取，标定的固定状态梯度只需计算一次每档，但等成本对照按其全部样本记账。JSON 同时报告样本等价成本和轨迹更新或标定探针次数。CPU 墙钟包含标定和评估。

## 机制、符号与 5% 门槛

机制拟合以同起点、同学习率、同 \(N\) 和同尾窗的无噪声 SGD 平均为参考。在白化快模态中，用拟合重复的前半冷支估计方向，并在后半独立重复上投影衡量冷热偏置。斜率是热冷投影偏置比的对数除以 \(\log c\)。任一投影无可分辨的正偏置时记录 `zero_bias`。若固定候选的位移在该方向显著背离参考，记录 `wrong_direction`。\(c\) 的分母不可辨识时记录 `unidentifiable_ratio`。

从后半拟合重复的冷热白化偏置均值构造直线。以独立测量的第三档噪声比为横坐标，以该直线预测第三档偏置向量。残差取向量误差范数除以实测第三档偏置范数。第三点偏置、方向或温度差不能分辨时记证据不足。正例机制阈值为斜率 \([0.7,1.3]\)、相对残差 \(\le 0.2\)。输出各重复向量、参考、实测分母与状态。

损失预测沿用共同局部参考和两种子叉积/差分估计。协方差项贡献为 \(2w_Hw_C\) 乘以 \(\tfrac12\operatorname{tr}(K\operatorname{Cov}(H,C))\)。标签流独立计算目标损失，再对比最强等成本对照。每种配对方式预定 40 个正机制实例为符号分母，缺失、零增益、不可分辨和测量不足均保留。两个符号类别、恒正/恒负基线及 90% 目标单列。三个负例机制族分别记录达到预定拒绝原因的次数。

超额损失用同一势能的精确下界 \(V(0)=0\)。每实例先对各臂取独立标签的期望估计，再选最强对照。报告收益 \(L_{\rm ctrl}-L_{\rm ex}\)、分母 \(L_{\rm ctrl}\)，以及检验 5% 的配对量 \(0.95L_{\rm ctrl}-L_{\rm ex}\)。候选对照的联合区间按端点最小值传播。分母不能与零分辨时记不足。每个幅度按实例等权汇总，保留每实例的配对收益与分母成对重采样，用 \(\overline{L_{\rm ctrl}-L_{\rm ex}}/\overline{L_{\rm ctrl}}\) 的百分位区间判定 5% 门槛。符号也按实例重采样，总体区间按两个正族分层。同一实例内的时间点不参与重采样。标签样本均值位置的真实损失作为补充诊断。该值由有限重复估计。

## 开发验证和预算

以下命令复现已完成的两次新版 CPU 开发冒烟。正式测量需要另行封存调用参数、种子、校准与标签重复数、协方差形状阈值、置信规则、负例和费用。命令中的数值用于开发和预算测算。

```bash
set -eu
mkdir -p /home/yu/workspace/llm-opt-runs/tmp
bench_cache=$(mktemp -d /home/yu/workspace/llm-opt-runs/tmp/T-0061-v2-dev.XXXXXXXX)
trap 'rm -r -- "$bench_cache"' EXIT
export TMPDIR="$bench_cache" TORCHINDUCTOR_CACHE_DIR="$bench_cache/inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python_project=/home/yu/workspace/llm-opt/.venv/bin/python
for spec in '8 32 8 8 64' '64 128 16 16 128'; do
  read -r dim steps labels mechanism calibration <<< "$spec"
  cell=()
  if [[ $dim == 64 ]]; then
    cell=(--cell dev-batch-strong-00)
  fi
  /usr/bin/time -f 'wall=%e s, peak_rss=%M KiB' timeout 180 \
    "$python_project" -B -m physopt.experiments.n1_valley batch-run \
    --split development "${cell[@]}" --fast-dim "$dim" --steps "$steps" \
    --label-repeats "$labels" --mechanism-repeats "$mechanism" \
    --calibration-draws "$calibration" --min-label-repeats 8 \
    --prediction-seed 1271 --label-seed 8291 --calibration-seed 3911 \
    --mechanism-seed 6217 --third-seed 5981 --bootstrap-seed 7621 \
    --critical-value 2.25 --zero-tolerance 0 --shape-limit 1.5 \
    --bootstrap-repeats 128 --bootstrap-confidence 0.95 \
    > "$bench_cache/dev-$dim.json"
done
"$python_project" -B -m physopt.experiments.n1_valley batch-plan \
  --split holdout --label-repeats 128 --mechanism-repeats 128 --calibration-draws 512
```

| 开发规模 | 进程墙钟 | 峰值 RSS | 实际完成 |
| --- | --- | --- | --- |
| 8 快维、\(N=32\)，5 个结构 | 0.44 s | 42,496 KiB | 4 个可标定结构各两种配对，每种 2 预测、8 标签、8 拟合、8 第三点；零噪声结构在标定拒绝 |
| 64 快维、\(N=128\)，1 个结构 | 0.45 s | 65,116 KiB | 两种配对各 2 预测、16 标签、16 拟合、16 第三点 |

每个完成的预测或标签重复含 14 个读出。8 维强例 \(c=1.8452\)，64 维强例 \(c=2.1896\)。64 维例共享、独立配对的主标签分别为 −0.03875、−0.12853，最强等成本对照均为热 WSM。两次冒烟中正例均未分辨出偏置，8 维反向例也未分辨出预定的方向拒绝原因。语义测试用已知向量检验可识别的反向拒绝与第三点残差。开发读数用于核验链路和计时。

以 128 标签、128 曲线拟合、128 第三点和每档 512 次标定抽取为预算示例，100 个结构包含 1,016,576,000 个合成梯度样本等价及 398,668,800 次轨迹更新或标定探针，包含对不可识别情形的预排工作。64 维开发例的 104,960 次对应实例内部 0.334 s，线性外推约 21 分钟单核 CPU 时间。正式长窗内存、序列化时间和所需统计精度尚未实测。GPU 时间和真实 token 均为零。新版 100 个留出结构与原版 40 个留出格均未运行。
