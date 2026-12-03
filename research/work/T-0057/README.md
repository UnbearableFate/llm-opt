# N1 一维非谐 SGD 的 CPU 实现

实现范围为 N1 §3(a) 的基础 SGD。`k=1`，状态为实数，梯度噪声为独立标准正态，更新后投影到 \([-R,R]\)。三次势 \(V(x)=x^2/2+gx^3/6\) 的适用域是该区间。默认非零 \(g\) 使用 \(R=0.9/|g|\)，最小曲率为 \(0.1\)。谐振子使用 12 倍无界谐振平稳标准差作为半径。无噪声时零是收缩映射的固定点。

## 接口

从本任务 checkout 根目录运行。单格接受 `--eta`、`--sigma`、`--g` 和可选 `--radius`，并支持 \(g=0\)、\(g\) 反号和 \(\sigma=0\) 对照。

```bash
t=/home/yu/workspace/llm-opt-runs/tmp/T-0057
mkdir -p "$t/inductor"
export TMPDIR="$t" TORCHINDUCTOR_CACHE_DIR="$t/inductor" OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
/home/yu/workspace/llm-opt/.venv/bin/python -B -m physopt.experiments.n1_scalar \
  cell --eta 0.01 --sigma 0.1 --g 0.5 --sample-pairs 2048 --sample-seed 57
```

`--out PATH` 写入 JSON，否则输出到标准输出。后续 execute 可用 `grid` 子命令生成 24 个指定组合，固定 \(\eta k\in\{0.01,0.02,0.04,0.08\}\)、\(\sigma\in\{0.1,0.3\}\)、\(g\in\{0.5,1,2\}\)。单格和全网格都可设置 `--points-per-sd`、`--tol`、`--max-iterations` 和采样参数。`--sample-pairs` 取值至少为 2 时启用采样，默认关闭。下游 Python 可从 `stationary`、`sampling`、`report` 分别调用 `Cell`、`solve`、`sample`、`cell_report`、`summarize` 及 `richardson`。

## 数值和误差口径

- 在共同的对称物理网格上构造 Gaussian Markov 转移。中心采用均匀网格，超出 10 倍谐振标准差后使用逐级加宽的区间，直到物理边界。每次加密平分所有区间。按正态 CDF 将两侧尾概率直接放到端点。对区间内落点按线性基函数积分，将质量分配给相邻网格点。因此离散化保持概率和条件一阶矩，并增加与网格间距平方同阶的局部舍入方差。
- 每级从零点质量迭代，输出 \(L_1\) 和 \(W_1\) 平稳残差。真实映射在区间上的同步耦合收缩因子为 \(q=1-\eta(1-|g|R)\)。线性舍入可按相同均匀随机数做单调耦合，保持此 \(W_1\) 收缩界。离散平稳均值的迭代误差以 \(W_1(p,pP)/(1-q)\) 估计，默认停止阈值为 \(2\times10^{-10}\) 倍谐振标准差。
- 用三个网格级别估计空间误差。变化同向且后一变化至多为前一变化的一半，或后一变化落在迭代误差内时，主估计为 \((4m_{h/2}-m_h)/3\)。不确定度取两级空间外推之差的绝对值，加两次外推传播的迭代误差。方差采用相同方式，迭代误差按 \(4R\) 乘均值的 \(W_1\) 误差界折算。空间误差是经验估计。加密趋势不足时输出最细网格的值和 `spatial_converged=false`。相对误差区间由均值不确定度传播，区间跨 10% 或空间收敛不足时标为 `unresolved`。
- 物理边界原子质量为平稳分布上的一步投影尾概率，逐级输出。把投影前的值记为 \(Z\)，左、右平均越界量记为 \(L=E[(-R-Z)_+]\)、\(U=E[(Z-R)_+]\)。有限区间上的均值方程是 \(m=-gE[X^2]/2+(L-U)/\eta\)。输出最后一项及方程残差。对保持严格凸的扩展半径 \(R'\)，以 \(q'\) 表示扩展区间收缩因子，同步耦合给出 \(|m_{R'}-m_R|\le(L+U)/(1-q')\)。报告该界的数值代入估计。极小尾概率可能随网格大幅变化或在 float64 下舍入为零。
- 对有限半径的尾部另给网格无关的解析上界。由漂移的径向收缩 \(|F(x)|\le a|x|\)、\(a=1-\eta(1-|g|R/2)\)，对平稳状态迭代 \(E[\cosh(tX)]\)，可得投影前一步 \(P(|Z|>r)\le 2\exp[-r^2/(2v)]\)，其中 \(v=(\eta\sigma)^2/(1-a^2)\)。在 \(R\) 处取尾界，在 \(R\) 以上积分得 \(L+U\le (2v/R)\exp[-R^2/(2v)]\)。据此报告总原子质量、漂移修正绝对值及扩展半径均值差的上界。上界以 `log10` 表示以保留极小数值。
- 随机核验直接执行原 SGD 递推，每对路径用相反噪声，每对之间独立。每条路径只取 burn-in 后的一个终点。均值及二阶矩标准误按独立路径对计算，初始化误差用 \(Rq^n\) 和 \(2R^2q^n\) 界定。解析均值仅用于报告比较。

## JSON schema v1

| 字段 | 含义 |
| --- | --- |
| `schema_version`, `command`, `solver_settings` | 版本、所用子命令及求解／采样设置 |
| `cells[].cell` | 实际 \(k,\eta,\sigma,g,R\) |
| `cells[].mean`, `variance`, `reference_mean` | 平稳估计和参考值 \(-g\eta\sigma^2/[2(2-\eta)]\) |
| `cells[].relative_error` | 相对误差、区间及 10% 状态。参考为零时为 `null` |
| `cells[].boundary` | 左右原子、漂移修正、均值方程残差、扩展半径及尾部上界 |
| `cells[].convergence` | 均值／方差不确定度、空间收敛标记及三级原始网格统计、残差、迭代次数和秒数 |
| `cells[].sampling` | 种子、路径对数、步数、矩、标准误、初始化误差界、原子频率、差值、秒数。关闭时为 `null` |
| `summary` | 最大相对误差及对应格、最大误差区间、无法判定的格、相邻步长 \(s=1\) Richardson 残差 \(2m_\eta-m_{2\eta}\)、\(\lvert r\rvert/\eta^2\)、相邻残差的实测阶数和区间，以及单列的分辨率不足残差 |

Richardson 按相同 \(\sigma,g,R\) 配对，残差绝对不确定度为 \(2u_\eta+u_{2\eta}\)。空间收敛不足或残差区间覆盖零时，阶数留空。

## 开发核验和成本

在本机 AMD EPYC 9354P x86-64 上使用项目 Python 3.13.14、NumPy 2.5.5、SciPy 1.18.1、pytest 9.2.0。两次单格开发核验均使用 CPU。

| 单格 | 主估计与收敛 | 独立路径核验 | 墙钟和峰值 RSS |
| --- | --- | --- | --- |
| \(\eta=.01,\sigma=.1,g=.5,R=1.8\) | 均值 \(-1.2563010\times10^{-5}\)，均值绝对不确定度 \(4.65\times10^{-12}\)，最细级 1,345 点，\(L_1\) 残差 \(1.52\times10^{-13}\) | 2,048 对，17,042 步。均值差 \(1.75\times10^{-7}\)，标准误 \(2.20\times10^{-7}\) | 3.53 秒，167 MiB |
| \(\eta=.08,\sigma=.3,g=2,R=.17\) 投影压力格 | 相对误差 \(9.38534\%\)，区间 \(9.38521\%\)–\(9.38546\%\)。均值绝对不确定度 \(4.69\times10^{-9}\)，边界漂移修正 \(2.88\times10^{-4}\) | 8,192 对，232 步。均值差 \(-1.77\times10^{-6}\)，标准误 \(2.52\times10^{-5}\) | 0.29 秒，66 MiB |

压力格的半径为开发核验覆盖有效投影而设。较慢小步长格的三级求解合计 1.13 秒。按每个步长六格、收缩迭代次数近似随 \(1/\eta\) 缩放估计，24 格串行求解约 15–35 秒墙钟。若每格附加 2,048 对路径，预计约 25–60 秒。完整网格留给独立 execute 封存运行。

准备任务的 13 项语义测试包括转移质量、一阶矩和边界尾概率、谐振方差、符号对照、无噪声 CLI、半径敏感性界、温度外推和残差汇总，以及独立 Gauss–Legendre 密度加端点原子解与随机 SGD 的交叉核验。测试命令在任务 checkout 根目录运行。

```bash
t=/home/yu/workspace/llm-opt-runs/tmp/T-0057
mkdir -p "$t/inductor"
TMPDIR="$t" TORCHINDUCTOR_CACHE_DIR="$t/inductor" OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  timeout 120 /home/yu/workspace/llm-opt/.venv/bin/python -B -m pytest -q tests/n1_scalar -p no:cacheprovider
```
