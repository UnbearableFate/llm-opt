# T-0058 N9-K 恒温玩具交付

## 模型与单位

- `Committee(k, n, output_noise)` 使用 `N >= K = M`，教师权重是前 `K` 个单位坐标向量。每步取一个独立 `x ~ N(0, I_N)`。输出是 `sum_i tanh(w_i · x) / sqrt(K)`，训练标签是教师输出加独立 `N(0, output_noise²)`，噪声标准差以归一化输出为单位。更新仅作用于学生输入权重，梯度第 `i` 行是 `(student(x) - y) * (1 - tanh(w_i · x)²) * x / sqrt(K)`。`eta` 直接乘单样本半平方误差梯度。固定留出样本上的泛化误差以无噪声教师为目标，报告均方误差。
- `GaussianMixture(k, sigma, separation)` 的成分等概率，中心是 `separation / sqrt(2) * (e_j - 1/K)`，其中 `1/K` 表示每个坐标均为 `1/K` 的向量。状态与输入都在 `K` 维欧氏空间。`separation` 是任意两中心的距离，`sigma` 是样本到所属中心的 RMS 距离，两者以输入坐标为单位且随 `K` 保持固定。条件协方差为 `(sigma² / K) I_K`，各坐标标准差为 `sigma / sqrt(K)`。每步更新最近的一个原型 `p_i += eta * (x - p_i)`，等距时选行号最小者。`eta` 是沿该位移的无量纲步长。泛化误差是固定留出样本到最近原型的平方距离均值，分配规则和目标对所有步长相同。
- 初始化、在线训练和固定留出样本由同一显式种子的三个独立 PCG64 子流生成。近对称起点围绕一个随机单位向量（委员会）或混合质心（原型）独立扰动各行。专化起点以教师或成分中心为基点。`jitter` 是行扰动的 RMS 范数，委员会用教师范数为单位，原型用 `sigma` 为单位。默认构型与下文的步长用于工程验证，封存实验可显式指定模型参数。

## 入口与窗口记录

```python
from physopt.experiments.n9_k import Committee, GaussianMixture, Simulation

toy = Committee(k=16, n=16, output_noise=0.1)
# toy = GaussianMixture(k=16, sigma=1.0, separation=4.0)
initial = Simulation(toy, seed=79, initialization="near_symmetric", eval_size=256)
start = initial.observe()
low, high = initial.fork(), initial.fork()
low_window = low.advance(8, eta=0.02, observe_every=4)
high_window = high.advance(8, eta=0.08, observe_every=4)
high_window += high.advance(8, eta=0.08, observe_every=4)
```

`fork()` 在同一步保存训练随机流的位置、逐行状态和固定留出集，以相同样本和标签噪声驱动不同步长的分支。`advance()` 从当前步继续，按绝对步数的整数倍记录观察量。`observe()` 可记录初始点或任意窗口端点。`state` 返回状态副本，`weights` 可指定自定义起点。精确分叉使用进程内的 `fork()`。

- `row_norms` 给出每个单元的欧氏范数。`finite` 检查范数、泛化误差和匹配矩阵的有限性。数值失效时保留步数和范数，专化量与缺陷数置空。
- `responses[i,j]` 是第 `i` 行对第 `j` 类的方向响应。委员会用对教师的有符号余弦，原型用从固定混合质心指向该原型和成分中心的两方向之间的余弦。零向量响应为零。`specialization` 是所有行的“最优一对一配对响应减本行全部类的平均响应”的均值。若响应矩阵各行相同，或各行内所有类响应相同，全局配对增益为零。单独缩放某行的正幅值保持其方向响应。各向同性抖动可产生瞬时的配对增益，窗口比较可同时查看响应、尺度和身份持续性。
- `pair_measure` 保存委员会有符号余弦或原型的欧氏距离。可行边分别取 `> 0.5` 或 `<= 0.5 * sigma`。Hungarian 求解先最大化可行配对数，再以可行边的总余弦最大或总距离最小破同分。`defect` 等于 `K` 减去可行配对数。
- `specialization_assignment` 和 `defect_assignment` 都把行号映射到教师或成分编号。后者用 `-1` 标识未匹配行。比较两个有限窗口时，可按相同行号计算 `mean((a >= 0) & (a == b))`，其中 `a` 和 `b` 是两个窗口的 `defect_assignment`。分母为 `K`，只计持续存在的可行身份。零响应或完全重复行的方向匹配存在同分，需结合连续专化量与缺陷配对解读身份。

## 环境、检查与耗时

本机 AMD EPYC 9354P，x86_64，CPython 3.13.14。锁定版本为 NumPy 2.5.5、SciPy 1.18.1、pytest 9.2.0。依赖检查核对了当前 worktree 的 `uv.lock`。共用虚拟环境的 editable 安装指向主 checkout，因此用 `PYTHONPATH` 显式导入任务 worktree 的 `src`。在 NumPy 和 SciPy BLAS 运算后确认进程只有一个线程。

`tests/n9_k` 共 25 项测试，其中 6 项覆盖两个模型在 `K=16/32/64` 的端到端 smoke，每项检查两种起点、无结构状态和两个步长分支。另有 3 项核对有序原型在连续更新后的匹配和噪声尺度。其余核对逐步更新、独立留出集、匹配边界、重复命中、最大可行匹配及固定窗口续跑。

两次计时试跑分别耗时 1.15 秒和 2.09 秒。下表的成本来自最终实现。每种构型预热 64 步，计 10,000 步训练样本生成与更新的平均成本，再计 40 次含 256 个留出样本的完整观察成本。训练按每 `w` 步观测一次时，可用 `更新成本 + 观测成本 / w` 估算步均耗时。委员会计时用 `N=K`。

| 玩具 | K | 更新 µs/步 | 观测 µs/次 | 无结构响应专化量 |
| --- | ---: | ---: | ---: | ---: |
| 委员会 | 16 | 9.05 | 74.51 | 0.393 |
| 原型 | 16 | 7.81 | 90.15 | 0.406 |
| 委员会 | 32 | 9.98 | 111.68 | 0.332 |
| 原型 | 32 | 8.54 | 160.23 | 0.337 |
| 委员会 | 64 | 13.55 | 241.13 | 0.271 |
| 原型 | 64 | 11.16 | 500.60 | 0.273 |

无结构参照取 20 组独立标准高斯行的专化量均值。精确对齐时，委员会的参照值为 `1 - 1/K`，原型为 `1`。这些参照用于解释不同 `K` 的观测值。

若一类样本都更新其对应原型，且 `0 < eta < 2`，则在该原型的更新时钟下，稳态平方位移的期望是 `sigma² * eta / (2 - eta)`。总 RMS 的 σ 约定使稳态 RMS 与 `0.5 * sigma` 匹配半径的比值与 `K` 无关。固定种子从有序原型起点续跑 20,000 步，在 12,000 至 20,000 步的所有 5 个观察点上，各 `K` 和 `eta` 的缺陷数均为 0。下表汇总这些观察点上原型到对应成分中心的 RMS 距离（默认 `sigma=1`）。

| K | η = 0.02 | η = 0.08 |
| ---: | ---: | ---: |
| 16 | 0.098 | 0.203 |
| 32 | 0.100 | 0.204 |
| 64 | 0.101 | 0.203 |

从包含 `src/physopt/experiments/n9_k.py` 的 worktree 执行以下命令。

```bash
tmp_dir=$(mktemp -d /home/yu/workspace/llm-opt-runs/tmp/T-0058.XXXXXXXX)
trap 'rm -r -- "$tmp_dir"' EXIT
export TMPDIR="$tmp_dir" TORCHINDUCTOR_CACHE_DIR="$tmp_dir/torchinductor"
export UV_CACHE_DIR="$tmp_dir/uv" UV_PROJECT_ENVIRONMENT=/home/yu/workspace/llm-opt/.venv
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTEST_ADDOPTS
python_bin=/home/yu/workspace/llm-opt/.venv/bin/python
uv sync --locked --offline --check --no-install-project --inexact
"$python_bin" -m pytest -q tests/n9_k
timeout 120s /usr/bin/time -f 'wall=%es' "$python_bin" - <<'PY'
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg.blas import dgemm

from physopt.experiments import n9_k

source = Path(n9_k.__file__).resolve()
assert source == Path.cwd() / "src/physopt/experiments/n9_k.py", source
matrix = np.ones((256, 256))
assert (matrix @ matrix)[0, 0] == dgemm(1.0, matrix, matrix)[0, 0] == 256
assert len(list(Path("/proc/self/task").iterdir())) == 1

print("model K update_us observation_us")
for k in (16, 32, 64):
    for toy in (n9_k.Committee(k, k), n9_k.GaussianMixture(k)):
        sim = n9_k.Simulation(toy, seed=79, eval_size=256)
        sim.advance(64, eta=0.02)
        start = perf_counter()
        sim.advance(10_000, eta=0.02)
        update_us = (perf_counter() - start) * 1e6 / 10_000

        start = perf_counter()
        for _ in range(40):
            obs = sim.observe()
            assert obs.finite
        observation_us = (perf_counter() - start) * 1e6 / 40
        print(type(toy).__name__, k, f"{update_us:.2f}", f"{observation_us:.2f}")

print("model K random_direction_specialization")
for k in (16, 32, 64):
    for toy in (n9_k.Committee(k, k), n9_k.GaussianMixture(k)):
        rng = np.random.default_rng(23)
        scores = [
            n9_k.Simulation(toy, seed=79, eval_size=16, weights=rng.standard_normal(toy.shape))
            .observe().specialization
            for _ in range(20)
        ]
        print(type(toy).__name__, k, f"{np.mean(scores):.3f}")

print("ordered_mixture K eta defects rms_distance")
for k in (16, 32, 64):
    toy = n9_k.GaussianMixture(k)
    ordered = n9_k.Simulation(toy, seed=79, eval_size=16, initialization="specialized")
    for eta in (0.02, 0.08):
        sim = ordered.fork()
        sim.advance(10_000, eta=eta)
        observations = sim.advance(10_000, eta=eta, observe_every=2_000)
        defects = [obs.defect for obs in observations]
        rms = np.sqrt(np.mean(np.stack([obs.pair_measure.diagonal() for obs in observations]) ** 2))
        print(k, eta, defects, f"{rms:.3f}")
PY
```

本交付仅使用合成输入，消耗 0 GPU·h 和 0 训练 token。计时与 smoke 属于准备工作，恒温判据与证据运行留待封存任务。
