# T-0042 · H08-P1 优化器、历史模式与离线影子观测器

本任务交付 H-0031（H08-P1）所需的优化器、观测器和配置，不含控制器与分叉臂。规格见 `research/work/T-0039/prep1-h08-optimizer.md`（DOC-0070）。

## 1. 优化器 `h08_rowcol`

以 `optimizer.name: h08_rowcol` 注册，替换 AdamW，对运行中所有可训练参数生效，不与 EO 优化器组合。学习率日程与全局裁剪仍由 Runner 负责。所有超参数在 RunSpec 中显式写出，`optimizer.matrix` 缺任何一项都会被拒绝。

- 二阶矩：2-D 参数（含 embedding）用行、列均值的 EMA（β2 = 0.95，做偏差修正），`ṽ = R̂Ĉ / (mean R̂ + ε1)`，`P = 1/(√ṽ + ε)`。1-D 参数用完整 `v`。
- 动量：β1 = 0.9 的 EMA，不做偏差修正。权重衰减解耦，按框架 `decay_rule`（`ndim_lt_2`）。
- 历史模式只作用于选定矩阵 `layers.{1,4,7}.mlp.down_proj.weight`（512 × 1376），其余参数一律完整动量：
  - `full`：`M = V`。
  - `lowrank(r)`：`V = (1−β1)G + β1·U·M`，`M = UᵀV`。`U` 为 512 × r，`M` 为 r × 1376。
  - `none`：`V = (1−β1)G`。
  - `mlorc(r)`：动量以随机 SVD `U S Vᵀ` 存储，每步重压缩到秩 r。
- 刷新：更新计数 `n % K == 0`（K = 128，含 n = 0）时，用当前 G 做高斯随机范围查找（过采样 8，QR，小 SVD，无幂迭代），随后迁移 `M ← U_newᵀ U_old M`。顺序是 G → R/C → 刷新与迁移 → V、M → 更新。
- 模式或秩的变更用 `CompositeOptimizer.request_history(name, mode, rank, from_zero=None)` 提出，在下一次刷新生效。`full → lowrank` 默认把完整动量投影到新基，`from_zero` 则从空历史开始。
- 刷新基是 `(seed, 参数序号, n // K)` 的纯函数；高斯矩阵在 CPU 上生成后再移到设备。同一 seed 与输入下，同一设备上的基逐位相同。CPU 与 CUDA 的 QR/SVD 不逐位相同，只保证张成同一子空间。
- 字节数按实际张量统计并写入指标：`full` 为 4(mn+m+n)，`lowrank` 为 4[r(m+n)+m+n]，`mlorc` 为 4[r(m+n)+r+m+n]，`none` 为 4(m+n)。刷新工作区（`workspace_bytes`，下界）与刷新耗时（`refresh_ms`）另行报告，不计入持久状态。
- 断点续跑逐位一致：CPU 与 L4，均含中途（刷新之间）、刷新边界、秩变更之后、待生效请求在途四类。状态是变形张量（U、M、MLorc 因子等），框架的 `fresh()` 目标按清单形状建立，无需改动。

## 2. 离线影子观测器

对每个选定矩阵，观测器在运行自己的历史模式之外保存：完整参考（沿同一梯度流；完整动量运行中它就是运行自己的 `M`，不占额外内存）和秩 8/16/32/64 的独立影子。每个影子的基用与在线 `lowrank(r)` 完全相同的刷新规则和种子（不是秩 64 基的前缀），在首次刷新时把参考投影进来起步，或从零起步（`shadow_from_zero`）。在线与影子共用同一套核函数，因此秩 r 的影子与在线 `lowrank(r)` 在同一梯度流上逐位相同。

每步记录（与 P0 定义一致）：`P⊙V_r` 对 `P⊙V_ref` 的 cos 与 relerr、投影残差、`‖G‖`、`‖P⊙V_ref‖`、G 的 16 维 CountSketch 及其方向变化 `1−cos`；刷新处另记被替换基下的残差、丢失历史范数与刷新耗时。运行自身的对应列带 `run_` 前缀。缺值用 NaN：`resid_pre`、`lost`、`refresh_ms` 只在刷新步有值，`dsk` 在第 0 步没有上一步草图，`run_refresh_ms` 与 `run_lost` 在 `full` 模式下全为 NaN。窗口表用的是 `resid`、`dsk`（`t0 ≥ 512` 时窗口不含第 0 步）、`gnorm`、`cos`、`relerr`，均为有限值。观测器只读 G、P 与运行的 V，不进入更新：关闭与开启时参数与在线历史张量逐位相同（`test_run.py` 覆盖）。

输出在 `<run>/observer/`：`meta.json` 与 `obs-FIRST-LAST.npz` 分块，每次 checkpoint 之前及最终 checkpoint 之前写出一块，因此续跑的运行目录接续被中断运行的行。观测器状态（影子基、动量、上一步草图）随 checkpoint 保存。观测器耗时用 CUDA 事件测量，作为 `observer_seconds` 报告。

窗口表：

```python
from physopt.optim.h08_windows import load_observer, window_table
obs = load_observer([prefix_run_dir, resumed_run_dir])   # 按更新序号拼接，后者覆盖重叠，有缺口则报错
table = window_table(obs, threshold=None)               # 阈值由调用方给，不在此固定
```

列：`matrix, rank, t0, e_now, e_4, dsk, log2rho, gnorm, cos_w, rel_w`，给 `threshold` 时多一列 `fail = cos_w < threshold`。决策点 `t0 ≡ 0 (mod 128)`，自 512 起。`e_now = resid[t0−1]`，`e_4` 为 `t0, t0−128, t0−256, t0−384` 处残差均值，`dsk` 为 `[t0−128, t0)` 内方向变化均值，`log2rho = log2(r/512)`，`gnorm` 取 `t0−1`，`cos_w`/`rel_w` 为 `[t0, t0+128)` 窗口均值。

## 3. 配置（`src/physopt/configs/p1_h08/`）

| 文件 | 内容 |
| --- | --- |
| `optim_h08_rowcol.yaml` | 优化器层：lr 3e-4、betas (0.9, 0.95)、eps 1e-8、wd 0.1、eps1 1e-30、K 128、过采样 8，三个选定矩阵均为 `full`，观测器开（秩 8/16/32/64，草图 16 维） |
| `base.yaml` | Dense 42M，v1 `text.train`，序列 1024，每更新 16 × 1024，L4 上 8 × 2 累积，确定性，warmup 5%，cosine 到 10% |
| `r5_base.yaml` | R5 前缀：6,103 步（99,991,552 token），日程周期 1 亿 token，checkpoint 步 1536、2560、3584 与终点 |
| `r5_cal.yaml`、`r5_hold.yaml` | 种子 1、2（`experiment.seed` 与 `optimizer.matrix.seed` 相同），其余同 `r5_base` |
| `r5_cal_gh200.yaml`、`r5_hold_gh200.yaml` | 同全局批次，GH200 上单微批 16。微批布局改变 BF16 累加，与 L4 轨迹不逐位可比 |
| `screen.yaml` | 3,052 步（50,003,968 token），日程周期 5000 万 token，同形状，checkpoint 1536、2560，最多 3 次试跑 |
| `lr_check_3e-4.yaml`、`lr_check_1e-3.yaml` | 短 LR 检验：1,024 步（16,777,216 token），日程周期为其自身，仅学习率不同，观测器关 |

执行入口与 T-0034 相同（见 `research/work/T-0034/BRIEF.md`）：在仓库根目录，先 `physopt data verify`，再

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 uv run --frozen physopt run \
  --config src/physopt/configs/p1_h08/r5_cal.yaml --runs-root "$runs" --ledger "$runs/ledger.jsonl"
```

GH200（aarch64）用 `r5_*_gh200.yaml`，同一入口。注意：

- checkpoint 步是已提交步数；全部为 128 的倍数，从这些 checkpoint 恢复时下一步正好是刷新步。
- 配置里的 `history` 是按键合并的映射，叠加覆盖时不能用覆盖删除键；换一组矩阵要写出完整的 `optimizer` 段。

## 4. 测试（`tests/p1_h08`，161 项）

| 文件 | 项数 | 内容 |
| --- | ---: | --- |
| `test_kernels.py` | 26 | 种子、基性质、迁移、丢失历史、字节公式、MLorc 重建、cos/残差边界 |
| `test_optimizer.py` | 36 | `U=I` 等同 full、`r=0` 等同 none、完整更新对手写参考、P 手算、刷新与迁移、秩变更、full→lowrank、from_zero、瘦高矩阵、MLorc、配置检查 |
| `test_observer.py` | 22 | `r=m` 时影子 cos=1、影子与在线 `lowrank(r)` 逐位相同、观测器不进入更新、每步特征对独立 FP64 计算、草图、窗口表定义、拼接 |
| `test_resume.py` | 19 | 8 个场景 × 观测器开关的逐位续跑，变形状态、配置变更被拒绝、观测器数组接续 |
| `test_config.py` | 39 | 配置加载与校验、步数与 token、种子、checkpoint 步、选定矩阵在真实 Dense 42M 上存在 |
| `test_run.py` | 9 | 小模型 CPU 上 `run_training` 的全链路：指标、刷新事件、观测器分块、manifest、驱动层断点续跑逐位一致 |
| `test_cuda.py` | 10 | CUDA 上同样的保证（无 GPU 时跳过） |

## 5. 取舍与限制

- 规格未定处的选择：刷新序号取 `n // K`，在线与影子共用；CountSketch 用稠密 `dim × numel` 有符号指示矩阵（确定性，不用原子操作），形状大时占显存（见下）；观测器必须在刷新步出生（从第 0 步起，或载入不含观测器的优化器状态后下一步恰为刷新步，影子按参考投影或从零起步），否则报错；续跑时观测器状态来自所续跑的 checkpoint。续跑改变 RunSpec 会被 digest 检查拒绝，所以不能在续跑时才打开观测器。
- LR 检验把"短 LR 检验"解释为两个 1,024 步的独立日程、观测器关，只比损失；规格未给更细的设置。
- R5 与 screen 的学习率 3e-4、种子 1/2 是占位值，待 screen 与 LR 检验后由负责人确定。
- 为接入新优化器，对 `registry.py`、`build.py`、`composite.py`、`driver.py` 做了增量修改（新增 kind `all`、指标、刷新事件、checkpoint 前写观测器分块），不改变现有优化器路径。

## 6. L4 冒烟

在单张 L4 上，提交 `a83c168`，配置 `p1_h08/base.yaml`（Dense 42M、`full` 模式、每更新 16 × 1024、8 × 2 累积、确定性），仅覆盖步数 150（2,457,600 token）与资源上限。观测器开与关各一次，均以 `steps_reached` 结束，两次都登记为 `--trial`（RUN-0356、RUN-0357）。运行目录在 `/home/yu/workspace/llm-opt-runs/T-0042-smoke/`。同卡当时无其他作业，但本机 CPU 负载约 10。

| 量 | 观测器开 | 观测器关 |
| --- | ---: | ---: |
| 吞吐（中位数，采样行去掉前两行） | 48,731 token/s | 49,102 token/s |
| 优化器步耗时中位数 | 18.5 ms | 14.8 ms |
| 前向反向中位数 | 313.0 ms | 314.5 ms |
| 150 步墙钟 | 62.1 s | 56.2 s |
| 峰值已分配显存 | 6.294 GB | 6.246 GB |
| 峰值保留显存 | 7.111 GB | 7.107 GB |
| checkpoint（含优化器状态） | 321.8 MiB | 319.1 MiB |

- 观测器使稳态吞吐降低约 0.8%（每更新约 3.7 ms），峰值已分配显存多约 49 MB。后者来自 CountSketch 矩阵 45,088,768 B（16 × 704,512 个元素 × 4 B，其中 704,512 = 512 × 1376；三个选定矩阵同形同种子，共用一份）加影子状态 2,718,912 B，与公式相符：每个矩阵 4 × 120 × (512+1376) = 906,240 B。
- 墙钟多出的 5.9 s 与步数无关，主要是首次刷新：第 0 步 12 个影子共耗 2,505 ms，其中第一个（秩 8）单独 2,468 ms，是 CUDA QR/SVD 的首次调用开销；第 128 步 12 个影子合计 26.9 ms，各 1.9–3.8 ms。`observer_seconds` 报告 3.29 s（含上述首次开销）。
- 开关观测器的两次运行，损失逐位相同（第 10 步 9.615694，第 150 步 6.927581），150 步 checkpoint 的 74 个参数与全部非观测器张量逐位相同，时钟与日程相同；只多出观测器自己的 27 个张量。
- `full` 模式下三个选定矩阵的持久状态均为 2,825,600 B，等于 4(mn+m+n)；总状态 167,235,584 B。该运行没有在线刷新（所有矩阵为 `full`），刷新耗时与工作区字节由 `lowrank`/`mlorc` 运行报告，见 `test_run.py`。
- 与 T-0034 的 `adamw_torch` L4 短测（约 49.5k–49.9k token/s）同量级，但两者不是受控对比。
- 观测器数组 95,301 B（150 步 × 3 矩阵），第 0–149 步连续。影子在训练早期相对参考的平均 cos（第 129–149 步）：秩 8 为 0.54，16 为 0.61，32 为 0.68，64 为 0.75。仅作健全性检查，不是结论。
- 本次 L4 用量：两次试跑共 118 GPU 秒，加 CUDA 回归 108 秒，合计约 0.06 L4·h；主 token 共 4,915,200，在 5M 以内。CUDA 回归 24 项全部通过：`tests/p1_h08/test_cuda.py`（10）、`tests/optim/test_optim_cuda.py`、`tests/driver/test_driver_gpu.py`、`tests/runtime/test_cuda_smoke.py`。
