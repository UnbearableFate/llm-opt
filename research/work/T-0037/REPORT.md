# T-0037 · E-0014 Miyabi GH200 验收

实测使用封存提交 `66b2d7919564781d22ea12f485b2d90237f027c6`，其 Git 树 `28f986682c6afc3c1766105d0cfef1b0f2054386` 与 RV-0042 通过的 `08e6c134a9f123ffbeafc92d022b03de39ac7cc5` 一致。按 D-0034 复用该评审。Smooth Research 仍按任务编号显示 `unreviewed`，评审原记录挂在 T-0033。

设备核验通过。实测环境为 aarch64、GH200 可见显存 95 GiB、Python 3.13.13、Torch 2.12.1+cu130、CUDA 13.0、NCCL 2.29.7 与驱动 615.71.09。冻结环境的锁标识为 `0c24bf4b58d2-cu130`。各运行核验 `text.train` 的四个数据文件，数据 manifest 指纹为 `4285c08cfa03f71d33a451cbe99a9847be44c2780b700da51f65c10b384dc70b`。

## 单卡计时

每组预热 20 步，CUDA 同步计时 100 步。每步 16,384 main tokens，每个计时窗口 1,638,400 tokens。显存列是窗口内 CUDA allocator 峰值。

| 模型 | tokens/s | 计时窗口（s） | 峰值分配（GiB） | 峰值预留（GiB） |
| --- | ---: | ---: | ---: | ---: |
| Dense42M AdamW | 290,330 | 5.643 | 5.971 | 6.666 |
| Dense110M AdamW | 121,635 | 13.470 | 5.649 | 5.867 |
| M67 hash EO Muon | 50,607 | 32.375 | 3.743 | 4.232 |

## 两节点 NCCL 配对

两个 W1 证书均在 2026-12-01 23:58:21 UTC 发布至 Miyabi，早于首批 W2 提交。两份证书分别绑定参考、独立原序重跑与独立逆序重跑的 trace 摘要。W2 从共享盘读取证书和原序的四份参数快照。每组比较四步 FP32 更新，使用相同的全局样本、有效 token 数与学习率时钟。

| 配对 | 统计项 | loss 绝对差 | 参数相对 L2 | 参数最大绝对差 |
| --- | --- | ---: | ---: | ---: |
| AdamW | W1 原序重跑 | 2.384e-07 | 2.551e-08 | 4.275e-07 |
| AdamW | W1 逆序重跑 | 0 | 2.546e-08 | 3.427e-07 |
| AdamW | 冻结容差 | 1e-06 | 1e-06 | 1.71e-06 |
| AdamW | W2 实测（通过） | 0 | 2.574e-08 | 4.433e-07 |
| Muon | W1 原序重跑 | 2.384e-07 | 7.275e-08 | 3.017e-07 |
| Muon | W1 逆序重跑 | 0 | 7.467e-08 | 3.79e-07 |
| Muon | 冻结容差 | 1e-06 | 1e-06 | 1.516e-06 |
| Muon | W2 实测（通过） | 2.384e-07 | 7.423e-08 | 2.012e-07 |

- AdamW 的两个 NCCL rank 位于 `mg0005` 与 `mg0028`，各自的 collective sum 为 3。
- Muon 的两个 NCCL rank 位于 `mg0184` 与 `mg0187`，各自的 collective sum 为 3。

W2 的校验覆盖 各 rank 间参数与复制优化器状态的逐位一致性、不同 rank 的 RNG 和数据游标，以及 Muon 各层 owner 的私有状态与广播遥测。M67 的专家层集中在同一个 owner，本次配对衡量该布置下的更新一致性。单卡计时每个模型只有一个种子和一个窗口。

## PBS 运行与用量

首批 W2 遇到 Open MPI 的 `-x` 与站点 `mca_base_env_list` 冲突。重试的外层 PBS 包装先加载 `nvidia/25.9`、`nv-hpcx/25.9`，把此时的 `mpirun` 路径记入 `E3_SITE_MPIRUN`，再将 [MPI 环境适配器](mpirun-env-adapter.sh) 安装为作业目录内的 `mpi-adapter/mpirun` 并将该目录放到 `PATH` 首位，然后执行封存的 W2 脚本。适配器沿用 bb-muon 的 `/usr/bin/env` 参数传递方式，同样传递封存脚本的 rank 环境变量及 `PBS_JOBID`。MPI 映射、训练参数和校准证书均来自封存流程。

两个单卡计时作业因 12 分钟的请求无法进入 PBS 的空闲窗口，在启动前撤回，改用按实测耗时选定的 3 分钟请求。Muon 第一次使用适配器的作业在 PBS substate 41 停滞，超过请求时间后撤回，PBS 最终记录 12 秒。随后一个 4 分钟的 debug-g 请求因预留窗口在启动前撤回，最后一次提交使用 regular-g 和 3 分钟请求。

共登记 18 个 PBS 尝试。按 PBS `resources_used.walltime` × 节点数累计 **0.2536 GH200 GPU·h**，包含全部启动失败和撤回作业。E-0014 各臂累计训练 6,422,528 个 main tokens，计入预热和校准。D-0034 之前的设备准备尝试另在 U-0005 登记 0.0136 GPU·h。

| 尝试 | PBS 作业 | 臂 | 节点 | PBS 墙钟（秒） | 结果 |
| --- | --- | --- | ---: | ---: | --- |
| ATT-0336-1 | 4357716.opbs | `doctor` | 1 | 72 | RES-0333 |
| ATT-0337-1 | 4357717.opbs | `timing_dense42m` | 1 | 69 | RES-0332 |
| ATT-0338-1 | 4357718.opbs | `timing_dense110m` | 1 | 0 | 排队时撤回 |
| ATT-0339-1 | 4357719.opbs | `timing_m67_hash` | 1 | 0 | 排队时撤回 |
| ATT-0340-1 | 4357720.opbs | `adamw_w1` | 1 | 63 | RES-0334 |
| ATT-0341-1 | 4357721.opbs | `muon_w1` | 1 | 65 | RES-0335 |
| ATT-0342-1 | 4357738.opbs | `adamw_w1_repeat` | 1 | 49 | RES-0336 |
| ATT-0343-1 | 4357740.opbs | `adamw_w1_reverse` | 1 | 51 | RES-0337 |
| ATT-0344-1 | 4357741.opbs | `muon_w1_repeat` | 1 | 60 | RES-0338 |
| ATT-0345-1 | 4357742.opbs | `muon_w1_reverse` | 1 | 58 | RES-0339 |
| ATT-0346-1 | 4357807.opbs | `adamw_w2` | 2 | 3 | MPI 启动失败 |
| ATT-0347-1 | 4357809.opbs | `muon_w2` | 2 | 3 | MPI 启动失败 |
| ATT-0338-2 | 4357813.opbs | `timing_dense110m` | 1 | 42 | RES-0340 |
| ATT-0339-2 | 4357814.opbs | `timing_m67_hash` | 1 | 62 | RES-0341 |
| ATT-0346-2 | 4357822.opbs | `adamw_w2` | 2 | 66 | RES-0342 |
| ATT-0347-2 | 4357823.opbs | `muon_w2` | 2 | 12 | PBS 启动停滞后撤回 |
| ATT-0347-3 | 4357841.opbs | `muon_w2` | 2 | 0 | 排队时撤回 |
| ATT-0347-4 | 4357855.opbs | `muon_w2` | 2 | 77 | RES-0343 |

[汇总](summary.json)由封存的 `summarize` 入口从 12 份 trace 和原始 manifest 重建。原始 trace、日志及 manifest 保存在各 ATT 的项目 artifact 目录。完整 W1 参数快照保留在 Miyabi 对应运行目录。
