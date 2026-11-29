# 面向八个物理启发假设的 LLM 优化器研究框架建设计划

**版本：v1.0｜日期：2026-11-28｜资源上限：同时使用 8 × GH200**  
**总体生态：Hugging Face｜优化器底座：NVIDIA-NeMo/Emerging-Optimizers｜MoE 参考：marcoshernanz/muon-moe-routing**

本文是可交给研究者与 coding agent 分阶段执行的建设计划。源码接口已做只读核对；尚未实现本框架，也未在 GH200 上运行兼容性或性能实验。八项科学问题沿用已有 H01–H08 v2 计划；这里统一工程底座、模块边界、实验协议与协作方式。下面的自定义类名、目录和 CLI 均是拟建设接口，不是宣称上游已经提供这些能力。

/home/yu/workspace/bb-muon 已经完成了很多工作,包括如何利用Emerging-Optimizers和muon-moe-routing, 可以参考

## 1. 总体方案与首期范围

建议建立一个仓库 `physics-optimizer-lab`，采用 **Transformers 模型与 tokenizer + Datasets 数据处理 + Accelerate 自定义训练循环 + Emerging-Optimizers 适配层**。AdamW 基线使用 `torch.optim.AdamW`；新算法以少量版本化研究变体接入。

共享的是训练、数据、观测、恢复和评估协议。八个假设保留各自的状态更新语义，能够单独启用；只有通过兼容性验收的组合才允许同时运行。

| 实验环境 | 主配置 | 首先服务的假设 | 可以复用什么 |
| --- | --- | --- | --- |
| 矩阵优化环境 | Dense + SOAP/Shampoo | H02、H03 | 矩阵分块、谱诊断、刷新事件、配对 checkpoint |
| 动力学控制环境 | Dense + AdamW | H04、H05、H06、H07 | 训练轨迹、受控探针、低秩基底、状态识别、分叉运行 |
| MoE 环境 | 统一的研究用 MoE + AdamW/Muon | H01、H04；后续 H06 | 专家元数据、路由统计、分组优化与分布切换 |
| 状态预算配置 | Dense + H08 对应参考优化器 | H08 | 上述模型/数据/记录器；单独维护正确的完整状态参考 |

首期做到单卡和完整参数 DDP。FSDP、张量并行、专家并行和特殊加速核分别作为后续能力项验证。这样可以尽早开展 P0/P1，同时避免矩阵被分片后悄悄改变优化算法。

## 2. 两个上游仓库的使用方式

### 2.1 锁定可审查版本

| 上游 | 本次核对的版本 | 在框架中的角色 |
| --- | --- | --- |
| Emerging-Optimizers | 建议首期锁定 v0.5.0：`78d0548380adb01fcb62455dff0586c5b7a4a32e` | Muon、SOAP、Shampoo 实现与可复用矩阵原语 |
| muon-moe-routing | `7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d` | 参数分组、路由诊断、机制对照和原配方复现参考 |

Emerging-Optimizers 当前 main 已是另一个开发快照，但本计划所需的上述优化器核心文件与 v0.5.0 相同，首期不需要跟随 main。安装元数据要求 **Python ≥3.12、PyTorch ≥2.10**；具体 PyTorch、Transformers、Accelerate、Datasets、CUDA/NCCL 组合在 GH200 实测后写入锁文件。参考 MoE 仓库自身要求 Python ≥3.13、PyTorch ≥2.11，不能直接合并两份依赖清单。[S1][S2][S7]

### 2.2 Emerging-Optimizers 的真实接口及工程影响

已核对的公开导入如下，框架只在一个适配文件内依赖这些路径：[S3–S5]

```python
from torch.optim import AdamW
from emerging_optimizers.orthogonalized_optimizers import Muon
from emerging_optimizers.legacy_soap import SOAP
from emerging_optimizers.shampoo import Shampoo, KlShampoo, KlSoapV3
```

需要在实现前明确五件事：

1. **AdamW 不由该库公开提供。** `torch.optim.AdamW` 是正式基线；H01/H08 的状态规则需要研究变体，不能虚构一个 `emerging_optimizers.AdamW`。
2. **首期采用 FP32 主参数与状态，BF16 autocast 前后向。** 所审查 Muon 的 Newton–Schulz 路径要求 FP32 输入，动量默认跟随参数 dtype；直接把模型参数转成 BF16 不等价于上述混合精度配方。真正的 BF16 参数加 FP32 master-weight 方案另行验收。[S3]
3. **上游没有通用的 `block_size`、`max_precond_dim`、`precondition_frequency` 构造参数。** H02/H03 所需的 1024 分块和周期刷新必须由研究实现负责；不能把未读取的配置项传入参数组后认为已经生效。
4. **现有 SOAP 换基实现未完成 H03 要求的对角二阶状态近似输运。** 因此保留 B0 原上游、B1 近似输运、B2 对齐、B3 谱簇方法的区分。这里不保留跨坐标相关，不能称为完整协方差的精确输运；基线修复与谱簇创新分别评价。[S4]
5. **扩展点有明确边界。** Muon 的 `weight_update_hook` 包围最终权重更新；`orthogonalize` 接收到的已是动量/Nesterov 方向。新 SOAP/Shampoo 的 `PreconditionerCls`、`_scalar_update` 可复用，但它们不组成覆盖所有训练阶段的通用事件系统。本节所列 EO 矩阵优化器拒绝非 None closure，多梯度与二阶探针放在外层管理。[S3–S5]

实现策略为“原始上游基线 + 项目内小型研究子类/变体 + 必要的窄补丁”。补丁记录原 commit、变更理由、数学差异及验收结果；依赖升级集中进行。不要在运行中全局 monkey-patch 上游函数。

### 2.3 如何参考 muon-moe-routing

| 可借鉴内容 | 计划中的采用方式 | 需要重新验证的部分 |
| --- | --- | --- |
| `tfg/optim.py` 的角色分组 | 建立 router、experts、shared、attention、dense、tables/norms 的语义分组 | HF 参数名称不同，必须用模型适配器生成角色，并按 Parameter identity 去重 |
| Muon 去掉正交化的动量对照 | 加入保持动量与更新范数的机制对照 | 与选定 EO Muon 的 Nesterov、NS 系数、步数、缩放和衰减逐项对齐 |
| 同形状矩阵批处理 | 后续用于减少大量小专家矩阵的调用开销 | 原实现继承 `torch.optim.Muon`，不是 EO Muon；不能直接替换后声称是同一个 baseline |
| `tfg/telemetry.py` | 复用负载比例、churn、输入相似性、router 更新公共方向分量等指标的定义 | 原遥测会复制参数并保留较多中间量，正式性能运行只保留必要的低成本统计 |
| checkpoint 和配置固定 | 采用临时文件写入、完成标记和不可静默改配方的原则 | 本框架还要保存多 rank、随机探针、数据游标和控制器状态 |

原仓库使用自定义 PyTorch 模型，其主要 MoE 配方包含 **32 专家、top-4、共享专家、仅首块 Dense、untied head、16,384 词表**，并有 QK norm、attention output gate 和 loss-free 路由偏置等设置。[S7–S10]

因此保留两个独立 recipe：

- `reference_reproduction`：尽量忠实复现原仓库的模型、tokenizer、裁剪和路由设置，用于验证移植和诊断指标。
- `common_hypotheses`：使用 H01 的 8 专家、top-2、无共享专家、偶数层 MoE、32k tied embeddings，供八假设共享。

原仓库按不同优化器分别裁剪梯度；共同研究配置按全部唯一参数做一次全局裁剪。两种规则必须显式标注。原仓库的预分词数据只能服务其 tokenizer 配方；共同研究配置另行分词。迁移代码时保留代码的 MIT 许可与来源，优化器派生实现保留相应 Apache-2.0 归属。[S1][S7][S9]

## 3. 代码架构与状态所有权

### 3.1 总体关系

```mermaid
flowchart TD
    A["研究者与 agent：任务卡"] --> B["RunSpec 与能力校验"]
    B --> C["Accelerate 训练循环"]
    D["HF 模型与固定数据流"] --> C
    C --> E["优化器适配与研究变体"]
    C --> F["探针与动力学服务"]
    E --> G["模块动作与状态提交"]
    F --> G
    G --> C
    C --> H["指标、成本与证据"]
    G --> I["完整 checkpoint"]
    I --> B
    H --> A
```

| 拟建设目录 | 职责 | 首期边界 |
| --- | --- | --- |
| `src/physopt/runtime/` | 训练循环、真实/预测时钟、动作顺序、分布式协调 | 一个训练核心 |
| `models/` | HF Dense、研究 MoE、原配方适配、ParameterSpec | 每个参数有稳定语义身份 |
| `data/` | 分组切分、分词、固定序列索引、领域配额 | 复现路径先使用可定位的离线数据 |
| `optim/` | EO 工厂、AdamW、参数分组、研究变体、状态读写 | 所有优化器构造集中管理 |
| `methods/h01_...h08_/` | 方法状态、配置、动作与专用诊断 | 默认只启用一个主动方法 |
| `services/` | ProbeRunner、低秩 sketch、AR/DMD、谱计算、预算分配 | 有实际重复需求才抽公共接口 |
| `experiments/` | 分叉、配对 baseline、停止规则、结果汇总 | 不复制训练循环 |
| `configs/` | model/data/optimizer/method/protocol/资源配置 | 运行前解析为不可变配置 |
| `tests/` | 数学参照、状态恢复、单卡/DDP语义及模块契约 | 优先覆盖会使结论无效的错误 |
| `research/` | 八份假设、任务卡、设计决策、证据索引 | 与代码 commit 相互引用 |

### 3.2 五类核心接口

以下是设计接口，应在建设 M0/M1 时冻结最小版本：

- **`ModelAdapter / ParameterSpec`**：列出逻辑参数名、共享别名、层/专家/角色、二维矩阵形状、优化器 owner；提供受控的探针上下文与 MoE 元数据。
- **`OptimizerAdapter`**：构造与保存优化器，导出声明支持的梯度/矩/更新量，提供窄状态干预入口。无法正确导出某种量时返回不支持，不能猜测。
- **`ResearchModule`**：声明读取量、允许写入的状态、需要的历史与探针、支持的 backend，以及 `state_dict/load_state_dict`；通过计划的事件返回动作。
- **`ProbeRunner / GradientOracle`**：在指定权重与训练样本上计算额外梯度、响应或 GGN，恢复受影响状态，并记录不可回滚的真实计算费用。
- **`RunSpec / RunLedger`**：冻结配置、资源上限与终点；记录每次运行、分叉、失败、实际成本和产物。

状态所有权固定：Runner 拥有数据和正式时钟；优化器拥有基本统计；模块拥有自身辅助状态；ProbeRunner 拥有探针随机数与事务恢复。H05 通过优化器提供的窄入口写入动量；H04/H06/H07 的位移由 Runner 在规定时刻提交。日志 callback 只读。

HF `TrainerCallback` 主要用于观察和训练控制，复杂循环变更需要 subclass。考虑八模块所需的多次梯度、脉冲和无 backward 宏步，主执行路径采用 Accelerate 自定义 loop；Trainer 可作为常规基线的核验路径。[S11][S12]

## 4. 模型、数据与公共参考轨迹

### 4.1 统一模型配置

Dense 继续使用 42M、110M、350M、1.3B 四档：层数/宽度/FFN 分别为 `8/512/1376`、`12/768/2048`、`24/1024/2816`、`24/2048/5504`。配置为 RMSNorm、RoPE、SwiGLU、无 bias、完整多头注意力、head dimension 64、32k tied embeddings，运行时打印精确参数量。

Dense 可从 HF 配置随机初始化；研究 MoE 实现 HF-compatible config/model 与 `save_pretrained`，同时暴露专家语义。H01 与 H04 共用上述 `common_hypotheses` MoE；H04 旧的四专家等总参数配置另命名为消融。

MoE 配方沿用 H01：M67 为 `8/512/1376/688`、M195 为 `12/768/2048/1024`、M653 为 `24/1024/2816/1408`、M1182 为 `20/1536/4096/2048`，依次表示层数/hidden/Dense FFN/每专家 FFN。最后一档不能直接从 Dense 1.3B 换 FFN 得到；总参数、激活参数和实际 FLOPs 分别报告。

共同配置另有显式 `routing_policy`：H01 P1 使用文档 hash 的受控路由，P2 才启用学习型 top-2、负载辅助项 0.01、z-loss 0.001 且不丢 token。原仓库的 sigmoid/loss-free bias 配方单独保留，不能在移植中默认替换 H01 的路由规则。

MVP 每个专家保持独立二维 Parameter，便于状态所有权与 EO 适配。以后采用 packed experts 时增加显式布局适配；不能把 `E×M×N` 张量当成一张普通二维矩阵。矩阵分块在原 Parameter 内维护 block state，不把共享 storage 的切片重复注册成多个可训练参数。

### 4.2 固定数据流

文本用 FineWeb-Edu，代码用 codeparrot-clean，遵循八份计划的文档/仓库分组及跨 split 去重。固定 revision、tokenizer、过滤规则和序列清单。P1 长度 1024、目标全局有效预测 token 16,384；P2/P3 长度 2048、目标 131,072，通过 microbatch 与累积次数满足。

数据层同时提供 `input_ids`、目标、loss mask、domain ID、document/group ID 和唯一 batch ID。明确 causal shift 只做一次：可以预先形成 x/y 配对并在外部计算 CE；如果使用模型内置 labels，则采用其 shift 口径。所有预算按真正参与 loss 的目标位置统计。

首期把必要子集处理为可定位的 Arrow/固定序列文件；全局样本顺序由 seed 和索引决定，支持恢复数据位置与 packer 尾部。HF streaming 可用于下载和探索，但其 shuffle buffer 在恢复时可能丢失并重填，不能直接据此承诺精确续训。[S14]

H06 的首版仍采用固定各半 A/B batch，只让损失权重 λ 改变；分别记录主曝光、探针曝光、重复曝光和累计权重。未来改抽样比例时用独立 quota policy，不与首版混写。

### 4.3 参考轨迹的复用规则

| 参考运行 | 首轮建议 | 用途 | 复用限制 |
| --- | --- | --- | --- |
| R1 | Dense 42M + AdamW，200M token | H04/H05/H07；H08 离线特征探索 | H05 分支须有固定 LR/数据混合的 256 步识别窗口及后续评价窗口；不满足时仅供其他方法使用 |
| R2 | Dense 42M + 明确 variant 的 SOAP，100M token | H02/H03 | 保存矩阵状态、基底和分块定义；stock 与 research 之间必须显式转换或采用一致重建规则 |
| R3 | common MoE 67M + AdamW，20M token | H01/H04 | 完整保存路由策略、专家更新计数与实际权重质量 c；缺 c 时各臂统一重置优化器或重建前缀，不能保留旧 m 后猜测 c |
| R4 | Dense 42M + AdamW，100M token；A/B 样本各半、λ＝0.2 | H06；H05 分布切换扩展 | A/B loss 权重 0.8/0.2 与样本配额分开保存，同时保存累计曝光 |
| R5 | H08 的完整动量＋同一行列二阶因子；正式 P1 两个独立种子各 0.1B token | H08 正式比较 | 一条校准、一条留出；与 AdamW 二阶统计不同，R1 只能探索特征，不能替代正式标签与参考 |

先完成短 smoke，再创建长前缀。R1–R4 每类一个 seed 足以开发；需要留出校准或确认时补第二个 seed。不同 seed 独立训练，多个 checkpoint 分叉不增加独立 seed 数。观察轨迹可复用，但控制器历史必须在正确的坐标、优化器语义和时间段下有效。

## 5. 八个模块的接入位置与组合规则

### 5.1 独立启用的模块契约

| 模块 | 首版形式 | 读取 | 修改或新增状态 | 必须通过的专用验收 |
| --- | --- | --- | --- | --- |
| H01 双时钟 | 专家优化器研究变体 | 全局专家 token 数、漂移探针、梯度 | m/v、证据质量 c、局部计数 a、漂移缓存 | 无 token 只按规则折扣旧 m/c；不重复衰减，不更新 v/a/参数/decay |
| H02 刷新共振 | 矩阵优化器内的刷新策略 | 完整更新计数、因子状态、事件表 | 刷新日程；渐进接入时额外保留旧因子 | P/J 在完整窗口匹配间隔多重集、刷新次数和实际年龄直方图；不完整尾段另报差异 |
| H03 谱簇 SOAP | SOAP 状态研究变体 | 特征谱、基底、原梯度 | 原坐标 M、V 近似输运、谱簇及迟滞 | 四级基线可分；先对齐再输运；谱簇只生成临时 V_use，不覆盖底层 V |
| H04 非互易 | 基础优化器＋低秩控制器 | 梯度、预条件尺度、历史响应 | 低秩基底、R/C、附加位移 | 参数坐标中的反对称性；扰动恢复；学习与随机/对称对照 |
| H05 Mpemba | 基础优化器＋动量脉冲 | θ/m/v 的联合投影历史 | AR/DMD、模式置信度、脉冲队列；经窄接口修改 m | 不可识别/不可控时拒绝；截断后复核；结束后基础动力学一致 |
| H06 反绝热 | 双域损失策略＋控制器 | 同一 θ 的域梯度差、低秩 GGN | λ、曲率缓存、控制位移 | 域曝光一致；Δλ 不重复乘 LR；真实调用数按块求和 |
| H07 MZ | Runner 的宏步模块 | 去衰减真实位移、因果历史 | 预测器、基底与参数宏步 | 宏步无新 batch/backward/optimizer step，不推进真实 m/v 与 decay |
| H08 信息预算 | 在线仅存压缩历史的优化器变体 | 完整当前梯度、低秩历史、预算特征 | U/M、行列二阶因子、rank 和控制器 | 允许离线由相同完整参考投影初始化，另保留零历史对照；正式进程不创建完整参考历史，扩秩计费 |

模块模式统一为 `off / observe / active`；需要完整真实参考的实验另用 `oracle` 运行类型。`off` 不分配额外方法状态、不额外采样；`observe` 不改变训练算法但有观测成本；`active` 使用声明的动作。`oracle` 的内存和吞吐不能作为正式性能结果。

每个 RunSpec 显式保存 `matched_baseline`。关闭方法不自动切换到 stock：H01 保留共同的零 token/局部二阶计时/decay 规则；H03 以近似输运和对齐后的 B2 判断谱簇增益；H08 以相同行列因子的完整动量作为机制参考。上游 stock 另列竞争基线。

### 5.2 原上游与研究实现分开命名

建议 registry 保留 `adamw_torch`、`muon_eo_stock`、`soap_eo_stock`、`shampoo_eo_stock`，以及 `expert_dual_clock`、`soap_research`、`history_budget` 等明确的研究实现。名字同时进入 checkpoint 和结果表。

H02/H03 的公共研究实现需独立完成矩阵分块、逐步因子更新、可变刷新、最终基对齐、状态输运和明确的求解失败策略。与原上游比较时匹配能够匹配的配置，并报告因分块/刷新造成的算法差异。库内部 FP64 fallback 是否允许也必须固定并记录，不能只在一个方法上静默重试。

H07 需要可信的真实更新量。EO 的输出 hook 可服务部分优化器；AdamW 可使用经过逐步等价核验的 `InspectableAdamW` 窄实现，导出规定作用范围内的完整真实去衰减位移。v2 默认覆盖全参数；局部层快照属于另命名的变体，须重新通过 oracle 进展保留与扰动预测验收。不可通过复制整个模型每步差分后漏算成本，也不能把未验证的公式重建当作实际更新。原生优化器的性能基线仍保留。

### 5.3 组合规则

默认每次运行只启用一个主动模块。加载配置时检查读写冲突、历史语义和 backend 能力。

第一项允许开发的组合是 **H02 的 P/J 刷新策略 + H03**：H02 只决定刷新时刻，H03 负责同一研究优化器内的对齐、输运和谱簇。先验证各自机制，再做“P/J × 谱簇关闭/开启”的 2×2 实验。H02 的渐进接入 S 首版是 Shampoo 路线，混合旧、新完整预条件方向，不分别插值左右逆根，也不直接与 H03 拼接。

H01+H04、H04+H05、H05+H07、H07+H08 等组合先标记为未验证。它们会改变状态含义或被识别的动力学，需要明确联合算法后再注册。多个模块都能单独启用，并不意味着把开关全部打开仍然具有可解释的数学语义。

## 6. 训练执行：先把语义固定，再做加速

### 6.1 一次真实训练步

Runner 对一次完整有效 batch 执行以下顺序；各模块只能在声明的阶段参与：

1. **准备数据与时钟**：冻结本次样本 ID、域配额、参数版本和 LR。正式训练的路由统计进入本步临时记录。
2. **正式前后向**：累计各 microbatch 梯度；完成 DDP 同步和必要的 unscale，按 recipe 裁剪。路由 token 数在所有 microbatch、所有 rank 上求和。
3. **独立探针**：在同一个更新前参数 θ 上执行需要的梯度、响应或 GGN；保留正式 `.grad`，恢复探针影响的参数、buffer、Python 缓存及 RNG。计算费用始终累计。
4. **形成动作**：模块返回刷新计划、脉冲或参数位移等结构化动作；检查有限性、幅度与兼容性。H02/H03 的内部矩更新、刷新及输运由其研究优化器按固定顺序完成。
5. **提交基本更新**：各参数只由一个 owner 更新，weight decay 只执行一次。所有子优化器通过统一非有限检查后才能开始提交。
6. **提交方法动作**：按已有算法，H04/H06 施加附加位移；H05 对原始一阶矩实施本步后的脉冲；更新路由平衡偏置、控制器历史与成功计数。不同相位另命名为消融，不能静默改变。
7. **安全边界**：清除梯度和临时计算图，按本次新增的成功提交 token 更新 scheduler，记录指标；此时才允许 checkpoint。

MVP 使用 BF16 autocast，但 NaN/Inf 仍要全 rank 一致地拒绝或终止。若以后启用动态 loss scaling，跳步必须同时约束全部优化器、脉冲、刷新和模块历史，不能只跳过某一参数组。开始写参数后发生内部失败，不能假装已经自动回滚；应终止该次运行并从完整 checkpoint 恢复。

**H07 另有宏步分支**：不读取新训练 batch、不做 backward、不调用普通 `optimizer.step()`，不推进真实梯度计数、m/v 和 weight decay。只提交被接受的预测位移，增加 `macro_steps` 与参数版本；若协议要求哨兵探针，其成本单列。LR 和主评估默认按 `committed_main_tokens` 推进，拒绝的真实步和宏步不增加该时钟；额外按墙钟或已消费 token 触发的评估另行命名。宏步历史不能标成真实观测。

### 6.2 梯度和探针的归一化

复杂路径建议让 Accelerate 的 `gradient_accumulation_steps=1`，由 Runner 显式管理累积；前几个 microbatch 的 forward/backward 一起进入 `no_sync`，最后一次同步。scheduler 也只由 Runner 管理，防止框架和外层各推进一次。[S12]

设 DDP 有 W 个 rank，某个 microbatch 的有效 token loss 总和为 S，全局本步有效 token 数为 N。若 DDP 默认平均梯度，且 Accelerate 不再额外缩放，则该 microbatch 使用 `W × S / N` 做 backward。这样支持不同 rank/微批量的不同有效长度，避免对“每卡均值”再简单平均。H06 对两个域分别按各自全局有效 token 数归一化，再以 λ 加权。辅助 loss 的分母单独定义。

本窗口 backward 前先确定全部 microbatch 的 token counts 并归约 N，尾部不足整窗口时使用实际分母。正式目标或探针需要的域必须有正的全局有效 token 数，否则全 rank 统一补取或拒绝本步；局部为空的 rank 仍走预定空批与通信路径，不能自行跳过。

ProbeRunner 使用不经过 DDP wrapper/reducer 的独立 functional graph 和独立参数叶子，返回额外 tensor，不写入主梯度；显式按全局样本/token 权重归约。**DDP 不会自动为 `autograd.grad` 返回值完成普通 backward 的归约协议**。完整复制参数上的范数也不能跨 rank 重复相加。H06 的 GGN 与完整 loss Hessian 分开命名，按 `Jᵀ H_loss J` 构造；attention、activation checkpoint 与高阶自动微分的组合逐项做能力测试。[S15][S17]

H05 等涉及影子 optimizer step 的响应探针，还须隔离并恢复优化器、模块状态、时钟与数据游标；重复曝光计入成本。只恢复权重并不足以回到同一训练状态。首版最多维持一个影子副本，实际峰值内存计费。

MoE 适配器必须区分 `train / probe / recompute / eval`。只有正式 forward 的唯一 microbatch 提交专家曝光；activation checkpoint 重计算不重复计数，探针不更新 loss-free bias。`functional_call` 本身不能隔离普通 Python 属性，因此需要显式上下文，而不是仅切换 `eval()`。[S8][S17]

### 6.3 单卡到多卡的顺序

先对相同全局 batch 做单卡与 2-rank 配对验证，再验证 4/8-rank。必须检查参数更新、专家全局计数、共享参数、刷新/脉冲事件及恢复；长轨迹允许经过校准的数值差异，不要求跨硬件逐位一致。

MoE 初期按实际 unused parameter 情况配置 DDP，不假设路由图静态。H01 依据全局路由计数判断专家是否活跃，不能仅以本地 `grad is None` 或全零梯度替代。基底、谱簇、rank 分配和接受/拒绝动作必须在各 rank 一致；必要时由 rank 0 决策后广播，通信计入费用。迭代 solver 与多次探针的停止条件、调用次数、collective 顺序和 shape 也须一致，不能让某个 rank 单独提前退出。[S15]

FSDP 是独立建设项：FSDP1 的 double-backward 和参数分片限制会影响曲率探针及矩阵状态；FSDP2 也不能凭 DTensor 的存在就推断 EO 兼容。只有对应优化器、模块、恢复与矩阵逻辑形状全部验收后才启用。显存不足时，先缩小模型、选择性作用于少量层或使用已经验证的分块，而不是无声切换分片算法。[S6][S16]

## 7. 恢复、观测与计算成本

### 7.1 三种不同的启动方式

| 启动方式 | 条件 | 可以声称什么 |
| --- | --- | --- |
| 完整恢复 | 同配置、代码、数据位置、状态映射和支持的运行拓扑 | 继续同一次实验；中断前后轨迹按预定容差一致 |
| 受控分叉 | 显式指定可继承的权重/优化器状态，并采集或重置方法历史 | 从共同起点比较后续干预；共同前缀成本单独列出 |
| 仅权重迁移 | 新优化器/新语义重新初始化，并规定 warmup | 新实验的初始化来源；不能称为完整续训 |

完整 checkpoint 至少包含：

- 模型权重、全部相关 buffer、config、共享参数映射；各 optimizer state、组顺序、dtype、block 划分和版本。
- 模块基底、历史、计数、谱簇、控制器、脉冲队列、预算、刷新事件表及随机状态。
- 正式与探针 RNG、数据游标、packer 尾部、域队列/配额、λ、scheduler、scaler（若使用）。
- 所有训练/探针/宏步计数，以及完整 RunSpec、代码 commit、上游 SHA、数据指纹和环境信息。

Accelerate 的 `save_state/load_state` 与自定义对象注册可作为基础，但不能代替数据与模块恢复设计；仅 `save_pretrained` 不足以恢复研究运行。复制状态和 rank 私有状态分别保存，后者使用明确的 `rank-xxxx/` 文件，不假设自定义 checkpoint 自动提供 rank 隔离。每个文件先写临时文件并校验，所有 rank 完成后最后写 manifest 完成标记。[S13]

验收至少做“连续 100 步”对“50 步保存＋恢复 50 步”，比较下一批样本 ID、参数、状态 dtype、模块事件和计数；再覆盖一次刷新、脉冲、宏步或扩秩边界。CPU 小模型用紧容差，GPU 容差由无方法的重复运行校准。优化器加载前核对参数身份、形状和顺序，不能只看 `load_state_dict` 没有报错。[S18]

恢复后、继续训练前，直接核对所有持久 tensor 与标量的数值，包括 m/v、预条件器、基底/谱簇、历史、控制器和 RNG。首期将完整恢复限定为固定顺序、固定游标可重建的确定性数据流水线；有状态 collator、多 worker 随机处理或预取状态未保存时，不认证精确恢复。

### 7.2 每次运行的证据包

每个 run 输出 `manifest.json`、`metrics.jsonl`、`events.jsonl`、`cost.json`、完整 checkpoint 和自动汇总 Markdown。至少保留以下独立字段：

| 类别 | 必须记录 |
| --- | --- |
| 正式训练 | 成功基础步、已消费 token、已成功提交对应 token、数据位置、LR、累计 decay |
| 额外工作 | 探针 token、重复曝光、forward/backward、HVP/GGN matvec、拟合/刷新次数、宏步接受/拒绝 |
| 质量与机制 | NLL、困惑度及各假设指定指标；参数/更新范数、动作大小、失败与自动退回原因 |
| 时间 | 数据、训练、探针、谱计算、控制器、通信、评估、保存、编译/初始化以及端到端墙钟 |
| 内存 | 每卡峰值 allocated/reserved、持久状态、临时 QR/SVD/扩秩空间、CPU 内存和任何 offload |

离线 oracle、调参、失败和公共前缀都进入总账。不同 checkpoint 的分叉不作为独立随机种子；共同前缀在总项目成本中只计一次，另报告从头训练的方法成本。只有研究干预后续成本时明确写“分叉后”。

保留两套计时配置：轻量观测的正式性能配置，以及丰富遥测的机制诊断配置。与方法无关的诊断开销两边匹配；方法必需的探针和状态维护必须保留。原生 baseline 与可观测 adapter 的额外开销单独测，防止用慢 adapter 人为制造加速收益。

### 7.3 8 × GH200 的预算规则

资源上限是同时 8 卡，具体 HBM、节点连接方式、CPU 架构、驱动和通信拓扑在 M0 测清。不要按卡型号假定统一内存就是可等价使用的 HBM。

先测每个候选 100–200 个稳定真实步，并覆盖完整刷新、拟合、探针或扩秩周期。计时在区间边界同步 CUDA，多卡按完整作业墙钟和慢 rank 核算，避免只测异步提交时间。

`GPUh = Σ(占用卡数 × 作业实际秒数) / 3600`。再依据各臂实测吞吐估算目标 token 成本；已计入完整 step 的探针费用不重复相加。每个任务卡必须填最大 GPU 数、墙钟、token、试跑次数和 GPUh 上限；8 卡上限不能替代总预算。

建议排程：CPU P0 并行；P1 默认每作业 1 卡；P2 两个 4 卡作业或一个 4 卡加若干单卡；P3 一个 8 卡作业。数据构建与离线分析主要占 CPU，但仍记录时间。未经实测，不在计划里承诺某个 1.3B 或 SOAP 配置一定放得下。

## 8. 配置与命令：让 agent 有明确输入

建议分层 YAML 配置加类型校验，运行前展开为完整 RunSpec。可以用 OmegaConf/Hydra，但首期不需要自建复杂调度平台。下面仅示意 H03 P1；数值来自已有计划，全部接口均待实现：

```yaml
experiment:
  hypothesis: H03
  stage: P1
  recipe: common_hypotheses
  seed: 17
  matched_baseline: h03_B2_transport_alignment
model: {name: dense_42m, precision: fp32_params_bf16_autocast}
data:
  manifest: manifests/text_p1.json
  sequence_length: 1024
  global_target_tokens: 16384
optimizer:
  name: soap_research
  upstream: emerging_optimizers_v0.5.0
  block_max_dim: 1024
  refresh: {policy: periodic, interval: 16}
  transport: diagonal_second_moment_approx
  # LR、betas、epsilon、decay 等由锁定的 base 配置展开；缺失则拒绝运行。
methods:
  h03:
    mode: active
    variant: spectral_clusters
    cluster_policy: h03_v2
  # 未列出的模块为 off；任何组合必须存在已验证的兼容规则。
runtime:
  backend: single_gpu
  accumulation_owner: runner
  schedule_clock: committed_main_tokens
  nonfinite_policy: fail_run
  resume_mode: controlled_branch
  parent_run: R2_seed17
protocol:
  stop_rule: h03_p1_v2
  primary_endpoint: h03_p1_mechanism
  performance_profile: minimal_required_telemetry
resources:
  max_gpus: 1
  max_wall_hours: REQUIRED
  max_gpu_hours: REQUIRED
  max_main_tokens: REQUIRED
  max_trials: REQUIRED
```

`REQUIRED` 必须由研究者在开发后、启动前补齐；它是预算校验失败值。不要让 agent 用无限制默认值替代。计划命令如下：

```bash
physopt doctor --target gh200
physopt validate --config configs/h03/p1.yaml
physopt smoke --config configs/h03/p1.yaml
physopt run --config configs/h03/p1.yaml
physopt compare --manifest experiments/h03_p1_comparison.json
```

`validate` 检查 source pin、参数 owner、方法组合、backend、恢复语义、数据与预算；`smoke` 不替代科学 pilot。`compare` 读取预先声明的 arms、种子、指标与失败处理规则，生成统一的质量—token、质量—时间、状态—内存及机制图表。

## 9. 研究者与 agent 如何合作

### 9.1 角色与边界

| 角色 | 主要责任 | 可独立交付的产物 |
| --- | --- | --- |
| 研究者 | 科学优先级、终点、预算、升级/终止决定 | 假设卡、预算卡、冻结的比较方案 |
| 框架集成 agent | Runner、接口、checkpoint、上游适配与集成 | 可运行基线、契约测试、版本迁移说明 |
| 模块 agent | 在指定 Hxx 目录实现数学规则及专用诊断 | 小步代码变更、P0 证据、单卡 smoke、实验配置 |
| 审查 agent 或研究者 | 独立审查公式、状态语义与实验有效性 | 具体问题清单、验证结果、结论适用范围 |

这些是角色，不要求同时部署四个 agent。一个 agent 与研究者也可以按阶段切换角色；使用多 agent 时，shared core 只能有一个 owner，不让不同任务同时修改时钟或 checkpoint schema。

每个任务使用独立 branch/worktree，先冻结任务范围，再实现、审查和集成。GPU 作业只从已记录 commit 与解析后的配置启动；保存 dirty diff 的开发试跑要明确标记，不能混入最终确认结果。

### 9.2 最小任务卡

```markdown
# H03-P0-02：验证二阶状态输运与基底旋转
目标：区分实现错误、基线输运修复和谱簇贡献。
输入：指定 upstream SHA、H03 v2 公式、CPU 合成谱。
允许修改：methods/h03、optim/soap_research、对应 tests。
接口与基线：ParameterSpec v1；B0/B1/B2/B3 分开。
验收：关闭干预时等价于声明基线；随机换基与簇内旋转满足预定性质；恢复一致。
预算：CPU-only；明确最大运行数和墙钟；本任务不分配 GPU。
停止条件：基线输运未正确，或数学参照不一致。
证据：配置、代码 commit、测试输出、失败案例和一页结论。
下一步：验收通过后进入既有预算覆盖的单卡 smoke。
```

在仓库 `AGENTS.md` 固定：来源与假设版本、可改路径、测试入口、预算、完成定义、禁止静默改 baseline/数据/终点的规则。研究结论使用“支持/未支持/证据不足”，不能把“代码跑通”写成“假设成立”。

**日常闭环**：任务卡 → 小实现 → P0/契约验收 → 单卡 smoke → 证据审查 → 已授权预算内的 pilot。agent 可以在既定预算和范围内自主修复、重试及继续；失败重试也扣预算。增加预算、改科学终点或跨越尚未授权的实验阶段时，再把已有结果和具体增量方案交给研究者决定。

调度层首期只需 RunLedger 加资源租约：记录哪些卡被哪个作业占用、预算余额、退出原因和证据路径。若已有 Slurm，则复用它。agent 不应抢占其他实验、重复提交相同 run，或在一台 8 卡机器上同时启动两个各需 8 卡的作业。

## 10. 从最低成本到论文实验的建设路线

这里的 M0–M7 是**框架建设里程碑**；八份计划中的 P0–P3 是**科学实验阶段**。工程验收通过不代表假设成立，负结果也可以是有效完成。

| 里程碑 | 资源与工作范围 | 必须交付及验收 | 通过后能做什么 |
| --- | --- | --- | --- |
| M0：冻结边界 | CPU；GH200 做短环境检查 | 锁定上游与初始依赖，检查 aarch64/驱动/CUDA/NCCL；参数与状态 schema、模块能力表、预算卡 | agent 可并行实现互不冲突的 P0；不等 GPU 环境全部优化 |
| M1：可恢复基线 | CPU tiny + 单卡 42M，先 100 步 | HF 模型/固定数据/AdamW；有效 token 归一化；100 对 50+50 恢复；基础证据包 | 建立 R1/R4 短前缀，开展无干预观察 |
| M2：优化器与 MoE | 单卡短运行，覆盖 100–200 步及至少两个刷新事件 | EO stock 与 adapter 等价；唯一参数分组；common MoE 与原仓库 recipe 分开；路由计数/裁剪验证 | 建立 R2/R3；复现新增仓库的一项诊断或机制趋势 |
| M3：公共探针与八项 P0 | 以 CPU 为主；单卡小块检查 | ProbeRunner 无副作用；sketch/AR/DMD 只按需要共享；H01–H08 的数学参照与拒绝条件 | 已通过的模块立即进入 P1，不等待全部八个完成 |
| M4：状态类模块 | 每作业 1 卡，优先 H01/H02/H03/H08 | 单模块 off/observe/active；研究变体与 stock 差异清楚；缺 token、换基、刷新、扩秩恢复 | 按各自 v2 计划执行正式 P1 分叉与消融 |
| M5：控制与宏步 | 每作业 1 卡，H04/H05/H06/H07 | 同一 θ 的探针；脉冲相位；GGN 校验；宏步零隐藏 backward；完整周期计时 | 只有机制与费用都过关的方法进入 P2 |
| M6：多卡与有限组合 | 2 → 4 → 8 卡，先短轨迹后必要周期 | 相同全局 batch 的 DDP 配对；所有状态/动作一致；跨 rank 恢复；H02-P/J+H03 单独验收 | 多 seed 的中模型比较；某模块失败不阻塞其他模块 |
| M7：确认与交付 | 110M/350M 为主，最多 8 卡；1.3B 按需 | 固定协议、强基线、机制消融、独立种子、成本与失败全账、可复跑报告 | 支撑论文对应范围的结论；不以大模型尺寸代替机制证据 |

M2 的原仓库移植先验证模型、参数分组和指标定义，再决定是否投入完整论文配方复现。一个短跑没有重现论文趋势不直接判定移植失败；应先检查对应模型、训练区间和统计量是否一致。

M4/M5 中的 P1 运行长度必须满足方法需求：例如 H07 不能短于初始 sketch＋完整历史窗口＋至少 128 个部署真实步；H05 要覆盖脉冲及共同后续动力学，H02/H03 要覆盖足够的刷新事件。100 步只用于 smoke 和恢复验收，不能用于否定需要更长历史的算法。

M7 默认每个关键比较至少 3 个独立种子，报告逐种子配对差与区间；从 3 扩到 5 个种子的条件、终点和统计解释提前写入 `stop_rule`，只扩关键比较，不扩全部网格。超参数只用开发数据和开发种子选择，最终测试集不用于选择动作阈值。保持 baseline 的调参预算可比，记录全部试跑；论文规模和主要科学门槛继续以各 Hxx v2 为准，不要求八项全部进入 P3。

### 首批可直接分配的五张工程任务卡

1. **环境与依赖**：运行 GH200 doctor，生成锁文件和最小可导入/可训练记录。
2. **基线与数据**：Dense 42M + 固定 token 数据 + AdamW，完成 token 归一化和短轨迹。
3. **状态与恢复**：RunSpec/RunLedger、三种启动模式、100 对 50+50 及 rank 状态规范。
4. **EO 与矩阵适配**：stock parity、二维参数所有权、明确研究变体所需的最小扩展。
5. **MoE 参考迁移**：完成两个 recipe 的配置差异表、参数角色和低成本遥测；先验证 32-expert 参考，再验证 8-expert 共用设置。

先完成 1–4 的最短闭环；5 可与不改 shared core 的 P0 并行。随后优先落地 H02/H03 的共同矩阵底座和 H01 的受控 MoE 机制，再根据 P0/P1 证据选择其他模块投入。框架的完成定义是：任何已认证模块都能通过配置独立运行、恢复、配对比较和核算成本，并能解释它实际改了哪些训练状态。

## 11. 已核对的主要来源

以下链接对应源码或官方文档。代码以固定 commit 为依据；HF/PyTorch 文档用于设计边界，正式实现还需匹配最终锁定版本。本计划中的建设顺序、接口命名和资源分配是设计建议，不是上游承诺。

- **S1 — Emerging-Optimizers 源码与版本**：[v0.5.0 README](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/README.md)、[所核对的 main 快照](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/tree/5e094bd352c847b835a172bf9e06059a6c753a1c)。
- **S2 — 安装要求**：[EO pyproject.toml](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/pyproject.toml)、[官方 nanoGPT 优化器工厂](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/examples/nanogpt/optimizers.py)。
- **S3 — Muon 的接口与数值路径**：[Muon](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/emerging_optimizers/orthogonalized_optimizers/muon.py)、[基础 step](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/emerging_optimizers/orthogonalized_optimizers/orthogonalized_optimizer.py)、[Newton–Schulz 原语](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/emerging_optimizers/orthogonalized_optimizers/muon_utils.py)。
- **S4 — SOAP 状态更新**：[legacy SOAP](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/emerging_optimizers/legacy_soap/soap.py)、[soap_v3.py](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/emerging_optimizers/shampoo/soap_v3.py)。
- **S5 — 研究扩展边界**：[precond_base.py](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/emerging_optimizers/shampoo/precond_base.py)、[Shampoo](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/emerging_optimizers/shampoo/shampoo.py)、[weight update hook 协议](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/emerging_optimizers/weight_update_hooks/base.py)。
- **S6 — EO 分布式边界参考**：[官方 nanoGPT 训练实现](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/examples/nanogpt/train.py)、[layerwise distributed optimizer 说明](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/78d0548380adb01fcb62455dff0586c5b7a4a32e/docs/primer/layerwise-distributed-optimizer.md)。
- **S7 — 新增 MoE 参考与依赖**：[README](https://github.com/marcoshernanz/muon-moe-routing/blob/7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d/README.md)、[pyproject.toml](https://github.com/marcoshernanz/muon-moe-routing/blob/7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d/code/pyproject.toml)。
- **S8 — MoE 模型与规模配方**：[model.py](https://github.com/marcoshernanz/muon-moe-routing/blob/7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d/code/tfg/model.py)、[tier.py](https://github.com/marcoshernanz/muon-moe-routing/blob/7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d/code/tfg/tier.py)。
- **S9 — MoE 优化器与训练规则**：[optim.py](https://github.com/marcoshernanz/muon-moe-routing/blob/7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d/code/tfg/optim.py)、[train.py](https://github.com/marcoshernanz/muon-moe-routing/blob/7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d/code/tfg/train.py)。
- **S10 — MoE 遥测与恢复**：[telemetry.py](https://github.com/marcoshernanz/muon-moe-routing/blob/7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d/code/tfg/telemetry.py)、[checkpoint.py](https://github.com/marcoshernanz/muon-moe-routing/blob/7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d/code/tfg/checkpoint.py)。
- **S11 — HF Trainer callback 边界**：[Callbacks 官方文档](https://huggingface.co/docs/transformers/main_classes/callback)。
- **S12 — Accelerate 梯度累积**：[Gradient accumulation 官方文档](https://huggingface.co/docs/accelerate/main/usage_guides/gradient_accumulation)。
- **S13 — Accelerate checkpoint**：[官方使用说明](https://huggingface.co/docs/accelerate/en/usage_guides/checkpoint)、[自定义 checkpoint 文件实现](https://github.com/huggingface/accelerate/blob/main/src/accelerate/checkpointing.py)。
- **S14 — Datasets 数据位置与 shuffle 恢复**：[Streaming 官方文档](https://huggingface.co/docs/datasets/en/stream)。
- **S15 — DDP 的归约与 unused 参数限制**：[PyTorch 官方 DDP 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)。
- **S16 — FSDP 限制**：[FSDP1 官方文档](https://docs.pytorch.org/docs/stable/fsdp.html)、[FSDP2 fully_shard](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)。
- **S17 — 探针与高阶导数**：[functional_call](https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html)、[torch.func 限制](https://docs.pytorch.org/docs/stable/func.ux_limitations.html)、[Jacobians/Hessians 教程](https://docs.pytorch.org/tutorials/intermediate/jacobians_hessians.html)。
- **S18 — 优化器状态映射**：[Optimizer.load_state_dict 官方文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.load_state_dict.html)。
