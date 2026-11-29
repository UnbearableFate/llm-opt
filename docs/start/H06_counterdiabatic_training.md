# H06｜反绝热驱动：主动补偿训练目标切换的滞后

版本：v2；日期：2026-11-28  
资源上限：同时使用 8×GH200。以下均为待执行方案，不包含已经取得的结果。

## 1. 研究目标与可证伪假设

文本转代码等阶段切换中，参数需要追踪变化的低损失解。核心假设是：利用目标变化速度与局部二阶响应构造附加位移，可以减小这种追踪滞后，使快速切换达到缓慢切换的质量，同时节省总时间。

设 $L(\theta,\lambda)=(1-\lambda)L_A+\lambda L_B$，$g_D=\nabla_\theta L_D$。沿可追踪的稳定驻点分支，有

$$
H\,\frac{d\theta^*}{d\lambda}=-(g_B-g_A).
$$

首版只验证“固定数据路径上的低秩补偿”，暂不联合搜索数据路径。它不保证跨越奇异 Hessian、分岔或任意任务冲突。若收益只能用额外计算或更新幅度解释，就不能支持反绝热机制。

## 2. 首版算法：计算什么、何时计算

**基础设置。**使用 AdamW，初始 $(\beta_1,\beta_2)=(0.9,0.95)$、epsilon $10^{-8}$、矩阵 weight decay 0.1、全局梯度裁剪 1.0；归一化参数不衰减。所有实验臂共用同一规则。P1 只控制第 4 层 FFN up 矩阵；P2/P3 默认控制约 1/3、2/3 深度的两个 FFN up 矩阵，down 矩阵作为后续消融，其余参数按基础优化器更新。

**状态。**每个受控参数块保留：正交基 $U\in\mathbb R^{d\times r}$、最近 $2r$ 个域梯度差方向、投影曲率 $C$、控制向量 $a$、基础更新范数的 EMA。开始取 $r=8$、刷新间隔 $K=32$ 个真实更新；基底只使用已经计算的训练梯度，不能使用评估集。范数 EMA 系数取 0.9，统计基础梯度位移，不包含衰减或控制项。

**数据路径。**令 $u$ 为主训练 token 进度，等批量时用 $u_t=(t-0.5)/T$，默认

$$
\lambda_w(u)=0.2+0.6\,\operatorname{clip}\!\left(\frac{u-(1-w)/2}{w},0,1\right).
$$

快、慢切换分别取 $w=0.1,0.6$。离散实现要求 $\lambda_t+\lambda_{T+1-t}=1$。第一版每批始终各取一半 A/B token，仅改变两域平均 loss 的权重；因此所有路径看到相同的样本队列、域 token 总量及累计损失权重。后续才验证按 $\lambda$ 改变抽样比例的版本，并用配额表保证最终各域 token 数严格相等。

**一次真实更新。**

1. 在同一 $\theta_t$ 上先算 A 域、再算 B 域梯度，中间不更新参数；累积 $g_t=(1-\lambda_t)g_A+\lambda_tg_B$。刷新步另存受控块的未裁剪差 $h_t=g_B-g_A$；其他步直接反传加权 loss。成对反传的额外启动与缓冲开销单独计时。两域与所有曲率计算都固定在同一更新前参数；用不累积到主梯度缓冲的自动微分接口，防止探针覆盖主梯度。若原型使用参数扰动，每次恢复同一参数、RNG与优化器状态；默认 dropout 为零。
2. 刷新时，从过去差向量的 Gram 矩阵提取主方向，再 QR 得到 $U$。仅保留奇异值超过最大值 $10^{-3}$ 的独立方向；历史不足时降低有效 rank，完全没有有效方向时关闭控制，不能让 QR 凭空补方向。当前差向量在本次求解后加入下次历史。计算 $C=U^\top G_\lambda U$。首版采用正半定的广义 Gauss–Newton（GGN）近似：对当前训练批的固定小子集做 JVP/VJP，逐列得到 $r$ 个投影乘积。P1 使用 4,096 个探针 token，P2/P3 使用 8,192 个，A/B 各半；曲率权重仍为 $\lambda_t$。总乘积调用数为所有受控块有效 rank 之和：两块、各 rank 8 就是 16 次 GGN–vector product，而不是 8 次。需记录每次 JVP/VJP及额外前向，不能把二阶调用当作免费复用。
3. 令 $\mu=c_\mu\max(\operatorname{tr}(C)/r,10^{-8})$，解 $a=(C+\mu I)^{-1}U^\top h_t$。缓存 $Ua$，最长复用 $K$ 步；非有限、分解失败或归一化线性求解残差大于 $10^{-3}$ 时关闭本块控制，直到下次成功刷新。
4. 每步控制位移为 $\delta_t=-\alpha(\lambda_{t+1}-\lambda_t)Ua$，其范数限制为基础梯度更新范数 EMA 的 0.3 倍。**这是参数位移，不再乘学习率。**最后执行一次 AdamW 更新和一次 $\delta_t$；Adam 动量只吸收实际加权梯度，weight decay 只应用一次。

GGN 替代 Hessian 后不再是精确的驻点追踪公式，必须实测方向是否有用。若采用真实 Hessian 作为后续消融，需报告负特征值与正则化强度，不能直接把不定矩阵求逆称为稳定补偿。

## 3. 统一模型、数据与小范围调参

Dense 模型统一采用 32k 固定 tokenizer、tied embeddings、SwiGLU、RoPE、RMSNorm、无 bias、head dimension 64；实际参数数以脚本输出为准。

| 名称 | 层数 × hidden / FFN | 用途 |
| --- | --- | --- |
| 42M | 8 × 512 / 1376 | 单卡算法筛查 |
| 110M | 12 × 768 / 2048 | 多种子机制与迁移 |
| 350M | 24 × 1024 / 2816 | 主实验 |
| 1.3B | 24 × 2048 / 5504 | 规模验证 |

A 为 FineWeb-Edu，B 为 codeparrot/codeparrot-clean。先全局构建文档/文件精确与近重复群组；代码再将 repository 与重复群组合并为不可拆分的数据组，按组 hash 固定 train/dev/test。不同仓库中的复制文件也必须同组或只保留一个副本；不能只做 split 内去重。每域固定独立序列队列，打包不跨 split；分词器不随实验臂变化。开发集各固定 2M token，最终测试各 5M token；测试集不参与控制、调参或目标阈值确定。

P1 长度 1,024、global token batch 16,384；P2/P3 长度 2,048、global token batch 131,072。微批量按 HBM 实测选择，通过梯度累积保持全局批量。预算按主训练 token 定义，另列探针及重复处理 token；1B/131,072 约为 7,630 次真实更新。

基础峰值学习率先试 $\{10^{-4},3\times10^{-4},6\times10^{-4}\}$，共享 5% token warmup及 cosine 衰减至峰值 10%。随后控制项只搜索 $r\in\{4,8\}$、$c_\mu\in\{0.1,1\}$、$\alpha\in\{0.25,1\}$ 的 8 种组合，固定 $K=32$。保留一组后才单独验证 $K=16/64$ 和范数上限 0.1/1.0，不做全面笛卡儿积。各可调算法获得相同实际调参 GPU 小时上限，公布所有候选与淘汰原因。

## 4. 分阶段实验与运行数量

### P0｜CPU：确认控制确实抵消滞后

构造 $L_A,L_B$ 为具有不同中心和 SPD Hessian 的二次损失；中心取固定种子的单位范数向量，Hessian 特征值在 $[1,\kappa]$ 对数均匀分布，B 域将若干特征方向旋转。混合目标的精确最优点可直接求出。

主扫参：32 维，$\kappa=\{10,100,1000\}$、旋转角 $0,\pi/4$、切换宽度 $\{8,32,128\}$ 步、相对梯度噪声 $\{0,0.01,0.1\}$，5 个随机种子。先试代表设置，再补完整网格；二维用于画轨迹，128 维只验证已出现的机制。比较快/慢基础更新、精确控制、rank 4/8 控制、对角控制、同梯度调用预算的额外普通更新。

记录追踪误差 $\|\theta_t-\theta^*(\lambda_t)\|^2$ 的时间积分和控制成本。**Go：**低秩控制在中等噪声下仍降低误差，且改变切换速度会系统性改变收益。**No-Go：**只有精确全逆矩阵有效，或匹配调用次数后优势消失。

### P1｜1×GH200：最小语言模型分叉

42M 先用 $\lambda=0.2$ 训练 100M 主 token，得到一次共享 checkpoint；若已有符合配置、数据来源明确的 checkpoint，可复用并记录来源。每个短调参分支用 10M token；最终主体为 5 臂 × 50M token × 1 种子，共 250M 主 token，另计调参和探针：

1. 慢切换 AdamW；
2. 快切换 AdamW；
3. 快切换＋低秩控制；
4. 快切换＋额外普通更新，获得与控制组相同的额外计算预算；
5. 快切换＋随机控制方向，匹配控制项范数和刷新次数。

每 5M 主 token评估一次。随机方向保持所在子空间但打乱系数；额外更新基线重用对应控制探针的训练样本；重复曝光及计算必须记录，不能额外取未配平的新代码数据。额外更新的 LR路径不提前推进；每个主批次的累计 weight decay与主臂相同，排除附加衰减的收益。**Go：**控制组优于快切换，并在等时间比较中仍接近或超过慢切换；否则先诊断控制方向与成本，不直接放大。

### P2｜2–4×GH200：机制、方向与重复性

110M 使用每个种子独立的共享起点；没有合格 checkpoint时，每种子预训练 1B token，成本单列并可供其他计划复用。固定超参数后，保留前四个主臂，做文本→代码及代码→文本两个方向，每臂 200M token、3 个配对种子：**24 次接续运行，共 4.8B 主 token**。

消融只在首个方向追加：去掉二阶响应、改变秩、冻结控制向量、固定静态混合。先单种子筛查，只将能改变结论的消融扩到 3 种子。加入一个调好的低成本预测—校正基线，若它强于原对照，进入最终主比较。

**Go：**至少两个迁移方向均有一致收益，控制成本不吞掉收益，旧域退化没有被平均指标掩盖。若只适用于一种速度/领域，应明确缩窄论文范围。

### P3｜最多 8×GH200：同行评审级验证

350M 保留方法、慢切换、快切换、最强等成本基线：4 臂 × 1B 接续 token × 3 种子，**12 次、12B 主 token**。1.3B 仅比较方法与最强基线：2 臂 × 3B 接续 token × 3 种子，**6 次、18B 主 token**。每个种子都从同一对应起点分叉。新建起点的建议预算分别为 3B、5B token/种子，属于公共预训练成本，不能隐藏为零。

若主结果成立，再做一个不同模型家族的 0.6B–3B LoRA 迁移验证；它是外部验证而非替代大规模主实验。本文默认主张阶段迁移/持续预训练，不由接续实验声称从零预训练全面更优。

### 首轮执行伪代码

~~~text
for each main batch at theta_t:
    lambda = path(main_tokens / budget)
    compute weighted g_A and g_B without changing theta, m, v
    if refresh step:
        U = independent past directions; disable if rank is zero
        C = reduced GGN on the declared training probe
        a = solve(C + damping, projected(g_B - g_A))
    base_delta = AdamW_gradient_step(g); update real moments once
    control_delta = -alpha * (next_lambda - lambda) * U @ a
    clip control relative to EMA(norm(base_delta))
    apply weight_decay once, base_delta, control_delta
    account main/probe tokens, derivative calls and wall time
~~~

基础梯度、GGN与控制求解均使用更新前参数；伪代码中更新动量不表示中途改变模型权重。probe token按确实发生的前向重复累计，反向及二阶调用数另记，避免把一次样本重用等价成一份新数据。

## 5. 指标、日志与判定

主质量指标固定为终态混合开发 NLL：
$V_{\rm end}=0.2V_A+0.8V_B$；反向迁移交换域。主效率指标为达到预注册 $V_{\rm target}$ 的总时间，包含控制、探针、评估和检查点。阈值由独立 pilot 固定；最终运行没有达到阈值应按“未达到”报告，不能删掉失败曲线。另报告两域 NLL、旧域遗忘量 $F_A=V_A^{\rm end}-V_A^{\rm start}$、切换期超额损失 $\int [V_{\rm end}(t)-V_{\rm target}]_+dt$、最终测试结果与峰值 HBM。达到目标需连续两次统一频率评估通过，报告第二次通过的时间，防止瞬时越线被当成稳定改善。

每次更新日志至少含：seed、真实 step、主/探针 A/B token计数、$\lambda,\Delta\lambda$、LR、两域梯度范数及夹角、控制/基础更新范数比、rank、曲率最小/最大特征值、阻尼、求解残差、缓存年龄、裁剪/跳过原因、各项耗时和内存。每次评估记录两域独立结果。

P2 后锁定“实际时间至少改善 5%，且终态混合 NLL不劣于基线 0.01 nat/token”作为操作性推进门槛；它是事先选定的门槛，不是预期结果。报告配对种子差、95%区间及原始曲线；3 种子不能稳定判断时，关键比较增至 5 种子，不能用大量评估 token代替独立训练种子。

## 6. 资源预算与第一轮执行清单

先对每个尺寸各跑 200 个稳定步，另完整测量至少 4 个含刷新/评估的周期。用实测每臂秒数估算：
$\mathrm{GPUh}=\sum_j G_jT_j/3600$。预测时分别累计普通步、刷新、评估、保存和共享预训练；测量前不填固定小时数字。8 卡优先串行承载一个大模型实验，小实验并行时总占卡数仍不超过 8。

第一轮顺序：固定数据清单和 tokenizer → 跑 P0 代表设置 → 测基础优化器与成对梯度内存 → 检查 $\Delta\lambda$ 未重复乘 LR、$\Delta\lambda=0$ 时控制为零 → 建共享 42M 起点 → 完成五臂短分叉 → 审核域曝光、探针和计时账本 → 决定是否投入 P2。P0/P1 失败时保留日志与失败条件，不启动 P3。

## 7. 新颖性边界与参考

反绝热量子控制和时变预测—校正均有先例。可争取的贡献是适用于随机、相关 LLM 梯度的低成本控制，以及切换速度、二阶响应和收益之间的因果证据；量子性能保证不能直接移植。

1. [Counterdiabatic Driving with Performance Guarantees，PRL 2025](https://arxiv.org/abs/2503.01958)
2. [Improving Variational Counterdiabatic Driving with Weighted Actions and Computer Algebra，PRX Quantum 2026](https://arxiv.org/abs/2505.18367)
3. [A Regression-Based Prediction-Correction Method for Stochastic Time-Varying Optimization Problems，2025](https://arxiv.org/abs/2512.15205)
4. [FineWeb-Edu 数据卡](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
5. [codeparrot-clean 数据卡](https://huggingface.co/datasets/codeparrot/codeparrot-clean)
