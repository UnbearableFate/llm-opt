# H07｜Mori–Zwanzig 有效动力学：用带记忆的低维模型跨过部分反向传播

版本：v2；日期：2026-11-28  
资源上限：同时使用 8×GH200。以下是实验计划，不表示假设已经成立。

## 1. 目标、假设与失败边界

核心假设：语言模型训练在部分时间窗口内，存在少量可预测的集体坐标；未保留自由度的反馈可由有限历史近似。因此，少量真实训练步之间可以插入低成本参数宏步，减少达到指定质量所需的真实梯度调用。

必须依次验证：低维坐标是否保留足够的优化进展；带记忆模型是否能预测独立扰动的响应；预测宏步能否在端到端时间上获益。预测器拟合平滑训练曲线不是充分证据。非线性残差不默认独立高斯，也不直接套用平衡涨落—耗散关系。

首版定位为**参数宏步 wrapper**：真实 Adam 状态不在预测期间虚构更新。它不等同于执行若干次完整的虚拟 AdamW。只有第一版成立，才研究参数与动量的联合闭合。

## 2. 首版算法与有限状态

**底座与计数。**先用 AdamW：$(0.9,0.95)$、epsilon $10^{-8}$、矩阵衰减 0.1、全局裁剪 1.0，归一化参数不衰减。维护真实更新计数 $n$、实际主训练 token $N$、宏步计数 $j$，三个计数不能混用。基础学习率按 $N$ 调度。

**因果子空间。**从优化器直接取得去掉 decoupled weight decay 后的真实参数位移 $d_n$，避免每步备份全参数。在线用最多 $2r$ 列的加权低秩 sketch 近似过去位移的协方差。实现取增量薄 SVD：将旧 sketch乘 $\sqrt\rho$，追加 $\sqrt{1-\rho}\,d_n/\eta_n$，压回 $2r$ 列；$\rho=\exp(-1/256)$。SVD与投影累积使用 FP32，其他存储精度需单独验证。每个建模周期从已有 sketch 固定正交基 $U\in\mathbb R^{D\times r}$，默认 $r=8$，不使用未来轨迹或评估梯度。只保存固定 $U$、活跃 sketch 和低维历史，不保存数百份全参数快照。

定义 $x_n=U^\top(\theta_n-\theta_{\rm anchor})$、$u_n=U^\top d_n/\eta_n$。固定基底期间只需保存 $a_{\rm anchor}=U^\top\theta_{\rm anchor}$，不必保留一份全参数 anchor。维护 $x$ 时真实步必须投影完整参数位移，包括 weight decay；$u$ 才使用去衰减的 $d_n$。可定期重算 $U^\top\theta-a_{\rm anchor}$ 检查累积误差。若实现仍保存整模型 anchor，必须计入峰值 HBM。辅助观测 $s_n$ 包含最近真实梯度、动量、二阶尺度的 log-RMS及当前 log-LR；这些统计在宏步中保持已知值。先拟合岭回归：

$$
\widehat u_{n+1}
=b+A_xx_n+A_ss_n+\sum_{\ell=0}^{h-1}K_\ell u_{n-\ell}.
$$

默认 $h=4$。输入标准化只用拟合窗口；相对 ridge 系数乘 $X^\top X$ 的平均对角量，避免单位改变搜索含义。$r=16,h=4$ 时参数量约千级，先不引入神经网络。对照包括线性外推、$h=1$ 的模型，以及同参数量/求解成本的无额外历史预测器。后者将当前 $x,u,s$ 用固定随机特征扩展到相同输入维度，不引入过去观测；特征种子预先固定，避免比较仅反映参数量不同。

**一个建模周期。**

1. 若起点没有合法历史，先用 64 个真实更新建立初始 sketch；这部分照常计入训练成本。随后固定 $U$，收集 256 个连续真实更新；前 192 个拟合，后 64 个只检验多步预测，不用自预测数据拟合自身。5/10 步检验必须自由滚动：初始历史之后的 $\widehat u,\widehat x$ 由模型递推，未观测的 $s$ 保持初始可用值；未来真实 $u,x,s$ 只能用于打分，不能输入预测器。离线目标是投影更新序列，不将其精度等同于完整 Adam 状态轨迹精度。
2. 通过误差门槛后，交替执行 5 个真实更新和 $q$ 个宏步；先 $q=1$，再试 2、4。宏步计算 $\widehat d=\eta(N)U\widehat u$，更新参数和预测器的内部坐标/历史；位移范数不超过最近 64 个真步中位数的 0.5 倍。
3. 宏步不读取新 batch，不更新真实 $m,v,n,N$，不施加额外 weight decay。下一次真实步在当前位置正常前反向，更新真实状态并记录预测残差。
4. 最多部署 512 个真实更新后，从因果 sketch 刷新 $U$，重置预测器历史并重新收集。若真实校正残差连续三次超过拟合期 95 分位的两倍，提前回到真实训练。NaN/Inf按失败运行记录，不能从曲线中隐去。

真正更换子空间时默认重置，重新收集成本必须计时。可选输运消融先仅限同一子空间内部换基：用 $T=U_{\rm new}^\top U_{\rm old}$ 一致变换坐标、历史、系数及投影 anchor。仅保存旧投影 anchor时，不能声称对任意新子空间做了精确输运；跨子空间近似须另立消融并计误差，不能直接拼接历史数值。

## 3. 模型、语料、批量与调参

Dense 配置统一为：42M＝8 层、宽 512、FFN 1376；110M＝12/768/2048；350M＝24/1024/2816；1.3B＝24/2048/5504。使用固定 32k tokenizer、tied embeddings、SwiGLU、RoPE、RMSNorm、无 bias、head dimension 64；保存脚本实测参数数。

主语料 FineWeb-Edu，外部验证 codeparrot/codeparrot-clean。先在全语料上建立精确/近重复群组，代码将同仓库及跨仓库重复文件联合成不可拆分数据组，再按组 hash分割；不同 split 不得保留同一重复群。固定训练序列队列、数据版本及打包方式，另做跨 split 重复审计，不能只做 split 内去重。开发集各 2M token，最终测试各 5M token；预测器与在线误差门槛只使用训练轨迹，评估集不进入控制反馈。

P1 sequence length 1,024、global token batch 16,384；P2/P3 为 2,048 和 131,072。微批量按实际 HBM选择，累积维持全局批量。基础 LR先试 $\{10^{-4},3\times10^{-4},6\times10^{-4}\}$，5% token warmup、cosine 衰减至峰值 10%。所有 wrapper共用选定底座，另给强基线相同调参 GPU 小时预算。

离线搜索 $r=\{8,16\}$、$h=\{1,4\}$、相对 ridge $\{10^{-4},10^{-2},1\}$，共 12 个廉价拟合。在线只选离线最好的两个配置，分别试 $q=1,2,4$：最多 6 个 64M-token pilot，不做更大搜索。64M/131,072 约 488 个真实步，可覆盖 64＋256 步初始采集和一段部署，不能使用短于采集期的 pilot判定算法无效。若 256 步不足以拟合，先增至 512，此时 pilot 至少扩为 128M token，并把收集成本纳入比较。统一要求 $N_{\rm pilot}/B\ge64+W+128$，即初始 sketch、$W$ 步采集之后还至少有 128 个真实部署步。短 pilot 从稳定 checkpoint分叉，固定当时的 LR；正式运行使用完整日程，warmup仅走真实步，拟合窗口取 warmup之后连续的真实更新。

## 4. 分阶段实验与运行数量

### P0｜CPU：可解析的记忆动力学

生成可观测 $x\in\mathbb R^8$ 与隐藏 $y\in\mathbb R^{32}$：

$$
\dot x=-Ax-By,\qquad \dot y=-B^\top x-Cy,\qquad
A=I+BC^{-1}B^\top.
$$

这样整体二次型为正定。$C$ 的特征值取快慢比 1、10、100，$B$ 归一化后乘耦合强度 0.1、0.5、1。用矩阵指数产生参考离散轨迹，再加已知幅度 0、0.01、0.1 的观测噪声；噪声模型与采样间隔固定写入配置。

先跑 27 个环境设置，每个 10 个初态种子；对照无记忆、线性外推、岭回归记忆、解析记忆。训练与测试初态分开，测试还包括对 $x$、$y$ 的独立微扰。**Go：**短记忆在有时间尺度分离时准确，且能预测微扰后的响应；**No-Go：**只在原轨迹重放有效，或所需历史与隐藏系统规模一起膨胀。最后只对代表设置增加维数，观察失败边界。

### P1｜1×GH200：先确认投影，再确认预测

42M 运行一次 200M-token普通训练，约在 50M、100M、150M 处取三个 checkpoint。每个 checkpoint的 $U$ 在它之前固定，并在随后仍早于 checkpoint的 256 个真步拟合；绝不能用分叉之后的更新反推“最佳基底”。

每个点做全更新、rank 8 oracle 投影、rank 16 oracle 投影三个 128 真步分支；oracle仍计算真实梯度，只投影去衰减位移，其他优化器规则相同。再做四个 64 真步扰动分支：保留子空间/正交方向，扰动幅度分别为近期真实更新中位范数的 0.1、1 倍。扰动后先提供 $h$ 步真实观测，再预测未来 5 步。

主体为 9 个 oracle分支、12 个扰动分支，约追加 31.5M 主 token；离线拟合不追加 GPU 训练。若 128 步内基础验证改进小于评估噪声，可延长至 512 步再判断。

**Go：**oracle保留至少 90% 的可辨认验证改进，且带记忆模型在独立分支的 5 步误差比同成本无记忆模型至少降低 20%。这些是事先选定的筛查门槛。任何一项失败，先换坐标或停止，不直接上线跳步。

### P2｜2–4×GH200：真实在线宏步

110M 从每个种子对应的共享 checkpoint出发；若没有公共起点，每种子先训练 1B token并单列成本。固定 pilot选出的配置后，比较底座、线性外推、明确标注的 PrePO-style 移植版、同参数量短历史对照、MZ记忆模型：5 臂 × 500M 实际主 token × 3 配对种子，**15 次、7.5B token**。

500M预算约为 3,815 次真实更新，足以覆盖多个采集—部署周期及稳定段、衰减段；另用短启动分支检查 warmup是否必须关闭宏步。外部代码语料只比较方法与最强基线，2 臂 × 200M × 3 种子，**6 次、1.2B token**。若只能在稳定段获益，冻结“其他阶段自动禁用”的规则后再继续。

**Go：**包含建模/校正成本的 time-to-target改善，且最终质量与回退率可接受。若预测位移反复被真实校正抵消，或时间增益仅来自少评估/少保存，则停止。

**PrePO 的适用边界。**公开工作主要针对同一 rollout batch 上的 RLVR 更新，并补充监督微调；这里的跨 batch 自回归训练不完全相同。移植版保留“两次实际优化转移估计远端点＋真实梯度校正”的公开规则，仅替换损失和数据调度，逐项公布差异；不能直接引用原论文的性能结论。另用相同 batch 复用日程做小型对照，所有臂都遵守同一复用规则并统计重复 token。若无法得到明确可复现的移植版，则用已验证的最强公开外推规则替换该臂，并明确名称，主运行数量不变。

### P3｜最多 8×GH200：完整训练与规模验证

350M 从零到 7B 实际主 token，方法、底座、最强外推基线各 3 种子：**9 次、63B token**。1.3B 从零到 20B token，仅方法与最强基线各 3 种子：**6 次、120B token**。这是通过前序门槛后才投入的主实验，不要求将所有消融都跑到 1.3B。

从零运行可以在 warmup阶段完全使用底座，随后按预先冻结的规则启用宏步；初始收集、无效周期、回退都计入时间。若资源优先级只允许持续预训练，改用共享起点并明确收窄论文主张，不能将两种实验混写。

### 在线执行伪代码

~~~text
build basis from past real updates; clear history
collect 256 true transitions; fit and test the ridge model causally
while deployed real steps < 512 and reliability gate passes:
    execute 5 real AdamW steps; consume and count their batches
    for q predicted steps:
        predict velocity from currently available low-dimensional state
        theta += clipped(lr(real_tokens) * U @ predicted_velocity)
        update forecast history only; do not update data/m/v/Adam_step/decay
    use the next real transition to score the precomputed prediction
refresh basis and restart the real-data collection phase
~~~

真实更新进入在线 sketch，预测更新不进入 sketch。在线剩余误差只用于决定停用和重新收集，不把模型自身输出当作新监督样本。

## 5. 公平计数、指标和日志

**不虚增工作量。**宏步不推进数据队列，不计作新 token，不在后台计算“用于诊断”的完整梯度。真实参考轨迹只存在于独立 oracle实验。完整统计主 token、前向探针 token、重复反向 token、真实 backward调用及宏步数量；GGN等特殊调用按实际耗时另计。

**状态一致性。**真实 $m,v$、Adam bias-correction step及 LR只由真实训练更新驱动。预测器的内部历史与这些真实统计分开保存。宏步不施加 decay，因此在相同真实 token位置，累计乘法衰减 $\prod_n(1-\eta_n wd)$ 与基线一致。预测几步不是偷偷提前执行学习率衰减或额外正则化。

**主指标。**达到独立 pilot预注册开发 NLL目标的端到端时间，同时给出固定实际 token和固定时间的验证曲线。固定真实 token时，backward数量通常相同，宏步还增加开销；因此不能由这个比较直接声称“省了反向传播”。真正收益必须表现为达到目标时需要更少实际梯度计算，或更好的固定时间质量。

辅助指标包括：oracle进展保留率 $R=(V_0-V_{\rm proj})/(V_0-V_{\rm base})$，分母不可辨时延长实验；自由滚动误差 $E_k=\|\widehat u_{t+k}-u^{\rm ref}_{t+k}\|/(\operatorname{median}\|u^{\rm ref}\|+\epsilon)$，归一化尺度固定于拟合窗口；扰动响应误差；真实校正与宏步总位移的反向投影；回退率；基底/拟合/宏步/真实更新各项耗时；峰值 HBM。实际测试与机制测量分开，测试集只在最终运行结束使用。

日志字段至少为：seed、真实 step、宏步 index、各类 token计数、LR、累计 decay、basis版本与年龄、rank、历史长度、ridge、预测/真实位移范数、预测残差、接受/禁用原因、真实梯度范数、NLL、各项时间、内存和模型拟合窗口。保留真实/预测观测标签，防止把自身预测回填为真实训练数据。

P2后要求 time-to-target至少改善 5%，且最终 NLL不劣于最强基线 0.01 nat/token；报告逐种子配对差、95%区间与所有失败。3 种子无法区分时只扩大关键比较到 5 种子。状态维度逼近全维、正交化/校正吞掉收益或跨分支误差爆炸，均为明确 No-Go。

## 6. 预算与第一轮执行清单

基向量与活跃 sketch在大模型上分片，测量其真实 HBM和通信；不得只报告千级岭回归参数而忽略 $O(Dr)$ 状态。若单卡 P1连 rank 8 都不经济，先降低存储精度并重测误差，不能假定统一内存等价于 HBM带宽。

每尺寸先测 200 个普通步及完整“收集→拟合→部署→刷新”周期。按各臂实测总秒数计算 $\mathrm{GPUh}=\sum_jG_jT_j/3600$，分别列公共 checkpoint、pilot、主实验、评估和失败运行。P3共 15 次长运行分批执行，始终不超过 8 卡；测量之前不承诺固定天数。

第一轮：固定数据与模型 → 验证 P0解析核 → 导出去衰减真实更新 → 实现有界 sketch与坐标重置 → 建42M轨迹 → 做 oracle投影 → 做独立扰动预测 → 只上线 $q=1$ → 审核无隐藏 backward、真实计数与累计 decay → 决定 P2。任何阶段失败都保留失败边界，不以增加预测网络容量代替机制检验。

## 7. 新颖性边界与参考

普通预测跳步已有 PrePO；Mori–Zwanzig理论本身也不是新方法。可争取的贡献是可闭合集体状态的选择、未解析反馈的可验证记忆，以及在真实 LLM 上优于普通外推的成本—质量证据。物理系统粗粒化成功不保证 LLM同样可压缩。

1. [Data-driven Mori–Zwanzig modeling of Lagrangian particle dynamics in turbulent flows，PNAS 2026](https://arxiv.org/abs/2507.16058)
2. [Dynamical coarse-graining of neural-network training，2026](https://arxiv.org/abs/2610.36180)
3. [Limits of the Non-Linear Generalized Langevin Equation，JCP 2026](https://doi.org/10.1063/5.0345751)
4. [Skip What You Can Predict: Predictive Repositioning for Policy Optimization for Efficient LLM Training，2026](https://arxiv.org/abs/2605.06755)
5. [FineWeb-Edu 数据卡](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
6. [codeparrot-clean 数据卡](https://huggingface.co/datasets/codeparrot/codeparrot-clean)
