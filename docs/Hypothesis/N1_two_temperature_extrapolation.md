# N1｜双温度零噪声外推：平均权重的“热膨胀”能否替代一部分冷却

**初版 v1｜冷却阶段与权重平均｜最多同时 8 × GH200｜2026-11-30｜尚未执行。** 查新结论见 §7 与 [README](README.md)。

## 1. 要检验的命题与物理联系

非谐振子的平均位置随温度线性漂移，即热膨胀。对 $V(y)=\tfrac12 k y^2+\tfrac{g}{6}y^3$，有 $\langle y\rangle\approx-\tfrac{g}{2k}\operatorname{Var}(y)$，而 $\operatorname{Var}(y)\propto T$。量子误差缓解中的零噪声外推（ZNE）先在几个放大过的噪声强度下测量，再用 Richardson 外推到零噪声 [1]。常步长 SGD 的平稳均值偏差为 $O(\gamma)$；凸情形下，用 $\gamma$ 与 $2\gamma$ 两条平均轨迹做 Richardson–Romberg 外推可以消去主导偏差项 [2,3]。

**工作假设：**LLM 预训练进入 WSD 稳定阶段后，在固定温度（学习率 $\eta$、batch $B$）下取尾部平均，得到的权重 $\mu(T)$ 相对“冷极限”还带一个 $O(T)$ 的偏移 $T\,a$，下称热膨胀向量。单一温度的平均（EMA、LAWA、WSM、TSA）只能降低方差，消不掉这一偏移。从同一 checkpoint 分叉两条轨迹，取 $\mu_{\rm ex}=2\mu(T/2)-\mu(T)$ 可消去主导项。预期在相同 token 下，它收回的冷却收益多于单温度平均。

分三层检验，结论各自报告：

- **A，机制成立。**$\Delta\mu=\mu(T)-\mu(T/2)$ 在不同数据顺序种子之间可复现，幅度与 $T$ 成正比，第三个温度点落在线性外推线上。
- **B，训练有效。**等 token 下，外推模型的开发集 NLL 优于最佳单温度平均和正系数分支合并，并接近或优于匹配长度的冷却。
- **C，资源有效。**作为冷却的替代或补充，time-to-target 改善至少 5%；或在“任意时刻评估”场景下，至少节省 20% 的冷却 token。

**必须排除的竞争解释：**

1. **外推只是沿河道多走了一步。**两支按连续时间 $s=\eta t$ 对齐，确定性进展相同；若外推方向仍主要沿河道，就与沿单条轨迹的外推（Extra-Merge 式）没有区别。
2. **低温分支本身就是部分冷却。**用第三个温度点 $T/4$ 检验线性，并直接与等 token 冷却比较。
3. **收益来自方差，而非偏差。**两支独立时 $\operatorname{Var}(\mu_{\rm ex})=4\operatorname{Var}(\mu_{T/2})+\operatorname{Var}(\mu_T)$，外推反而放大方差。用双种子把 loss 中的偏差项与方差项分开。
4. **偏移来自离散化，而非热噪声。**离散化偏差随 $\eta$ 变化、与 $B$ 无关；固定 $\eta$、只改 $B$ 时，变化的只有噪声温度。

**主要风险（用户上一轮已指出）：**若训练后期局部二次近似已足够准确，非谐偏移会很小。WSM 只靠合并 checkpoint 就能替代衰减 [5]，也提示偏移可能不大。因此 P0 和 P1 先测偏移大小，再谈收益。

**已有的支持与反面证据：**

- **支持：**He 等在一维非对称谷中证明平均解偏向平坦一侧，偏差下界 $\propto\eta$，并在 CIFAR 的 SWA 解上看到这一偏移 [13]。Nitanda 等把平均 SGD 解释为在平滑后的目标上求极小 [14]。Ajroldi 等发现权重平均不能完全替代退火，且两者差距随学习率下降而缩小 [15]。
- **反面：**Sandler 等从同一 checkpoint 分出 $\lambda$ 与 $\lambda/2$ 两支，发现高学习率支的平均点与低学习率轨迹的 loss 几乎一致；他们的模型里平均是无偏的 [16]。
- **待测：**没有人在深网中测过这一偏移随 $\eta$ 或 $B$ 的标度、跨种子的可复现性，也没有人用它外推。

**非对称谷带来的附加风险：**若偏移的主要成分是“偏向平坦一侧”，外推会把模型推回尖锐一侧。单遍预训练中训练与测试分布相同，这未必有害，但量化或扰动的稳健性可能变差。因此 P1 同时报告扰动稳健性。

在 Hyperball 下，权重范数固定，温度由角步长 $\eta_t$ 决定；Hyperball 原文 Sec. 3.3 写明 $\eta_t$ 直接设定相对更新长度 [10]。外推在切空间进行，再投影回半径 $R$。

## 2. 首版算法

### 2.1 分叉、平均与外推

从稳定阶段 checkpoint $\theta_c$（学习率 $\eta_0$、batch $B_0$）复制参数和优化器状态，开两支：

- **热支 H：**$(\eta_0,B_0)$ 跑 $N$ 步。
- **冷支 C：**$(\eta_0/2,B_0)$ 跑 $2N$ 步。两支的连续时间相同，token 合计 $3NB_0$。
- **平均窗口：**两支各取后半段的均匀平均，连续时间窗口相同：

$$
\mu_H=\frac{2}{N}\sum_{t=N/2+1}^{N}\theta^H_t,\qquad
\mu_C=\frac{1}{N}\sum_{t=N+1}^{2N}\theta^C_t .
$$

- **外推：**$\mu_{\rm ex}(s)=\mu_C+s\,(\mu_C-\mu_H)$。主臂预先固定 $s=1$，即 Richardson 外推。开发集上对 $s\in[-0.5,3]$ 做线搜索，结果只作诊断，不作主结论。
- **一般温度比：**温度比为 $c$ 时，$\mu_{\rm ex}=\dfrac{c\,\mu(T/c)-\mu(T)}{c-1}$。

**嵌套 batch 变体（共同随机数，预先指定为第二主臂）：**

- **构造：**$\eta_0$ 不变，冷支用 batch $B_0$ 跑 $N$ 步。热支同样跑 $N$ 步，第 $t$ 步只用冷支第 $t$ 步 batch 的前 $B_{\rm hot}$ 条序列。两支连续时间相同，噪声高度相关，热支不消耗新数据，只多花 $B_{\rm hot}/B_0$ 倍的计算。
- **外推：**温度比 $c=T_{\rm hot}/T_{\rm cold}$，$\mu_{\rm ex}=\dfrac{c\,\mu_{\rm cold}-\mu_{\rm hot}}{c-1}$。
- **为什么要共享噪声：**Keslin 与 Wu 在强凸情形下指出，两条步长分支若用独立噪声而不是共享观测，外推估计量的极限协方差约放大 5 倍 [17]。
- **温度比的标定：**SGD 的温度近似 $\propto\eta/B$，取 $B_{\rm hot}=B_0/2$ 即 $c=2$。Adam 类在噪声主导区近似服从平方根缩放 [11]，温度约 $\propto\eta/\sqrt B$。$c$ 不事先假定：在 P0 中用三档 $B_{\rm hot}$ 拟合 $\mu(B)$ 的线性关系标定后冻结。
- **适用范围：**该变体只消除热偏移，不含离散化偏移，是检验“热膨胀”最干净的一臂。

学习率减半一臂（上文主臂）同时包含热偏移与离散化偏移，两臂之差用于拆分二者。

**Hyperball / MuonH：**位于超球面上的矩阵先平均，再按 $\hat W_{\rm ex}=R\cdot\mathrm{Normalize}(2\bar W_C-\bar W_H)$ 投影回原半径。平均本身会缩小范数，“平均后投影”与“不投影”都要报告。不在超球面上的参数（嵌入、归一化增益）按普通线性外推处理。

### 2.2 状态与成本

两支依次运行，每支额外保存一份参数大小的运行平均，外推只是一次向量运算，优化器本身不改动。

成本口径：

- 学习率减半臂：花 $3NB_0$ token。
- 嵌套 batch 臂：花 $NB_0$ 个新 token，外加 $(B_{\rm hot}/B_0)N$ 步当量的计算。

所有基线使用同样的起点 checkpoint，并同时按“新数据 token”和“总 FLOPs”两种口径对齐报告。

```text
从稳定阶段 checkpoint θc 读取参数与优化器状态（两支各复制一份）
热支：η0, B0 跑 N 步；从第 N/2 步起累计均匀平均 μH
冷支：η0/2, B0 跑 2N 步；从第 N 步起累计均匀平均 μC
（Hyperball 矩阵：平均后投影回半径 R，另记不投影版本）
μex = μC + s·(μC − μH)；主臂 s=1；Hyperball 矩阵再投影回 R
嵌套 batch 臂：冷支 (η0, B0) 与热支 (η0, B_hot ⊂ 同步 batch) 各跑 N 步，按标定的 c 外推
在开发集上评估 μH、μC、μex 与等 token / 等 FLOPs 基线
记录 Δμ 的逐层范数、跨种子方向余弦、沿 Δμ 的 loss 剖面
```

## 3. P0：先确认偏移存在、可外推、并且与 loss 有关

**第一步，CPU 单元机制。**

(a) **一维非谐势。**运行 $y\leftarrow y-\eta\,(V'(y)+\sigma\xi_t)$，扫描 $\eta k\in\{0.01,0.02,0.04,0.08\}$、$\sigma\in\{0.1,0.3\}$ 和三档 $g$，核对 $\langle y\rangle\approx-\dfrac{g\eta\sigma^2}{2k^2(2-\eta k)}$，确认 Richardson 把偏差降到 $O(\eta^2)$。再加入动量 $\beta=0.9$ 和 Adam 式归一化，标定“同温度”的 $(\eta,B)$ 配对：预测温度相同的配对应给出相同的 $\langle y\rangle$。

(b) **河谷玩具。**设 64 个快坐标，曲率谱 $[0.01,1]$，随机三次耦合的范数可控；一个慢坐标沿河道漂移，噪声随 $B$ 缩放。等 token 比较以下方法：热支或冷支的单独尾平均、ZNE、$3N$ 步线性冷却、WSM 式合并权重、EMA。另做一组“冷极限”本身不是谐振的情形。

(c) **偏差—方差诊断。**用两个种子估计偏差项 $\tfrac12 b^\top Hb$ 与方差项 $\tfrac12\operatorname{tr}(H\,\Delta{\rm Cov})$，预测 ZNE 收益的符号，并在留出配置上检验。

**第一步继续条件：**

- (a) 的解析式在 10% 以内复现；否则先查实现。
- (c) 的诊断在留出配置上至少 90% 判对收益符号。
- 写清 ZNE 在哪些非谐强度与噪声组合下胜过匹配冷却。若强非谐玩具里 ZNE 也从不胜过匹配冷却，删除“训练有效”主张，只保留诊断用途。

**第二步，小型真实网络（本机 L4，≤2 GPU·h）。**

- **模型与起点：**4 层、宽 256 的 Transformer（32k 词表，约 11M 参数），在训练切分上用 AdamW WSD 训练到 50M token。
- **分叉：**从 2 个 checkpoint 各开以下几支，每支用 2 个数据顺序种子：
  - 学习率阶梯：$(\eta,N)$、$(\eta/2,2N)$、$(\eta/4,4N)$。
  - 嵌套 batch：冷支 $(\eta,B,N)$，热支 $B_{\rm hot}\in\{B/2,B/4\}$。
  - 同温度对照：$(\eta,B,N)$ 与 $(\eta/2,B/2,2N)$，温度相同、离散化不同。
- **测量：**
  - $\|\Delta\mu\|$ 对 $T$ 的双对数斜率（3 个温度点）。
  - 用相互独立的种子算 $\Delta\mu$ 的跨种子余弦。
  - 三点残差 $\|\mu(T/4)-(1.5\mu(T/2)-0.5\mu(T))\|/\|\Delta\mu\|$。
  - 开发集 loss 沿 $\mu_C+s\Delta$ 的剖面。

**第二步继续条件：**

- $\Delta\mu$ 跨种子余弦 ≥ 0.2，且高于种子置换零分布的 99 分位。
- 双对数斜率在 $[0.7,1.3]$ 内。
- ZNE 的开发集 NLL 比最佳单温度平均低至少 3 倍种子标准误。
- 若偏移可复现但 loss 不降，记为“偏移存在但近似与 loss 正交”，停止训练收益主张。

## 4. P1：在 42M LM 上分解冷却收益

**基线运行：**XS/42M，FineWeb-Edu，seq 1,024，每步 16,384 token。

- **AdamW：**betas (0.9, 0.95)，wd 0.1，clip 1.0，2% warmup。峰值 LR 先在 50M token 试跑中从 {1e-4, 3e-4, 1e-3} 选出，再以恒定 LR 训练到 0.6B token（约 36.6k 步），在 0.2/0.4/0.6B 处保存 checkpoint。
- **MuonH：**同样 token。需在 physopt 注册 `muon_hyperball`。EO 0.5.0 的实现要求所有参数共用一个半径，而原文取每个矩阵的 $R=\|W_0\|_F$，所以要么按半径分组，要么在 physopt 中实现逐矩阵半径的 hook。该 hook 先做单元测试再使用。
- **两种优化器都在第 2 和第 7 层**（0 起计）各保存一个 FFN down-projection 的完整轨迹采样，供逐层分解使用。

**分叉（每个 checkpoint、2 个数据顺序种子，$N=1{,}024$ 步，约 16.8M token）：**

- H：$(\eta,N)$
- C：$(\eta/2,2N)$
- Q：$(\eta/4,4N)$
- 嵌套 batch 对：冷支 $(\eta,B,N)$，热支 $(\eta,B/2,N)$ 与 $(\eta,B/4,N)$，热支 batch 取自冷支同一步 batch 的前部。
- 同温度对照：$(\eta/2,B/2,2N)$，用于拆分离散化偏移。

**等 token 基线（$3N$ 步）：**

- 线性冷却到 0；1−sqrt 冷却。
- 恒定 LR 下的均匀平均与 EMA。
- WSM：按其衰减等效权重，合并 $3N$ 窗口内的 checkpoint。
- TSA。
- Extra-Merge 式单轨迹外推，系数在开发集上调。
- H 与 C 的正系数合并，$\lambda\in[0,1]$，即 Trajectory Soup 式合并。这是最近邻：同样跨学习率分支，只是权重非负。
- 组合臂“ZNE + WSM”：两支各自先按 WSM 合并，再做外推。

**指标：**

- 主指标：等 token 的开发集 NLL。
- 冷却缺口收回比例：$(L_{\rm avg}-L_{\rm method})/(L_{\rm avg}-L_{\rm cooldown})$。
- 逐参数组贡献：一次只外推一组（嵌入、QKV、O、MLP up/gate、MLP down、归一化增益）。
- 机制量：斜率、跨种子余弦、三点残差、偏差/方差分解。
- 热偏移与离散化偏移的拆分：比较嵌套 batch 对、学习率阶梯与同温度对照。
- 扰动稳健性：对 $\mu_{\rm ex}$ 与对照模型做权重 int8 逐通道量化，以及 $\sigma=10^{-3}\|W\|_F/\sqrt{mn}$ 的高斯扰动，记录 NLL 的上升，用于检查外推是否推向尖锐一侧。

**成本：**

| 项目 | token |
| --- | --- |
| 两种优化器的基线运行 | 约 1.2B |
| 分叉：每个 checkpoint 每个种子约 10N 步等效（约 0.16B）× 2 种子 × 3 个 checkpoint × 2 种优化器 | 约 1.9B |
| 等 token 基线 | 约 1.2B |
| 合计 | 约 4–5B |

在本机 L4 上约 12–15 小时（按约 0.1M token/s 估算，未实测），不计入 Miyabi 预算；若在 GH200 上跑，约 4–6 GPU·h，在 P1 节点 100 GPU·h 之内。

**进入 P2 的门槛：**

1. 在至少一种优化器上，3 个 checkpoint 中至少 2 个通过 P0 第二步的机制检验。
2. 等 token 下，ZNE（$s=1$）的开发集 NLL 比最佳单温度平均和正系数分支合并都低至少 0.01 nat，且不比匹配线性冷却差 0.005 nat 以上。
3. 写清热偏移与离散化偏移各占多少。

若只有在开发集上调 $s$ 才有收益，记为“经验外推”，不归因于 Richardson 机制。

## 5. P2 与 P3

| 阶段 | 运行规模 | 必须完成的比较 | 升级/终止标准 |
| --- | --- | --- | --- |
| P2-A | 110M，WSD 至 2B token，3 种子；每作业 2–4 卡 | AdamW 与 MuonH 各自比较：ZNE（$s=1$）；匹配冷却（线性与 1−sqrt，冷却占 10%/20%）；WSM；TSA；正系数分支合并；EMA | 在至少一种优化器上，ZNE 以 ≥0.01 nat 胜过最强单温度平均，且不差于匹配冷却；否则止于 P1 的机制结论 |
| P2-B | 110M，“任意时刻评估”场景：每 0.25B token 产出一个可评估模型 | 每个评估点比较：嵌套 batch 版（N 步新数据 + 0.5N 步计算）、学习率减半版（3N）、短冷却分支、WSM | 达到相同 NLL 时，额外 token 节省 ≥20% |
| P3 | 350M × 7B token、1.3B × 26B token（或按用户给定预算）；3 种子；每作业最多 8 卡 | 只比较 P2 胜出的 ZNE 版本、最强冷却与最强合并；AdamW 与 MuonH 各一组 | time-to-target 改善 ≥5%，或冷却 token 节省 ≥20%；大模型沿用 P2 定下的 $s$ 与温度比，不重新搜索 |

粗估（未实测吞吐，可能偏差 2–3 倍）：P2 约 30–60 GPU·h，P3 约 400–1,000 GPU·h。按 constraints.md，P2 和 P3 都须由用户先批准并给定预算。

## 6. 必要消融、日志与反证

**必要消融：**

- 外推系数 $s\in\{0.5,1,2\}$；温度比 $c\in\{2,4\}$。
- 平均窗口占比 {25%, 50%, 75%}。
- 对齐方式：按连续时间对齐与按步数对齐。
- 温度旋钮：只改 $\eta$ 与只改 $B$。
- 外推范围：只外推单个参数组。
- MuonH：投影与不投影。
- 数据顺序：共同随机数（两支共享前缀）与完全独立。
- 公平性：先前一批的教训是有效步长差异会冒充机制，见 T-0025。因此每个外推臂都配一个“相同参数位移范数”的对照：把 $\mu_C$ 沿随机方向，或沿单轨迹方向，移动同样的距离。

**新增日志：**每层记录 `delta_mu_norm/mu_norm, cross_seed_cos, slope_T, three_point_residual, loss_along_line(s), bias_term, variance_term, cooldown_gap_recovered, window_loss_slope`。最后一项检查平均窗口内是否已近似平稳。

**明确反证：**

- $\Delta\mu$ 跨种子不可复现：不存在热膨胀向量。
- 幅度与 $T$ 不成线性（斜率出界）：偏移不是线性响应量，Richardson 不适用。
- 等 token 下 ZNE 输给正系数合并或更长的单支平均：收益只是方差降低。
- 机制成立但 110M 的 loss 收益不足 0.005 nat：停止训练有效主张。
- MuonH 上投影抹掉收益：单独报告，不把 AdamW 的结论外推到 Hyperball。

**第一轮即可交付的材料：**玩具中的偏移—温度曲线与偏差/方差判据；11M 网络的三点线性检验；42M 上的冷却收益分解表，包括单温度平均、正系数合并、ZNE 与冷却。

## 7. 相关研究与新颖性边界

1. [Temme, Bravyi, Gambetta, Error mitigation for short-depth quantum circuits（2017）](https://arxiv.org/abs/1612.02058)：零噪声外推的来源，物理类比，不是 LLM 证据。
2. [Dieuleveut, Durmus, Bach, Bridging the gap between constant step size SGD and Markov chains（2017/2020）](https://arxiv.org/abs/1707.06386)：常步长 SGD 的 $O(\gamma)$ 偏差与 $\gamma/2\gamma$ Richardson–Romberg 外推，凸情形。
3. [Bach, On the effectiveness of Richardson extrapolation in machine learning（2020）](https://arxiv.org/abs/2002.02835)：Sec. 1 把步长外推列为已有工作，本文改为在迭代数和正则参数上外推，没有深度网络实验。
4. [Emmanouilidis et al., Shuffling the data, stretching the step-size（ICLR 2026）](https://arxiv.org/abs/2604.10373)：随机重排与步长外推组合，结论限于结构化变分不等式和二次博弈。
5. [WSM（2025）](https://arxiv.org/abs/2507.17634)：用单条恒定 LR 轨迹的 checkpoint 凸组合替代衰减，Eq. 1 的权重非负。
6. [Terminal Shrinkage Averaging（2026）](https://arxiv.org/abs/2609.25482)：在最终迭代与近期平均之间插值，同样是单轨迹。
7. [Extra-Merge（2026）](https://arxiv.org/abs/2605.26484)：沿单轨迹合并点的切向外推，超出凸包，但不跨学习率。
8. [Trajectory Soup（2026）](https://arxiv.org/abs/2609.37169)：从同一 checkpoint 分出不同峰值 LR、batch 的分支再合并（App. D.3），系数非负（App. C.3，Eq. A26）。这是本方向最近的 LLM 邻居。
9. [ExPO（2024）](https://arxiv.org/abs/2404.16792)：对齐阶段的负系数权重外推，两端点来自同一学习率的同一条轨迹。
10. [Hyperball（2026）](https://arxiv.org/abs/2606.16899)：固定权重与更新的 Frobenius 范数；MuonH 是本方向必须比较的基线。
11. [Malladi et al., On the SDEs and scaling rules for adaptive gradient algorithms（2022）](https://arxiv.org/abs/2205.10287)：Adam 类的平方根缩放，用于定义“同温度”配对。
12. [Wen et al., River valley loss landscape（2024）](https://arxiv.org/abs/2410.05192)：WSD 稳定阶段与冷却的河谷解释。
13. [He, Huang, Yuan, Asymmetric valleys（2019）](https://arxiv.org/abs/1902.00744)：一维模型中平均解偏向平坦侧，偏差下界 $\propto\eta$（App. E）；CIFAR 上 SWA 解偏向平坦侧（Sec. 6.1）。没有跨学习率比较，也没有外推。
14. [Nitanda et al., Objective smoothing perspective（2023）](https://arxiv.org/abs/2302.09376)：平均 SGD 收敛到平滑目标的极小点（Sec. 2.2、Sec. 4）。
15. [Ajroldi, Orvieto, Geiping, When, where and why to average weights?（2025）](https://arxiv.org/abs/2502.06761)：平均不能完全替代退火（Sec. 1、Sec. 6）；GPT-2 124M 上两者差距随学习率下降而缩小（Sec. 7）。
16. [Sandler et al., Training trajectories and the curious role of the learning rate（2023）](https://arxiv.org/abs/2301.02312)：$\lambda$ 与 $\lambda/2$ 两支的比较（Sec. 4、Fig. 6），作者视二者等价，模型中平均无偏（App. A.2）。这是与本计划最接近的实验。
17. [Keslin & Wu, Strong Gaussian approximation of constant learning rate SGD（2026）](https://arxiv.org/abs/2610.14567)：$2\theta(\gamma)-\theta(2\gamma)$ 外推（Sec. 4.2）；独立噪声使极限协方差约放大 5 倍。限于强凸问题与合成实验，非凸问题列为未来工作。

另参见 [LAWA（2023）](https://arxiv.org/abs/2306.03241)：GPT-2 125M 在两档学习率下比较平均收益（Fig. 2），只用单轨迹均匀平均。

**候选贡献：**

- 在非凸 LLM 预训练中，测得或否定一个随噪声温度线性变化、跨种子可复现的平均权重偏移（热膨胀向量）。
- 检验跨温度分叉（学习率减半，或嵌套 batch 的共同随机数设计）的负系数外推，能否补足单温度平均与冷却之间的缺口。

跨步长的 Richardson 外推本身已有凸情形理论，平均解偏向平坦侧也已有一维证明，这两点都不作为贡献。尚未证明该方法比冷却更省算力。
