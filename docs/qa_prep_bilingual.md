# MCE5901 Group 12 汇报答辩高频 Q&A 应答清单（中英双语）

> **适用场景**：12 月 18 日课堂汇报（10 分钟报告 + **2 分钟问答**）。  
> **使用原则**：2 分钟问答通常只能回答 **2–3 个问题**，每题英文口头回答请严格控制在 **20–30 秒**（先给直接结论 → 再给 1 个核心物理/统计原因 → 最后用 1 个测试集 `run 0057` 的精准数字收尾）。

---

## 一、方法选择与模型设计（Model Choice & Architecture）

### Q1. Why did you use MLPs instead of 2D CNNs like ChannelNet or ReEsNet?
**中文问题**：文献里 ChannelNet、ReEsNet 都用二维卷积网络（CNN），你们为什么只用多层感知机（MLP）？

- **建议作答**：Speaker 3
- **English Spoken Answer (~25s)**:
  > "ChannelNet and ReEsNet treat a full 2D time–frequency resource grid as an image, leveraging correlation across both OFDM symbols and subcarriers. In our setup, we reconstruct a single snapshot at a time—just a short 1D vector of 4, 8, or 16 pilots—so 2D spatial/time convolutions do not directly apply. For such a compact vector input, an MLP is a natural, flexible universal approximator, and in the joint 32×16 setting we also tested a structured generative prior (GMM) specifically tailored to measured multi-antenna CSI."
- **中文要点与依据**：
  - ChannelNet / ReEsNet 针对的是**二维时频资源网格**（多 OFDM 符号 × 多子载波），像图像超分一样利用二维局部相关性；
  - 我们的主任务是**单快照（single-snapshot）**下的短一维向量（仅 4/8/16 个导频），不存在时间维图像结构，全连接 MLP 更匹配该输入形态；
  - 在需要更强结构先验的空频联合任务中，我们进一步引入了专门面向实测多天线信道的 **GMM 条件均值估计器**（Turan et al., 2022）。

---

### Q2. In the 64-subcarrier task, MLPs never beat LMMSE. Could that simply be because your network is too small or trained for only 15 epochs?
**中文问题**：64 子载波上 MLP 一次都没赢过 LMMSE，是不是因为你们网络太小（2×128）、或者只训练了 15 轮没收敛？

- **建议作答**：Speaker 3
- **English Spoken Answer (~25s)**:
  > "We cannot rule out every larger architecture theoretically, so we state our claim carefully for the tested models and budget. However, three pieces of evidence suggest capacity is not the bottleneck: first, a wider 3×256 network tested on validation actually performed worse at 30 dB (−1.92 and −1.14 dB); second, the residual MLP—which starts directly from LMMSE—drove its correction to nearly zero (< 0.005 dB difference); and third, the first two covariance eigenmodes already carry 99.99% of the block energy, leaving almost no nonlinear structure to exploit."
- **中文要点与依据**：
  - **严谨态度（避坑）**：不宣称“证明所有神经网络都无法更优”，只严格限定于已测模型与预算；
  - **三条证据**：① 验证集试过更宽的 `3×256` 网络，30 dB 下反而更差（16/8 导频分别为 −1.92 / −1.14 dB）；② 从 LMMSE 出发的残差 MLP 自动把修正量学到接近 0（差距 `< 0.005 dB`）；③ 训练协方差前 2 个特征值占了 **99.99%** 能量，频域近乎二维线性族，LMMSE 空间极小。

---

### Q3. Since 2 eigenmodes carry 99.99% of the energy, does that prove LMMSE is the theoretical optimum for all estimators?
**中文问题**：前 2 个特征值占了 99.99% 的能量，这是否从数学上证明了 LMMSE 是所有估计器（包括非线性）的理论上限？

- **建议作答**：Speaker 2
- **English Spoken Answer (~22s)**:
  > "No, mathematically LMMSE is only guaranteed to be optimal among linear estimators—or globally optimal if the channel and noise are jointly Gaussian. Even in a 1D non-Gaussian channel, a nonlinear conditional mean can beat LMMSE. So the 99.99% two-mode concentration is an empirical explanation for why LMMSE is so strong here, not a mathematical proof that nonlinear gains are impossible."
- **中文要点与依据**：
  - **经典理论区分**：LMMSE 仅在**线性估计器类**中最优，只有当信道与噪声联合高斯时才等于全局最优 MMSE；只要信道先验非高斯，即使是一维低秩信号，非线性条件均值 $\mathbb{E}[\mathbf{h}\mid\mathbf{y}]$ 理论上也能赢过 LMMSE；
  - 因此 99.99% 能量集中只提供“LMMSE 基线为何极强”的物理/统计解释，绝不夸大成“理论证明”。

---

## 二、数学建模与评估协议（Formulation & Protocol）

### Q4. How exactly does your LMMSE estimator relate to ridge regression, and why do you add diagonal loading $\rho$?
**中文问题**：你们说 LMMSE 等价于岭回归（Ridge Regression），具体是怎么对应的？对角加载 $\rho$ 起什么作用？

- **建议作答**：Speaker 2
- **English Spoken Answer (~25s)**:
  > "For centered training channels $\tilde{\mathbf{h}}_i = \mathbf{h}_i - \boldsymbol{\mu}$, minimizing the expected squared error of a linear map $\mathbf{W}$ over white pilot noise yields $\sum_i \|\tilde{\mathbf{h}}_i - \mathbf{W}\tilde{\mathbf{h}}_{\mathcal{P},i}\|^2 + |\mathcal{T}|\sigma^2\|\mathbf{W}\|_F^2$. That is literally ridge regression from clean pilots to the full channel, with noise variance $\sigma^2$ acting as the $L_2$ penalty. The extra diagonal loading $\rho \bar{p}$ adds slight shrinkage—tuned on validation—to stabilize matrix inversion when the empirical covariance is ill-conditioned at high SNR."
- **中文要点与依据**：
  - 中心化后，对噪声求期望得到目标函数 $\sum_i \|\tilde{\mathbf{h}}_i - \mathbf{W}\tilde{\mathbf{h}}_{\mathcal{P},i}\|^2 + |\mathcal{T}|\sigma^2\|\mathbf{W}\|_F^2$，精确对应岭回归，其中**噪声功率 $\sigma^2$ 就是正则系数**；
  - 额外的对角加载 $\rho\bar{p}$ 相当于增加微小收缩，防止高 SNR（$\sigma^2$ 极小）时样本协方差求逆数值不稳定或过拟合。

---

### Q5. You mentioned that per-snapshot power normalization leaked information and gave the MLP a 1–2 dB advantage. How does that leak work?
**中文问题**：为什么按每个快照自身的功率归一化会造成信息泄露，让 MLP 凭空多出 1–2 dB 优势？

- **建议作答**：Speaker 2
- **English Spoken Answer (~25s)**:
  > "In a real receiver, the true channel norm $\|\mathbf{h}\|$ is unknown before estimation. If you normalize every snapshot to unit power before adding noise, you implicitly hand the estimator a constant-norm prior: any sample with small noisy pilots still gets pulled toward unit norm. An MLP can easily learn that nonlinear radial constraint, whereas linear LMMSE cannot—creating a 1 to 2 dB artificial gain that vanishes once we switch to one global training scale."
- **中文要点与依据**：
  - 按自身真实功率归一化等价于强行把所有信道向量投影到单位球面上（$\|\mathbf{h}\|^2 = N$），把接收机本来不知道的**真实信道能量**泄露给了模型；
  - 非线性 MLP 能学到这种“球面约束”，而线性 LMMSE 学不到，于是产生了 **1–2 dB 的虚假增益**；改用训练集拟合的单一全局常数 $c$ 缩放后，假优势立刻消失。

---

### Q6. You screen out ~0.4% bad vectors using fourth-order differences on the full reference CSI. Can an online receiver do that?
**中文问题**：你们用完整参考 CSI 的四阶差分筛掉了约 0.4% 的纯噪声坏样本，但实际部署时接收机只有稀疏带噪导频，做不到这一步吧？

- **建议作答**：Speaker 1
- **English Spoken Answer (~25s)**:
  > "Correct—an online receiver cannot do this, and we explicitly do not claim it as a receiver capability. That step is offline reference-data quality cleaning: in DICHASUS, about 0.4% of recorded CSI vectors are pure sounder glitches that the provided SNR field fails to flag. Because the measured CSI serves as our ground truth, keeping corrupted reference vectors would distort NMSE for all methods equally. Our results strictly describe performance on the cleaned reference distribution."
- **中文要点与依据**：
  - **坦诚界定（避坑）**：明确承认这不是在线接收机能力，而是**离线参考数据清洗**；
  - 因为实测 CSI 在本实验中充当 **ground truth（真值参考）**，若不剔除采集仪器本身损坏的纯噪声样本（数据自带的 `snr` 字段查不出来），所有方法的评估真值都会被污染；
  - 训练集 / 验证集 / 测试集剔除率高度一致（`0.44% / 0.40% / 0.40%`），阈值固定且透明公开。

---

## 三、经典基线与 SNR 失配（Baselines & Robustness）

### Q7. Why is natural cubic-spline interpolation consistently 0.8–1.5 dB worse than simple linear interpolation at every SNR?
**中文问题**：三次样条插值阶数更高、更平滑，为什么在所有 SNR 下反而比最简单的线性插值差 0.8–1.5 dB？

- **建议作答**：Speaker 3 (or Speaker 2)
- **English Spoken Answer (~20s)**:
  > "Within a 3.1-MHz block, the measured channel is already extremely smooth—correlation across the full 64 subcarriers is about 0.97—so interpolation bias is negligible compared to pilot noise. Under white noise, the noise-amplification factor $\sum w_j^2$ of cubic-spline weights is larger than that of convex linear weights, causing splines to oscillate between noisy pilots and amplify noise by 0.8 to 1.5 dB."
- **中文要点与依据**：
  - 64 子载波块（3.1 MHz）两端相关系数高达 ~0.97，真实信道本身极平滑，**插值近似误差远小于导频噪声**；
  - 线性插值权重在 $[0,1]$ 内为凸组合（会衰减噪声方差），而三次样条为拟合曲率会产生负权重和大于 1 的权重，放大了加性白噪声（Runge/噪声放大效应），导致全程落后 0.8–1.5 dB。

---

### Q8. Why is the SNR-mismatch penalty so asymmetric—hurting much more when SNR is underestimated than overestimated?
**中文问题**：为什么 SNR 失配的损失这么不对称？假设 SNR 偏低 10 dB 损失 2.1–2.4 dB，而偏高 10 dB 只损失 0.7 dB？

- **建议作答**：Speaker 3
- **English Spoken Answer (~25s)**:
  > "It comes directly from the bias–variance trade-off in LMMSE. When the receiver underestimates SNR, it assumes excessive noise and applies overly heavy shrinkage, smoothing away true channel variations—creating a huge bias penalty of up to 17 to 20 dB at high true SNR. Conversely, overestimating SNR applies too little regularization, which merely lets slightly more noise pass through—bounded to at most about 3 dB even at 0 dB true SNR."
- **中文要点与依据**：
  - **偏差-方差权衡**：
    - **估低 SNR**（以为噪声很大）→ 过度正则化/过度收缩 → 把真实信道信号抹平（**高偏差**），在高真实 SNR（30 dB）下可暴跌 **16.8–20.0 dB**；
    - **估高 SNR**（以为很干净）→ 收缩不足 → 只是多放了一点噪声进来（**方差略增**），即使在 0 dB 极端情况最多也只多亏 **2.9–3.0 dB**。

---

### Q9. How can the blind MLP stay within 0.29 dB of matched LMMSE up to 20 dB without receiving the SNR as an input?
**中文问题**：盲 MLP（不给 SNR 输入）是怎么做到在 0–20 dB 范围内，几乎追平“知道真实 SNR”的 LMMSE 的？

- **建议作答**：Speaker 3
- **English Spoken Answer (~25s)**:
  > "Because the 64-subcarrier channel lies almost inside a 2-dimensional subspace, the noisy pilot vector itself carries a strong implicit signature of the noise level—namely, the energy orthogonal to those two dominant signal modes. Trained across uniform 0–30 dB noise, the blind MLP implicitly estimates the noise level from the pilot residuals and adapts its shrinkage automatically, staying within 0.29 dB of ideal LMMSE up to 20 dB."
- **中文要点与依据**：
  - 信号能量高度集中在 2 个主特征方向，**其余正交子空间里的能量几乎全来自导频噪声**；
  - 盲 MLP 在 0–30 dB 均匀噪声上训练后，能直接从带噪导频的“高频抖动/正交分量”里隐式感知噪声大小，并自适应调整平滑强度，从而在 0–20 dB 仅落后理想 LMMSE `≤ 0.29 dB`。

---

## 四、空频联合 GMM、计算复杂度与局限（Joint Setting, Cost & Limitations）

### Q10. In your 512-dimensional joint GMM, EM stopped after 2 iterations without changing the k-means partition, and $K=64$ hit the grid ceiling. Doesn't that weaken your GMM result?
**中文问题**：512 维联合 GMM 的 EM 只迭代了 2 轮就没改变 k-means 划分，且 7/8 行选中的 `K=64` 顶到了搜索上界，这会不会影响结论可靠性？

- **建议作答**：Speaker 4
- **English Spoken Answer (~28s)**:
  > "It actually makes our reported GMM gains conservative—essentially a lower bound. With 15,404 training snapshots in 512 complex dimensions, log-likelihoods become very sharp, so EM quickly locks onto the k-means Voronoi cells with one shrunk local covariance per cell. Even this simple piecewise-Gaussian prior already beats joint LMMSE in all 8 test settings by up to 5.85 dB. Exploring larger $K$ or structured Kronecker covariances to better use limited samples is a key direction for future work."
- **中文要点与依据**：
  - 512 维复空间里仅有 15,404 条联合训练样本，对数似然差异极大，EM 的软分配迅速退化为硬分配（等价于“k-means 分区 + 每类一个局部收缩协方差”）；
  - 正因为 `K=64` 顶到网格上界且没做结构化协方差降维，**当前高达 +5.85 dB 的增益应视为保守下界**，而不是过拟合假象；未来用 Kronecker 结构化协方差有望在减少参数的同时进一步提效。

---

### Q11. At 8×4 pilots, GMM beats joint LMMSE by 5.85 dB, yet its absolute NMSE is still −4.9 to −8.8 dB, and it costs 64× the MACs. Is that practically usable?
**中文问题**：8×4 导频下 GMM 虽然比 LMMSE 高了 5.85 dB，但绝对 NMSE 只有 −4.9 到 −8.8 dB，而且要 64 倍计算量和 840 万参数，这在工程上实用吗？

- **建议作答**：Speaker 4
- **English Spoken Answer (~28s)**:
  > "That is an exact limitation we highlight in our conclusion. Scientifically, 8×4 pilots prove that nonlinear spatial priors genuinely help when pilots leave the 32-antenna manifold underdetermined—whereas linear LMMSE stalls around −2 to −3 dB. Practically, −5 to −9 dB NMSE is still too rough for high-order QAM, and 0.76 ms with 8.4M parameters is heavy. For a real receiver, the takeaway is clear: use fast LMMSE in narrow blocks, and only invest in structured/compressed mixture priors when antenna pilots are severely constrained."
- **中文要点与依据**：
  - **科学价值 vs 工程边界分开讲（加分点）**：
    - 科学上，它清晰验证了“**非线性流形 + 导频欠定**”正是学习先验击败 LMMSE 的边界条件（联合 LMMSE 卡死在 `−1.97` 到 `−2.96 dB`，GMM 提升 `+2.95` 到 `+5.85 dB`）；
    - 工程上，我们诚实指出 `−4.9` 到 `−8.8 dB` 尚不足以支撑高阶 16-QAM，且 `K=64` 需 `763 µs`（61× 耗时）与 `8.39M` 参数，因此后续需要 Kronecker 压缩或低复杂度混合先验。

---

### Q12. All five runs come from one indoor room, and the test run covers the same area. Does run 0057 really test generalization?
**中文问题**：5 个 run 全都在同一个房间采集，测试集 run 0057 轨迹也覆盖同一区域，这能代表跨环境泛化吗？

- **建议作答**：Speaker 1 or Speaker 4
- **English Spoken Answer (~22s)**:
  > "No, we explicitly state it tests cross-run generalization within the same room, not cross-environment generalization. Splitting by complete robot runs prevents temporal leakage between adjacent snapshots, which is far stricter than random snapshot splitting, while keeping channel statistics matched as assumed by covariance-based LMMSE. Testing distribution shift in a second environment—such as DICHASUS dichasus-015x—is our top priority for future work."
- **中文要点与依据**：
  - **精准划界（避坑）**：按完整机器人轨迹（run）切分保证了**无相邻时间泄露的同环境跨 run 泛化**，但这**不等于跨房间/跨环境泛化**；
  - 换到新房间后，无论是依赖训练集协方差的 LMMSE 还是在当前房间训练的 MLP / GMM 都会面临分布偏移，因此报告和 PPT 都将“在第二个实测环境 `dichasus-015x` 上测试”列为首要 Future Work。

---

## 五、答辩现场 30 秒速查数字卡（Cheat Sheet）

| 关键维度 | 测试集 `run 0057` 精准数字（勿说错） |
|---|---|
| 数据规模 | 训练 0053–0055（507,853 条 64-sc / 15,404 联合）；验证 0056（偶 83,502 / 奇 82,871）；测试 0057（159,400 条 / 4,807 联合，仅评估 1 次） |
| 坏样本筛除率 | 训练 `0.44%` / 验证 `0.40%` / 测试 `0.40%`（联合样本测试集 `3.88%`） |
| 频域能量集中度 | 64-sc 块：前 1 个特征值 `99.5%`，前 2 个 `99.99%`；512 维联合：90%/99%/99.9% 分别需 `17 / 28 / 43` 维 |
| LMMSE vs 插值 | LMMSE 胜线性插值 `1.7–9.7 dB`（导频减半约损 `2.3–2.7 dB`）；三次样条劣于线性插值 `0.8–1.5 dB` |
| 64-sc MLP 结论 | 84 格点（4 变体 × 3 密度 × 7 SNR）中 **`0` 个优于 LMMSE**（35 更差，49 在 `±0.1 dB` 内）；普通 MLP 在 30 dB 差 `0.93–1.56 dB`，加权损失缩至 `0.33–0.57 dB`，残差差距 `< 0.005 dB` |
| SNR 失配 | LMMSE 估低 10 dB 损 `2.1–2.4 dB`（−30 dB 损 `16.8–20.0 dB`）；估高 10 dB 仅损 `0.7 dB`（+30 dB 损 `2.9–3.0 dB`）；盲 MLP 在 ≤20 dB 内距理想 LMMSE `≤ 0.29 dB` |
| 联合扩展 GMM | **8/8 胜联合 LMMSE**（32×4 胜 `+0.17` 到 `+2.08 dB`；8×4 胜 `+2.95` 到 `+5.85 dB`）；8/8 胜普通联合 MLP，7/8 胜联合残差 MLP（8×4 10 dB 为 `+0.05 [−0.03, +0.13] dB` 不确定） |
| 单核计算耗时 | 64-sc（8 导频）：线性 `0.29 µs` / LMMSE `0.57 µs` (2k MACs) / MLP `3.9 µs` (33k MACs)；联合（32×4）：Joint LMMSE `12.4 µs` (262k) / Joint Res-MLP `65.8 µs` (1.11M) / GMM K=64 `763 µs` (16.81M, `64×` MACs, `8.39M` 参数) |
