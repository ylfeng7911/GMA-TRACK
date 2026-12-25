# GMA-Track：面向动态视角无人机集群的全局运动感知多目标跟踪

**Global Motion-Aware Multi-Object Tracking（GMA-Track）｜MUAV 研究报告**

## 摘要

当云台跟随无人机集群转动时，几十个目标会在同一时刻偏离各自的运动预测。即使检测器找到了每一架无人机，按位置最近或预测框重叠最大分配身份，也可能把右侧目标的编号交给从左侧移来的目标。第一个问题是如何利用短时间内可信的个体运动，第二个问题是当这一先验失效时如何利用轨迹历史、候选之间的竞争和群体运动恢复关联。

本文从匀速卡尔曼滤波与预测框交并比出发，保留其可解释、无需训练的**运动预测分支**。为处理遮挡、重现及复杂候选竞争，在 C-TWiX 基础上构建**学习式关联分支**。针对镜头运动造成的共同偏移，设计全局运动令牌（GMT）和全局运动估计器（GME）。前者让候选对在特征空间共享上下文，后者在坐标空间估计并补偿共同平移。短期关联把两个分支对同一候选对的打分融合后统一分配，长期关联用独立网络处理剩余候选。

在 MUAV 原生 25 FPS 的 97 条评估序列上，使用 GQ-R50 时，GMA-Track 的 HOTA / AssA 为 **55.210 / 54.598**，使用 GQ-LIGHT 时为 **47.351 / 44.103**。在其中 64 条存在明显公共运动的序列上，分别为 **57.182 / 56.323** 和 **49.750 / 46.361**。两种检测器下，完整方法相对各自的 C-TWiX 基线均有更高的关联准确率。在公共运动子集上，相对 ARC-SORT + CMC 的 HOTA 差值随检测器由 GQ-R50 换为 GQ-LIGHT，从 +0.158 变为 −4.687 点。

**阅读指引。** 第 1–2 节说明研究动机与总体结构，第 3–6 节推导两个分支及公共运动建模，第 7–8 节给出样本、训练和评估协议，第 9 节是四张论文主表，第 10–11 节讨论证据边界与后续实验。附录 A 保留与设计选择相关的历史结果，附录 B 给出项目关键实现。

## 1. 从单目标运动预测到多目标关联

### 1.1 任务与假设

输入是按时间排列的检测集合 $D_t=\{(b_j^t,q_j^t)\}$，框为原图像素坐标 $(x_1,y_1,x_2,y_2)$，$q$ 是检测置信度。跟踪器只可使用当前及过去的信息。输出是带有序列内唯一 ID 的逐帧观测。ID 的数值可任意重命名，评价关注同一真实目标能否持续关联到同一条预测轨迹，以及该轨迹是否混入其他目标。

本研究聚焦两个困难。其一，多架无人机外观相似、尺度小、交叉或遮挡时容易短暂漏检。再次出现时，多条暂存轨迹可能同时指向同一检测。其二，为保持目标处于视场内，传感器可能转动。与单个目标的机动不同，镜头运动能在同一帧使大量目标的预测同时失准。后一问题是本文新增结构的主要针对对象。

在短时、小视场、平移占主导的近似下，将目标中心的图像位移写成

$$
c_{i,t}-c_{i,t-1}=g_t+u_{i,t}+\epsilon_{i,t}.
$$

$g_t$ 是目标群共享的表观位移，$u_{i,t}$ 是目标相对于该公共分量的运动，$\epsilon$ 包括定位噪声、视差和未建模的形变。画面向右移动时 $g_x>0$，方向按图像内容定义。仅凭检测框无法唯一分离相机运动与机群同步飞行。因此全文使用“公共运动”描述可观测现象，涉及镜头转动的物理解释需要背景或传感器信息佐证。

### 1.2 研究路线与贡献归属

1. **从运动预测出发。** 每条轨迹维护少量状态，利用匀速假设外推中心，再按预测框与检测框的 IoU 衡量空间一致性。状态、噪声和误差均有明确含义。计算开销随轨迹数和候选对数增长，适合高帧率下的小幅运动。端到端速度仍需实测。
2. **引入学习式关联。** 短时预测在急转、漏检和交叉时会失准，多个不重叠候选甚至都得到零 IoU。固定公式无法从数据学习怎样利用不同长度的历史和其他候选的相对关系。本文沿用 C-TWiX 的短期/长期级联、TWiX 的对内/对间编码和双向对比学习，保留轨迹管理逻辑。
3. **处理公共运动。** 即使网络能学习复杂运动，共同平移仍会同时改变大量候选的相对几何。GMT 为各候选对提供共享的信息交换位置；GME 直接估计二维位移，让短期学习模型和运动预测在同一补偿坐标系下比较目标。
4. **联合决策。** 在短期分配之前融合两种打分，随后用长期网络处理残余歧义。本文提出的运动分支设计重点是补偿坐标系中的个体状态维护、分数尺度对齐与融合位置。匀速 KF、IoU、匈牙利算法及 C-TWiX 原有结构均属于已有方法。

以上是方法推导顺序。实验中的 SORT 是独立对照，其状态和轨迹管理与本文实现有差异。四张主表中的 C-TWiX 则用于衡量在同一学习式跟踪框架上加入全部改进后的变化。

## 2. 总体结构与一次在线推理

~~~text
第 t 帧检测 D(t) + 存活轨迹历史（原图框、真实帧号、轨迹 ID）
                           │
       ┌───────────────────┴──────────────────────┐
       │ GME：上帧有观测的轨迹与当前检测投票      │
       │ 零候选 + 最多 3 个非零候选 → Soft 加权   │
       └───────────────────┬──────────────────────┘
                    累计公共位移 G(t)
                           │
          ┌────────────────┴───────────────────┐
          │                                    │
   运动预测分支                         学习式关联分支 · STA
   已补偿的历史中心状态                 历史逐时刻减 G(s)，当前减 G(t)
   KF-Medium 预测中心                   每对归一化 → 4→32 投影 + 时间编码
   沿用最近观测宽高                     Intra-Pair ×1 → 每对 CLS
   与补偿后的当前检测算 IoU             GMT + Inter-Pair ×2 → 去 GMT
   2 IoU − 1                            残差 → Linear → Tanh
          │                                    │
          └─────────── 0.5 × 各自分数 ──────────┘
                           │
              STA 匈牙利分配 → 分数 > −0.4
                    │                 │
                 已匹配         余下轨迹和检测（原图框）
                    │                 ↓
                    │       学习式关联分支 · LTA
                    │       Intra-Pair ×4 → 每对 CLS
                    │       GMT + Inter-Pair ×4 → 去 GMT
                    │       残差 → Linear → Tanh
                    │       匈牙利分配 → 分数 > −0.2
                    └─────────────────┬─────────────┘
                              写回原图观测、管理 ID
                          用当帧已匹配及新生观测校正 KF
~~~

**两个分支与两个阶段是不同维度。** 分支区分相似度的来源，阶段规定匹配的先后次序。STA 和 LTA 都属于学习式关联分支。只有 STA 与运动预测分支并行提供分数。GME 随 STA 训练，在线时共享的是累计位移；GMT 在两套网络中各有独立参数。LTA 不再融合 KF，也不减去 GME 位移。

实际执行先预测 KF 状态，再计算当前公共位移。两步没有当前观测更新依赖。得到 $G_t$ 后才能将当前检测与预测框放在同一坐标系比较。图中按信息依赖分组，匹配结果只用于本帧校正和下一帧的预测，避免用待匹配检测提前校正其自身预测。

## 3. 运动预测分支：从模型驱动的关联出发

### 3.1 状态、测量与噪声

第一个观测建立轨迹，在水平和垂直方向独立维护位置与速度。以横轴为例，$s_t=[x_t,v_t]^\top$，位置单位为像素，速度为像素/帧。两轴共享二阶协方差。每个原始帧推进一步，模型为

$$
F=\begin{bmatrix}1&1\\0&1\end{bmatrix},\quad H=[1\ \ 0],\quad
Q=\sigma_a^2\begin{bmatrix}1/4&1/2\\1/2&1\end{bmatrix},\quad R=\sigma_z^2.
$$

KF-Medium 取 $\sigma_a=0.2$、$\sigma_z=0.5$、初始速度标准差 $\sigma_{v0}=1.0$。初始速度为零，初始协方差为 $\operatorname{diag}(R,\sigma_{v0}^2)$。这些值对应当前帧步长下的经验噪声尺度。改变采样频率时应重新检查过程噪声和时间步长。

$$
s^-_t=Fs_{t-1},\quad P^-_t=FP_{t-1}F^\top+Q,\quad
K_t=P^-_tH^\top(HP^-_tH^\top+R)^{-1}.
$$

基础方案可直接测量中心位置。在完整模型中，观测 $z_t=c_t-G_t$ 使用补偿后的中心。仅在轨迹本帧确有观测时执行 $s_t=s^-_t+K_t(z_t-Hs^-_t)$。协方差采用 Joseph 形式更新。短时失配继续预测，不拿预测框充当真实观测；轨迹删除时同步清除其滤波状态。

### 3.2 如何生成空间相似度矩阵

用预测中心加减最近一次实际观测的半宽、半高，得到本帧预测框。平移不改变框大小。每条轨迹与每个检测框计算交并比，输出 $N_P\times N_F$ 矩阵。项目使用包含端点的像素框约定，宽度为 $x_2-x_1+1$，高度同理。IoU 计算与 MOT 输出须保持这一约定。

原版 SORT 的七维状态包含中心、面积、宽高比及中心和面积的变化率。本文等效四维状态仅预测中心及速度，避免从相邻小框的宽高波动中再估计面积变化率。是否优于七维状态仍需独立对照。SORT 还包含自己的轨迹确认与输出规则，本文沿用 C-TWiX 的生命周期。

### 3.3 一个固定相似度失效的例子

设 A、B 的框宽均为 10 像素，上一帧横坐标为 100、115，均以每帧 2 像素向右运动。镜头转动引起额外 15 像素右移，本帧检测位于 117、132。直接外推得到 102、117。B 的预测与 A 的检测重合，而两条轨迹与各自正确检测的 IoU 均为零。若 GME 正确估计 15 像素，将检测移回 102、117，就可恢复合理对应。

该例只说明坐标补偿的几何作用。实际 GME 至少要求三条上帧有效轨迹，例中只列出群体中的两架。即使全局位移准确，交叉、机动和漏检仍可能造成歧义，这正是引入学习式关联的动机。

## 4. 学习式关联分支：从候选对到级联匹配

### 4.1 C-TWiX 提供的关联框架

TWiX 负责预测两组轨迹片段之间的相似度。C-TWiX 将两个参数独立的 TWiX 网络组织为在线级联跟踪器。当前应用的未来端只有当前帧检测，无需读取下一帧。输入包含几何和时间信息，不提取无人机外观特征，不把检测置信度直接拼入 TWiX 坐标嵌入。

- **STA，短期关联。** 所有仍存活的轨迹都参与，包括上一帧没有更新但尚未超时的轨迹。每条最多取最近 20 次有效观测，保留观测的真实帧号。当前检测进入候选集合。完整方法在该阶段融合两个分支。
- **LTA，长期关联。** 只接收 STA 未接受的轨迹和检测，使用最近 40 次有效观测与当前单帧检测重新打分。可尝试接回短时遮挡或漏检的轨迹。LTA 没有访问未来轨迹，也无法恢复已被删除的 ID。若 STA 已错误接受某对，LTA 没有撤销该分配的机会。

### 4.2 对内编码与对间竞争

设有 $N_P$ 条轨迹、$N_F$ 个检测，$K=N_PN_F$。历史坐标为 $[W_P,N_P,4]$，当前框为 $[1,N_F,4]$，帧号张量最后一维为 1。对第 $i$ 条历史依次配上全部 $j$ 检测，展平序号为 $iN_F+j$（从零计）。

1. **候选对独立归一化。** 对同一候选对全部有效框取最小左上角和最大右下角，在这个外接矩形内把横纵坐标分别线性映射到 $[-1,1]$。它保留对内的相对变化，同时削弱绝对位置和尺度信息。GME 的全图归一化在此前进行，两者不可互换。
2. **几何嵌入与时间。** 线性层将 4 维框映射到 32 维。以当前检测帧为时间零点，用真实帧差除以 FPS 转为秒，再叠加正弦和余弦时间编码。缺失观测用 NaN 标识，注意力通过掩码屏蔽。连续存储的两次观测即使相隔多帧，也不会被错误编码为相邻帧。
3. **Intra-Pair。** 每对添加一个共享初始 CLS，形成 $[W_P+2,K,32]$。每对独立沿时间轴编码，提取第一个位置得到 $[K,32]$。STA 在线长度为 22，LTA 为 42。此时 K 是并行候选对数。
4. **Inter-Pair。** 将 CLS 重排成 $[K,1,32]$，使 K 成为注意力序列长度。以 A、B 争夺检测 D 为例，(A,D) 可读取 (B,D) 以及其他组合的信息。编码器允许比较与竞争，不保证一对一约束；最终约束由匈牙利算法执行。
5. **相似度头。** 对间编码输出与对内 CLS 相加，经线性层 $32\to1$ 和 Tanh 恢复 $[N_P,N_F]$。分数落在 $[-1,1]$，没有按行归一化为概率。负阈值表示网络相似度的接受界限。

两套网络均使用隐藏维度 32、16 个注意力头、前馈层宽度 32、dropout 0.1。原始 STA 为 1 层对内、1 层对间；加入 GMT 后为 1 层对内、2 层对间。LTA 保持 4 层对内和 4 层对间。对间全注意力的分数矩阵随 $K^2$ 增长，目标密度对开销的影响可能远大于参数量所显示的差异。

## 5. 视角移动下的两种公共运动建模

### 5.1 GMT：在候选对之间传递场景信息

原有 Inter-Pair 已允许候选对直接通信。给它增加 GMT 的研究假设是：在大量真、假组合并存时，让每对都能访问同一个可更新的场景摘要，有助于判断局部异常是否符合群体趋势。它不要求预先选出真实对应，也没有绑定一个二维运动回归目标。

记 $H\in\mathbb R^{K\times1\times32}$ 为各候选对 CLS，令 $g_0$ 为本网络共享的可学习向量，形状为 $[1,1,32]$，以均值 0、标准差 0.02 的正态分布初始化。每次调用从同一参数开始，不把上一次的输出带到下一帧。计算为

$$
Z^0=[g_0;H],\qquad Z^\ell=E_\ell(Z^{\ell-1}),\qquad
H^\star=H+Z^L_{1:}.
$$

这里用从零开始的下标，第 0 行对应 GMT。对候选对保持原顺序，最后移除场景行，只有 K 个候选对进入相似度预测。若有 3 条轨迹和 4 个检测，序列长度从 12 变为 13，移除 GMT 后仍得到 $3\times4$ 矩阵。

**为什么短期对间编码需要至少两层？** 同一层的注意力同时读取上一层输入。第一层中，GMT 可读取本帧所有候选对，候选对读取的则是初始令牌；第二层才可以读取已吸收本帧信息的 GMT。候选对之间的直接交互仍然存在。该机制提供了信息通道，不能仅凭结构推断令牌必然编码了真实相机速度。通过同深度无 GMT 对照和令牌干预才能检验这一解释。

### 5.2 GME：在未知对应关系时估计公共位移

GMT 在特征空间起作用，无法直接给 KF 提供像素补偿量。GME 需要回答一个先于关联的问题：在不知道哪个检测属于哪条轨迹时，能否从许多可能的位移中找出得到多个目标支持的公共分量？

**示例。** 假设三个历史中心的横坐标为 100、190、330，当前为 108、199、337，纵坐标变化很小。九种组合中，三个候选位移约为 +8、+9、+7 像素，其余位移分散。即使不提供 ID，也能观察到 +8 附近的支持。实际实现先剔除远超搜索范围的组合，再按可学习权重累积证据。规则编队会产生多个峰，同步飞行也会形成强峰，所以不能直接把最高票视为相机真值。

#### 5.2.1 输入与投票网络

在时刻 $t$，对每条存活轨迹按帧号查找 $t-1,t-2,t-10,t-30$ 的观测。只允许 $t-1$ 确有观测的轨迹参与投票，避免将多帧失配误解释为单帧位移。这个限制只作用于 GME，STA 仍使用所有存活轨迹。令可用轨迹数为 $M$，当前检测数为 $N$。中心与宽高分别按图像宽高归一化。

- **历史编码器。** 最近一次中心与尺寸 4 维，加上三段二维速度 6 维与三段有效标志 3 维，共 13 维。速度按两次真实帧号差折算为每帧位移，缺失段填零并置为无效。经 Linear(13,64)、ReLU、Linear(64,64) 得到 $[M,64]$。
- **检测编码器。** 每个当前检测的归一化中心与尺寸共 4 维，经 4→64→64 两层线性映射，中间使用 ReLU，得到 $[N,64]$。
- **候选权重。** 两种 64 维表示与二维位移 $\delta_{ij}=c_{j,t}-c_{i,t-1}$ 拼为 $[M,N,130]$。经 130→64→1、ReLU 和输出 Sigmoid 得到每对的非负支持权重。该权重服务于位移估计，与最终身份相似度是两种不同的量。

仅保留 $\|\delta_{ij}\|_\infty\le r$ 的候选。对每一行，将有效权重除以该行总和与 1 的较大者，因此每条轨迹贡献的总票数至多为 1，弱证据不会被强行放大。若有效历史轨迹少于 3 条、无检测或没有范围内的组合，该步输出零增量，累计量保持原值。这个回退动作不代表已证实相机静止。

#### 5.2.2 从离散票箱到连续候选

令带宽 $b=0.0026682285$，半径 $r=0.0331352743$。这两个量都在归一化图像空间中定义。以 640×512 图像为例，一个箱宽约对应横向 1.71、纵向 1.37 像素，搜索上限约为横向 21.21、纵向 16.96 像素。快速运动超出半径时，正确候选可能在评分之前就已丢失。

1. 计算二维整数箱号 $\operatorname{round}(\delta_{ij}/b)$，把同箱权重求和形成稀疏直方图。原始最高峰附近的连续均值记为 $g_{\rm raw}$，用于辅助回归。
2. 固定第一个候选为精确零向量。非零峰须离原点超过 $b$，每选出一个峰，抑制其 $2b$ 邻域，最多保留三个非零峰。
3. 对峰中心 $p_k$，将范围内权重乘以高斯核 $\exp(-\|\delta_{ij}-p_k\|^2/(2b^2))$，截断在 $3b$ 之内。对原始连续位移做加权平均，得到 $\hat g_k$。细化后模长不超过 $b$ 的非零候选被屏蔽。最终输出具有亚箱精度。
4. 零候选即使附近没有投票也始终有效。它让网络在有效运动证据不足、静态背景或多峰冲突时选择不补偿。它与“低于某像素阈值就硬置零”具有不同的决策机制。

#### 5.2.3 C1 评分头与 Soft 融合

每个候选都使用 21 维描述，包括 8 维局部特征和 13 维共享特征。局部信息为候选横纵位移、模长、局部质量占比、逐轨迹最大支持的平均值、位移残差方差量、支持轨迹比例和零候选标记。共享信息包括原始回归向量与模长、前两非零峰高度、零峰支持度、峰间差异、首峰与零峰的质量差、投票熵、首峰逐轨迹支持度、轨迹数、检测数及其比值。

先在训练锚点中抽取 512 个样本，对有效候选估计各维均值和标准差。评分头共享参数，依次使用 21→64、LayerNorm、SiLU、64→32、SiLU、32→1。得到四个标量分数后，将无效位置设为负无穷，使用温度 1 的 Softmax：

$$
\pi_k=\frac{\exp a_k}{\sum_{\ell\in\mathcal V}\exp a_\ell},
\qquad \hat g_t=\sum_{k\in\mathcal V}\pi_k\hat g_k,\quad \hat g_0=(0,0).
$$

Soft 选择允许近似同样可信的候选共同影响输出，也可能在两个远离的峰之间生成支持度很低的平均位移。这是后续需要可视化的失效模式。

### 5.3 累计补偿与共享坐标系

设图像大小为 $W,H$，$G_1=(0,0)$。归一化预测先逐轴恢复为像素，再沿时间累加：

$$
G_t=G_{t-1}+(W\hat g_{x,t},H\hat g_{y,t}),\qquad
\tilde b_{i,s}=b_{i,s}-(G_{x,s},G_{y,s},G_{x,s},G_{y,s}).
$$

历史框使用自己所在帧的累计量，当前框使用当前累计量。若两个框同时减去同一常数，它们的位移差保持不变，无法实现补偿。例如第 100、101、102 帧公共增量依次按起点 0、+4、+6 计，累计量为 0、4、10；中心 100、106、114 变为 100、102、104，即每帧个体位移 2 像素。

训练时从样本最早有效历史位置开始累加，每一个原生时间步都运行 GME，包括没有被稀疏历史选中的中间帧。在线时从序列起点累加。局部起点差异对应给窗口内所有框加同一常量，对成对坐标归一化没有影响。补偿框允许超出原图边界，避免改变几何；保存的观测、给下一次 GME 的历史以及 LTA 都保留原图坐标。

## 6. 双分支决策与轨迹生命周期

### 6.1 先融合分数，再统一分配

运动预测与学习式打分必须使用相同轨迹和检测排序。将 IoU 映射至 Tanh 的值域，按固定权重融合：

$$
S_{\rm mot}=2\,\mathrm{IoU}-1,\qquad
S_{\rm STA}=0.5S_{\rm learn}+0.5S_{\rm mot},\qquad C=1-S_{\rm STA}.
$$

映射统一了值域，两项仍没有经过概率校准。若学习分数为 0.8、IoU 为 0.7，则融合分数为 0.6。若 IoU 为 0，则需学习分数严格大于 0.2 才能越过 STA 的 −0.4 阈值。由此可见零重叠没有被硬性禁止；同时，对于学习分数不高的真实对应，较差的预测仍可能导致拒配。

匈牙利算法先最小化总代价，再保留分数严格超过阈值的分配。先做全局一对一分配再删低分对，与预先屏蔽所有低分边的结果可能不同。两分支各自不输出独立 ID，也不对两个匹配列表投票。

### 6.2 在线状态更新

1. 首帧对通过输入过滤的所有检测初始化 ID。后续帧先对存活轨迹做 KF 预测，未观测到的轨迹也推进一步。
2. GME 使用原图历史和当前检测估计公共运动，更新缓存。STA 在补偿坐标中编码历史和当前框，并融合 KF 分数，接受阈值为 −0.4。
3. STA 剩余集合交给独立的 GMT-LTA，在原图坐标中重新计算分数、重新分配，接受阈值为 −0.2。没有候选时跳过相关网络计算。
4. 两阶段成功匹配都写回对应检测的原图框与分数，沿用原 ID。对最后仍未匹配的轨迹先检查失配时长是否已大于 1.6 秒，超过则移出存活集合，否则增加 1/25 秒。由于检查在累加之前，边界行为不能简单改写为“第 40 帧必删除”。
5. 对余下检测，仅当分数严格大于 0.7 才创建新 ID。跟踪输入分数门限 0.3，最小面积为 0。没有检测的帧照常推进时间。更新存活轨迹集合后，用本帧实际观测减去累计位移，校正或初始化对应 KF。
6. 每帧输出来自已记录的真实观测。等待重关联期间，内部预测状态不会直接写成检测结果。MOT 文件每行依次写入“帧号、ID、左上角 x、左上角 y、宽、高、置信度、−1、−1、−1”。每条序列单独清空状态。

**计算与适用边界。** $N_P$ 个独立小型 KF 的预测为线性开销，成对 IoU 为 $O(N_PN_F)$，GME 的候选几何也由两两组合产生。完整模型还包含两级注意力、候选生成和分配。不能将 KF 的轻量特性外推为整套系统实时，也不能把不读取原始图像理解为检测器无需图像。推理时 GMA-Track 的关联部分只读框、分数和轨迹；图像 CMC 对照额外访问视频帧。

## 7. 训练数据与优化方法

### 7.1 训练输入分两路组织

**关联监督。** 以视频为单位建立“帧号 × 序列内 GT 身份 × 4”的原图框数组，缺失位置保留 NaN。一个样本索引包含序列、历史结束帧 $e$ 和未来帧 $t$。GT 身份只决定哪些观测归入同一历史以及标签矩阵。网络不读取身份数值。训练不依赖在线匹配先产生一条正确轨迹。

**运动输入。** 在训练和验证各自的序列上，用 GQ-R50 检测和官方 DanceTrack 模型进行一次固定在线回放，记录真实写入轨迹的框及其预测 ID。对每次转移，GME 读取回放历史与该帧检测。回放中的漏检、误检和串轨都会影响投票。关联主任务仍使用 GT 构造的正负对；两路只需按序列和真实帧号同步，无须令回放 ID 等于 GT ID。在线测试取消固定回放，GME 读取当前跟踪器自己维护的轨迹。

这一区分关系到检测器迁移。GQ-LIGHT 对比复用同一套跟踪权重，GME 训练输入仍来自 GQ-R50。实验检验固定跟踪器对检测分布变化的响应，没有比较分别针对两种检测器重新适配后的上限。

### 7.2 从完整视频生成训练样本

以 25 FPS、1.6 秒名义窗口为例，共覆盖 40 帧。为控制对内序列长度，历史相对结束帧回看 0、1、2、4、9、19、29、39 帧。先在这八个位置中找出至少出现一次的 ID，再取每个 ID 在这些位置的实际框。缺失位置不会用最近框填充。开始阶段超出视频左边界的位置同样屏蔽。

- STA 取 $t=e+1$。从当前帧回看时对应 1、2、3、5、10、20、30、40 帧。
- LTA 对每个结束帧取一个间隔。按序列编号加 46 设置随机种子，将 1 至 40 打乱，逐个取出，用尽后重排。$t=e+g$，中间有 $g-1$ 个帧位置。越过末帧则跳过。训练候选来自历史时窗，不先用 STA 过滤，也不要求目标在中间全部缺失。
- 未来端取 $t$ 时刻所有有效 GT 框。同行历史与同列未来身份相同为 1，不同为 0。至少一个正对且候选对总数大于 1，才保留为样本。没有在任一采样位置出现的目标无法进入历史集合，即使它曾在窗口的其他帧出现。

**完整示例。** 设 $e=100$，索引依次是 100、99、98、96、91、81、71、61。A 全程可见，B 只在 81、91、96 可见且在 115 重现，C 从 98 开始可见并在 101 后离场，D 从 101 加入并持续，E 只在 85 至 89 出现。用 1 表示有框，点表示掩码：

~~~text
帧号      100  99  98  96  91  81  71  61
A          1   1   1   1   1   1   1   1
B          .   .   .   1   1   1   .   .
C          1   1   1   .   .   .   .   .
D、E       无有效采样位置，不构成历史行

STA，t=101                 LTA，假设抽到 g=15，t=115
           A   C   D                 A   B   D
A          1   0   0       A         1   0   0
B          0   0   0       B         0   1   0
C          0   1   0       C         0   0   0
~~~

B 在 STA 中只有负对，到了 LTA 示例可以构成正对。D 的整列为零，表示没有该历史身份。该标签不迫使每条轨迹都必须匹配。对第 101 帧的 GME，投票输入来自回放轨迹在 100、99、91、71 帧的记录；要把整个 STA 样本变换到相对坐标，还要逐步计算从最早有效帧到 101 的全部公共增量。

### 7.3 公共运动监督与可靠性

从相邻帧同一 GT ID 的框中心计算位移，只使用两帧都出现的目标。按宽高归一化后逐轴取中位数作为代理向量 $v$，以各位移与 $v$ 的欧氏距离中位数衡量离散度。可靠性标志沿用第 8 节的像素统计。仅用训练集可靠且未被标为明显运动的转移确定离散度分位数，取 P75 为带宽，P95 为离散上限。具体联合训练配置使用以下判据：

- 不可靠或共享目标少于 3 个，记 uncertain。
- 可靠且 $\|v\|_2\le0.0045$，记 normal，辅助目标为零。
- 超出上述幅度且离散度不超过 0.00309399，记 large，目标为 $v$；其余为 uncertain。

训练集 78,110 次转移中 normal / large / uncertain 分别有 68,945 / 6,435 / 2,730 次；验证集为 63,384 / 6,576 / 3,561 次。监督阈值在训练时定义标签，不在推理时把小位移硬截为零。训练标签 large 与报告中用于划分视频的明显运动事件使用不同判据，两者的计数不能互换。

### 7.4 损失与梯度路径

对于每个正对 $(i,j)$，行方向负样本为与轨迹 $i$ 不相符的当前检测，列方向负样本为与检测 $j$ 不相符的其他历史轨迹。以行方向为例：

$$
\ell_{ij}^{\rightarrow}=\log\left(1+B\cdot
\frac{1}{|\mathcal N_i|}\sum_{k\in\mathcal N_i}
\exp\left(\frac{S_{ik}-S_{ij}}{\tau}\right)\right).
$$

列方向交换行列计算。每个方向只平均存在负对的正对，再将两方向相加。温度 $\tau=0.1$，对比系数 $B=1024$，它不表示训练 batch size。预测矩阵中的行与列竞争均受到约束。

STA 的联合目标为

$$
\mathcal L_{\rm STA}=\mathcal L_{\rm BidC}+\mathcal L_{\rm reg}+\mathcal L_{\rm C1}.
$$

- 回归项用 Smooth L1 监督原始峰的连续位移，转折参数为带宽 $b$。仅在可投票且监督可靠时计算，large 样本乘 2。回归对象与 Soft 混合后的最终位移不同。
- 候选交叉熵对 normal 指定第 0 个候选，对 large 选择最近的有效非零候选，仅在误差小于 $2b$ 时监督。若正确运动未进入候选集，不强迫评分器选择错误峰。各辅助项分别对本窗口有效项求均值，无有效项时返回零。
- uncertain 跳过该步两种辅助监督，仍可参与坐标累计和样本关联。GMT 没有单独的位移回归头，LTA 仅以 BidC 训练。

**可微边界。** 分箱、硬峰选择、邻域抑制、候选描述和标签选择都不反传。前向固定离散峰中心，反向保留局部加权均值对投票权重的梯度；评分头通过 Soft 权重影响补偿坐标。由此 BidC 可以沿“相似度 → 相对框 → 累计位移 → 候选权重与连续候选”更新评分头和投票网络。梯度不跨越离散拓扑变化、固定回放、匈牙利分配或 KF。论文中的联合训练范围应限定为 STA 内部的学习模块。

### 7.5 初始化、训练预算与训练推理差异

官方 DanceTrack STA 的兼容权重全部复用，新初始化 GMT 与第二层 Inter-Pair；LTA 加入 GMT，保留原有四层结构。GME 和 C1 从新初始化的参数开始。关联网络没有冻结。固定随机种子 46，验证抽样种子 47，Adam 优化，梯度范数上限 5。

训练集中可用 STA / LTA 锚点分别为 77,947 / 75,921，验证集分别为 73,349 / 71,454。两支分别训练 20 轮，每轮从连续打乱的索引流取 10,268 / 7,700 个训练样本，验证各固定抽取 2,000 个样本。这里一轮只代表固定预算。STA 关联参数学习率为 $10^{-5}$，投票和评分头均为 $10^{-4}$，LTA 为 $10^{-4}$。按各自验证关联损失最低选 best。GMA-Track 采用 STA 第 18 轮和 LTA 第 19 轮，微调 C-TWiX 对照两者均为第 12 轮。

训练的八个稀疏位置覆盖长短不同时间尺度。推理的 STA/LTA 使用最近 20/40 次有效观测，连续可见时相对当前帧最远约 0.8/1.6 秒，漏检可使时间跨度更长。GME 的四个位置则始终按真实帧号精确查找。训练与推理均使用 25 FPS，但历史取法、候选质量和序列长度有差异。最终方案 A 仅推理时启用 KF，不将融合后的矩阵用于训练损失。

## 8. MUAV 数据集与实验协议

### 8.1 划分、图像及检测输入

本报告主实验全部在 MultiUAV（MUAV）上完成。按完整视频编号划分，偶数训练 103 条、78,213 帧，奇数验证 97 条、73,618 帧，共 200 条、151,831 帧。每条序列从第 1 帧开始，帧间隔 0.04 秒。无检测帧也推进时间。文中“测试全集”沿用项目名称，实际使用验证划分，且验证样本用于选 best、比较推理配置，不能据此宣称独立盲测。

两套检测器均使用对应 MUAV 训练权重。将图像转为 RGB，缩放至 640×640 后转为张量，检测后处理按原始宽高恢复像素框。使用类别 1、分数门限 0.3，裁到图像范围并剔除退化框。框输入按帧保存，ID 槽固定为 0。GT 仅用于监督、离线划分与计分。主表中的 C-TWiX（GT）指训练样本来自 GT 框和身份，推理使用该表对应的检测器。

- **GQ-R50** 使用 MUAV 实验 20261015_201606 的 best 权重。原第 10、20、30……帧沿用同一检测器的已有结果，其余帧补齐，最终共 1,658,391 个候选框。
- **GQ-LIGHT** 使用 MUAV 的 light_vfl15_20261218_121343 实验 best 权重，完整导出 1,853,705 个候选框。相对 R50 增加 195,314 个，约 11.78%。相同置信度数值不保证两个检测器处于相同精确率或召回率工作点。

每种检测器内部，12 个配置共用其检测文件。SORT 采用 max_age=10、min_hits=3、IoU 门限 0.3；ByteTrack 高分阈值 0.5、缓存 30、匹配阈值 0.8，输入已统一截到 0.3。ARC-SORT 采用 sportsmot 预设，CMC 版本开启图像补偿。C-BIoU 使用 Roboflow 实现，Hybrid-SORT 关闭 ReID，SparseTrack 关闭 GMC。对比回答固定检测缓存与既定配置下的系统表现，未对每种方法独立搜索最优检测门限。

### 8.2 公共运动子集如何产生

在原生帧率下，按原始有效标注的跨帧同 ID 中心差计算像素向量 $d_i$，新生和消失的目标不进入这一次统计。取各分量中位数 $m$，速度为 $s=\|m\|_2$，方向一致性为 $\|\sum_i d_i\|_2/\sum_i\|d_i\|_2$。无有效方向不计为明显运动。共享 ID 至少为 3，且残差模长中位数不超过 $\max(2,0.5s)$ 像素，才记为可靠。对各序列单独计算可靠速度均值 $\bar s$，要求 $s>\max(1,2\bar s)$ 且方向一致性至少 0.9。连续满足条件的转移合并为一个事件。

训练集有 80 条序列出现明显公共运动，包含 5,251 次明显转移、400 个事件。验证集 73,521 次相邻转移中，71,210 次可靠，4,473 次明显，合并为 313 个事件。64 条序列至少包含一个事件，占 97 条的 **65.98%**。它们的全部 48,507 帧、1,006,626 个评估 GT 框构成子集。其余 33 条共有 25,111 帧、500,167 个 GT 框。全集共 1,506,793 个 GT 框，平均每帧约 20.47 个。两组不能按序列数直接加权还原全集 HOTA。

验证集可靠转移的公共位移 P50/P75/P90/P95/P99 分别为 0.45、1.23、3.13、4.29、13.46 像素；明显运动转移为 4.25、5.36、15.15、15.97、17.57 像素。事件长度中位数 10 帧、P90 为 32 帧，约 0.40 秒和 1.28 秒。这解释了为什么高帧率时要同时保留小步运动预测和跨多帧的累计补偿。**子集指标涵盖事件前后及平稳时段**，不能直接解释为镜头移动瞬间的性能。

### 8.3 计分方式

使用 TrackEval 分序列计算后按指标自身规则合并。GT 与预测 ID 只在各自序列内解释。对平面框按 xywh 计算 IoU。预测 ID 17 可持续对应 GT 82，两者数值不同不会自动产生错误。

- **HOTA、DetA、AssA。** 对每个定位阈值分别匹配，DetA 为 TP/(TP+FP+FN)。对匹配到的 GT 轨迹与预测轨迹，令共同正确匹配次数为 TPA，GT 其余观测为 FNA，预测轨迹其余观测为 FPA。关联分数为 TPA/(TPA+FNA+FPA)，按匹配观测平均得到 AssA。例如 GT 有 10 帧、预测有 8 帧、共同匹配 6 帧，该对为 6/(6+4+2)=0.5。对每个阈值计算两项几何平均，再在 0.05 到 0.95、步长 0.05 的 19 个阈值上平均。不能直接以表中 DetA、AssA 两列的几何平均代替 HOTA。
- **IDF1。** 在序列级寻找预测和 GT 身份的一对一映射，计算 $2IDTP/(2IDTP+IDFP+IDFN)$。它反映正确身份覆盖了多少观测，能体现持续错误的影响。
- **MOTA、IDSW、FP、FN。** 使用 CLEAR 的匹配规则和 0.5 定位阈值。MOTA 为 $1-(FN+FP+IDSW)/N_{\rm GT}$。IDSW 记录同一 GT 相对上一次有效匹配的预测身份改变。匹配成功的框仍可能发生 IDSW。FP 和 FN 统计最终输出与 GT 的未匹配项，不是检测器原始框的直接计数。表中的 CLEAR 计数也不能拿来反算跨阈值的 DetA。

## 9. 主实验：两个检测器、两种评估范围

以下四张表均使用原生 25 FPS。前五项按百分制显示，后三项为次数。箭头表示优劣方向，粗体数值表示该列最佳，方法名加粗标识本文方案。差值按表中三位小数计算。

### 9.1 GQ-R50 · 测试全集（97 条序列）

| 跟踪方法 | HOTA↑ | DetA↑ | AssA↑ | IDF1↑ | MOTA↑ | IDSW↓ | FP↓ | FN↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SORT | 37.826 | 55.813 | 26.512 | 41.346 | 67.437 | 19806 | 228934 | 241918 |
| OC-SORT | 43.456 | 56.535 | 34.362 | 50.490 | 69.186 | 16390 | 223707 | 224208 |
| ByteTrack | 52.672 | 58.471 | 48.358 | 67.200 | 73.048 | 5093 | 177208 | 223805 |
| C-BIoU (Roboflow) | 51.482 | 52.844 | 51.123 | 66.375 | 69.239 | 4127 | 87804 | 371575 |
| Hybrid-SORT (no ReID) | 53.489 | **58.729** | 49.772 | 68.048 | **74.022** | 5161 | 168465 | 217809 |
| SparseTrack (no GMC) | 46.565 | 44.190 | 49.865 | 58.305 | 59.230 | 3561 | **41360** | 569397 |
| PD-SORT | 50.573 | 58.403 | 44.759 | 62.901 | 73.289 | 7814 | 170711 | 223952 |
| ARC-SORT | 50.737 | 52.567 | 49.827 | 65.329 | 68.857 | 4187 | 88999 | 376081 |
| PD-SORT + CMC | 48.945 | 58.001 | 42.233 | 60.030 | 72.623 | 9568 | 169816 | 233128 |
| ARC-SORT + CMC | **56.059** | 53.238 | **60.054** | **74.582** | 69.915 | **2300** | 90605 | 360418 |
| C-TWiX（GT） | 48.134 | 56.928 | 41.583 | 59.445 | 69.897 | 13729 | 244865 | 194996 |
| **GMA-Track** | 55.210 | 57.004 | 54.598 | 71.534 | 70.406 | 6623 | 244560 | **194736** |

GMA-Track 的 AssA 比 C-TWiX 高 13.015 点，HOTA 位居第二。ARC-SORT + CMC 的 HOTA、AssA 和 IDF1 最高，Hybrid-SORT 的 DetA 和 MOTA 最高。

### 9.2 GQ-R50 · 公共运动子集（64 条序列）

| 跟踪方法 | HOTA↑ | DetA↑ | AssA↑ | IDF1↑ | MOTA↑ | IDSW↓ | FP↓ | FN↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SORT | 35.769 | 57.021 | 23.155 | 38.649 | 70.427 | 13677 | 128890 | 155127 |
| OC-SORT | 41.713 | 58.104 | 30.693 | 47.774 | 72.855 | 10730 | 123405 | 139112 |
| ByteTrack | 50.121 | 59.662 | 42.787 | 62.641 | 75.700 | 4242 | 101161 | 139207 |
| C-BIoU (Roboflow) | 49.720 | 55.058 | 45.785 | 62.935 | 71.155 | 3738 | 64211 | 222414 |
| Hybrid-SORT (no ReID) | 52.154 | **60.202** | 45.983 | 65.366 | **77.310** | 3895 | 90523 | 133990 |
| SparseTrack (no GMC) | 41.842 | 42.956 | 41.459 | 49.917 | 56.375 | 3301 | **30109** | 405734 |
| PD-SORT | 49.394 | 59.781 | 41.556 | 60.649 | 76.494 | 5715 | 91548 | 139350 |
| ARC-SORT | 49.429 | 54.769 | 45.364 | 62.796 | 70.817 | 3421 | 64026 | 226318 |
| PD-SORT + CMC | 47.023 | 59.175 | 38.083 | 56.626 | 75.488 | 7433 | 90983 | 148333 |
| ARC-SORT + CMC | 57.024 | 55.739 | **59.259** | **75.717** | 72.349 | **1773** | 65570 | 210999 |
| C-TWiX（GT） | 47.442 | 58.863 | 38.952 | 57.819 | 73.864 | 10382 | 140802 | 111912 |
| **GMA-Track** | **57.182** | 58.989 | 56.323 | 74.355 | 74.635 | 4065 | 139797 | **111473** |

GMA-Track 的 HOTA 为 57.182，领先 ARC-SORT + CMC 0.158 点。本文方法覆盖更多 GT 观测，但 FP 更多；两项身份指标仍由 ARC-SORT + CMC 领先。

### 9.3 GQ-LIGHT · 测试全集（97 条序列）

| 跟踪方法 | HOTA↑ | DetA↑ | AssA↑ | IDF1↑ | MOTA↑ | IDSW↓ | FP↓ | FN↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SORT | 28.334 | 51.778 | 16.142 | 27.751 | 59.662 | 39209 | 305271 | 263334 |
| OC-SORT | 31.658 | 51.885 | 20.032 | 32.922 | 59.940 | 40650 | 304738 | 258233 |
| ByteTrack | 50.748 | **56.840** | 46.093 | 64.172 | 71.092 | 6384 | 196268 | 232933 |
| C-BIoU (Roboflow) | 50.091 | 53.731 | 47.372 | 64.083 | 70.183 | 6307 | 109870 | 333110 |
| Hybrid-SORT (no ReID) | 48.763 | 56.727 | 42.702 | 60.393 | **71.232** | 8630 | 198051 | 226787 |
| SparseTrack (no GMC) | 43.925 | 42.756 | 45.718 | 53.935 | 57.051 | **4377** | **42359** | 600413 |
| PD-SORT | 42.599 | 55.724 | 33.198 | 50.462 | 68.844 | 20029 | 202933 | 246497 |
| ARC-SORT | 47.120 | 53.238 | 42.289 | 59.323 | 69.281 | 8524 | 111649 | 342698 |
| PD-SORT + CMC | 41.584 | 55.384 | 31.832 | 48.816 | 68.289 | 21671 | 200692 | 255459 |
| ARC-SORT + CMC | **52.622** | 53.903 | **52.077** | **68.784** | 70.348 | 6201 | 115138 | 325455 |
| C-TWiX（GT） | 39.163 | 51.440 | 30.419 | 46.180 | 58.566 | 27171 | 399891 | **197265** |
| **GMA-Track** | 47.351 | 51.758 | 44.103 | 59.136 | 59.896 | 15538 | 391286 | 197459 |

ARC-SORT + CMC 在 HOTA、AssA、IDF1 上领先。GMA-Track 相对 C-TWiX 少 11,633 次身份切换，仍有 391,286 个 FP。

### 9.4 GQ-LIGHT · 公共运动子集（64 条序列）

| 跟踪方法 | HOTA↑ | DetA↑ | AssA↑ | IDF1↑ | MOTA↑ | IDSW↓ | FP↓ | FN↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SORT | 26.251 | 53.715 | 13.393 | 25.272 | 64.524 | 26980 | 155717 | 174415 |
| OC-SORT | 29.236 | 54.109 | 16.419 | 29.586 | 65.400 | 27107 | 153689 | 167494 |
| ByteTrack | 47.986 | 57.963 | 40.353 | 59.241 | 73.539 | 5138 | 116976 | 144251 |
| C-BIoU (Roboflow) | 49.948 | 56.804 | 44.576 | 63.428 | 73.361 | 5115 | 83590 | 179454 |
| Hybrid-SORT (no ReID) | 47.385 | **58.137** | 39.277 | 57.713 | **74.497** | 6263 | 111343 | 139114 |
| SparseTrack (no GMC) | 39.001 | 41.351 | 37.377 | 45.564 | 54.173 | **3909** | **30181** | 427215 |
| PD-SORT | 41.229 | 57.040 | 30.338 | 48.029 | 72.055 | 13511 | 114208 | 153586 |
| ARC-SORT | 47.334 | 56.274 | 40.374 | 59.318 | 72.560 | 6058 | 83302 | 186863 |
| PD-SORT + CMC | 39.805 | 56.536 | 28.539 | 45.855 | 71.228 | 15125 | 112167 | 162332 |
| ARC-SORT + CMC | **54.437** | 57.219 | **52.506** | **71.389** | 74.058 | 4179 | 86724 | 170240 |
| C-TWiX（GT） | 38.293 | 53.705 | 27.776 | 44.582 | 63.680 | 19445 | 230583 | **115578** |
| **GMA-Track** | 49.750 | 54.129 | 46.361 | 62.544 | 65.494 | 8932 | 222616 | 115803 |

GMA-Track 的 HOTA 低于 ARC-SORT + CMC 4.687 点，高于 ByteTrack 1.764 点。相对 C-TWiX，AssA 由 27.776 升至 46.361。

### 9.5 消融实验

## 10. 结果解释与论文结论的边界

### 10.1 哪些改进在两种检测器上都能观察到？

在 GQ-R50 全集上，完整模型相对 C-TWiX 的 HOTA、AssA、IDF1 依次提高 7.076、13.015、12.089 点，DetA 仅提高 0.076 点。公共运动子集上前三项分别提高 9.740、17.371、16.536 点，DetA 提高 0.126 点。全集 IDSW 从 13,729 降至 6,623，公共运动子集从 10,382 降至 4,065。更高的 AssA 和 IDF1 与较少的 IDSW 同时出现，支持“身份对应关系更稳定”的总体判断。

GQ-LIGHT 全集的 HOTA、AssA、IDF1 相对同检测器基线提高 8.188、13.684、12.956 点，公共运动子集提高 11.457、18.585、17.962 点。两组的 FN 分别比基线增加 194 和 225 个。完整方法在这两组主要改善身份关联，无法声称所有指标同时变好。

作为补充，在没有检出明显公共运动的 33 条序列上，R50 下 C-TWiX 与完整方法的 HOTA 为 49.388 和 51.164，LIGHT 下为 40.684 和 42.492。对应提升 1.776 和 1.808 点，均小于公共运动子集的提升。场景密度、位置噪声、序列长度和遮挡难度也会随分组改变。整体对照还涉及网络深度和多个模块变化，不能据此给出单个模块的因果贡献。

### 10.2 与传统跟踪系统相比，优势出现在哪里？

**GQ-R50。** 全集 GMA-Track 的 HOTA 排第 2，比 ByteTrack 高 2.538 点，低于 ARC-SORT + CMC 0.849 点。公共运动子集 HOTA 排第 1，仅高于 ARC-SORT + CMC 0.158 点。后者的 AssA 和 IDF1 仍分别高出 2.936 和 1.362 点，而本文方法的 DetA 高出 3.250 点。这个例子说明综合分领先并不等价于身份关联领先。没有配对置信区间前，应称为本次测量中的小幅数值差异。

**GQ-LIGHT。** 全集 HOTA 排第 5，公共运动子集排第 3。子集上 GMA-Track 相对 ByteTrack 的 HOTA、AssA 分别高 1.764 和 6.008 点，但 HOTA 低于 ARC-SORT + CMC 4.687 点，也低于 C-BIoU 0.198 点。此时不能沿用 R50 的排名结论。ARC-SORT 的图像 CMC 可利用目标框之外的背景证据，对受虚警污染的目标群运动估计具有潜在优势。这一机制解释仍需在同一匹配器下控制 CMC 信息源后验证。

### 10.3 相同检测输入为何产生不同的 FP 和 FN？

以 LIGHT 全集为例，GMA-Track 相对 ByteTrack 少 35,474 个 FN，同时多 195,018 个 FP。由 $N_{\rm out}=N_{\rm GT}-FN+FP$ 得到二者分别输出 1,700,620 与 1,470,128 个框。多出的 230,492 个输出在 CLEAR 汇总中对应更多匹配框和大量额外未匹配框。这里的差额是两套输出的总量之差，不代表已逐框确认了每一个差异的来源。

C-TWiX 系列允许达到新建阈值的目标直接形成带 ID 的观测，已有关联也能接收较低分检测。ByteTrack 的分数分组、未确认轨迹处理和激活条件不同。其他方法还可能采用不同的预测框、过滤规则及保留时长。因而统一检测缓存控制了上游输入，未控制最终的输出数量和位置。低 IDSW 也可能伴随大量漏报，应联读 DetA、AssA、IDF1 和 FN。

### 10.4 更换检测器后的风险

固定 GMA-Track 后，R50 换为 LIGHT 的全集 HOTA 下降 7.859 点，AssA 下降 10.495 点。FP 增加 146,726，FN 增加 2,723，IDSW 增加 8,915。优先排查高分虚警、重复检测、框中心抖动，以及这些输入是否让投票峰或新生轨迹增加。现有汇总不足以区分上述原因。另一种可能性是 GME 使用 R50 的回放分布训练，在 LIGHT 的分数和候选密度下出现分布偏移。需要固定检测器重新生成训练回放，并保持关联监督与训练预算一致后检验。

### 10.5 为什么最终方案把运动预测放在推理阶段？

工程版本选择记录中，R50 全集的推理融合方案 A 得到 HOTA 55.210、AssA 54.598；训练时引入 KF 的方案 B 为 54.736、53.725。方案 A 便于复用同一学习模型，也避免把某一组滤波噪声参数写入学习目标。另一种最小二乘速度外推方案曾取得 HOTA 55.287，略高于 KF-Medium。选择后者的工程理由是能够递推维护位置、速度与协方差，并在无观测时推进状态。现有数字不足以证明 KF 在所有运动先验中最好。

## 11. 后续验证、可视化与展望

以下为待完成的论文验证计划。建议先冻结权重、场景划分和阈值，再确定事件窗口及展示样本。

### 11.1 检验机制与泛化

- **同预算的结构对照。** 保持 STA 对间层数、数据顺序、优化预算、检测输入与 LTA 配置一致。区分令牌、额外深度、补偿坐标和运动融合的作用。单独运行本文的运动预测时也要保持相同的轨迹管理，以免把 SORT 的确认规则差异计入运动分支。
- **身份重现检验。** 按同一 GT 的观测中断时长、重现时邻近目标数和镜头运动强度分组。报告重现后恢复原预测 ID 的比例、延迟与误接率。区分标注中断、检测漏检和真实可证实的遮挡。分别记录 STA 已接回、LTA 挽回、错误续接和轨迹已删除的数量。
- **事件级因果诊断。** 在每个事件前后取等长窗口，为相同目标记录预测中心误差、正确候选排名、匹配分数、身份切换及恢复时间。与同一视频的平稳片段配对，减少场景差异。用相同序列集合配对重采样并重新合并 TrackEval 统计，给出 HOTA 与 AssA 差值的区间；补充多训练种子结果。
- **公平工作点。** 同时报告统一输入门限和在另设开发集上确定的接近输出召回率工作点。统计检测器原始 TP/FP、重复框、各跟踪器新建/拒绝/未确认/输出的流量。单列使用图像 CMC 与仅使用框的方法。
- **泛化与效率。** 在 UAVSwarm 等低公共运动数据上区分直接迁移和重新训练；在同一设备按目标数分档记录检测、GME、两级注意力、KF、分配的时间和峰值显存。报告预热、同步、图像读取及批量设置，分别给出跟踪器与全系统速度。

### 11.2 论文图件

1. **已有统计，需重排版。** 原生帧间位移、方向、事件时长和速度曲线可用于展示训练分布。标出可靠样本数和阈值，说明为什么平稳先验和公共运动补偿都值得研究。旧 gap 图若来自抽帧锚点，须按原生 25 FPS 的 LTA 索引重算。
2. **已有案例，需按最终配置重导。** 002 展示短促镜头移动，142 展示机群上升与跟随拍摄，100 展示困难案例。三者均属偶数训练序列，只用于说明机制。主结果图必须另从奇数验证序列选取成功、失败与平稳片段，并注明检测器和帧号。
3. **待制作的关联过程图。** 同帧并排展示原图检测、未补偿 KF 预测、补偿坐标中的预测与检测，以及最终原图 ID。绘制一致颜色的轨迹和真实位移箭头，坐标补偿图须标注参考帧。其作用是直接观察镜头转动造成的错误重叠是否被纠正。
4. **待制作的投票与评分图。** 以二维归一化位移为坐标绘制投票热图、三个非零峰、零候选、Soft 概率、代理标签与输出。分别展示正确选择、正确峰缺失和多峰平均错误，区分候选召回问题与评分问题。
5. **待制作的两分支矩阵图。** 固定行列顺序展示学习分数、映射后 IoU、融合矩阵和分配结果，用不同标记区分正确、错误、拒配和 LTA 恢复。展示一例融合纠错与一例融合破坏正确分配，检验互补性。
6. **待制作的 GMT 干预图。** 展示第一层 GMT 读取候选对和第二层候选对读取 GMT 的注意力分布，同时比较屏蔽或替换令牌后正确候选排名。注意力热图只能描述信息流，不能单独证明网络学到了公共位移。
7. **待制作的误差分布图。** 对同一检测器按目标密度与公共位移强度给出分箱样本数、每序列配对差异和区间；对不同检测器画精确率与召回率曲线。防止少量高密度视频或门限差异主导结论。

### 11.3 方法的边界与迭代顺序

首先测量正确候选是否落入搜索半径、是否进入前三峰、进入后是否获得足够概率。若证据稀少或多峰冲突，可利用候选熵、轨迹支持率与 KF 创新量估计可靠度，研究何时降低补偿或运动分支权重。当前实现为固定等权融合，这些自适应策略尚未进入主模型。

其次检验整群同步飞行、明显视差、强变焦和长时遮挡。在这些场景中，单一平移可能无法解释所有目标。可用背景特征作为独立参考，比较平移、仿射和分区模型的残差与代价。扩展到 LTA 前，应先比较累计漂移随时间间隔的增长与可恢复的身份数量，避免把短期估计误差带入长间隔重关联。

## 附录 A　历史实验与当前主表的关系

早期工作在相同的序列划分下保留原始第 10、20、30……帧，形成 2.5 FPS 序列，验证集 7,359 帧。0.8 秒只有两个采样位置，1.6 秒有四个。相邻帧间隔、位移、有效观测密度与生命周期更新次数都会改变。以下仅解释设计来源，不能与原生 25 FPS 主表混算。

**训练样本选择。** 在旧 0.8 秒设置下，用 RT-R18 检测逐帧赋 GT ID、先组短轨迹再赋监督、直接用 GT 框和身份三种方式微调，并统一用 GQ-R50 测试，HOTA 分别为 38.51、36.94、44.26，AssA 分别为 27.55、26.13、35.61。结果促使后续选用 GT 构造关联主任务。检测器跨域和锚点抽样均可能影响比较，结论不应外推为所有检测训练样本都更差。

**额外训练路线。** 旧四阶段 C1 版本依次训练 GMT 跟踪器、训练 GME 投票网络、固定 GME 适配 STA、固定前述模块训练显式零候选评分头。历史记录中，四阶段与同期 Soft 联合训练版本的全集 HOTA 为 53.52 与 52.60，运动子集为 54.67 与 53.05。这些都是抽帧设置下的旧模型，未包含当前 KF-Medium 融合。主方法采用原生帧率、联合学习 STA 内部模块并在推理时融合 KF 的方案 A。

## 附录 B　关键实现

下列代码来自实际实验实现，按模块列出完整类或函数。它们依赖项目已有的 PyTorch、NumPy、张量重排工具和跟踪器上下文。为便于阅读，保留关键逻辑与原变量名，省去文件级导入和命令行调度。代码中的历史文件名或实验简称不改变本报告的命名。

### B.1 运动预测与融合

CenterKF 按轨迹 ID 管理状态。observe 在匹配后调用，predict 只外推一次。hook 接收到的输入已经经过 STA 的坐标补偿。

~~~python
class CenterKF:
    def __init__(self, acceleration, measurement=.5, initial_velocity=1.):
        self.r = measurement**2
        self.p0 = np.diag([self.r, initial_velocity**2])
        self.F = np.array([[1., 1.], [0., 1.]])
        self.Q = acceleration**2 * np.array([[.25, .5], [.5, 1.]])
        self.bank = {}
        self.frame = 0

    def observe(self, tracks, t, offset):
        # Each row is one track. Both axes share a 2x2 covariance.
        assert t == self.frame
        ids = list(tracks)
        if not ids:
            self.bank = {}
            return
        obs = np.asarray([v.coordinates[-1] for v in tracks.values()], dtype=float)
        z = (obs[:, :2] + obs[:, 2:]) / 2 - offset
        x = np.stack((z, np.zeros_like(z)), axis=1)
        P = np.broadcast_to(self.p0, (len(ids), 2, 2)).copy()
        old = [j for j,k in enumerate(ids) if k in self.bank]
        if old:
            x[old] = [self.bank[ids[j]][0] for j in old]
            P[old] = [self.bank[ids[j]][1] for j in old]
            update = [j for j in old if tracks[ids[j]].frames[-1] == t]
            if update:
                prior = P[update]
                gain = prior[:, :, 0] / (prior[:, :1, 0] + self.r)
                x[update] += gain[:, :, None] * (z[update] - x[update, 0])[:, None, :]
                # Joseph form keeps the covariance positive semidefinite.
                A = np.eye(2) - gain[:, :, None] * np.array([1., 0.])
                P[update] = A @ prior @ A.transpose(0,2,1) + self.r * gain[:,:,None] * gain[:,None,:]
        self.bank = dict(zip(ids, zip(x, P)))

    def predict(self, tracks, t):
        assert t == self.frame + 1 and tracks.keys() == self.bank.keys()
        self.frame = t
        if tracks:
            x, P = map(np.asarray, zip(*(self.bank[k] for k in tracks)))
            x = self.F @ x
            P = self.F @ P @ self.F.T + self.Q
            self.bank = dict(zip(tracks, zip(x, P)))
            self.centers = x[:, 0].copy()

    def hook(self, module, args, output):
        p, _, f, _ = args
        center = torch.as_tensor(self.centers, dtype=torch.float32, device=p.device)
        assert len(center)==p.shape[1]
        half = (p[0,:,2:] - p[0,:,:2]) * .5
        pred = torch.cat((center-half, center+half), dim=-1)
        a, b = pred[:,None], f[0,None].float()
        lo = torch.maximum(a[...,:2], b[...,:2])
        hi = torch.minimum(a[...,2:], b[...,2:])
        inter = (hi-lo+1).clamp_min(0).prod(-1)
        def area(v):
            return (v[...,2:]-v[...,:2]+1).clamp_min(0).prod(-1)
        iou = inter / (area(a)+area(b)-inter).clamp_min(1e-6)
        assert iou.shape==output.shape
        return .5*output.float()+.5*(2*iou.clamp(0,1)-1)
~~~

### B.2 学习式关联的两级 Transformer 与 GMT

重点看序列轴与批次轴的转换、掩码、去除首行后的残差和矩阵还原。

~~~python
class TWiX(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, num_layers, dropout, inter_pair=True, device='cuda',
                 use_global_motion_token=False, inter_num_layers=None):
        super().__init__()

        self.device = device
        self.inter_pair = inter_pair
        self.use_global_motion_token = use_global_motion_token
        if inter_num_layers is None:
            inter_num_layers = max(num_layers, 2) if use_global_motion_token else num_layers
        if use_global_motion_token and (not inter_pair or inter_num_layers < 2):
            raise ValueError("GMT requires inter_pair and at least two Inter-Pair layers")

        self.norm_coordinates = NormCoords()
        self.projection = nn.Linear(4, d_model)
        self.temporalEncoding = TemporalPositionEncoding(d_model=d_model, device=device)
        self.cls_pair_token = nn.Parameter(torch.randn(1, 1, d_model))

        # Transformer Encoder applied on a pair of tracklet
        self.encoder_intra = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout),
            num_layers, enable_nested_tensor=False
        )

        # Transformer Encoder applied on set of pair of tracklets
        if self.inter_pair:
            self.encoder_inter = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout),
                inter_num_layers, enable_nested_tensor=False
            )

        self.mlp = nn.Linear(d_model, 1)
        self.tanh = nn.Tanh()
        if use_global_motion_token:
            self.global_motion_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.global_motion_token, mean=0.0, std=0.02)

    def forward(self, coordsP, framesP, coordsF, framesF, fps):
        """
        Compute a similarity matrix between the tracklets of the past and those of the future
        :param coordsP : coordinates of the past tracklets, shape (WP x NP x 4)
        :param framesP : timestamp of the past tracklets, shape (WP x NP x 1)
        """

        # Size of the window
        assert len(coordsP) == len(framesP)
        assert len(coordsF) == len(framesF)

        WP, NP, _ = framesP.shape
        WF, NF, _ = framesF.shape

        if (NP == 0) or (NF == 0):
            return torch.zeros((NP, NF)).to(self.device)

        # Create pairs of tracklets
        coordsP_rep = repeat(coordsP, 'w m d -> w (m n) d', n=NF)  # WP x (NP*NF) x 4
        coordsF_rep = repeat(coordsF, 'w n d -> w (m n) d', m=NP)  # WF x (NP*NF) x 4
        x = torch.cat((coordsP_rep, coordsF_rep), dim=0)           # (WP+WF) x (NP*NF) x 4

        # Normalize the spatial coordinates inside each pair
        x = self.norm_coordinates(x)                     # (WP+WF) x (NP*NF) x 4

        # Replace NaN from padding values. Otherwise, softmax return NaN
        x[x != x] = 0                                    # (WP+WF) x (NP*NF) x 4

        # Linear projection
        x = self.projection(x)                           # (WP+WF) x (NP*NF) x D

        # Add the temporal positional encoding : the timestamp for each observation (t=0 is the first one of the future tracklet)
        x = x + self.temporalEncoding(framesP, framesF, fps)             # (WP+WF) x (NP*NF) x D

        # Replace NaN from padding values. Otherwise, softmax return NaN
        x[x != x] = 0                                                    # (WP+WF) x (NP*NF) x D

        # Padding mask in the attention mechanism for the first encoder
        framesP_rep = repeat(framesP, 'w m d -> w (m n) d', n=NF)             # WP x (NP*NF) x 1
        framesF_rep = repeat(framesF, 'w n d -> w (m n) d', m=NP)             # WF x (NP*NF) x 1
        frames_rep = torch.cat((framesP_rep, framesF_rep), dim=0)             # (WP+WF) x (NP*NF) x 1

        padmask = rearrange(torch.isnan(frames_rep), 'w n () -> n w')                         # (NP*NF) x (WP+WF)
        false_pad_cls = repeat(torch.tensor([False]), '() -> k ()', k=NP*NF).to(self.device)  # (NP*NF) x 1
        padmask = torch.cat((false_pad_cls, padmask), dim=1)                                  # (NP*NF) x (WP+WF+1)

        # Add a CLS token for each pair of tracklet
        repeat_cls_token = repeat(self.cls_pair_token, '() () d -> () n d', n=NP*NF)  # 1 x (NP*NF) x D
        x = torch.cat((repeat_cls_token, x), dim=0)                                   # (WP+WF+1) x (NP*NF) x D

        # Transformer Encoder applied on each pair
        # NB : an attention mask is applied to take into account the padding
        x = self.encoder_intra(x, src_key_padding_mask=padmask)                       # (WP+WF+1) x (NP*NF) x D
        x = x[0]                                                                      # (NP*NF) x D

        x = rearrange(x, 'b d -> b () d')             # (NP*NF) x 1 x D

        # Skip connection + Inter-Pair Transformer Encoder
        if self.inter_pair:
            if self.use_global_motion_token:
                token = self.global_motion_token.expand(-1, x.shape[1], -1)
                encoded = self.encoder_inter(torch.cat((token, x), dim=0))
                x = x + encoded[1:]
            else:
                x = x + self.encoder_inter(x)                 # (NP*NF) x 1 x D

        # Linear linear and tanh
        x = self.mlp(x)                               # (NP*NF) x 1 x 1
        x = self.tanh(x)                              # (NP*NF) x 1 x 1
        x = rearrange(x, '(m n) () () -> m n', m=NP)  # NP x NF

        return x
~~~

### B.3 GME 投票与连续位移回归

注意有效轨迹的筛选、逐行票数限制、分箱和峰附近的高斯加权。

~~~python
class GlobalMotionEstimator(nn.Module):
    def __init__(self, bandwidth, radius, min_tracks=3):
        super().__init__()
        self.bandwidth = bandwidth
        self.radius = radius
        self.min_tracks = min_tracks
        self.past = nn.Sequential(nn.Linear(13,64), nn.ReLU(), nn.Linear(64,64))
        self.future = nn.Sequential(nn.Linear(4,64), nn.ReLU(), nn.Linear(64,64))
        self.vote = nn.Sequential(nn.Linear(130,64), nn.ReLU(), nn.Linear(64,1))

    def forward(self, boxes, frames, detections, t, size, learned=True, return_aux=False):
        # Online load_tensors packs observations newest first. Stale tracks
        # would turn a multi-frame displacement into a false single step.
        keep = frames[0,:,0] == t-1
        zero = boxes.new_zeros(2)
        if keep.sum() < self.min_tracks or detections.shape[1] == 0:
            return (zero, False, None) if return_aux else (zero, False)
        p = center_size(boxes[:,keep]) / size.repeat(2)
        f = center_size(detections[0]) / size.repeat(2)
        dt = frames[:-1,keep] - frames[1:,keep]
        valid = dt.isfinite() & (dt>0)
        vel = ((p[:-1,:,:2]-p[1:,:,:2])/dt).nan_to_num()
        delta = f[None,:,:2]-p[0,:,None,:2]
        inside = delta.abs().amax(-1) <= self.radius
        if not inside.any():
            return (zero, False, None) if return_aux else (zero, False)
        if learned:
            history = torch.cat([p[0],vel.transpose(0,1).flatten(1),
                                 valid[:,:,0].T.float()],1)
            hp,hf = self.past(history),self.future(f)
            pair = torch.cat([hp[:,None].expand(-1,len(f),-1),
                              hf[None].expand(len(hp),-1,-1),delta],-1)
            weights = self.vote(pair).squeeze(-1).sigmoid()
        else:
            weights = torch.ones_like(delta[:,:,0])
        weights = weights * inside
        weights = weights / weights.sum(1,keepdim=True).clamp_min(1.)
        # Sparse histogram over supported displacements; no clamping outliers
        # into border bins. The local continuous estimator keeps gradients.
        bins, idx = torch.unique(torch.round(delta[inside]/self.bandwidth).long(),
                                 dim=0,return_inverse=True)
        votes = weights.new_zeros(len(bins)).scatter_add_(0,idx,weights[inside].detach())
        peak = bins[votes.argmax()].float()*self.bandwidth
        sq = ((delta-peak)/self.bandwidth).square().sum(-1)
        local = weights * torch.exp(-.5*sq) * (sq<=9.)
        motion = (local[:,:,None]*delta).sum((0,1))/local.sum().clamp_min(1e-8)
        if return_aux:
            return motion, True, (delta, weights, inside, bins, votes)
        return motion, True
~~~

### B.4 显式零候选与 C1 评分

候选描述在无梯度上下文中生成。首行永远有效，其他行的有效性由掩码决定。

~~~python
@torch.no_grad()
def features(motion, aux, bandwidth, nt, nf, return_centers=False):
    # Four hypotheses, 13 global and 8 local features; slot 0 is always valid.
    shifts = motion.new_zeros(4, 2)
    local_features = motion.new_zeros(4, 8)
    local_features[0, -1] = 1
    valid = torch.zeros(4, dtype=torch.bool, device=motion.device)
    valid[0] = True
    global_features = motion.new_zeros(13)
    global_features[:3] = torch.cat((motion, motion.norm().view(1)))
    global_features[-3:] = motion.new_tensor([nt, nf, nf/max(nt, 1)])
    centers_used = motion.new_zeros(4, 2)
    if aux is not None:
        delta, weights, inside, bins, votes = aux
        centers = bins * bandwidth
        prob = votes / votes.sum().clamp_min(1e-8)
        global_features[8] = -(prob * prob.clamp_min(1e-8).log()).sum()
        eligible = centers.norm(dim=1) > bandwidth
        peaks = [motion.new_zeros(2)]
        heights = []
        for _ in range(3):
            if not eligible.any():
                break
            idx = votes.masked_fill(~eligible, -1).argmax()
            peak = centers[idx]
            peaks.append(peak)
            heights.append(prob[idx])
            eligible = eligible & ((centers-peak).norm(dim=1) > 2*bandwidth)
        for i, center in enumerate(peaks):
            centers_used[i] = center
            sq = ((delta-center)/bandwidth).square().sum(-1)
            w = weights * inside * (-0.5*sq).exp() * (sq <= 9)
            mass = w.sum()
            if i:
                shifts[i] = (w[..., None]*delta).sum((0, 1))/mass.clamp_min(1e-8)
                if shifts[i].norm() <= bandwidth:
                    continue
            valid[i] = True
            local_features[i, :2] = shifts[i]
            local_features[i, 2] = shifts[i].norm()
            local_features[i, 3] = mass/weights.sum().clamp_min(1e-8)
            local_features[i, 4] = w.amax(dim=1).mean()
            local_features[i, 5] = ((delta-shifts[i]).square().sum(-1)*w).sum()/mass.clamp_min(1e-8)
            local_features[i, 6] = (w.amax(dim=1)>0).float().mean()
        for i, h in enumerate(heights[:2]):
            global_features[3+i] = h
        # Compare peak and null with the same kernel mass normalization.
        global_features[5] = local_features[0, 3]
        global_features[6] = global_features[3]-global_features[4]
        global_features[7] = local_features[1, 3]-local_features[0, 3]
        global_features[9] = local_features[1, 4]
    candidate = torch.cat((local_features, global_features.expand(4, -1)), dim=1)
    if return_centers:
        return candidate, shifts, valid, centers_used
    return global_features, candidate, shifts, valid

class DecisionHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('scale', torch.ones(dim))
        self.score = nn.Sequential(nn.Linear(dim,64), nn.LayerNorm(64), nn.SiLU(),
                                   nn.Linear(64,32), nn.SiLU(), nn.Linear(32,1))

    def forward(self, x):
        return self.score((x-self.mean)/self.scale).squeeze(-1)
~~~

### B.5 STA 联合前向与辅助损失

最终版使用 soft=True。历史兼容分支中的 argmax 仅供其他实验使用。注意重新计算可微局部均值和按真实帧号索引累计量。

~~~python
class JointSTA(nn.Module):
    def __init__(self,soft,no_gmt=False):
        super().__init__()
        self.sta=e.network('sta',fresh_gmt=True,no_gmt=no_gmt)
        self.gme=e.GlobalMotionEstimator(r.BW,r.CFG['radius']).cuda()
        self.head=r.DecisionHead(21).cuda()
        self.soft=soft

    def estimate(self,x,t,size):
        p,tp,f=x
        raw,ok,aux=self.gme(p,tp,f,t,size,return_aux=True)
        feat,sh,mask,centers=r.features(raw,aux,r.BW,int((tp[0,:,0]==t-1).sum()),f.shape[1],return_centers=True)
        # Keep the discrete NMS topology and descriptor values fixed for backward.
        # Re-evaluate only the local weighted means so BidC reaches the vote weights.
        if aux is not None and torch.is_grad_enabled():
            delta,w,inside,_,_=aux
            vectors=[sh[0]]
            for i in range(1,4):
                if mask[i]:
                    sq=((delta-centers[i])/r.BW).square().sum(-1)
                    mass=w*inside*(-.5*sq).exp()*(sq<=9)
                    vectors.append((mass[...,None]*delta).sum((0,1))/mass.sum().clamp_min(1e-8))
                else:vectors.append(sh[i])
            sh=torch.stack(vectors)
        logits=self.head(feat).masked_fill(~mask,-torch.inf)
        used=(logits.softmax(0)[:,None]*sh).sum(0) if self.soft else sh[logits.argmax()]
        return used,raw,ok,sh,mask,logits,feat

    def forward(self,sample,hist,labels,sizes):
        p,tp,f,tf,y,info=sample
        n=info['scene']; size=sizes[n]
        start=int(tp[tp.isfinite()].min());end=int(tf[tf.isfinite()].max())
        increments=[];reg=[];ce=[]
        for t in range(start+1,end+1):
            used,raw,ok,sh,mask,logits,_=self.estimate(hist[n,t],t,size)
            increments.append(used*size)
            kind,target=labels[n,t]
            if kind=='uncertain':continue
            if ok:
                reg.append(F.smooth_l1_loss(raw,target,beta=r.BW)*(2 if kind=='large' else 1))
            if kind=='normal':
                ce.append(-logits.log_softmax(0)[0])
            else:
                dist=(sh[1:].detach()-target).norm(dim=1).masked_fill(~mask[1:],torch.inf)
                best,k=dist.min(0)
                if best<2*r.BW:ce.append(-logits.log_softmax(0)[k+1])
        curve=torch.stack([size.new_zeros(2)]+increments).cumsum(0)
        def relative(box,frames):
            idx=(frames.squeeze(-1)-start).nan_to_num().long()
            return box-curve[idx].repeat(1,1,2)
        scores=self.sta(relative(p,tp),tp,relative(f,tf),tf,fps=info['fps'])
        zero=scores.new_zeros(())
        return scores,y,torch.stack(reg).mean() if reg else zero,torch.stack(ce).mean() if ce else zero
~~~

### B.6 在线补偿与分支调度

先注册 STA 输入补偿，再挂接输出融合。LTA 不注册这两个钩子。

~~~python
class FrameCompensation:
    def __init__(self,n,device):
        self.G=torch.zeros(n+1,2,device=device)
    def update(self,t,increment):
        self.G[t]=self.G[t-1]+increment
    def inputs(self,p,tp,f,tf):
        return relative_boxes(p,tp,self.G),tp,relative_boxes(f,tf,self.G),tf

def apply_sta(net,cache):
    # Register on STA only. Arguments are temporary tensors; observation objects
    # and the separate LTA model never see relative coordinates.
    def hook(module,args):
        return (*cache.inputs(*args[:4]),*args[4:])
    return net.register_forward_pre_hook(hook)
~~~

### B.7 完整序列推理循环

此处为 GQ-LIGHT 评估入口，运行参数与 R50 对齐。length=20，accel=0.2，joint 为联合 STA，lta 为独立长期模型。Latest 对四个 GME 时间点使用精确帧号检索，对两次关联使用最近有效观测。

~~~python
class Latest(n.old.Sparse):
    def load_tensors(self,dict_tracks,detections,WP):
        if WP==4:
            return super().load_tensors(dict_tracks,detections,WP)
        return e.DetectorAdapter.load_tensors(self,dict_tracks,detections,WP)

@torch.inference_mode()
def run():
    tr=Latest(scene=scene,detection=e.DETECTOR,method_twix_1='',method_twix_2='',**e.base.PARAM)
    tr.gme_offsets=c.OFF
    assert tr.SWP==tr.LWP==40 and scene.fps==25
    cache=e.FrameCompensation(len(scene.list_frames),'cuda')
    hook=e.apply_sta(joint.sta,cache)
    kf=CenterKF(accel)
    kf.frame=1
    kf.observe(tr.alive_tracks,1,0.)
    fusion=joint.sta.register_forward_hook(kf.hook)
    size=torch.tensor([scene.width,scene.height],device='cuda')
    try:
        for t in scene.list_frames[1:]:
            tr.t=t
            kf.predict(tr.alive_tracks,t)
            ds=list(tr.all_detections[t])
            p,tp,f,_=tr.load_tensors(tr.alive_tracks,ds,4)
            used=joint.estimate((p,tp,f),t,size)[0]
            cache.update(t,used*size)
            # Switch to the original valid-observation packer for association only.
            tr.matching(tr.alive_tracks,ds,t,tr.theta_1,joint.sta,length)
            tr.matching(tr.unmatched_tracks,tr.unmatched_dets,t,tr.theta_2,lta,40)
            tr.kill_and_update_tracks()
            tr.create_new_tracks(t)
            tr.update_states()
            kf.observe(tr.alive_tracks,t,cache.G[t].cpu().numpy())
        assert cache.G.isfinite().all()
        tr.save(dest)
    finally:
        fusion.remove()
        hook.remove()
~~~
