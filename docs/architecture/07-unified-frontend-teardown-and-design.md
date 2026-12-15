# 07 · 统一前端拆骨与重构设计规范：原话锚点、数学公式与单一可逆 Map 骨架

**2026-12-15 实施前规范**。本地分支 `refactor/unified-map-live-frontend`，起点 `3f4555a`。本文约束后续实现。当前估计器、查询和提交均为空桩，不能用于导航，也不代表真实包验收。
**前置归档**：
- 三轮核心问答原稿：`docs/design/unified-surface-dialogue.md`（位于设计归档工作树 `docs/unified-surface-design @ 0a5ddbd`）
- [统一地图与事件后端总纲](06-unified-live-map-slam.md) 和 [可逆地图规格](07-unified-reversible-voxel-livo-slam.md)。本篇约束前端实施，旧原型实测和旧代码路径以各自归档日期为准。
- 本地教材与桌面推导原稿：`桌面《lidar slam的介绍》` 目录下 `完整对话原文/01_点云配准与记忆地图.md`、`完整对话原文/08_推导路线与七个工程模块.md`、`2026-12-12_LiDAR-SLAM对话轮次纪要.md`、`特征体素_从局部几何到ICP选点.md`、`2026_激光视觉SLAM_面元高斯与自适应纹理.md`、`后端拆解_从两帧配准到历史轨迹校正.md`，以及 `Slam-learn/README.md`、`vol0_reference/01..03`、§9.3、§10.1、§10.3 和 §12.3。

---

## 0. 本次为什么直接拆掉旧前端核心？

本分支从 Stage 0 开始。原在线路径先在 `voxel_map_` 的 `VoxelOctoTree` 上做 LIO 并调用 `UpdateVoxelMap`，再用 `feat_map` 的 `VisualPoint*` 做 VIO。若视觉改变位姿，同一采集就有两个写入锚点。离线影子账本无法撤回这一时刻已经影响在线估计的偏差。

不改变前端“读什么图、怎样选特征、何时修改图”，只在旁路离线流上测动态或平面拟合，会陷入严重自举因果失真（旧前端已把动态位姿偏差吸收到轨迹与协方差里）。因此本次执行**彻底拆骨重构**：

- 本分支从 `live_frontend_core` 移除 `voxel_octree.cpp`、`lio_iekf.cpp`、`voxel_map_viz.cpp`、`voxel_map_internal.hpp`、`vio_map_points.cpp`、`vio_warp_retrieve.cpp`、`vio_retrieve.cpp`、`vio_iekf.cpp`、`visual_point.cpp`、`visual_point.h`、`feature.h`、`visual_snapshot.*`、`multicamera_native.*`、`multicamera_joint.h`、`plane_retirement.hpp`、`surface_pipeline_hook.hpp`、`surface_support_diagnostics.h`、`surface_validity.h`。
- 仅保留硬件与底层接口（200 Hz IMU 传播与反向去畸变 `IMU_Processing`、点云预处理 `preprocess`、顺序入口队列与严格 `PendingLivoPair`、`live_control` / `live_surface_frame` SHM、`snapshot_bridge`、ROS 2 发布器），并将所有位姿与地图读写统一收口到：
  - `include/fast_livo2_core/core/unified_frontend_map.hpp` / `src/unified_frontend_map.cpp`（`UnifiedFrontendMap`）
  - `include/fast_livo2_core/core/unified_frontend_estimator.hpp` / `src/unified_frontend_estimator.cpp`（`UnifiedFrontendEstimator`）

---

## 1. 必读原话与设计原点（严禁篡改因果）

从点到点 ICP 出发，依次明确被打破的假设、产生的误差和需要的证据。下文区分用户原话、教材推导和本分支的工程选择。

### 1.1 第 1 轮原话：四个理想假设与“新旧观测分离”主线

摘自桌面《完整对话原文/01_点云配准与记忆地图.md》第 1 轮：

> 目前关于激光的lidar如何进行ICP或者slam？ 首先是静态世界的假设，两块点云假设是不同的位置姿态对于同一片物体/环境进行的观测，同时点云非常的密，可以近似每一个点都可以找到最近似上一次那一个点的近似（即角度对应的不同，但是集合中都包含了），由此可以解方程得到变化。 给一下这个假设下面的数学推导，非常仔细，完善的推导，这就是点到点的icp 之后是，点到面，点到体素，点到iKdtree的，乃至语义，动态，针对平面先验的，为什么？方便匹配查找优化，更加的快速，同时去掉一些实际场景的问题（自由度的限制等等） 那么主要是面临几个问题 1.静态世界假设---假设所有的点云集是静止不变的，运动所观测到的物体不会变，但是实际上往往是会变的，比如动态的，比如随着物体的位姿变化会有对于世界的新的观测（比如走进房间的门） 2.稠密的假设---两个点云集不是完全互相在世界坐标系重合的，往往是稀疏的，只是某一个物体的投影（理论上正是视觉的互补的一个很好的点） 3.无偏，精准的假设---激光点云事实上是有数mm的误差，这导致无法找到R，T使得点云完全一致，这代表需要优化。有一定不确定性的 这也带来了激光slam后续的记忆地图--多种不同的数据存储方式的目的--除了是建图之外，还有利用已有的地图作为先验--体素地图，ikdtree快速匹配，给一个优化上的初始值域，或者说平面的先验，或者说动态，或者说分割出新观测（事实上在旧的理想条件下，只有出现过的点云（出现过的物体被转化为点云观测）才对于位置姿态的求解有利）与旧有观测，就是始终的主线。 在以上的主线下，结合多种激光slam，lio来说一下公式，推导，

《完整对话原文/08_推导路线与七个工程模块.md》第 37 页用户原话如下。

> 你说的不精确，有点自我放飞，过于迎合的感觉，算了，还是只是叙述我们的叙述推导路线，以及各个模块的知识点即可，需要符合工程的严谨，平铺直叙

第 8 轮**答复**把瞬时采样列为第四个假设。理想静态、全重叠、点对唯一且无偏时，求 $\min_{R,t}\sum_i\|Rp_i+t-q_i\|^2$。放宽条件之后，按下表处理。

| 放宽的假设 | 失效表现 | 导出的接口或处理 |
|---|---|---|
| 静态且有重叠 | 移动物体给出强假约束，转角暴露新房间，旧面可能已搬走 | 分离静态、未知、争议和遮挡。只有可信历史参与本帧定位 |
| 稠密且重复采样 | 采样相位制造切向假约束，重复结构有多个极值 | 验证有限支撑和对应唯一性，以法向约束几何，用已锚定纹理补切向 |
| 无偏且精准 | 测距、角度与共享面误差不同，外参误差会跨点相关 | 传播独立噪声，消去共享误差，系统偏置要校准或停用 |
| 瞬时采样 | 扫描期间旋转会拉斜墙面 | 先统一时钟、外参与逐点补偿，再检验残差对扫描时间的系统趋势 |

第 8 轮归纳的七个模块在这里分别对应状态流形（§2.1）、时空同步与去畸变（§3）、几何与噪声（第一、二步）、记忆地图与动态隔离（§2.2、第一和第五步）、紧耦合求解与退化（第二、四步）、视觉光度（第三步）、初始化与闭环重建（第五步）。这七项是职责划分，单帧调用顺序以 §3 为准。

### 1.2 第一性原理：增益与结构化噪声的同一性

摘自 `Slam-learn/vol0_reference/02_signal_vs_noise_and_degeneracy.md`（T.2）：

> “只有确认符合模型假设（同一静态刚体表面、准确时间戳、一致的几何或外观模型与正确的数据关联）的观测，才能对状态 $\mathcal{X}$ 与地图 $\mathcal{M}$ 产生正向信息增益；其余不符合假设的观测，无论表面上多密集或清晰，本质上都是噪声（外点）。”

### 1.3 第 7 轮原话：Map 作为前后端唯一结构枢纽

摘自桌面《2026-12-12_LiDAR-SLAM对话轮次纪要.md》第 07 轮用户原话：

> “因为map是所有历史的积累，状态的积累，先验的存储。而前端则是增量，后端则是维护，主要是时序上的，都是利用map的，前端在匹配上利用了map的信息，也就利用了历史的信息，进而吞掉了一部分老旧后端的机制。”

以及判断任何 SLAM 前后端边界的**三个接缝问题**（《后端拆解》第 4–5 节与 `Slam-learn §10.3`）：

1. **本次前端观测关联到了什么？**（裸点云、只进不出烘焙局部盒，还是带可逆归属的多历史物理表面？）
2. **在当前这一次求解里，哪些量是固定参照，哪些量可以动？**（前端冻结 $\mathcal{M}_{t-1}$ 只解当前帧，还是半途篡改同一张图？）
3. **后端把历史轨迹改对之后，修正有没有真正落实回可用地图？**（应按关键帧归属重建局部地图，单改 `T_map_odom` 无法修复局部变形。）

设计归档 `0a5ddbd` 三轮提问原文节选如下。

> 那么，视觉有没有参与呢？视觉可以参与相对应的更新，另外物体的远近对于体素的占据（这是不是回到点云了？）以及射线相关的能否有帮助
>
> 这是两个方向。

> 我有一个问题--图像patch是否可被看作点云？

> 本来就是。。。只是之前你一直注重激光。。。**统一体素－纹理地图本质上就是构造完全满足理想slam环境下的对于真实世界的投影来做特征匹配进而3D重建/语义分类/动态分割，目前的这个**是不是就是少迭代的高斯？基础？不过无所谓了，我们目前有传感器模型以及视觉，二者都原本涉及多视角（统一到map之后就是重访），事实上目前可以开哪些分支？

对应的设计约束是用同一物理面预测 $\hat z^k=h_k(\mathcal M,T)$。激光测距离，图像块提供带空间支撑的光度采样，语义、重建和动态分割消费同源证据。平面反投影的 64 个像素共享平面和姿态，不能作为 64 个独立测距点。占用、存在和可用于静态定位分别记账。体素编号相同也可能发生厘米级的位移。

### 1.4 四个不可违背的定量反例

1. **走廊移动横板反例（`特征体素_从局部几何到ICP选点.md §1`）**：
   直廊侧墙法向 $\pm e_y$、地面法向 $e_z$，前方横板法向 $e_x$。横板前移 $+20\text{ cm}$ 而机器人静止，其雅可比、法向、平整度、旋转杠杆与静止横板**完全一致**。给定先验标准差 $0.20\text{ m}$、9 点各 $\sigma=0.02\text{ m}$、面截距共享误差 $\tau=0.01\text{ m}$，整片创新平方马氏距离仅 $0.9964 < 1$。令 $p=0.20^2, s^2=0.02^2/9+0.01^2$，误作静态时估计增量为 $-0.20p/(p+s^2)=-199.3\,\mathrm{mm}$，报告标准差仅 $\sqrt{ps^2/(p+s^2)}\approx12.0\,\mathrm{mm}$。仅凭该组几何不能判定谁在动。
   **工程铁律**：`先检验关联唯一性、有限支撑域与静态/单一来源可靠性，再决定几何模型，最后才用剩余预算按信息增益选点`。
2. **离散采样相位反例（`对话纪要 第09轮`）**：
   保持机器人和墙静止，采样间距 $50\text{ mm}$，仅把相位差由 $+0.30$ 改为 $-0.30$，点到点 ICP 第一步沿墙会产生 $\pm 15\text{ mm}$ 假位移。故必须投向物理法向释放切向自由度，并用**谱间隔** $\lambda_1 - \lambda_0$ 区分下列按最大值归一化、按降序引用的真薄片 `(1, 0.8, 0.001)` 与单扫描线/细杆 `(1, 0.001, 0.001)`。
3. **写字平墙 vs 白漆楼梯反例（`2026_激光视觉SLAM_面元高斯与自适应纹理.md §1`）**：
   写满字的平墙外观误差大，但**几何是一张平面，绝不允许为拟合文字灰度切出假起伏几何面元**；全白楼梯外观变化极小，但**几何必须切分踏面与立面，否则压成斜坡丢掉锁死前进方向的立面**。
   **工程铁律**：`几何自由度、纹理自由度（可逆潜变量、分辨率与各向异性长宽比）、当前帧观测使用预算 三者必须完全解耦`。
4. **10° 长坡道（《特征体素》§3.2）与匀速直行（本仓库可逆地图规格 §6）**：
   坡角 $10^\circ$ 上沿坡前进 $1\text{ m}$（水平 $+0.985\text{ m}$、升高 $+0.174\text{ m}$）满足 $n^\top u = 0$，盲锁 `地面法向 = 重力` 会压扁长坡；两单位权重法向夹角为 $\Delta$ 时，在其张成的二维平面内，近零夹角才有 $\lambda_{\min} \simeq \Delta^2/2$ 纵向刚度。同时匀速直线运动的比力与角速度与静止无异，**严禁纯靠 IMU 过零门触发 ZUPT**。

---

## 2. 数学与接口合约

### 2.1 坐标、目标与唯一先验

统一目标为
$$
\min_{\mathcal X,\mathcal M}\ \frac12\sum_{ik}w_{ik}\rho\!\left(r_{ik}^{\top}\Sigma_{ik}^{-1}r_{ik}\right).
$$
相关观测按块白化。前端固定历史位姿和地图版本，仅优化当前状态，局部消去共享误差。后端可放开窗口状态和地图参数，固定坐标与亮度规范自由度。重访的 $X_i^{-1}X_j=Z_{ij}$ 与邻帧配准同形。后端改姿后必须重建受影响的地图，不能将同源后验当成独立量测再更新前端。

$T_{AB}$ 把 B 系变到 A 系。下文 W 是前端连续里程计系 `odom_frame`，与 LVFT 全局世界系用 `T_world_odom` 相接。$R=R_{WI},t=p_{WI}$。激光点 $p_I=R_{IL}p_L+t_{IL}$，$p_W=Rp_I+t$。相机外参为 **IMU 到相机**
$$
R_{CI}=R_{CL}R_{IL}^{\top},\qquad t_{CI}=t_{CL}-R_{CI}t_{IL},\qquad p_C=R_{CI}p_I+t_{CI}.
$$
`point_b/body_var` 在激光系，`point_i/cov_I` 在目标 IMU 系，$\Sigma_I=R_{IL}\Sigma_L R_{IL}^\top$。`point_w` 只是预测初值。迭代用 `point_i` 重投影。外参和位姿都只能作用一次。

`StatesGroup` 的 19 列从零计数，$a=$ `inv_expo_time` 本身为逆曝光，无额外取逆。

| 列 | 0–2 | 3–5 | 6 | 7–9 | 10–12 | 13–15 | 16–18 |
|---|---|---|---|---|---|---|---|
| 增量 | $\delta\phi_I$ | $\delta t_W$ | $\delta a$ | $\delta v_W$ | $\delta b_g$ | $\delta b_a$ | $\delta g_W$ |

$R\leftarrow R\operatorname{Exp}(\delta\phi)$，其余各项相加。`operator+` 与 `operator+=` 共用 Sophus，避免旧三标量 `Exp` 对小转角的截断。`operator-` 取 $\operatorname{Log}(R_b^\top R_a)$。令 $\hat x^\kappa$ 表示本轮切点，$(x^-,P^-)$ 始终是 `LidarFrameInput::prior`，定义
$$
r_0^\kappa=\hat x^\kappa\boxminus x^-,\quad
\theta=\operatorname{Log}((R^-)^\top\hat R^\kappa),\quad
(\hat x^\kappa\boxplus\delta x)\boxminus x^-
=r_0^\kappa+J_\kappa\delta x+O(\|\delta x\|^2).
$$
旋转项为 $\operatorname{Log}(\operatorname{Exp}(\theta)\operatorname{Exp}(\delta\phi))$，故
$$
J_\kappa=\operatorname{diag}(J_r^{-1}(\theta),I_{16}),\quad
J_r^{-1}=I+\tfrac12[\theta]_\times+
\frac{1-\tfrac{\alpha}{2}\cot(\alpha/2)}{\alpha^2}[\theta]_\times^2,\quad \alpha=\|\theta\|.
$$
小角时，$1/12+\alpha^2/720$ 是二次项系数的近似。仅在同一对数分支内线性化。$J_\kappa$ 已含逆右雅可比，不能再取逆。旧切空间协方差重置使用的 $J_r(\delta\phi)$ 与这里的导数用途不同。

### 2.2 同一物理表面、两个锚点和三类证据

- `VoxelKey` 为 $\lfloor p_W/s\rfloor$，每格最多 **8** 槽，编号 0–7。`surface_id` 为代内稳定非零编号，跨格只扩展 `occupied_voxels` 和索引。`pack_grid_surface_id` 的三轴 21 位编码无法再塞 3 位槽号，也不能标识跨格面。共享误差按物理面合组，连通物体按 `source_group_id` 做单一来源检查。
- 每个面按关键帧在本地保存支持点与 `Cluster10d`。对正权 $\omega_i$，$z_i=[p_{I,i}^\top,1]^\top$，
$$
M_k^{(I)}=\sum_i\omega_i z_i z_i^\top,\quad
M_W=\sum_k T_{WI,k}M_k^{(I)}T_{WI,k}^\top
=\begin{bmatrix}Q&s\\s^\top&W_s\end{bmatrix},\quad
q=\mu_W=s/W_s,\quad C=Q/W_s-qq^\top .
$$
  10 个独立标量足够做单簇合同变换。单位权时 $W_s=N$。长期矩、当前帧匹配矩、点散布 $C$ 和面参数估计协方差 $\Sigma_\pi$ 含义各异。禁止用 PCA 特征值直接充当三个参数的方差。
- $Cv_i=\lambda_i v_i$，$0\le\lambda_0\le\lambda_1\le\lambda_2$，$n=v_0$。定向沿用历史。小扰动满足 $\delta n\simeq\sum_{i=1}^2v_i(v_i^\top\delta C v_0)/(\lambda_0-\lambda_i)$。须同时通过数量、$\sqrt{\lambda_0}$ 厚度上限、$\sqrt{\lambda_1}$ 跨度下限及 $\lambda_1-\lambda_0$ 间隔下限，并检查间隔相对散布噪声是否显著。最小特征值重根时禁用法向。可按来源帧传播或重采样估计 $\Sigma_\pi$，保留角度与距离交叉项。
- 几何锚点 $q=$ `center_W`，平面常数 `offset_W` 为 $-n^\top q$。纹理锚点 $q_0=$ `tangent_frame.anchor_W`，位于同一名义平面，**允许 $q_0\ne q$**。取 $n_0=n$，正交切基 $B_0=E=[e_1,e_2]$。墙面可取重力上方向的切向投影。水平面先投影旧基，首次选与法向最不平行的坐标轴再投影。改基、翻面、换锚须同步变换 UV、支撑和参数协方差。不能随 PCA 轴任意翻转。
- 矩形外扩 `support_margin_m` 只粗筛，细筛投影足点须落在实测 `support_mask`，不可跨门洞填空。双面或折边需原始点重新分簇。小曲率近似下半径 $\ell$ 的法向偏差约 $\kappa_{\max}\ell^2/2$，据此取 $\ell\lesssim\sqrt{2\epsilon/\kappa_{\max}}$。多帧、足够跨度和稳定谱下达到 `freeze_min_points` 才冻结重复几何拟合。冻结期间仍保留冲突、遮挡和重访证据，修订时重新评估。
- 纹理单独扩覆盖、调分辨率、选低通读取层和增视角。原稿 §5.1 的合成平面在 $u,v$ 方向分别有 21、2 周期/米。同为 512 纹素，`8×64` 和 `64×8` 的亮度均方根误差为 0.13154 和 0.02757。该例只说明表示带宽，不能推断轨迹改善。

### 2.3 五步因果估计

#### 第一步　可信关联先于收益

冻结一次 `FrozenFrontendMapView` 及本扫描的 `LiveSurfaceFrame`。先检查同步、外参和大范围系统偏差，再查时效内的动态框、历史可见性与静态证据。预测点查同格及覆盖邻格，按物理面去重。仅 `tracking_surfaces` 出定位行。`pending_surfaces` 用于确认、争议复核与遮挡。检查有限支撑、谱、厚度、正深度、遮挡和创新，拒绝多候选无法区分、重复纹理多峰及历史失效。新区域、动态、无重叠和几何秩亏分别报告。

对 $x_i=Rp_{I,i}+t$、$r_i=n^\top(x_i-q)$，使用
$$
J_i=n^\top[-R[p_{I,i}]_\times,\ I_3],\qquad
A_i=[(x_i-q)^\top E,\ -1].
$$
在原始预测处计算创新，$P^-_{6}$ 取前六列对应的边际协方差，
$$
s_{p,i}^2=n^\top R\Sigma_{I,i}R^\top n,\quad
S_i=s_{p,i}^2+\sigma_{\rm model}^2+A_i\Sigma_\pi A_i^\top+J_iP^-_6J_i^\top,\quad
r_i^2/S_i\le\chi^2_{\rm gate}.
$$
此式假设条件独立。已知地图和当前状态相关时加入交叉项，未知时保守降权或弃用。$S_i$ 只门控。`Active` 的共享协方差按 `tracking_variance_scale` 放大一次。LVFT 仅补未匹配点，动态框在世界系判断，静态提示保留 `physical_group_hash`。同一采集、同一物理面或无法排除同源的提示不得再作独立信息。

对候选纯激光信息按物体或连通面组做剔除前后方向比较，检查原有弱方向的刚度下降，不能只比较本来就为零的最小特征值。若唯一关键来源缺少多时刻射线、独立相对运动或静态跟踪佐证，隔离该来源并重算候选谱。`single_source_critical` 不等价于动态。大残差、低残差或满秩均不能单独证明静态。

#### 第二步　激光矩压缩、共享面消元与预算

以下省略面号 $j$。$Z$ 每行为 $z_i^\top$。一次线性化内固定关联与权重，$D_r^{-1}=\operatorname{diag}(w_i)$，$w_i=\gamma_i w_{\rho,i}/(s_{p,i}^2+\sigma_{\rm model}^2)$。$\gamma_i$ 为可信度折扣，$w_{\rho,i}$ 为鲁棒权。零权行移除。$D_r$ 不含 $\Sigma_\pi$ 或预测协方差。

$$
M=Z^\top D_r^{-1} Z,\qquad
a_j=\begin{bmatrix}R^\top n\\ n^\top(t-q)\end{bmatrix},\qquad
B_j=\begin{bmatrix}-[R^\top n]_\times&0_{3\times1}\\0_{3\times3}&n\end{bmatrix}\in\mathbb R^{6\times4}.
$$
$r_i=z_i^\top a_j$，$J_i^\top=B_j z_i=[(p_{I,i}\times R^\top n)^\top,n^\top]^\top$。面扰动 $\eta=(\delta\nu_1,\delta\nu_2,\delta h)^\top$ 在 **$q$** 定义，单位为弧度、弧度、米。
$$
(n+E\delta\nu)^\top(x_i-q-n\delta h)
=r_i+(x_i-q)^\top E\delta\nu-\delta h+O(\|\eta\|^2),
\quad U=ZF_j,\quad
F_j=\begin{bmatrix}R^\top E&0_{3\times1}\\ (t-q)^\top E&-1\end{bmatrix}\in\mathbb R^{4\times3}.
$$
$U$ 的第 $i$ 行即 $A_i$。$F_j$ 为 $4\times3$，只有待解的共享块为 $3\times3$。令 $C_r=D_r+U\Sigma_\pi U^\top$，正定时
$$
M_{\rm eff}=Z^\top C_r^{-1} Z
=M-MF_j(\Sigma_\pi^{-1}+F_j^\top MF_j)^{-1}F_j^\top M,
$$
$$
H_{L,j}=B_jM_{\rm eff}B_j^\top,\qquad b_{L,j}=-B_jM_{\rm eff}a_j,\qquad E_{L,j}=a_j^\top M_{\rm eff}a_j.
$$
$b=-g$ 是右端，$E$ 为未乘 $1/2$ 的平方代价。用矩阵分解求解。秩亏协方差用非零平方根列 $S$，以 $F_jS$ 和单位阵替代 $F_j$ 和 $\Sigma_\pi^{-1}$。仅共享截距方差 $\tau_h^2$、独立点方差 $\sigma^2$ 时，法向平移信息为 $m/(\sigma^2+m\tau_h^2)$。不能把这个上界套到所有方向。

**外层循环**。冻结历史版本和原始预测，不冻结 $(R,t)$。每轮从当前切点重建 $a_j,B_j,F_j$、共享块、$M_{\rm eff},H,b,E$。仅在点集、关联、独立噪声投影与鲁棒权全未变时复用 $M$。若法向投影方差随旋转变化，也须按 `point_indices` 回读 `frame.points_body` 重累加。重关联必须重过第一步。禁止缓存初值的有效矩跨轮使用。

**选择**。预留空间、法向覆盖和探索预算。对候选组 $G$，用隔离副本 $P_S$ 从 $P^-_6$ 起步，模拟 $P'=(P_S^{-1}+H_G)^{-1}$。按 $\tfrac12\log(\det P_S/\det P')$ 或 $v^\top(P_S-P')v$ 除以新增计算时间选组。同面追加时用合块前后信息之差。限额截断后按实际点集重建。`select_lidar_and_diagnose` 是 Stage 0 独立标量参考，不能把同面行当独立测量调用它替代组消元。

分别计算 `H_candidate` 和 `H_selected`。对 $D=\operatorname{diag}(\ell_0^{-1}I_3,I_3)$，在 $D^\top H D$ 中查几何弱方向 $U_w$，不混入先验或阻尼。对 $P^-_6=LL^\top$，在 $L^\top H L$ 中查相对先验增益。候选强、已选弱时先补激光覆盖，候选也弱时追加视觉预算。两套谱须在同一切点比较，离开先验中心时将 $P^-_6$ 用 $J_{\kappa,6}^{-1}P^-_6J_{\kappa,6}^{-\top}$ 搬到当前切空间。比较噪声底与方向稳定性，避免把法向噪声误报为刚度。$P_S$ 不回写。

#### 第三步　共面纹理、弱方向与可逆共视

选用切平面直接采样。在名义面上 $X=q_0+E\xi$，$\xi$ 为米制二维坐标。扰动时 $X_m=X+n d$，固定名义切向坐标。由 $(n+E\delta\nu)^\top(X_m-q-n\delta h)=0$ 得
$$
d=\delta h-(X-q)^\top E\delta\nu+O(\|\eta\|^2),\qquad
G_X=\frac{\partial X_m}{\partial\eta}=n[-(X-q)^\top E,\ 1].
$$
这里的高度斜率与法向扰动反号。若确需以 $q_0$ 表示面误差，同基时 $\eta_0=L_q\eta$，$L_q=\begin{bmatrix}I_2&0\\-(q_0-q)^\top E&1\end{bmatrix}$，$\Sigma_{\pi,0}=L_q\Sigma_\pi L_q^\top$。全组统一换基一次。默认所有模态都在 $q$ 消元。

令 $p=R^\top(X-t)$，$y=R_{CI}p+t_{CI}=(x_c,y_c,z_c)^\top$，$u=\pi_\ell(y)$。校正针孔模型在第 $\ell$ 层的投影导数为
$$
J_\pi=\begin{bmatrix}f_{x,\ell}/z_c&0&-f_{x,\ell}x_c/z_c^2\\0&f_{y,\ell}/z_c&-f_{y,\ell}y_c/z_c^2\end{bmatrix},\quad
\frac{\partial u}{\partial\xi}=J_\pi R_{CI}R^\top E.
$$
采用半像素中心缩放时，$u_\ell=(u_0+0.5)/2^\ell-0.5$，焦距按 $2^{-\ell}$ 缩放，主点同像素中心变换。金字塔低通过滤和坐标约定须一致。用切向投影足迹选层和采样密度。逐纹素检查正深度、插值边界、实测支撑、掠射、饱和、重复图案、动态框，以及历史面和本帧实测近景共同形成的深度遮挡。被剔出的前景仍能挡住背景。`VisibleTexels::indices` 只对当前切点有效，部分遮挡不得放行整块。

取校正亮度 $y_I=a I_\ell(u)+b$，$a=$ `inv_expo_time`，本骨架固定 $b=0$。潜在纹素亮度为 $c$，残差 $r_V=y_I-c$。令 $w=a\nabla I_\ell(u)^\top J_\pi R_{CI}$，则
$$
J_{V,0:5}=w\big[[p]_\times,\ -R^\top\big],\qquad
J_{V,6}=I_\ell(u),\qquad J_{V,\eta}=wR^\top G_X,\qquad J_{V,c}=-1 .
$$
其余状态列为零。关闭曝光估计时固定 $a$，量测第 6 列置零。Stage 0 `score_and_select_visual_patches` 中 B 系取 I 系，`image_grad` 传 $a\nabla I_\ell$，焦距用当前层值。它只返回前六列。`VisualTexelRow` 保存当前层原始梯度、状态和面扰动行。每轮重投影、采样、求梯度和核验可见性，不能用块中心梯度替代整块。

`SelectedVisualTexel` 保留块、行优先纹素下标、层和分数。质量合格后，按 $\|R_V^{-1/2}J_{V,0:5}D U_w\|_F^2$ 与增量耗时分配额外预算，$R_V$ 是相应光度创新的条件噪声块。保留基础视觉预算，限制像面网格、同面和同源贡献。评分只用于选取，不再乘入统计权重。

**视觉运动反证**。归档第一轮取 $f_x=607.8$ 像素，在 $Z=2$ m 处横移 1 cm 可产生 $\Delta u\approx f_x\Delta X/Z=3.04$ 像素，即使仍在同一格。`motion_matches` 保存独立匹配位置 $u_{\rm obs}$，用其他可信来源约束自运动，计算 $e_v=u_{\rm obs}-\pi(T_{CW}X)$ 及 $e_v^\top\Sigma_v^{-1}e_v$。$\Sigma_v$ 含匹配、姿态与深度误差。排除遮挡和曝光影响后，多块连续同向异常才降低下帧两模态共用的静态可信度。反证不能更新静态纹理均值。

**潜变量与共享误差**。每个纹素使用独立有效历史。条件于位姿和面参数，令历史校正亮度为 $y_i$，独立精度为 $w_i$，$h=\sum_{i\in H}w_i$，$\bar y=\sum w_i y_i/h$。本帧精度为 $w_c$。对 $\sum_{i\in H}w_i(y_i-c)^2+w_c(y_I-c)^2$ 消去 $c$ 后，当前与历史差 $y_I-\bar y$ 的精度为
$$
w_{\rm eff}=\frac{w_ch}{w_c+h},\quad
\sigma_{\rm ind}^2=w_c^{-1}+h^{-1}.
$$
$K$ 个等方差独立历史给出相对权 $K/(1+K)$，$K=0,1,3,9$ 分别为 $0,0.5,0.75,0.9$。无历史只建证据，不求均值、不出定位行。重采样、重复像素和同帧重复投影不能增加 $K$。异方差、相关曝光或共姿误差不得按视图数硬套。

同面历史随面参数重投影时，差分行的面列为 $A_V=J_{V,\eta}-\sum w_iJ_{i,\eta}/h$。$\sigma_{\mathrm{geo},j}^2=A_V\Sigma_{\pi,j}A_V^\top$ 是灰度平方量纲的边际增量，仅可用于边际诊断、门控或独立单行近似。多行还包含非对角项及激光与视觉交叉项 $A_i\Sigma_\pi A_V^\top$。固定历史条件下只用当前新增差分，不重复累加历史内部散布。若放开历史位姿或曝光，须对相关块联合白化、消元并扣除已入图历史信息。无法恢复相关性时保守限制或弃用。

**联合消元**。对共面激光从未消元的 $M$ 构造下列块，状态补零至 19 维。
$$
H_{xx}=B_jMB_j^\top,\quad H_{x\eta}=B_jMF_j,\quad H_{\eta\eta}=F_j^\top MF_j,\quad
g_x=B_jMa_j,\quad g_\eta=F_j^\top Ma_j.
$$
加入光度差分行 $[J_{V,x},A_V]$ 和独立权，再加一次面先验 $C=H_{\eta\eta}+\Sigma_\pi^{-1}$。同一切点只消一次
$$
H_j=H_{xx}-H_{x\eta}C^{-1}H_{\eta x},\qquad
g_j=g_x-H_{x\eta}C^{-1}g_\eta .
$$
不得再加纯激光 $H_{L,j},b_{L,j}$ 或把 $\sigma_{\mathrm{geo},j}^2$ 塞进独立方差。奇异面先验同第二步处理。

`CurrentImage` 是本帧只读校正灰图。每个有效来源以 `ReferenceImage::evidence` 持有一份自有零层灰图、内参、关键帧号、位姿、协方差与曝光，另记相机号、原始时间、外参与标定版，可按需重建金字塔和梯度。`SurfaceTexelPatch::Texel::views` 通过 `TexelObservation` 索引共视帧、原像素、层、局部 UV、强度及独立方差。均值与精度都是可撤销缓存。`observed_texels` 仅提交终态复核的新采样，首见面用 `candidate_index` 绑定。`reference_image` 可在首见面尚未拟合时保存共视来源。改姿后重投影、剔除遮挡并重算统计，禁止单帧烘焙替代共视记录。

**只在独立修订时精化持久几何**。参考相机用 $n_r^\top X_r=d_r>0$，单应为 $K_c(R_{cr}+t_{cr}n_r^\top/d_r)K_r^{-1}$。纯旋转可约束姿态，不能提供面深度或法向信息。局部窗口须有平移视差、二维纹理、去规约后消去姿态和曝光仍有足够信息，且原始激光簇厚度和留出残差通过复核。先只更新融合面法向两维，保留原始激光矩。前端的共享误差消元不写回持久几何。

#### 第四步　单一先验和联合求解

纯激光试算 $x_L$ 只提供初值。所有外层迭代从同一 $(x^-,P^-)$ 计算
$$
\Lambda_0=J_\kappa^\top(P^-)^{-1}J_\kappa,\qquad
g_0=J_\kappa^\top(P^-)^{-1}r_0^\kappa,\qquad
(\Lambda_0+\sum_j H_j+H_Z+\Lambda_{\rm damp})\delta x
=-(g_0+\sum_j g_j+g_Z).
$$
更新 $\hat x^{\kappa+1}=\hat x^\kappa\boxplus\delta x$，检查实际代价、收敛与有限性。真实退化时对可疑测量的行和残差一致降权或投影，保留未观方向的不确定度。阻尼只参与步长控制。终态在最终切空间重线性化，以不含阻尼的有效信息逆作为局部协方差近似，不能再重置一次。鲁棒权、关联选择和相关地图误差下仍须实测一致性。

静止假设每帧至多更新一次。`control.soft_zupt_enabled` 与 `unified_map.zupt_enabled` 同时允许才可加入 $r_Z=v_W$、第 7–9 列为单位阵的软约束。后者默认关闭。用 `imu_window`、新鲜且持续为零的命令、`control_allows_stationary` 及可信静态参照实测的位移或视差，检查潜在运动方向可观性和连续帧滞回。证据不足须显式置 `lv_observable=false`，不能沿用 Stage 0 默认真值和零位移。匀速无法排除时记 `velocity_uncertain`，禁止事后改速度或再收缩协方差。若加入静止角速与重力倾角行，按传播器 $a_W=Rf_I+g_W$ 取静止比力 $f_I=-R^\top g_W$，与第 06 篇中重力方向简写区分。须处理与传播复用相同 IMU 样本的相关性。选择和动态分流配置均不能绕过可信性检查。

#### 第五步　初始化、负射线与单次原子提交

- `Reject` 为默认。空点、初始化未完、数据失配、外参失效或跟踪不收敛时不写图、不发布成功后验。正常传播的先验保留。`Bootstrap` 只在建图或显式重置后的初始化期开放，要求有效、稳定、时间连续且不确定度受控的先验。只按原始先验保存候选证据，不得冒充收敛定位。
- 第一个有效采集将未见且无动态冲突的点放进 `candidate_lidar_points`。分簇建号进入 `Candidate`，不足拟面时保留局部支持点。第二次独立采集从 `pending_surfaces` 做跨帧确认，未成面时在提交端用保留点重新分簇。每个重置代、关键帧、物理面最多记一次命中，按 `DeskewedReturn::scan_stamp_ns` 追溯原始扫描头，同一扫描跨图像切片、重排或重发都不能多投票。逐点校准采样时间 `stamp_ns` 仅用于时序。混合来源的降采样质心不能单独证明新增命中，须回查归属明确的有效实测束。穿空同样按原扫描去重。几何、覆盖和静态检查通过且至少两次独立命中才升 `Active`，共享方差放大 4 倍。该帧提交后才可见，最早第三帧参与跟踪。首次晋升即关初始化，不能因水位已非零提前关闭，也不能在丢跟踪时重开。至少三次独立命中、跨度至少 500 ms、有跨视角支撑且无冲突才升 `Verified`。短窗仅用可信 `Active` 补充 `Verified`。外部 LVFT 和长期锚点仍仅接收 `Verified`。不能直接把核心逐簇计数当成充分条件。
- `Tracking` 必须有通过健康检查的收敛终态。两种提交均要求 `state_valid`、`pose_valid` 和 `extrinsic_valid`，初始化时 `final_state=frame.prior` 且 `converged=false`。定位子集与写图子集分开。`static_lidar_points` 只含终态复核的静态点。首见点继续积累候选。已知动态、争议、遮挡与关联不明的点不写进静态面。不得把本帧图像以当前历史参与本次求解。
- `measured_returns` 来自去畸变时保留的实际发射原点与回波终点，两者同在目标 IMU 系，保留时间和有效性。不能用体素质心造射线。`lio.ray_max_range_m` 与 `lio.ray_angular_resolution_rad` 须来自真实传感器，有效值为正。默认零表示未知，禁止据此退役历史面。角采样间隔与测角噪声 `lio.beam_err` 不可混用。终态变到 W 系后令 $o$ 为原点，$u_r$ 为单位方向，$r_s=n^\top(q-o)/(n^\top u_r)$。仅检查有效视场、量程、正向交点距离、入射余弦、实测支撑及无遮挡路径。裕量 $\Delta$ 至少覆盖配置下限、测距与位姿不确定度、距离乘角分辨率及掠射放大。$r_{\rm hit}<r_s-\Delta$ 为近景遮挡，保护背景。$r_{\rm hit}>r_s+\Delta$ 且穿过可信内部才可记 `RayAssociation::is_hit=false`。近邻一致才记命中，缺测、边界和无效回波均不作穿空。
- 命中与点簇去重。独立穿空默认一次转 `Disputed`，两次经不同视角确认转 `Archived`，立即停止争议面定位。保留恢复证据，重新证实后方可恢复。存在、占据、静态概率分开更新，纯光度变化不能单独清除几何。离线未来帧验证不可进入当前决策。
- 单写者比较 `batch.base` 的快照、重置代、标定版、位姿修订、水位和依赖摘要，核对帧身份与单调时间。拒绝时整批不变。成功时一次发布证据、后验、生命周期、纹理、裁剪和索引，同一帧仅一个 `T_W_I`。视图按代隔离。原始点、射线、共视图及旧视图按半径、时间、数量和字节预算留存，超窗材料须可恢复或拒绝依赖它的修订。
- `apply_backend_delta` 校验基版、依赖、参考帧及覆盖范围。通过 `base_snapshot_id` 查回保留的基版元数据，不能假设提案自带依赖摘要。新增观测必须重放至当前水位或整批拒绝。仅在帧间切锚，用同一参考帧配对 $T_{\rm map,odom}=T_{\rm map,I_k}T_{\rm odom,I_k}^{-1}$，将后端修订转到本地连续系。若改变本地坐标基准，先验、协方差和视图须同步换基，输出平滑不得反馈。按修订位姿重建局部矩、支撑、占据、射线判交、共视与纹理，撤销错误归属，不能直接从截断后的概率倒减。整体成功才换版。单独调用 Stage 0 `commit_backend_delta` 或只发布全局刚体修正都不满足本契约。`trigger_reset` 只负责地图换代。重置的调用者还要清除待交接帧并重建估计器以清空滞回，旧作业不得回灌。

## 3. 两步同步和单次交接

1. `img_cbk` 保留原始整数纳秒与图像身份。校准目标为 $T=t_{\rm header}+$ `img_time_offset` $+$ `exposure_time_init`。最后一项为时间偏移，和逆曝光状态 $a$ 无关。`stamp_ns` 取同一个 $T$ 四舍五入转纳秒，不能反算原始消息身份。
2. `LIVO` 下 `sync_packages` 先等点云和 IMU 端点覆盖 $T$。仅消费 $(T_{\rm last},T]$ 的 IMU，保留更晚样本。无可用样本时放弃该图像。端点覆盖不能证明区间内部无缺口。Ouster 按点时刻严格小于 $T$ 切分，后续残片在每个边界再次切分并重定时。瞬时点云的 5 ns 容差仅处理时钟舍入。完整扫描水位只认证覆盖，不能推断自由空间。
3. `LioSelected → ImuProcessed → LioReady`。`processImu` 仅在这一步调用 `Process2`，传播到 $T$ 并去畸变。重力对齐后复制 `state_propagat = _state`。`handleLIO` 冻结本扫描的 LVFT、控制窗口、原始回波和降采样候选。`pending_frame_` 独占本对先验与协方差、代号、标定版、时间与帧号。此时图像仍在队首，禁止试写地图、提取当前视觉历史或发布定位。
4. `VioSelected → VioImuProcessed`。再次同步只核对原始纳秒、校准时间和图像身份并取出同一张图，不等待新扫描或 IMU。图像包 `m.imu` 为空，`m.lio_time=m.vio_time=T`。主循环仍进入 `processImu`，但只检查交接并返回。两阶段间到达的 IMU 留在队列，不能重采样、重跑零时长传播、清空点云或覆盖先验。
5. `handleVIO` 只消费一次交接包。针孔灰图按实际标定缩放和校正，其他模型不生成光度行。单次读取冻结视图并核对代号和标定版。`estimate_frame` 决定模式与归属。`lidar_admitted/visual_admitted` 表示证据允许入库，和定位是否使用分开。桥接按同一终态填姿态和协方差，移动原始回波到批次后最多调用一次 `commit_frame_observations`。初始化、空点、身份变化、停止及失败须退役本对。`ONLY_LIO` 在扫描末端直接调用同一入口，图像为空。
6. 仅成功跟踪提交才更新状态、发布导航点云与里程计。`used_visual` 只表示实际保留光度约束。动态点由 `dynamic_points_W` 经 `pubDynamicCloud` 发到 `/dynanav/slam/dynamic_cloud`，坐标为 `odom_frame`。后端快照沿用 `static_lidar_points[].point_index`，排除未知与动态。`SnapshotBridge` 是可选外送，回灌须另接显式修订入口。`on_lio/on_vio` 检查修正前后健康，不写滤波状态。

旧配置 `common.same_pair_vio_handoff=false` 在本分支告警并按同对运行。通用 LIVO 同样强制 IMU 端点覆盖，Ouster 仍要求显式 `common.require_complete_imu=true`。LVFT 框最长 500 ms 并受自身到期时间约束，静态面最长 1 s。LVFT 只提供外部候选，包围盒不能证明精细支撑或独立性。若不能独立复核则不得加入信息矩阵。

## 4. 交给 DSH 的实施和验收边界

截至 2026-12-15，`LIVMapper::runUnifiedEstimationAndCommit` 已接入 `UnifiedFrontendEstimator` 的单先验联合求解与 `UnifiedFrontendMap` 的冻结查询、五态表面和终态原子提交。初始化只积累候选，收敛跟踪才发布后验，失败帧拒绝写图。后端修订接口已实现当前基版校验和有界重放，按修订位姿与重放时的地图重新判交。该接口由 C++ 测试覆盖，真实包在线后端回灌仍待联调。第 06 篇中的高纹理细化在这里仅细化外观，几何切分仍须有几何证据。后端显著跳变通知阈值不决定是否重建历史。

- 先交可独立运行的 C++ 数值与生命周期测试。非单位姿态、非零外参、非零先验偏移和 $q_0\ne q$ 下逐列中心差分，先验、激光、光度、曝光和面扰动最大绝对误差小于 $10^{-6}$。在良态固定样例上逐轮对比稠密白化与 Woodbury 的 $H,b,E$，最大绝对误差小于 $10^{-10}$。覆盖异方差、秩亏、切点变化、同面跨模态联合消元及 $K=0,1,3,9$。核心 `ctest --repeat until-fail:3`。
- 复现第 1.4 节四组反例。单一移动横板复现错误基线后应隔离未证来源，不能以低创新判真。另测落在门洞内、重复纹理、未知近景遮挡、跨桶同面、同格多面、零重叠、非零命令与 0.5 m/s 匀速。记录候选和已选谱、选点耗时、跨帧误触发及动态漏入静态图的数量。
- 注入初始化、跨边界残片、单个新 IMU、图像换序、过期快照和提交失败。核验首次建槽、独立晋升、跨代拒绝、同帧无自匹配。令视觉显著改变终态，激光与纹理写入锚点差应为 0.00 mm。验证撤回和从原始证据重放等价、失败整批回滚、裁剪上界与旧视图寿命。
- 在相同冻结配置、时钟、外参和输入下，用 `M3DGR_Dynamic01`、`M3DGR_Dynamic03` 对比 `third_party/fast_livo2` 与本实现的 `ONLY_LIO`、`LIVO`。独立校准与评测分离。分别报告在线和后端最终轨迹、覆盖率、失败段、无尺度 Umeyama 刚体对齐 ATE、1 m 和 10 m 分方向 RPE、可验证自由度的 NEES、留出几何与下一帧投影误差。固定轨迹与在线闭环分表。不得用评测真值选点或补造缺失的姿态真值。
- 10 Hz 目标下前端平均耗时不超过 30 ms，同时报告 P95、队列积压、内存和丢帧。真实包与 Isaac 在线物理验收分别记录。新增拆分件目标不超过 850 行、85,000 字节，守护上限 900 行、90,000 字节。`unified_map_core` 保持 C++17 与 Eigen 边界。不得把 ROS、PCL、OpenCV 引入核心。
