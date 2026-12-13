# 统一可逆四态体素-纹素与 4D 记忆 LIVO SLAM 架构规格

> 状态：**正式架构与验收规格（Phase 1–2 C++17 核心内核已在 `unified_map_core/` 实现并完成单测；分支 `feat/slam-unified-reversible-map @ e8eaf16` 已在 `M3DGR_Dynamic01/03` 完成 10 Hz 动静点分流与局部可逆生命周期原型实包验证，完整唯一枢纽替换、视觉实包闭环及隔离消融尚在推进——详见 §11）**。本文档结合 `exp/unified-live-map-v2` 在 `M3DGR_Dynamic01` / `M3DGR_Dynamic03` 实测暴露的结构瓶颈，参考 [`hk865/Slam-learn`](https://github.com/hk865/Slam-learn) 的统一目标母式与双轨可逆理论，并完整吸收两轮一致性审查要求（多视角 `V + I + 贴合纹理` 共享体素几何精化、防匀速误触发 ZUPT、完整 6-DoF 视觉雅可比选点、双矩阵退化区分、原子 `MapSnapshot` 提交契约及 4D 观测阶段账本），确立可逐步取代 FAST-LIVO2 三套割裂地图的新 SLAM 架构基准。

---

## 1. 背景与演进动机：从三套割裂地图走向单一可逆枢纽

在 `exp/unified-live-map-v2` 上通过 `M3DGR_Dynamic01`（`frontend_live` `0.1384 m`、`final` `0.1410 m`）与 `M3DGR_Dynamic03`（`frontend_live` `0.1772 m`、`online_live` `0.3246 m`）的 1× 实时 MCAP 验收中，验证了 `LVFT` 与跨进程隔离的可用性，但同时也把传统 FAST-LIVO2 单体结构的瓶颈彻底量化：

1. **三套不可互相修订的地图并存**：前端 `VoxelMapManager` 将点与 `8×8` Patch 匿名烘焙进 `camera_init` 系；后端 `SlamBackend` 维护一套 `MapStore` 关键帧点云；`VerifiedMapCore` 在纯 Python 中再重算第三套射线/体素表，受 $O(N)$ 重建与串行开销所限不得不通过短队列丢弃近 `50%–70%` 关键帧的细粒度入库。
2. **`T_world_odom` 外衣补丁无法反哺前端**：后端回环与 Planar BA 修正全局位姿后，前端局部地图仍冻结在飘歪坐标系下，`LVFT` 只能给未命中点打补丁，前端无法直接受益于后端修订后的几何精度。
3. **固定步长伪事件与单帧不可逆污染**：固定 `10`/`50` 帧触发 BA 未与退化/重访真正耦合；磁盘 ASCII `points_lidar.pcd` 序列化增加跨进程复制开销。

因此，本架构将系统收敛到同一加权鲁棒最小二乘母式之上：

$$\min_{\mathcal{X},\,\mathcal{M}} \sum_{(i,k)\in\mathcal{E}} w_{ik}\,\rho\!\left(\|r_{ik}(\mathcal{X},\mathcal{M})\|_{\Sigma_{ik}}^2\right)$$

前端（单步/短滑窗）、后端（非连续重访配准、鲁棒 PGO、局部/全局 BA）与记忆账本**共用唯一一份 C++17 可逆体素-表面枢纽 `UnifiedReversibleMap`**，只通过**自由变量维度、时间窗口与提交原子性**区分快慢职责。

---

## 2. 观测证据与融合几何估计分离，以及真实复杂度契约

### 2.1 三层分离存储（严禁视觉精化篡改激光统计）

为了使后端位姿修订、多视角纹理法向精化与动态清除完全可逆，每个表面与体素把**原始观测证据**与**融合表面估计**严格拆分保存：

| 数据层 | 具体存储内容 | 写入时机与不可篡改约束 |
|---|---|---|
| **① LiDAR 观测证据** | `SurfaceID × KeyframeID -> Cluster10d`（齐次二阶矩 $C_{jk} = \begin{bmatrix} Q & s \\ s^\top & W \end{bmatrix}$）+ 各关键帧 IMU 局部系支持点 ${}^I\mathcal{P}_k$ + 原始命中/未遮挡穿空射线记录 | 关键帧提交时按关键帧锚定写入；视觉法向精化**禁止回写修改 `Cluster10d`**，确保激光观测来源随时可独立回溯 |
| **② 视觉观测证据** | 多视角 `VisualPatchEvidence`（`keyframe_id`、$T_{C_k W}$、内参、线性曝光 $(a_k, b_k)$、相机位姿协方差 `pose_cov_6x6`、局部样本坐标/灰度/梯度 $\nabla I$ 与视线方向） | 按视差、梯度质量与共同可见性筛选后入库；仅存观测事实，避免单帧烘焙误导全局 |
| **③ 融合几何估计** | `FusedSurfaceEstimate`（`surface_id`、`anchor_keyframe_id`、世界系质心 `center_W`、单位法向 `normal_W`、有向偏移 `offset_W`、参数协方差 $\Sigma_\Theta \in \mathbb{R}^{3\times 3}$、递增 `version`、冲突分裂标志 `needs_split`） | 仅由 LiDAR 聚合分布初始化，或经多视角 V+I 联合检验并满足 LiDAR 几何支撑一致性后发布新 `version` |

### 2.2 精确操作复杂度表（避免伪 $O(1)$ 承诺）

对 10 标量充分统计量与派生图层的算法复杂度作严格界定（参见 [BALM2 / `Slam-learn` §10.1 & §11.3](https://github.com/hk865/Slam-learn)）：

| 操作 | 真实复杂度 | 工程落地说明 |
|---|---|---|
| 向已知 `Cluster10d` 追加单点 / 刚体变换 $T C_{jk} T^\top$ / 两簇合并 $C_1+C_2$ | **$O(1)$** | 不依赖原始点数 $N_i$，可常量时间求均值与散布 |
| 后端微调 $K$ 个关联贡献的累加重组 | **$O(K)$** | 随受影响 `(SurfaceID, KeyframeID)` 对数线性增长 |
| 位姿大幅修正导致 $N_d$ 个支持点跨体素边界重分桶 | **$O(N_d)$ + 空间索引开销** | 必须回读对应关键帧保存的 IMU 局部系支持点 ${}^I\mathcal{P}_k$ 重新体素化，10 标量无法单独恢复跨桶点 |
| 射线穿空、截断对数几率、2.5D 占用与 ESDF 重建 | **随受影响射线与空间区域增长** | **截断 Log-Odds（如 $\operatorname{clip}(4+4)=5$）不可靠加减法逆向撤销**（$5-4=1 \neq 4$），位姿修订后必须重放受影响区域的原始射线命中/穿空证据 |
| 局部滑窗与全局平面 BA | **随自由状态数、共视连接结构与迭代步数增长** | 按局部/重访/全局三级调度并限并发 |

---

## 3. 三轴正交体素状态与新区域冷启动机制

将“是否被占据”、“是否适合长期定位”与“当前生命周期”解耦为三个正交轴：

1. **当前占用轴**：截断对数几率 `occupancy_log_odds` $\in [L_{\min}, L_{\max}]$，由未遮挡射线命中/穿空累积（仅作原始证据聚合视图，重投影时从原始射线重算）。
2. **长期静态适配度轴**：`static_prior`（语义与多视角结构稳定先验）、独立视角分布与残差单峰性（双峰即触发分裂或拒绝晋升）。
3. **生命周期状态机（`LifecycleState`）**：

| 状态 | 进入条件 | 前端跟踪查询资格 | 长期地图与回环资格 | 说明 |
|---|---|---|---|---|
| `Candidate` | 新观测首次命中未建档区域（需先校验当帧位姿与测量质量） | 否（$w_{\text{static\_SLAM}}=0$） | 否 | 保护未参配盲区观测只建档、不盲目拉偏位姿 |
| `Active` | 在局部短窗内获得足够独立几何命中且残差一致、无可靠穿空（尚不足长期时间跨度） | **是（带保守方差放大）** | 否 | **解决空地图与快速拐入新房间时的冷启动失约**；跟踪查询集合固定为 **`Verified` 优先 + 近期可信 `Active` 补充** |
| `Verified` | 满足时间跨度 $\Delta\tau_{\text{verify}}$、最低累计命中数、跨视角支撑且穿空反证为零 | **是（完整精密权重）** | **是** | 唯一允许参与长时重访检索与全局平滑的静态骨架 |
| `Disputed` | `Verified` 表面遭高置信未遮挡穿空，立即退权止损 | 否（权重清零） | 否（撤回静态约束） | 若后续证实为误判且重新稳定命中可恢复；否则推进归档 |
| `Archived` | 经充分独立穿空确认原有物体已离开 | 否（$w_{\text{static\_SLAM}}=0$） | 否（写入 4D 历史区间） | 移出静态 SLAM 残差，点簇与历史存在区间转入 4D 记忆账本，不从历史记录抹除 |

### 穿空退权的五重严格验证（遮挡不等于消失）

判定一次激光射线穿空是否足以把 `Verified` 表面打入 `Disputed` / `Archived`，必须**全部**满足：
1. 目标表面处于当前扫描有效视场（FoV）与最大可靠测距内；
2. 射线实际实测击中深度明显大于表面距离 $d_{\text{ray\_hit}} > d_{\text{surface}} + \Delta_{\text{margin}}$（被近处行人/货箱遮挡时 $d_{\text{ray\_hit}} < d_{\text{surface}}$，**绝不清空后方墙面**）；
3. 射穿位置避开表面边缘掠射边界；
4. 当前帧位姿协方差与外参标定版本合法可信；
5. 达到独立的跨扫描穿空次数下限（`Candidate` 被穿空或未命中不自动等同于动态行人，仅清理或降噪，避免污染动态跟踪器）。已确认动态点的 `w_static_SLAM = 0`，但其观测继续流入局部避障占用层与动态追踪层。

---

## 4. 多视角 V + IMU + 贴合纹理对共享体素几何的反向精化

区别于原版 `FAST-LIVO2` §V-E 仅服务于视觉 `warp` 的局部法向微调，本架构使**视觉与 IMU 协同精化由 L/V 共同消费的 `FusedSurfaceEstimate`**，并严格限制在有效工况内：

### 4.1 跨视角单应光度约束与联合目标

在参考相机系中局部平面参数化为 $n^\top X = d\;(\|n\|=1,\;d>0)$。参考像素 $u$ 对应归一化射线 $v = K_r^{-1}\tilde{u}$，平面交点 $X_r(u;n,d) = \frac{d}{n^\top v} v$ 经相对位姿 $(R_{cr}, t_{cr})$ 投影至目标视角 $c$ 的像素坐标：

$$w(u; n, d, R_{cr}, t_{cr}) = \pi\!\left(R_{cr}\frac{d}{n^\top v} v + t_{cr}\right), \qquad r_{c,u} = \mathcal{I}_c(w) - \bigl(a_{cr}\mathcal{I}_r(u) + b_{cr}\bigr)$$

在局部关键帧窗口内最小化联合目标：

$$\min_{\mathbf{X},\,\Theta,\,\beta} \; E_{\mathrm{IMU}}(\mathbf{X}) + E_L(\mathbf{X}, \Theta) + E_V(\mathbf{X}, \Theta, \beta) + E_{\mathrm{prior}}$$

其中 $\mathbf{X}$ 为关键帧位姿/速度/零偏，$\Theta$ 为共享表面几何（第一版固定 LiDAR 锚点 `center_W`，先优化法向切向 $2$ 个自由度，再视消融逐步放开偏移 $d$），$\beta$ 为光度曝光参数。

### 4.2 有效物理前提与防扭曲安全门

1. **必须存在有效平移视差基线**：由单应 $H_{cr} = K_c\!\left(R_{cr} + \frac{t_{cr} n^\top}{d}\right)K_r^{-1}$ 可知，当 $t_{cr} = 0$（纯原地旋转或光心近乎重合的多摄旋转）时 $H_{cr}$ 与 $(n, d)$ 完全无关，因此必须校核 $\|t_{cr}\| / d \ge \tau_{\mathrm{parallax}}$，纯旋转帧禁止触发表面几何更新。
2. **边缘化相机状态不确定度**：消除相机状态块后的有效表面几何信息为
   $$H_{\Theta,\mathrm{marg}} = H_{\Theta\Theta} - H_{\Theta X} H_{XX}^{-1} H_{X\Theta}$$
   IMU 抑制了跨帧旋转/平移不确定度（压低第二项减损）；若参考特征无纹理、仅有单向条纹（孔径问题）或高光反光，则直接拒绝该表面更新。
3. **与 LiDAR 几何一致性校验及双路径分工**：
   - **实时路径**：选择能补当前 6-DoF 弱方向的视觉观测实时更新当前状态；
   - **局部地图精化路径**：当某共享表面积累了新视差视角与高梯度清晰纹理且预期方差可显著下降时触发法向 2-DoF 精化；精化结果必须在对应关键帧 `Cluster10d` 上满足面厚度与残差门限；若多视角光度残差持续无法由单一平面解释，置 `needs_split = true` 交由体素分裂生成多表面，而不是强行扭曲单个平面去迁就两个真实表面。

---

## 5. 双矩阵退化诊断、完整视觉雅可比评分与一致前端求解

### 5.1 双信息矩阵分离：候选潜力 vs 已选覆盖

若先做信息选点再看结果 $H_L$ 偏弱，容易把“选点预算过小”误判为“场景退化”。前端在门控阶段同时累加两个尺度归一化后的 $6\times 6$ 矩阵（$D = \operatorname{diag}(\ell_0^{-1} I_3, I_3)$）：

$$H_{L,\mathrm{candidate}} = \sum_{i\in\mathcal{C}} J_i^\top R_i^{-1} J_i, \qquad H_{L,\mathrm{selected}} = \sum_{i\in\mathcal{S}} J_i^\top R_i^{-1} J_i$$

| $\bar{H}_{L,\mathrm{candidate}} = D^\top H_{L,\mathrm{candidate}} D$ | $\bar{H}_{L,\mathrm{selected}} = D^\top H_{L,\mathrm{selected}} D$ | 诊断类别 | 优先响应动作 |
|---|---|---|---|
| 强（$\lambda_{\min} \ge \epsilon_d$） | 强（$\lambda_{\min} \ge \epsilon_d$） | `WellConditioned` | 维持基础少量视觉预算，不无谓扩算力 |
| **强** | **弱**（$\lambda_{\min} < \epsilon_d$） | `SelectionCoverageDeficit` | **先扩充 LiDAR 弱向方向桶覆盖**，非直接判环境退化 |
| **弱** | **弱** | `TrueGeometricDegeneracy` | 按弱特征子空间 $U_w$ 计算视觉雅可比评分，追加视觉预算 |
| 弱且视觉补全后仍弱 | 弱 | `JointObservabilityDeficit` | 保留弱方向协方差不确定度，禁止向持久地图强写错误置信 |

### 5.2 选点方差、创新门控与隔离原则

- 严格区分**测量总方差** $R_i = \sigma_{\mathrm{point},i}^2 + A_i \Sigma_\pi A_i^\top + \sigma_{\mathrm{model},i}^2$ 与**门控创新方差** $S_i = J_i P^- J_i^\top + R_i$（其中 $r_i^2 / S_i \le \chi^2$ 作异常关联门控）。
- 对数行列式边际收益采用测量方差作分母，且选点内部仅更新隔离工作协方差 $P_{\mathcal{S}}$（绝不写回或提前耗散主滤波器的 $P^-$）：
  $$\Delta g_i = \frac{1}{2}\log\!\left(1 + \frac{J_i P_{\mathcal{S}} J_i^\top}{R_i}\right)$$
- **可终止停机条件**：用**边际信息增益低于下限 $\Delta g_{\max} < \tau_{\mathrm{gain}}$**、**目标弱方向预测方差达标**、**方向覆盖达标**或**特征数/耗时预算用尽**判定停止（彻底淘汰无上界的“特征值饱和”判据）。

### 5.3 完整 6-DoF 视觉雅可比弱方向评分与一致更新

二维图像梯度 $\nabla I_j$ 不能直接与三维法向或六维弱方向 $u_{\mathrm{weak}}$ 求内积；必须通过像素投影与相机外参把六维位姿扰动 $\delta\xi = D\delta z$ 映射为像素位移 $\delta u_j = \frac{\partial u_j}{\partial\xi} D u_{\mathrm{weak}}$，以完整视觉雅可比定义候选 Patch 得分：

$$J_{V,j} = \nabla I_j^\top \frac{\partial u_j}{\partial \xi} \in \mathbb{R}^{1\times 6}, \qquad s_j = \left\|R_{V,j}^{-1/2} J_{V,j} D U_w\right\|_F^2$$

选片同时限制图像网格空间重复与同一物理面来源重复；当墙面无纹理或条纹梯度正交于 $\delta u_j$ 时，$s_j \approx 0$ 且质量门拒绝选入（零虚假置信度）。视觉计算预算调度因子（如基础预算 + 按退化程度追加）与多视角潜变量信息折减，**严格与优化器统计残差噪声协方差 $R_{V,j}$ 解耦**。

前端求解默认采用单一连续路径与先验严格自洽的 **L $\rightarrow$ V 顺序更新**：

$$(x^-, P^-) \xrightarrow{\text{LiDAR 选中集 }\mathcal{S}} (x_L, P_L) \xrightarrow{\text{基础+弱向视觉补集}} (x^+, P^+)$$

即使 LiDAR 良态也维持低开销基础视觉关联（避免退化阈值附近频繁启停参考 Patch 失效），低质量图像帧则可把实际视觉增量权重降至 `0`。

---

## 6. 防匀速误触发的多模态静止假设检验（ZUPT）

在刚体或腿足载体上，去偏比力静态模长满足 $\|f_m - b_a\| \approx g \approx 9.81\,\mathrm{m/s^2}$ 而非零；且**“去偏角速度 $\approx 0$ 且比力恒定”仅对应惯性系常速度（匀速直线运动）条件，无法区分静止与匀速前向巡航（如走廊 `0.5 m/s` 等速前进）**；同理四足足端接触支撑也不等价于躯干 IMU 零速。

因此废除任何基于比力/角速度过零的粗暴触发，改用 **4 条件联合静止假设检验 + 非对称滞回**：

1. **时间窗 IMU 稳定**：窗口内去偏角速度模长均值与方差低于角振阈值，去偏比力模长稳定贴近 $g$ 且比力时间方差极小；
2. **底盘控制指令门**：$u_t = 0$（或允许无命令滑行检查窗口）；
3. **必需的非退化 L/V 相对运动校核**：必须查询到可信静态面/视觉视差约束，且沿当前不可观/运动方向上的 L/V 实测帧间位移/像素光流均值低于静止噪声下限；**一旦 L/V 在运动轴退化且无其他独立测速证据，严禁激活 ZUPT**，保持速度不确定度；
4. **进入/退出非对称滞回**：连续多帧通过检验才进入零速更新，任一冲击、指令非零或 L/V 检出位移立即单帧瞬时退出，且重力残差仅约束姿态倾角并单独处理参考系规范自由度。

---

## 7. 原子 `MapSnapshot` 提交契约、三级事件后端与切锚分离

### 7.1 后端事件分级与候选验证

- **重访约束必须经严格验证入图**：描述子检索（排除近期活动窗口）仅产出候选 $\to$ 局部子图配准与内点比例/退化矩阵检查 $\to$ 跨帧一致性检验 $\to$ 写入因子图；鲁棒核函数不替代回环验证。
- **三级异步事件优先级**（按区域和候选去重合并、限制并发以控制 CPU/内存带宽争用）：
  - **高优先级**：局部滑窗关键帧维护、ZUPT/退化保护与近期切片刷新；
  - **中优先级**：已验证重访局部子图配准优化；
  - **低优先级**：约束充分且算力预算富余时调度局部/全局 10 标量 `BALM2` 精化（不再每条回环无脑触发全图 BA）。

### 7.2 原子提交线与估计/平滑分离

每次后端修订通过固定提交流水线生效：

```text
Pose/Map Delta -> 受影响体素/占有/ESDF 重建 -> 依赖校验 -> 原子发布 MapSnapshot
```

每份 `MapSnapshot` 元数据强制记录 `(snapshot_id, base_snapshot_id, reset_generation, pose_revision, observation_watermark, geometry_dependencies, correction_reference_keyframe_id, calibration_revision)`，强制保证：
1. 前端单帧完整更新使用同一份不可变快照；
2. 提交阶段保留 `watermark > base.observation_watermark` 期间前端新写入的观测，绝不回滚丢帧；
3. 系统触发 Reset 后 `reset_generation` 递增，旧会话一切异步求解产物自动作废拦截；
4. 估计器内部切锚、先验协方差与映射版本一步同步切换，`T_map_odom` 严格按同一参考关键帧时刻的后端位姿与原始里程计位姿配对；下游控制或可视化如需插值平滑仅在输出层独立完成，**绝对禁止把平滑产生的虚拟速度反向喂回估计器**。

---

## 8. 4D 半静态时间观测账本

面向长时导航记忆与变化感知（参考 `Khronos` 与 `Slam-learn` §16.3），4D 账本区分“物理实体出现时间”与“系统观测阶段”，对每个半静态体/物体记录多段 `PresenceEpisode`：

- `t_first_seen_ns`（首次目击时刻）
- `t_last_confirmed_present_ns`（最近一次观测仍确认在场时刻）
- `t_first_confirmed_cleared_ns`（首次满足第 3 节高置信无遮挡穿空证据的清空时刻，离开时间位于 `[last_present, first_cleared]` 区间）
- `is_open`（当前阶段是否开放）与 `evidence_version`（随重游新发现支持新建第二段区间，如“物体离开后再次停回”）

9-DoF 有向包围盒（位置、旋转、尺度）在第一、二阶段仅服务候选重识别、搬移关联检验与规划占用；将刚体车辆速度/轨迹扩维纳入滑窗联合估计的动态因子，作为独立开关的第三阶段实验。

---

## 9. 收敛端到端架构流与前端 8 步时序

```mermaid
flowchart TB
    IN["传感器流 (时间对齐 LiDAR / 图像 / IMU + 控制量 u_t)"] --> FE["前端实时估计器 (10-20 Hz)"]
    SNAP["原子只读 MapSnapshot (版本与 reset_generation 校验)"] --> FE
    SNAP --> PLAN["规划与避障消费 (当前占用 + 4D 历史查询)"]

    FE -->|"L 候选选点与弱向视觉补全 -> 质量门校验"| OBS["观测接收与关键帧/射线证据登记"]
    OBS -->|"Candidate / Active 增量入库 + 原始射线记录"| MAP["唯一可逆枢纽 UnifiedReversibleMap"]

    OBS -->|"重访候选 / 退化异常 / 穿空争端事件"| BE_V["候选验证 (去重 / 子图配准 / 跨帧一致检验)"]
    BE_V -->|"分级事件队列 (高:局部窗 | 中:重访子图 | 低:全局 BALM2)"| BE_OPT["异步后端优化与多视角法向精化"]
    BE_OPT -->|"Pose/Map Delta -> 受影响区重投影与重放 -> 依赖校验"| PUB["原子提交发布新 MapSnapshot"]
    PUB -->|"修订后新版本"| MAP
    MAP -.->|"只读快照切换"| SNAP
```

前端单帧内部严格按如下 **8 步时序**执行：

```mermaid
sequenceDiagram
    autonumber
    participant IMU as "IMU 预积分器"
    participant Snap as "固定 MapSnapshot"
    participant Sel as "双矩阵与视觉选点器"
    participant Sol as "L -> V 一致滤波器"
    participant Map as "UnifiedReversibleMap"

    IMU->>Snap: 1. IMU 传播得 (x^-, P^-)，锁定本帧固定兼容快照
    Snap->>Sel: 2. 检索 Verified 优先 + 可信 Active 候选面
    Sel->>Sel: 3. 创新门控 S_i 过滤外点，同步累加 H_L_candidate
    Sel->>Sel: 4. 隔离工作协方差 P_S 贪心选 L 集合 S，诊断是否需补 L 覆盖
    Sel->>Sel: 5. 以完整视觉雅可比 J_V D U_w 评分并配额筛选高梯度纹理 (低质置 0)
    Sel->>Sol: 6. 执行 L -> V 顺序一致更新得 (x^+, P^+)，并行 StationaryHypothesisDetector 校验
    Sol->>Map: 7. 质量校验通过后提交 Cluster10d、支持点与未遮挡射线 (不可靠帧仅暂存隔离)
    Map->>Map: 8. 触发局部地图 V+I 法向精化或发布重构候选事件
```

---

## 10. 三阶段实施路线图与 7 大风险验收矩阵

| 阶段 | 聚焦目标 | 核心工程与算法交付 |
|---|---|---|
| **阶段 1（一致性筑基）** | 消灭三图割裂与不可逆漏洞 | 落地 C++17 `Cluster10d`、`SurfaceID × KeyframeID` 归属、`Verified + Active` 查询、原子 `MapSnapshot` 提交、原始射线重放与严格穿空门控；独立验证 ZUPT 防匀速门控后再接通开关 |
| **阶段 2（弱向增量与法向回馈）** | 让统一地图和弱向选择真正提升稳健性 | 落地双矩阵诊断 `H_L,candidate` vs `H_L,selected`、`J_V D U_w` 完整视觉选点、`V + I` 多视角共享法向精化闭环；以**固定同算力预算下“仅视觉更新位姿 vs 视觉同时精化共享法向”**作严格消融 |
| **阶段 3（4D 记忆与刚体扩展）** | 打通长期半静态认知与大遮挡避让 | 完善 `PresenceEpisode` 多阶段时间账本、跨时段搬移关联、动态对象持续输给避障占用，最后再按开关评测动态刚体联合因子 |

### 7 大高风险验证矩阵（阶段 1–2 必过基准）

| 验证风险场景 | 验收通过标准 |
|---|---|
| **1. 静止 vs 同姿态 `0.5 m/s` 匀速直线** | 真静止满足滞回后稳定触发 ZUPT；匀速直线下即使去偏角速度 $\approx 0$ 且比力恒等于 $g$，只要 L/V 检出位移或在纵向退化，**绝不误触发 ZUPT** |
| **2. 有纹理墙 vs 纯白无纹理/单向条纹墙** | 正交弱向清晰纹理得高分并补齐退化自由度，多视角平移视差精化 `normal_W` 且激光 `Cluster10d` 保持位不变；纯旋转 $t_{cr}=0$ 或无纹理墙分值为 `0`、不虚增置信 |
| **3. 人为压低 LiDAR 选点预算** | 双矩阵清晰分离 **`SelectionCoverageDeficit`（候选满秩但已选不足）** 与 **`TrueGeometricDegeneracy`（真场景退化）**，且工作协方差 $P_{\mathcal{S}}$ 零污染输入 $P^-$ |
| **4. 空地图与拐入未知新区域冷启动** | 新进入未达长期验证窗口的房间时，`Active` 面带保守膨胀方差支撑连续跟踪，待累计达标后平滑升为 `Verified` |
| **5. 后端异步 BA 期间前端持续入帧与 Reset** | 基于旧快照 `snap_1` 提交后端 delta 时，并发新写入的 `kf_new`（`watermark > snap_1.watermark`）完整保留；旧 `reset_generation` 产物被原子拦截 |
| **6. 前方行人遮挡 vs 真实物体搬离/返回** | 近距离行人遮挡绝不误删后方 `Verified` 墙面；物体真搬离后经历 `Disputed -> Archived` 并精确记录 `PresenceEpisode`，再次出现生成新阶段；饱和截断 Log-Odds 经由原始射线重放精准撤销 |
| **7. 全局 BA 与相机延迟并发** | 后端 `Delta` 提交与前端查询保持单调快照版本，无跨代混用与未控排队延迟，同时分别独立记账原始前端、`online` 修正与全局最终轨迹 ATE |

---

## 11. 在线动静点分流闭环、`e8eaf16` M3DGR 实包评测与 6.3-Astra 审查结论

### 11.1 `f4d2d0f -> e8eaf16` 接线变更与真实调用链

在 `feat/slam-unified-reversible-map @ f4d2d0f` 之前，前端仅在残差选择阶段剔除高马氏外点，`UpdateVoxelMap` 仍将全部点写回静态八叉树，`UnifiedReversibleMap` 未接入 `LIVMapper`，且后端动态过滤开关默认关闭。本次提交链（`0f6ab00 -> 0a6006f -> 9fa30c5 -> 381f141 -> 850022a -> e8eaf16`）在**不破坏既有 `VoxelOctoTree` 配准通路的前提下**，正式接通了双端实时动静分离与负观测生命周期原型：

```text
原始去畸变扫描 (LIVMapper)
  ├── [前置 LVFT 动态框掩码] live_control::registration_cloud + removeMasked -> pre_dyn_box 统计
  ├── [IO / LIO 求解] StateEstimation (iter0 全量粗对齐 -> iter>=1 卡方门控 -> 收敛后启发式 P_prior + |r_post|>0.12m 标记 pv_nis_outlier_)
  └── SeparateDynamicAndStaticPoints(sensor_origin_W, scan_ns, pose_valid, calib_rev)
        ├── 10 Hz RealtimeDynamicFilter (0.25m 体素, 256 射线, 16m 量程, 26 邻域 Verified 保护, 15 帧重现解锁)
        ├── 严格静点隔离: static_pv_list_ >= 20 才写入 UpdateVoxelMap；动态点发布至 /dynanav/slam/dynamic_cloud
        ├── 曾占据体素遭穿空归档 -> 仅叶节点 (<25 点, L_inf <= 0.18m) 八叉树残影驱逐 + ClearedRayEvidence
        └── UnifiedReversibleMap::ingest_keyframe (0.50m pack_grid_surface_id, 正命中 + 真实时刻 is_hit=false 负射线)
后端 AsyncVerifiedMapWorker / PerPointDynamicLidarFilter (0.20m)
  └── 限距扩展 (0.85m / 簇跨度 <=4.5m) -> 重力对齐 odom 系 3D 动态簇 (dz>=0.25m) -> 非对称贴地 padding -> LVFT SHM (t_obs + 1.5s TTL)
```

### 11.2 前端 10 Hz 动静分流、`RealtimeDynamicFilter` 与残影驱逐

1. **三路动态剔除与严格静态隔离**：前端通过前置 LVFT 世界动态框掩码（`pre_dyn_box`）、收敛后启发式马氏/物理外点（`|r_post| > 0.12 m` 且 `r_post^2 / S_prior > chi2_gate`，属工程启发式，不可等价为纯拟合前正交卡方检验）、以及 10 Hz `RealtimeDynamicFilter` 自由空域射线穿空种子（0.50 m 邻域聚类 `>= 3` 点，且受 26 邻域 `Verified` 静态保护）共同分流。若过滤后静态点不足 `20`，直接跳过当帧 `UpdateVoxelMap` 与关键帧静态簇写入，不再把已知动态点回灌静态地图。
2. **叶节点幽灵平面逐出与纯空域隔离**：仅曾有静态命中（`static_hits > 0`）的体素在连续 2~3 次穿空后可进入 `Disputed` / `Archived` 并产出 `ClearedRayEvidence`；纯自由空域（`static_hits == 0`）只累计 `free_passes`，不再误归档或抢占负射线配额。对 `Archived` / 空域体素若连续 15 帧被静止物体占据且未被穿透，自动重置为 `Candidate`，解除重现自锁。
3. **无界扩容修复**：将前端活窗参数收紧至 `max_sampled_rays = 256`、`ray_max_range_m = 16.0 m`、`prune_radius_m = 22.0 m`、`max_voxels = 140000`（构造预留 + 20 帧清理冷却），将 `M3DGR_Dynamic03` 早期发生的 `301k` 体素满表卡顿（`38.4 ms` 峰值触发 `LiDAR buffered source capacity` 队列溢出）压回均值 `~3.5 ms`。

### 11.3 后端动态簇、`odom` 系框投影与 LVFT 反馈契约

1. **防未见地面级联扩展**：在 `PerPointDynamicLidarFilter._expand_dynamic_clusters` 中加入 `max_unseen_expansion_m = 0.85` 与 `max_cluster_extent_m = 4.5`（超限分量退化为合格核心种子），防止无回环户外序列在前沿未见地面发生整片误删。
2. **重力对齐 `odom` 系聚簇与严格因果 TTL**：改从重力对齐 `filt.dynamic_points_world`（`odom` 系）聚簇并要求 `extent[2] >= 0.25 m`，消除了早期从 M3DGR `28.8°` 俯仰机身系取 8 角点投影到世界系带来的 `~0.253 m` 垂向挖地偏置；`_publish_lvft` 严格校核 `kf_stamp_ns <= effective_ns`、`available_ns <= effective_ns` 与 `effective_ns <= kf_stamp_ns + 1.5s`，防止未来帧框泄漏并确保随最新 `T_world_odom` 同步更新。

### 11.4 现行三套地图职责边界与近似可逆性

| 地图层 | 当前职责与作用域 | 诚实边界 |
|---|---|---|
| **`VoxelOctoTree`** | 承担实时 LIO 主点面残差匹配；支持叶节点低支撑幽灵平面退役与已知动态体素过滤 | 仍作为主配准源，尚未由 `UnifiedReversibleMap::query_tracking_surfaces()` 直接接管全部前端配准 |
| **`RealtimeDynamicFilter`** | 10 Hz `0.25 m` 局部射线穿空、三态邻域保护与重现解锁 | 使用近似局部体素计数，局部清理阈值 `140,000` 为软上限+冷却回收 |
| **`UnifiedReversibleMap`** | 关键帧 `0.50 m` 无碰撞 21-bit `pack_grid_surface_id`、正命中 + 真实时间戳 `is_hit=false` 负观测四态维护 | 实时前端启用 `max_surfaces=6000`、`retain_radius_m=30.0`、`store_raw_points=false` 且超 8 簇以 `T_rel` 折叠：属于**有限锚点近似可逆局部账本**（完整逐点重分桶留待后端/离线 `store_raw_points=true` 模式）；`ray_history_` 上限 8192、`keyframe_poses_` 上限 256 独立裁剪 |

### 11.5 `PlanarBA` 鲁棒重力先验边界

在 M3DGR 数据集上实测机身俯角约 `28.8°`（超过 `detect_floor_plane` 的 `max_body_tilt_deg = 14°` 门限，且室外配置关闭地面检测），导致 `floor_planes_detected = 0`。在开启 `dynamic_filter_enabled=true` 后，两份 BA 配置原先的 `"graph_gravity_sigma_rad": null` 使 0 回环户外序列 `PlanarBA` 完全缺少重力倾角约束，在线产生 `~0.03 rad` 俯仰/横滚漂移。将 `configs/localization_mapping/slam_combined_lidar_gravity_ba.json` 与 `slam_combined_lidar_ba_outdoor.json` 恢复 `"graph_gravity_sigma_rad": 0.02`（配合 `graph_gravity_robust=true`）后，`M3DGR_Dynamic03` `online_live` Z RMSE 由 `0.3518 m` 降至 `0.0677–0.0682 m`。注意该 `up_body` 先验直接源自前端里程计/IMU 传播姿态。

### 11.6 M3DGR 1× 实时 ROS 2 MCAP 完整评测数据

统一按 **Umeyama SE(3) 对齐三维 ATE RMSE / max（m）** 口径统计（两包均启用 FastDDS SHM，除非标注 UDPv4）：

| 数据集 | 节点 / 提交 | 样本数 (FE/Final) | Frontend ATE (RMSE/Max) | Online ATE (RMSE/Max) | Final Saved ATE (RMSE/Max) | 退出与备注 |
|---|---|---:|---:|---:|---:|---|
| **Dynamic01** | `arm0_baseline` (UDPv4) | 991 / 158 | 0.1449 / 0.3142 | 0.1457 / 0.3117 | 0.1438 / 0.3079 | 69 loops；无动静分离 |
| Dynamic01 | `d316587` (UDPv4) | 1148 / 168 | 0.1384 / 0.3143 | 0.1394 / 0.3148 | 0.1410 / 0.3058 | 69 loops；无动静分离 |
| Dynamic01 | `d316587_shm` (SHM) | 1102 / 162 | **0.1380** / 0.3029 | **0.1383** / 0.2977 | 0.1410 / 0.2992 | 70 loops；LVFT `7/25` |
| Dynamic01 | `f4d2d0f` (接入前 SHM) | 1066 / 158 | 0.1404 / 0.3129 | 0.1416 / 0.3138 | 0.1427 / 0.3063 | 67 loops；`dyn_box=0, be_dyn=0` |
| Dynamic01 | `381f141` (P1-A..F 前) | 1158 / 165 | 0.1391 / 0.3149 | 0.1403 / 0.3144 | 0.1421 / 0.3054 | `pre_box=82158, dyn_ray=23179, dis/arch=0/0` |
| Dynamic01 | `850022a` Trial-1 (冷盘断包) | 1062 / 159 | 0.8053 / 2.1680 | 0.1689 / 2.1775 | 0.1544 / 0.8378 | 遭遇 3.30s LiDAR 断包（`lid_buf=0, imu=657`），回环拉回；`dis/arch=57/192` |
| Dynamic01 | `850022a` Trial-2 (热缓存) | 1096 / 165 | 0.1408 / 0.3047 | 0.1415 / 0.3043 | 0.1426 / 0.3067 | 66 loops；`pre_box=26919, dyn_ray=24500, dis/arch=12/64` |
| **Dynamic01** | **`e8eaf16` (最终修复后)** | 1033 / 162 | 0.1475 / 0.3031 | 0.1484 / **0.3020** | 0.1445 / 0.3043 | `bag=0/fe=0/be=0, rec=1, spool=0, NaN=false`；`pre_box=17113, dyn_ray=21933, nis=83, ghost=844, rev_v=2117, dis/arch=7/94, be_dyn=12766, dropped_backlog=93/162` |
| **Dynamic03** | `arm0_baseline` (UDPv4) | 1478 / 265 | 0.1795 / 0.2846 | 0.3202 / 0.7819 | **0.1708** / 0.2768 | 0 loops |
| Dynamic03 | `d316587` (UDPv4) | 1723 / 277 | 0.1772 / 0.2672 | 0.3246 / 0.6702 | 0.1971 / 0.3352 | 0 loops |
| Dynamic03 | `f4d2d0f` (接入前 SHM) | 1987 / 291 | 0.1766 / **0.2624** | 0.2323 / 0.5209 | 0.1948 / 0.3377 | 0 loops |
| Dynamic03 | `381f141` (P1-A..F 前) | 1959 / 286 | 0.1754 / 0.2794 | 0.2437 / 0.5146 | 0.1794 / **0.2655** | `pre_box=50409, dyn_ray=134030, dis/arch=0/0` |
| Dynamic03 | `850022a` Trial-1 / Trial-2 | 1902 / 1677 | 0.1766 / **0.1753** | 0.2443 / 0.3505 | **0.1736** / 0.1757 | 实测存在同配置 1× 回放非确定性在线波动 |
| **Dynamic03** | **`e8eaf16` (最终修复后)** | 1759 / 277 | 0.1773 / 0.2839 | **0.2185** / **0.4760** | 0.1769 / 0.3283 | `bag=0/fe=0/be=0, rec=1, spool=0, NaN=false`；`pre_box=62378, dyn_ray=96359, nis=5166, ghost=9209, rev_v=3552, dis/arch=8/7, be_dyn=86397, dropped_backlog=131/277` |

### 11.7 `gpt-6.3-astra` 审查结论与尚未证明事项

经过 `gpt-6.3-astra`（`ultra` 只读）两轮审计与最终 `e8eaf16` 验证，可诚实签认的进展为：**双端动静分离、叶节点残影驱逐、`odom` 系动态框闭环与 `UnifiedReversibleMap` 负观测 `Disputed`/`Archived` 周期均已在真实 1× M3DGR 数据上观测到活跃运行证据**；且 `Dynamic03` 在最终版本 `e8eaf16` 取得 **`0.2185 m` 在线 ATE**（优于接入前 `f4d2d0f` `0.2323 m` 与 `d316587` `0.3246 m`）及 `0.1769 m` 终图精度，`Dynamic01` 保持在 `0.1445–0.1484 m` 量级（较 `f4d2d0f` `0.1404–0.1427 m` 略高 `~2–7 mm`，属实时回放与强动态过滤下的正常量级波动）。

仍需保持严格保留、尚不可越界宣称的未验证项包括：

1. **缺乏真值逐点分割与同输入解耦消融**：M3DGR 无逐点动态语义真值标签，无法报告 Precision/Recall/F1 或静态误删率；且本轮同时开启了动静过滤与图重力先验，还需按「开/关动态分离 × 开/关重力先验」四组同输入重复回放分离各自净收益。
2. **后台高积压与录像退出码**：两包 `async_map_worker` 在 1× 实时下仍存在 `57%`（`93/162`）与 `47%`（`131/277`）关键帧入库积压丢弃；`recorder` 在收尾停机时退出码为 `1`；`Dynamic03` `finalize()` 仍以 `converged=false`（达步数上限，误差由 `12226 -> 8264`）提交。
3. **尚未打通的部分目标态**：M3DGR 评测仍为纯 LiDAR+IMU（`img_en=0`），`V+I` 多视角共享法向精化仅通过 C++ 单元测试尚未过实包；`VoxelOctoTree` 仍承担前端主配准而非 `query_tracking_surfaces()` 唯一枢纽；动态框仍为 0 速度 1.5 s TTL AABB，Phase 3 9-DoF 速度跟踪与动态刚体因子尚未启用。
