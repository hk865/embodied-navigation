# Wave 2A 核心设计文档：中端四态占据、多尺度投影、可观测子空间 Track 与跨分支联动

- **文档定位**：本文档定义 `feat/slam-midterm-dynamic-track` 的**核心设计目的、第一性原理启发、数据结构、关键算法机理、未来演进方向与跨分支联动契约**；各轮消融明细与原始数据收据见 [experiments/slam-adaptive-observation-window/REPORT.md](../../experiments/slam-adaptive-observation-window/REPORT.md) 与 [experiments/slam-midterm-lidar-recall-refinement/WAVE2A_CLUSTER_TRACK_REPORT.md](../../experiments/slam-midterm-lidar-recall-refinement/WAVE2A_CLUSTER_TRACK_REPORT.md)。
- **工程边界**：不改写 `FAST-LIVO2` 19D ESIKF 传播/更新公式，不原地修改 `third_party/fast_livo2/fast_livo2_core/`，全部原生接缝走构建期补丁 `0013 / 0015 / 0016 / 0017`；冻结终验集 `M3DGR/Dynamic02.bag` 全程零触碰，保留至跨波次联合冻结后一次性盲验。

---

## 1. 设计目的与三端定位

传统 `FAST-LIVO2` 在静态场景下表现优异，但面对具身导航所需的动态环境与长期记忆存在两个结构性缺口：
1. **单帧不可判动且冻结机制锁死鬼影**：前端 19D ESIKF 依赖当前点面残差进行即时更新，单帧内无法区分“刚出现的动态物体”与“新探索到的静态墙”；更关键的是，原生 `VoxelOctoTree` 达到点数阈值后会置 `frozen=True` 停止更新，使短暂经过的行人/车辆永久固化为地图鬼影。
2. **后端延迟过高无法实时保护局部地图**：全局回环与离线清洗能事后去重影，但无法在毫秒级帧边界拦截正在污染当前里程计和局部建图的动态观测。

因此，项目采用**前端（19D ESIKF 实时里程计）— 中端（局部时空地图）— 后端（全局地图/回环/资产管理）**三端分工。**Wave 2A** 承担中端纯 LiDAR 核心职责，在不引入重型数据库事务或破坏性改写滤波器的前提下，同时达成三个目标：
- **前向拦新鬼影（`空 → 实`）**：利用历史多视角自由空间证据，把动态点挡在 `UpdateVoxelMap` 之外；
- **反向清旧鬼影（`实 → 空`）**：即使历史面元已 `frozen=True`，仍持续积累穿空证据并经双缓冲 `< 1 ms` 热清退回灌前端，同步解绑关联视觉点；
- **目标级动态跟踪与实例表达**：把动态分割与跟踪统一到“完整几何簇 + 多维随体证据”，并导出逐点实例 ID 与 3D 占据体素键，为视觉补盲、退化保护与下游认知层提供干净接口。

> **当前分支定位**：`feat/slam-midterm-dynamic-track` 是**纯 LiDAR 中端算法与跨分支接口验证的干净收口底座**。它已剥离所有淘汰路线（`3D DDA`、`B_fifo20`、`2b` 直接删除、`SparseVoidGrid`），补齐了逐点实例 ID 与 3D 占据导出，但**尚未融合视觉证据，也尚未把 10 帧旁路历史与底层 `VoxelOctoTree` 收拢为统一的局部地图**。

---

## 2. 核心设计思想、数据结构与算法机理

Wave 2A 的设计由四条相互衔接的第一性原理启发驱动：**“有/无”四态证据建模** → **传感器投影几何对齐的直接正反投影** → **面向动态分辨时间的时空观测窗口** → **面向“永远积累不够”的 Track 早介入与可观测子空间校验**。

### 2.1 “有/无”四态证据模型与数据结构

**启发来源**：单帧激光只能提供“此刻此处有回波”，无法判断它是否本该存在；只有当历史或后续射线穿过同一空间位置时，才产生“无”的证据。同时，真实激光存在测距误差、角分辨率离散化、位姿噪声与遮挡，不能将世界简化为脆弱的“有/无”二值或单一截断 `log-odds` 标量。

#### （1）四态物理语义（严格避免误扣分）
每一次跨帧几何观测严格归入以下四态之一，且**每帧对同一面元或同一空间目标至多投 1 票（强制逐帧去重）**：

| 状态 | 物理判据 | 投票规则 | 解决的误判 |
|---|---|---|---|
| **`HIT`（命中）** | 窗口内真实存在某像素满足 $\lvert d - r_k \rvert \le \epsilon$ | 计入命中证据、清零连续穿空 `free_streak`、刷新 `last_hit_ns` | 防止“近处路面 + 远处背景”跨区间制造假命中 |
| **`FREE`（确认穿空）** | 邻域最小有效深度 $r_{\min} > r_k + \epsilon$ 且非大掠射角 | **即使 `frozen=True` 也持续记证**；`free_frames += 1`、`free_streak += 1` | 打破死冻结，可靠累积物体离开后的清空证据 |
| **`OCCLUDED`（提前遮挡）** | 邻域深度 $r_{\min} < r_k - \epsilon$（前景提前截断射线） | **严格零反证不扣分**（仅可选计 `occluded_frames`） | 防止被路过行人临时遮挡的静态墙面被误判过期 |
| **`UNKNOWN`（未知）** | 视野外、无回波 `NaN`、超距、误差死区或大掠射角 | **严格零投票** | 避免天空/玻璃/盲区将真实静态物体刷成空域 |

#### （2）由传感器物理量推导自适应误差死区 $\epsilon$
为消除手写魔法阈值（如固定 `0.25 + 0.015r`），[spherical_occupancy.py](../../src/embodied_navigation/localization_mapping/midterm_map/spherical_occupancy.py) 中的 `_physical_margin` 直接从测距噪声 $\sigma_r$、位姿噪声 $\sigma_{\text{pose}}$、有效角分辨率 $\Delta\alpha_{\text{eff}} = \min(\max(\Delta\alpha_{\text{az}}, \Delta\alpha_{\text{el}}), 0.025\text{ rad})$ 及入射角余弦保护 $c_{\min}$ 推导死区：

$$\epsilon(r, \theta) = \sqrt{\frac{\sigma_r^2 + \sigma_{\text{pose}}^2}{\max(\lvert \mathbf{n} \cdot \mathbf{d} \rvert, c_{\min})^2}} + r \tan(\Delta\alpha_{\text{eff}}) \tan(\alpha_{\text{ref}})$$

（前向点查询尚无法向时省略余弦分母。）第二项为**单像素投影掠射深度拉伸项**，随着距离与角分辨率自适应放宽，直接压制了室内长廊斜墙上的像素离散误检。

#### （3）前向 SPRT 与反向面元独立四态计数器
经典 OctoMap 使用单一截断 `log-odds`，容易在“长期静止后突然启动”时因旧静态积分过深而响应迟钝，或在概率未校准时导致过自信。Wave 2A 将前反向状态解耦：
- **前向查点（`空 → 实`）采用逐帧去重 SPRT**：
  $$L_t = L_{t-1} + \ell(z_t), \qquad \ell_{\text{free}} = +2.83,\quad \ell_{\text{hit}} = -1.85$$
  超过 $T_{\text{dyn}} = 6.86$ 进入动态种子候选；低于 $T_{\text{static}} = -3.5$ 标记为**强静态屏障**（`barrier_mask`），防止连通切簇时向静态墙面蔓延。
- **反向查面（`实 → 空`）采用独立四态计数器 `SurfaceTemporalState`**：
  在每个活跃 `SurfaceElement` 上维护 `hit_frames`、`free_frames`、`free_streak`、`occluded_frames`、`first_free_ns`、`last_free_ns`、`last_hit_ns` 及命中/穿空质心统计。仅当同时满足 **`free_streak >= 4`**、**时间跨度 `last_free_ns - first_free_ns >= 0.3 s`** 且 **`last_free_ns > last_hit_ns`** 时，才将面元从 `DISPUTED` 推进至 `EVICTED`；若同面持续同时积累命中与穿空且质心分离，则触发混合面局部拆分（先迁静态视觉点，再撤动态子面）。

#### （4）空间索引、物理实体与观测记录分离的数据结构
吸取 `Slam-learn` 关于地图第一性原理的总结（不必引入重型数据库事务或全量历史回滚，但必须把身份、索引与证据分离），Wave 1–2A 确立了以下轻量数据结构映射：

```text
MidtermSpatialMap（中端局部地图容器）
├── SpatialIndex（Voxel / 粗空间块寻址，hash 仅作查找键）
│     └── SurfaceElement（唯一物理面元，0016 进程内永不复用 surface_id）
│           ├── 几何统计量（center, normal, radius, pose_seq）
│           ├── SurfaceTemporalState（四态计数 + 连续穿空 + 时间跨度 + 质心）
│           └── visual_point_ids ←── 0016 双向索引 ──→ VisualPatchRef（visual_point_id, host_frame_id）
├── FrameCache（热/温/冷分层帧缓存，按净增量逐出）
└── HotMapDoubleBuffer（按子图累计合并增量，帧边界 < 1 ms 热清退 + 0.4 s 叶节点冷却）
```

这一分离结构直接修复了三项工程隐患：视觉点重绑后不会被旧面误删、连续两次撤面未消费时不会相互覆盖、同址重建叶节点分配新 `surface_id` 避免内存地址复用串号。

---

### 2.2 直接球面深度图正反投影（吸收时序栅格思想，规避 3D 体素量化失配）

**启发来源**：时序栅格地图的核心洞见是“射线从传感器出发到达回波点之前，整条路径都是自由空间证据”。但在早期实现中，直接把这一思想写成 **3D 逐射线体素 DDA** 暴露出两个致命缺陷：纯 Python 遍历比实时慢 `45×`，且 `0.25 m` 世界轴对齐体素与真实墙面/斜坡产生严重的锯齿量化污染。

**核心方案**：保留时序栅格的“射线空/实证据”精神，但将数据容器更换为**贴合传感器真实发射几何的高分辨率球面深度图 `SphericalKeyframe`**（按首帧点云自动标定 `SensorProjectionProfile`：如 `kitti64` `1024×64`、`os1_32` `1024×32`、`mid360` `512×32`），并在建图时一次性向量化预计算每个像素的 `3×3` 邻域 `min_depth`、`max_depth` 与 `valid_count`：
- **前向 `空 → 实`（拦新动态点）**：将当前帧非支撑点变换至各历史关键帧雷达系，查表取得对应球面像素及其 `3×3` 邻域统计。若存在足够有效邻域像素，先用 `min/max` 区间快速筛选，再执行**单像素精确命中校验**（必须真实存在某个像素满足 $\lvert d - r_k \rvert \le \epsilon$ 才判 `HIT`），仅当 `min_depth > r_k + margin` 时投 `FREE`。完成 SPRT 汇总后，经 `5×5` 邻域孤立噪点滤除生成高精度动态种子 `seed_mask`。
- **反向 `实 → 空`（清旧鬼影，`< 1 ms` 查数千面元）**：把活跃 `SurfaceElement` 中心直接投影至当前帧球面深度图，更新 `SurfaceTemporalState`（`collectActivePlanes` 已按视距裁剪与粗空间块轮巡控算力）。若判定 `EVICTED` 或触发局部拆分，经 `HotMapDoubleBuffer` 在帧边界重置对应原生叶节点的 `init_octo_=false, update_enable_=true`，并仅对该叶节点施加 `0.4 s` 防写回冷却，**绝不向 `VoxelOctoTree` 插入空气节点**。

> **关键反面教训（为什么不外挂轴对齐 `VoidGrid`）**：Step 3 曾尝试在 `MidtermSpatialMap` 侧外挂 `0.25 m` 持久稀疏哈希 `SparseVoidGrid`（`3_V`）以突破 10 帧窗限并实现 $O(1)$ 前向查空。尽管内置了漂移裕度、掠射零票、静态命中退火和 120k 体素上限四道护栏，室内斜墙与长廊掠射依然造成严重的体素穿空污染：`isaac-static` 静态误删暴涨 `19.5×`（`115,222` 点，`SA` 跌至 `0.9927`），`Semi-indoor SA` 跌至 `0.9896`（`FP 248,527`）。**结论非常清晰：占据查询必须贴合传感器投影几何或物理面元自身朝向，绝不能在 `VoxelOctoTree` 旁硬挂一套世界轴对齐粗体素网格。**（`void_grid.py` 已在本干净收口分支彻底剥离。）

---

### 2.3 时空观测窗口与局部地图（启发自 `Slam-learn` 三窗口理论）

**核心矛盾**：现有基线虽有时间/平移/旋转准入（`0.25 s / 0.30 m / 5°`），但满 `10` 帧后按 **FIFO** 淘汰。对真实轨迹的离线核验显示，同样是 10 帧、时间跨度中位 `2.70 s`，空间基线跨度却可从毫米级（原地等待）变化到 `2.7 m`：机器人停在路口或遇到慢车/长车时，早期干净的背景视角会被大量重复帧迅速冲掉。

#### （1）位移分辨时间：为什么不同速度需要多时间尺度历史
在有效误差死区 $\epsilon$ 与目标相对表面法向速度 $v_n$ 下，目标至少需要经过以下观测时间才能与静态背景分离：

$$T_{\mathrm{detect}} \approx \frac{\epsilon}{\lvert v_n \rvert}$$

当 $\epsilon = 0.15\text{ m}$ 时：高速车（`10 m/s`）仅需 `0.015 s`，行人（`1 m/s`）约 `0.15 s`，慢移白板/堵车蠕行（`0.1 m/s`）需 `1.5 s`，极慢移（`0.02 m/s`）需 `7.5 s`，而**纯切向运动（$v_n = 0$）在单平面激光几何上不可观**，必须留给 Wave 2B 视觉光流/纹理。这从理论上否定了单一短时间尺度的 FIFO 窗口。

#### （2）三窗口拆分与四项区域充分度度量（设计蓝图）
`Slam-learn` 提出将中端局部地图拆为三个解耦窗口，避免用同一个“10 帧”同时约束空间范围、证据留存与优化预算：
- **空间活跃窗口**（距离/可见性/任务相关区域）→ 决定哪些面元需要保留与更新；
- **历史证据窗口**（时间跨度/独立性/视角覆盖）→ 决定哪些历史射线仍有判动与精化价值；
- **优化计算窗口**（信息增益/数值条件/算力预算）→ 决定哪些关键帧进入 2B/2D 联合优化。

衡量局部区域是否已被“充分观测”的四个参考物理量包括：相关性修正有效样本量 $N_{\mathrm{eff}} = (\sum w_i)^2 / \sum_{i,j} w_i w_j \rho_{ij}$、观测方向分布矩阵 $M = \sum_i w_i d_i d_i^\top$（供 2B 视差多样性共用）、动态位移可检测性 $T_{\mathrm{detect}}$ 与四态时序占据历史（注意单用占据熵会丢失“进入 vs 离开”的时间顺序）。

#### （3）当前 2A 已落地的第一阶段：等预算三层多时间尺度留存
在冻结全部物理阈值、**保持最大查询帧数不变（`cap = 10`，零额外前向查询开销）**的前提下，[spherical_occupancy.py](../../src/embodied_navigation/localization_mapping/midterm_map/spherical_occupancy.py) 的 `_evict_multiscale`（`kf_retention_policy="multiscale"`）将历史窗划分为三层：
- **近期层（`<= 0.5 s`，约 30% 配额）**：服务高速物体与短时遮挡；
- **中期层（`0.5–3.0 s`，约 40% 配额）**：服务普通行人、车辆；
- **远期层（`3.0–12.0 s`，约 30% 配额）**：服务慢移目标与长车经过后的背景恢复。

配合**防饥饿最小间隔淘汰策略**（老层未满时优先淘汰时间间隔最密集的冗余帧，确保最老背景帧能平滑晋升），在零算力增加的情况下把实际窗口跨度拉长至 `4.3–8.7 s`，同时使四公开集与纯静区静态误删同步下降 **`37.7%–71.4%`**。需坦诚说明的是，该机制目前仍属于中端旁路的 10 帧球面深度图缓存，尚未与底层 `VoxelOctoTree` 合并。

---

### 2.4 Track 带来的两重启发：目标级分割与早介入可观测子空间校验

#### 启发 A：“一次 3D 几何切簇”把动态分割与 Track 合二为一
单靠点级前向穿空，自重叠的长车车身中段或行人躯干往往没有穿空证据，只检出边缘碎片；碎片直接送跟踪又会引发剧烈质心抖动。因此 Wave 2A 将分割与跟踪合在同一次聚类步骤中完成：
1. 先剔除支撑地面（`true_ground`）与强静态屏障（`barrier_mask`）；
2. 在剩余点上做 `0.20 m` 体素 **26-邻域并查集连通切簇**；
3. 按簇内高精度 `seed_mask` 占比整簇投票：
   - 达标簇（点数/种子数/占比均过门）→ 整簇补齐为动态，并直接作为完整物体簇送 Track；
   - 极低占比孤立噪点簇 → 整簇洗回静态，抑制零星误报；
   - 超大连通簇（如连片建筑墙）→ 严禁整簇提升，仅保留高精度种子点。

#### 启发 B：面对“在线系统永远积累不够”，让 Track 早期介入并携带多维随体证据
在长车与慢车场景下，等单帧穿空占比高到 `>= 20%` 时，前半截车身早已漏入静态地图。**在线系统永远无法保证“在当下就积累够”**；因此需要把视角从单纯的“欧拉系固定点二值投票”，扩展为“**欧拉（历史空域证据）× 拉格朗日（早介入随体 Track）**”：

1. **早建轨但不早赋删除权**：对仅满足弱穿空苗头的簇提前建立 `SUSPECT` 旁路轨（`shadow_tracker.py`），让跨帧证据跟着物体走，同时用结构化多维 `ShadowEvidence`（`void_frames`、`peak_void_ratio`、`motion_frames`、`consistent_motion_streak`、`cumulative_obs_disp_m`、`static_frames`、`static_streak`、`obs_rank`、`n_eff`、`ever_confirmed_moving`）替代无界单标量 LLR，避免未校准概率直接喂给前端定位或删除门。
2. **核心数学防线——共同视野与可观测子空间 $H_{\text{obs}}$ 双假设校验**：
   单纯用簇质心差或 trimmed ICP 判定运动存在严重反例：例如机器人前进时，**扫描窗口滑过一段静态长墙 `[0, 8] → [1, 9]`**，在 `0.1 m` 间距下，零位移和 `+1 m` 平移的 trimmed RMSE 均为零，极易把静止长墙误判为“慢移目标”。`estimate_observable_cluster_motion` 通过三步彻底封堵这一反例：
   - **共同可见区域裁剪**：按参考与当前传感器原点将两帧簇点裁到共同视野；
   - **静止假设优先**：若静止 RMSE 已满足 $r_{\text{static}} \le \max(\tau_{\text{static}}, 1.5\sigma_r)$，直接判 `OBSERVABLE_STATIC`（仅在法向秩满 3 且重叠率 $\ge 0.70$ 时给出强静态结论，否则判 `INDETERMINATE`）；
   - **可观测法向子空间投影与复核**：提取参考点局部法向协方差矩阵 $H_{\text{obs}} = \sum \mathbf{n}_i \mathbf{n}_i^\top$ 的显著特征向量构成投影阵 $P_{\text{obs}}$，将 ICP 位移投影为 $\delta_{\text{obs}} = P_{\text{obs}}\delta_{\text{icp}}$，**强制验证仅用可观测分量 $\delta_{\text{obs}}$ 也能使残差相对静止假设大幅下降**且位移超过噪底 $\max(0.08, 3\sqrt{\sigma_r^2 + \sigma_{\text{pose}}^2})$。只有同时通过“真实穿空 + 连续一致可观测刚体位移”才准予晋升 `MOVING`。
3. **独立 6 态生命周期、复活红线与安全跨窗续跟**：
   ```mermaid
   stateDiagram-v2
       [*] --> SUSPECT: 弱穿空苗头建轨 (无删除权)
       SUSPECT --> MOVING: 可观测位移一致 + void_frames >= 1
       SUSPECT --> EXITED: 连续静止 / n_eff 耗尽 (加出生抑制区)
       MOVING --> STOPPED: 连续静止 >= stop_static_streak
       MOVING --> COASTING: 暂时失配 (<= 1.5s)
       STOPPED --> COASTING: 失配
       COASTING --> DORMANT: 超时 / 协方差发散 (仅曾确认目标保留摘要)
       COASTING --> EXITED: 未确认 SUSPECT 直接销毁
       DORMANT --> SUSPECT: 近邻重现 (保留 ID, 强制剥夺删除权重新校验)
       DORMANT --> EXITED: 超 10s / 协方差超限
   ```
   - **跨窗续跟消除（打破 10 帧窗限）**：仅对已确认的 **`MOVING`** 目标，在预测球内剔除地面与长期静态屏障（`free_votes == 0` 且命中年龄 $\ge 1.5\text{ s}$）后抽取零穿空 `continuation_only` 候选簇；同时施加**防吞墙尺寸膨胀门禁**（相对尺寸变化 `<= 45%` 且水平外扩不超过 `max(1.35 * ext_t, 6.0 m)`），贴墙粘连时直接拒绝吸收。
   - **逐点实例分割与 3D 占据导出（本收口分支补齐）**：
     - `ShadowStepOutput.point_track_ids: int32[N]`：与 `confirmed_delete_mask` 一一对应，`-1` 为非跟踪/静态，`>= 1` 为确认 `MOVING` 实例 ID；
     - `ShadowStepOutput.candidate_track_ids: int32[N]`：覆盖 `SUSPECT / MOVING / STOPPED` 全部当前帧观测簇，专供 Wave 2B 做实例级 ROI 裁剪；
     - `ShadowTrackSnapshot.point_indices` 与按 `0.20 m` 量化的 `occupied_voxel_keys`（进入 `COASTING` 自动清空防旧帧残留）。
     - C++17 侧经 `ShadowMidtermTrackerCore::update(..., out_point_track_ids, out_candidate_track_ids)` 与 C API `midterm_occ_process_frame_adaptive_with_ids` 保持完全同步。

```mermaid
flowchart LR
    Raw["原始扫描 + 位姿"] --> Sup["局部支撑面保护<br/>(自适应死区, 兼容斜坡/楼梯)"]
    Raw --> Multi["三层多时间尺度 10 帧窗<br/>0–0.5s / 0.5–3s / 3–12s"]
    Sup --> SPRT["四态逐帧去重 SPRT<br/>(单像素精确命中校验)"]
    Multi --> SPRT
    SPRT --> Clust["单次 26-邻域切簇投票<br/>(去地面 + 去强静态屏障)"]
    Clust --> Track["早介入 ShadowMidtermTracker<br/>(共同视野 + H_obs 双假设守卫)"]
    Track -->|"MOVING 且膨胀 <= 45%"| Cont["跨窗零穿空安全续跟"]
    Cont --> Out["dynamic_mask + point_track_ids<br/>+ candidate_track_ids + occupied_voxel_keys"]
    Raw --> Bwd["反向面元投影查空 (<=1ms)<br/>打破 frozen=True"]
    Bwd -->|"HotMapDoubleBuffer (0016)"| Front["FAST-LIVO2 帧边界热清退<br/>+ surface_id↔visual_point_id 解绑"]
```

---

## 3. 当前实现总览、精简实证与诚实边界

### 3.1 代码与补丁清单
- **Python 与 C++17 核心**（`src/embodied_navigation/localization_mapping/midterm_map/`）：`store.py`、`types.py`、`queries.py`、`spherical_occupancy.py`、`shadow_tracker.py`、`_cpp/spherical_occupancy_core.hpp`、`_cpp/shadow_tracker_core.hpp`、`_cpp/spherical_occupancy_c_api.cpp`（已彻底剥离淘汰的 `void_grid.py`）。
- **构建期原生补丁链**（`third_party/fast_livo2/patches/`，由 `fast_livo2_source.py` 暂存应用）：`0013`（桥接钩子）→ `0015`（四态占据与视距裁剪）→ `0016`（唯一 `surface_id ↔ visual_point_id` 双向生命周期）→ `0017`（多时间尺度窗 + 早介入 `ShadowTrack` + 安全续跟 + 实例 ID 接口）。

### 3.2 核心实证锚点（详见 `REPORT.md`，Online 与 Final 严格分列）

| 离线五集（全密度 `stride=1`） | 基线 `9199867` (`SA / DA / IoU / pureD`) | 本版胜出架构 (`SA / DA / IoU / AA_geo / pureD`) | 关键变化 / 外部参考 |
|---|---|---|---|
| `KITTI-00` (`<=50m`, 开发集) | `0.9996 / 0.8711 / 0.8092 / 0.3062` | **`0.9997 / 0.8862 / 0.8317 / 0.9412 / 0.2453`** | C++17 含 4,720 面元 **`17.22 ms/fr`** (`p95 19.65 ms`, `FP 3,134`, `IoU 0.8563`) |
| `KITTI-05` (`<=50m`, 未见) | `0.9996 / 0.5666 / 0.5505 / 0.5487` | **`0.9999 / 0.6634 / 0.6564 / 0.8145 / 0.4825`** | `c257` 公交 `43.48% -> 66.33%`；`FP -63.4%` |
| `AV2` (`<=30m` / 全距, 未见) | `0.9993 / 0.4671 / 0.4320 / 0.6852` | **`0.9994 / 0.6722`**（全距 `0.5550`）/ `0.6262 / 0.8196 / 0.5172` | 距 `DUFOMap⋆ (Online)` `DA 0.7398` 差距 `27.3 -> 6.8 pp`，`SA` 高 `1.3 pp` |
| `Semi-indoor` (`<=30m`, 未见) | `0.9986 / 0.4539 / 0.4279 / 0.4880` | **`0.9990 / 0.4798 / 0.4602 / 0.6923 / 0.4506`** | 距 `DUFOMap⋆ (Online)` `DA 0.5476` 差距 `9.4 -> 6.8 pp`；`FP -30.1%` |
| `isaac-static` (4 区 500 帧) | `SA 0.99932, FP 10,780, conf 7` | **`SA 0.99963, FP 5,894, conf 0`** | 纯静区误删 `-45.3%`，**假确认轨迹 `7 -> 0`** |

原生 `FAST-LIVO2` 四场景 SHM 真闭环（`--rate 1.0`，`unsync=0`）：
- **`lobby-walk` (OS1-32+RGB)**：Online LIO ATE **`1.7 mm`**（max `3.9 mm`，Baseline `1.9 / 6.2 mm`）；Final Post-VIO ATE **`1.9 mm`**（Baseline `2.1 mm`）；`occ_ms 5.34 ms`。
- **`M3DGR_Dynamic01` (Mid-360, `img_en=0`)**：Online ATE **`0.1414 m`** / Holdout 80% **`0.1448 m`**（与基线持平），动态点拦截 `+21.9%`（`105,830`），`occ_ms 4.01 ms`，`swap_us_max 4.35 us`。
- **`M3DGR_Dynamic03` (Mid-360, `img_en=0`)**：Online ATE `MapOnly 0.1720 m` / `Both 0.1736 m`（基线 `0.1737 m`），清退鬼影 `+40.1%`（`4,584`），`occ_ms 8.88 ms`，`swap_us_max 31.24 us`。
- **`M3DGR_Corridor02` (Mid-360, `img_en=0`, 293 s)**：`Both` 230.96 m 零失跟，端点闭合 **`0.360 m`**（发布端点真值 `0.205 m`），退化直廊 `[165..215 s]` 动态误触发 `= 0`，`occ_ms 2.90 ms`、`swap_us_max 3.31 us`（诚实说明：同批纯 LIO `Baseline` 在 `t+195.7 s` 发生几何退化滑飞，因 `Both` 启动晚 `0.90 s` 且直廊零介入，**不宣称 `Both` 修复了纯 LIO 几何退化**，仅证明本方案零误删、零失稳）。

### 3.3 四条诚实边界
1. **仍为 10 帧旁路深度图，未融合入底层 `VoxelOctoTree`**：`C_multi10` 只是优化了 10 帧时间尺度分布，前向查空尚未与前端里程计匹配的八叉树局部地图合一。
2. **纯激光物理盲区与论文差距**：天空/超距 `NaN`、贴墙纯切向慢移（$v_n \approx 0$）、远距稀疏骑行者（`23.8–48.9 m`）及低视差长车中段，纯激光无法单独追平外部标杆（`AV2` / `Semi-indoor` 相对 `DUFOMap⋆` 仍余 `6.8 pp` `DA` 差距，全距 `AV2` 与 `pureD` 仍有明显空间）。
3. **地面 `12 cm` 硬保护引发的底部漏检与粘连矛盾**：为不误吞斜坡/楼梯，`support_mask` 豁免了轮胎下沿/脚底（约 `4.7%–7.3%` 动态点），直接降低阈值又会导致地面粘连。
4. **前端漂移与单扫去畸变未全链路闭环**：`> 5–10 cm` 位姿漂移会产生假穿空；单扫内逐束运动去畸变（2B 离线对照已证实可将 Isaac 8 段激光误报从 `42,110` 降至 `257`）尚未统一前置至所有公开集评测管线。

---

## 4. 未来演进路线（从算法验证走向统一局部地图）

1. **底层八叉树与中端统一局部地图融合（打破 10 帧旁路局限）**
   不再在 `VoxelOctoTree` 外另起轴对齐体素网格（如已淘汰的 `VoidGrid`），而是把 `0016` 唯一 `surface_id`、面元四态证据 `SurfaceTemporalState`、多视角 `VisualPatchRef` 与空间块观测充分度（$N_{\text{eff}}$、方向覆盖矩阵 $M$、独有空间覆盖增益 $\Delta C_k$）**直接挂载到同一份里程计与中端共用的局部地图底座**，使“匹配、去鬼影、视觉精化、滑窗 BA”读取同一份活跃静态面元集合。
2. **地面保护与底部解粘连（两阶段足迹收割）**
   第一阶段保留严格 `support_mask`（零误吞斜坡/楼梯），先切出悬空主体并由 `ShadowMidtermTracker` 确认 `MOVING`；第二阶段仅在**已确认 `MOVING` 实例 `occupied_voxel_keys` 投影出的 2D 水平足迹正下方**，按相对局部拟合地面 `2–4 cm` 残差定向收割轮胎/脚底点并归入同一 `point_track_ids`，足迹外严格零扩散，兼顾召回补全与零地面粘连。
3. **按观测需求分级调度与单扫逐束去畸变前置**
   将当前 `collectActivePlanes` 的粗空间块数量轮巡升级为区域需求分级（近身安全区/动态预测区/矛盾区高频更新，稳定静态背景低频复核但设最长复核上限防由静转动，稀缺退化结构优先钉住），并把单扫逐束运动去畸变（deskew）前置为 2A/2B 共同输入处理。

---

## 5. 与其他分支的精确联动契约与合流路线

```mermaid
flowchart TD
    Base["feat/slam-midterm-dynamic-track<br/>(Wave 1–2A 干净底座：0013/0015/0016/0017<br/>+ C_multi10 + ShadowTrack + 实例 ID)"]
    W2B["Wave 2B: exp/slam-multiview-visual-surfaces<br/>(面元裁剪光流/ZNCC + 静态面元多视角精化)"]
    W2C["Wave 2C: exp/slam-degeneracy-guard-and-selection<br/>(补丁 0014：DALIO + 子空间投影 + 细结构保护)"]
    W2D["Wave 2D: 统一局部地图与滑窗 BA<br/>(融合 VoxelOctoTree + 消除 5–10cm 漂移)"]
    Down["下游：four_d_tracking / semantic_mapping<br/>/ LoopClearanceGate / 导航规划"]

    Base -->|"candidate_track_ids + surface_id"| W2B
    W2B -->|"视觉运动证据 + 逐束 deskew"| Base
    Base -->|"剔除 dynamic_mask 防污染 H"| W2C
    W2C -->|"protected_surface_ids 护稀缺面"| Base
    W2B --> W2D
    W2C --> W2D
    Base --> W2D
    W2D -->|"修正 pose_seq 重算动静"| Base
    Base -->|"point_track_ids + occupied_voxel_keys + 无鬼影面元"| Down
```

### 5.1 2A ↔ Wave 2B（`exp/slam-multiview-visual-surfaces`）：解决误报与纯激光盲区
- **合流前置**：Wave 2B 当前基于 `e7cadb7`，建议先合入本分支 `feat/slam-midterm-dynamic-track`，一次获得 `0016` 双向 `surface_id ↔ visual_point_id` 绑定、`C_multi10` 与 `ShadowTrack` 实例导出。
- **2A → 2B（消除 96k 背景误报）**：2B 首轮实测表明全图无约束补偿光流会新增 `96,322` 个误报且仅能检出 `6.70%` 相机可见漏检点。联动后 2B 不再对全图无差别做光流，而是仅对 `candidate_track_ids >= 1`（包含 `SUSPECT` 早建轨簇）或同一 `surface_id` 边界内的像素**按同一物理面元裁剪图块**执行短距光流/ZNCC 检验。
- **2B → 2A（去畸变前置 + 补盲 + 静态精化）**：把 2B 验证有效的**单扫逐束去畸变**前置给 2A；将通过深度与纹理检验的视觉运动证据接入 `ShadowEvidence` 预留槽位，使天空 `NaN`、贴墙纯切向慢移与远距稀疏骑行者无需激光穿空即可按统一可观测门控升级 `MOVING`；静态面元多视角法向/深度精化继续依托 `0016` 双向索引，在混合面分裂或清退时通过 `HotMapDoubleBuffer` 原子迁徙/解绑视觉点。

### 5.2 2A ↔ Wave 2C（`exp/slam-degeneracy-guard-and-selection`）：退化双闭环
- **补丁链零冲突**：2C 仅占 `0014-degeneracy-subspace-guard.patch`，与本分支 `0013 / 0015 / 0016 / 0017` 可在 `fast_livo2_source.py` 中直接按 `0011..0017` 顺序串联。
- **双向赋能契约**：
  - **2A → 2C**：在 `LIVMapper` 残差构建前剔除 `dynamic_mask` 点，避免近距公交/人群伪造法向污染 2C 的 6×6 白化信息阵最小特征值判断；
  - **2C → 2A**：2C 的 `FineStructureProtector`（13 方向半球法向直方图识别走廊门框/柱体等稀缺约束面）向 2A 导出 `protected_surface_ids`，在退化态下提升稀缺支撑面的清退门槛或强制仅拆分不清退，防止失去唯一纵轴约束。
- **联调验证目标**：合流 `0014 + 0017` 后重跑 `M3DGR_Corridor02` 纯 LIO（`img_en=0`），一次性验证“退化走廊不滑飞 + 动态场景无鬼影”双闭环。

### 5.3 2A ↔ Wave 2D（统一局部地图与滑窗 BA）及下游认知层
- **与 Wave 2D 联动**：由 2D 推进第 4 节方向 1（底层 `VoxelOctoTree` 与中端时空证据合一）并执行局部滑窗 BA 消除前端 `5–10 cm` 累积漂移；位姿修正后通过递增的 `pose_seq` 通知中端重算受影响面元的穿空与几何一致性，根治漂移引发的假穿空。
- **向下游交付**：`semantic_mapping/four_d_tracking/` 与导航避障层（`LoopClearanceGate`、`planning/exploration/`）直接消费 `point_track_ids`、`occupied_voxel_keys`、速度向量与无鬼影活跃面元，建立带实例 ID 的 4D 动态障碍轨迹资产。

### 5.4 推荐合流顺序与终验纪律
1. 以 `feat/slam-midterm-dynamic-track` 为公共干净底座；
2. 并行推进 **2A+2B**（视觉面元裁剪与运动补盲）与 **2A+2C**（`0014 + 0017` 原生双闭环）；
3. 汇合进入 **Wave 2D**（底层八叉树统一局部地图 + 滑窗 BA + 两阶段地面足迹收割）；
4. 所有联合分支冻结后，再一次性解封盲验 **`M3DGR/Dynamic02.bag`**。

---

## 附录：用户关键原话与设计落点对照（2026-12-17 至 2026-12-20）

| 日期 | 用户核心原话摘录 | 当前设计落点 | 后续留待项 |
|---|---|---|---|
| 2026-12-17 | “在单帧来判断这个物体是否运动，其实是不可能的……体素地图解决了匹配的问题，但是没有解决存储……射线经过这一个方格就可以得到空以及探测到的证据……分 unknown、known（有和无）……运动慢的影响小、统计密度大。” | §2.1 四态证据模型 + §2.2 球面正反投影 | 底层八叉树直接承载证据（§4.1） |
| 2026-12-18 | “分为前端、中端、后端这 3 个端……我们应该维护的不是平常 voxel-livo 等的 10 帧一个窗口，而是和空间、时间、可观测性都相关的地图……中端处理鬼影、track。” | §1 三端分工 + §2.3 三窗口蓝图与三层多尺度留存 | 区域级充分度调度与真正打破 10 帧（§4.1/4.3） |
| 2026-12-19 上 | “高速车辆等场景是否能够保持不失效……激光打在物体上有误差，只能靠统计、概率等模糊聚类？track 其实就是动态点云的聚类和分割……前端 map 是否有冻结机制导致永久鬼影？” | §2.1 自适应死区 + 打破 `frozen=True` + §2.4 一次切簇合一 | 持续验证全距高速目标（§3.3） |
| 2026-12-19 下 | “有魔法数字调参过拟合的风险……把当下的与 track 路线联动，弥补只检测到边缘没有捕捉到躯干……利用传感器参数自己设置参数，以及利用视觉来弥补。” | §2.1 `_physical_margin` + 自动标定 + §2.4 整簇投票 | 视觉补盲归 Wave 2B（§5.1） |
| 2026-12-19 晚 | “可能需要自适应一个度量……Track 把 10 帧以后的同一个动态物体一并消除——我们现在不能在线做到。” | §2.4 `MOVING` 安全跨窗续跟 + 防吞墙膨胀门禁 | 结合底层局部地图长期维持（§4.1） |
| 2026-12-20 早 | “对于在线系统来说，永远积累不够……长车、慢车早期就有值得 track 的迹象，让 track 早期介入……动态静态划分连续化/多维度化……部分保留 track 状态到下一个窗口……多状态、时空间兜底。” | §2.4 `ShadowEvidence` + $H_{\text{obs}}$ 双假设守卫 + 6 态生命周期与 `DORMANT` | 接入 2B 视觉运动维度（§5.1） |
| 2026-12-20 收口 | “仍有场景比不过已有论文，需要加上图像优化……依然局限于 10 帧，没有扩展到和底层的八叉树相结合……track 不能分割出点云/占据空间并进行 id 标识，且有 ground 保护导致可能粘连。” | §2.4 补齐 `point_track_ids` / `candidate_track_ids` / `occupied_voxel_keys`；§3.3 诚实边界 | 2A+2B 图像联合、2D 八叉树统一局部地图与两阶段足迹收割（§4/§5） |
