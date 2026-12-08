# ADR-0006: 非因果双向清理、静态物体持久度追踪与 SLAM 后端三层反哺闭环

- 状态：已定稿并完成首轮实测 · 2026-12-03
- 目标实现分支：`exp/slam-dynamic-and-generalize`（B6，三层静态增强提交 `5555d55`）
- 关联文档：[ROADMAP.md](../ROADMAP.md)、[BASELINES.md](../BASELINES.md)、[BRANCH_EXPERIMENTS.md](../BRANCH_EXPERIMENTS.md)、[BRANCH_ACHIEVEMENTS.md](../BRANCH_ACHIEVEMENTS.md)、[ADR-0004](0004-incremental-mesh-3dgs-and-layered-backend-eval.md)、[ADR-0005](0005-causal-keyframe-memory-hybrid-retrieval-and-4d-evolution.md)

---

## 1. 背景与问题陈述

在 Phase 5 之前与 `B6` 第一版（`PerPointDynamicLidarFilter` + `DynamicTrackIMMTracker`）中，动态 SLAM 遵循的是**“单向剔除 + 独立追踪”**路线：`SlamBackend` 仅用自由射线将动态点从当前关键帧剥离，再由下游 `DynamicTrackIMMTracker` 消费 SLAM 位姿追踪动态目标。该路线存在两个经实测暴露的根本瓶颈：

1. **纯点云因果动态剔除的天花板（`M3DGR Dynamic03` 实测现象）**：
   - 在线滤波天然具有因果滞后：刚进入视野的前 1–3 帧、或原本静止（站立行人、停放车辆）刚起步的目标尚未触发 `ever_free`，其点云已写入早期历史 `MapStore` 关键帧与子图中；
   - 在高动态高遮挡序列 `M3DGR Dynamic03`（277 KFs）上，纯因果过滤剔除 14.73% 动态点后，虽将 Z 轴 RMSE 从 `0.0795 m` 压降至 `0.0639 m`，但剩余静态点云因遮挡支离破碎，使纯点云 ScanContext 回环从 `7` 降至 `4`，终图 Umeyama 3D ATE 从 `1.7903 m` 升至 `2.0683 m`。
2. **为何不采用“行人局部恒速假设反拉自车位姿”（DynaSLAM II / VDO-SLAM 路线）**：
   - 室内与园区场景的主导动态目标是**行人**（非刚体、摆臂迈腿导致局部质心抖动、随时急停急转），强行将局部恒速因子反向注入自车 `PoseGraph`，会把行人加速度误导成自车漂移，冲击现有 **2 cm 级静态底座**；
   - 同时，我们在 `exp/proprio-motion-observer-train` 已建成物理误差界可控的**本体动力学观测器**（Wave 2 CUDA 12-epoch `val_vel_rmse_mps = 0.1292 m/s`、`cov_95_coverage = 99.20%`），在退化段托底自车远比猜测外部行人速度可靠。

**核心洞察**：时间轴上的**“非因果固定滞后回溯”**是通用方法论，且真正值得被**实例级追踪、多视角补全并非因果回灌进 SLAM 后端**的，不是行人本身，而是分层管理后的**静态与半静态物体地标**；对动态物体则应坚持**正向滤波去畸变 + 负向滞后回溯擦除残影**。

---

## 2. 核心架构决策：三层静态增强 + 非因果双向闭环

我们将环境物体严格划分为**永久结构层**（墙面/地面/立柱，交由 `planar_ba.py` 处理）、**准静态物体地标层**（可搬移家具、设备、停放车辆，交由 `StaticLandmarkMap` 维护持久度）与**瞬时动态层**（行人/移动车辆），形成“负向净化历史 + 正向增强回环与子图”的双向闭环：

```mermaid
flowchart TB
  KF["Keyframes (points_lidar, T_odom_body, T_body_lidar)"] --> DF["L2: PerPointDynamicLidarFilter (连续 odom 系)"]

  DF -->|"Layer 2a: 自由射线持续击穿 >= semi_static_evict_clears"| EVICT["半静态体素驱逐\nstatic_confirmed -> ever_free + cleared_voxel_keys"]
  EVICT -->|"Layer 2b: 非因果滞后清洗 (odom 系体素比对)"| PRUNE["回溯清洗滞后窗口历史帧\nMapStore.update_points + ScanContextIndex.update"]
  EVICT -->|"Layer 2c: odom 系同步驱逐"| LM_EV["StaticLandmarkMap.evict_cleared_voxels"]

  DF -->|"静态点云 + query_voxel_persistence 评分"| EXT["extract_keyframe_static_landmarks\n(脱离地面有界静物簇 + 旋转不变尺寸)"]
  EXT -->|"Layer 1: 两两距离/高差/尺寸星座匹配"| CONST["StaticLandmarkMap.query_constellation_candidates\n(输出完整 SE(3) T_target_query 初值)"]

  MAP_REF["目标子图构建 (_loop_submap)"] -->|"Layer 3: 高持久地标多视角融合表面回填"| AUG["StaticLandmarkMap.augmented_submap_points\n(obs_count >= 3, persistence >= 0.65)"]
  PRUNE --> MAP_REF

  CONST -->|"SC 未命中的大视角/强遮挡补充候选"| ICP["粗->精 ICP + 完整四门控\n(Tilt / Degeneracy / Odom / Surface)"]
  AUG --> ICP
  ICP -->|"通过全部门控才入图"| PG["PoseGraph + Oriented Planar BA / PGO"]
  PG -->|"_sync_map_poses (anchor_key 零重算重投影)"| LM_MAP["StaticLandmarkMap.update_poses + MapStore.update_poses"]

  MEM["B3 / B4 / B7 语义与 4D 记忆\n(未来升级口: label + embedding)"] -. "接口预留 (StaticLandmarkObs.label / embedding)" .-> EXT
```

---

## 3. 三层数学机制与工程硬约束

### 3.1 Layer 2：体素持久度、半静态驱逐与非因果滞后清洗

1. **体素静态持久度模型（`PerPointDynamicLidarFilter.query_voxel_persistence`）**：
   设前端体素 $v$ 的累计静态命中扫描数为 $h_v$、被有效自由射线（严格扣除 32 线仰角间隙、波束保护锥、步态俯仰裕度与表面厚度后的内部射线）穿空扫描数为 $c_v$，定义体素持久度：
   $$p(v) = \begin{cases} 0.0, & v \in \mathcal{V}_{\text{ever\_free}} \cup \mathcal{V}_{\text{evicted}} \\ \max\!\left(\mathbf{1}_{v \in \mathcal{V}_{\text{confirmed}} \land c_v=0}\cdot 0.75,\ \dfrac{h_v}{h_v + 2 c_v + 1}\right), & \text{其余} \end{cases}$$
   单帧内每个体素至多累计一次 $c_v$，防止同帧密集射线连击。当开启 `semi_static_evict_clears`（$> 0$）且某已确认静态体素满足 $c_v \ge N_{\text{evict}}$ 时，将其从 `static_confirmed_voxels` 移出并加入 `ever_free_voxels` 与 `semi_static_evicted_voxels`。
2. **非因果固定滞后关键帧回溯清洗（`_retroactively_prune_history`）**：
   每帧产生非空 `cleared_voxel_keys` 时，回溯最近 $L_{\text{lag}}$ 帧历史关键帧；将历史关键帧投影至**前端连续 `odom` 系**（严禁使用随回环跳变的 `world` 系），剔除落入 `cleared_voxel_keys` 的动态残影点，并以 `MapStore.update_points` 原位重算 `ScanContext` 描述子同步刷新 `ScanContextIndex`。
3. **跨层坐标系硬不变量**：
   前端体素网始终处于连续无跳变的 `odom` 系，后端 `StaticLandmarkMap` 存储锚定于局部关键帧的融合表面并于图优化时按 `world` 坐标输出。每次联动驱逐 `evict_cleared_voxels` 时，必须传入 `poses_override={k: kf.T_odom_body}` 将地标从局部锚点重投回 `odom` 系再比对体素键，避免大回环修订后坐标系错位误杀真静物。

### 3.2 Layer 1：旋转不变静态物体星座回环提议（`StaticLandmarkMap`）

1. **有界静物地标提取**：在去除局部地面（第 5 百分位 $z_{\text{ground}} + [0.30, 3.50]\ \text{m}$）并过滤掉低持久点（$p < 0.20$）后，做 `0.15 m` 体素降采样与 `0.50 m` 欧氏聚类，保留高度 $\ge 0.30\ \text{m}$ 且水平包络 $\le 4.50\ \text{m}$ 的有界实体（刻意剔除连续长墙，聚焦可分辨物体与结构件，与 `planar_ba.py` 正交互补）。
2. **SE(2)+$\Delta z$ 星座图配对**：先用每帧物体两两水平距离直方图（16 bins, $0\text{–}32\ \text{m}$）做快速粗筛；再对前 $K$ 个历史帧匹配同时满足水平基线一致（$|\Delta d_{xy}| \le 0.45\ \text{m}$）、高度差一致（$|\Delta z_q - \Delta z_h| \le 0.45\ \text{m}$）与绕 Z 旋转不变包络 $[s_{\min}, s_{\max}, \Delta z]$ 兼容的物体对，解出偏航假设，做 1-to-1 贪心内点检验（要求内点数 $\ge 3$），最后以 **2D Kabsch + 中值 $\Delta Z$** 精算出完整的局部相对位姿初值 $T_{h, q} \in SE(3)$。
3. **严格门控不变量**：星座候选**绝不绕过几何验证**，只作为 ScanContext 未召回（如大角度跨视点或近距强遮挡）时的补充初始猜测，必须同样经 `_register`（ICP 精配准）及 Tilt、Degeneracy、Odometry Consistency 与 Surface Verification 全套门控放行。

### 3.3 Layer 3：多视角表面融合、零重算锚定与子图增强

- **锚点局部存储与零重算刷新**：每个持久静态地标 `PersistentStaticLandmark` 在首次关联关键帧 `anchor_key` 的局部 body 系下增量体素融合多视角表面点 `fused_points_anchor_body`。无论全局 PGO 还是滑窗 `planar_ba` 提交新位姿，通过 `_sync_map_poses` 直接 `transform_points(pose[anchor_key], fused_points_anchor_body)` 零重算同步世界坐标；
- **子图几何增强与瞬时驱逐**：构建目标子图 `_loop_submap` 时，仅回填满足 `not evicted` 且 `obs_count >= aug_min_obs_count`、`persistence >= aug_min_persistence` 的高可信静物融合表面；一旦物体在后续帧被自由射线大比例击穿（击穿体素占比 $\ge 0.35$），立即标记 `evicted=True`，同时退出星座检索与子图增强；
- **静态基准零回归守卫**：全部新参数在 `BackendConfig` 默认为 `False` / `0`，未显式开启时 `SlamBackend` 执行路径、数据结构与 2 cm 静态基准完全一致。

---

## 4. 首轮验证结果与后续演进

### 4.1 单元测试与离线四臂对照结果（`2026-12-03`）

- 单元测试新增 [test_static_landmark_and_retroactive_slam.py](../../../tests/unit/test_static_landmark_and_retroactive_slam.py)，覆盖半静态连续击穿驱逐、历史残影非因果回溯清理、120° 大旋转 + 遮挡星座回环召回与默认开关零退化；在 `exp/slam-dynamic-and-generalize`（`5555d55`）上全量校验通过：**965 条单元测试 0 失败 0 跳过**、**60 条回归测试 0 失败（本机 3 条按环境 skip）**。
- 真实序列四臂消融与 `D1` 静态守卫（产物归档 `$PROJECT_DATA_ROOT/embodied-navigation/runs/20261203-b6-static-3layer-eval/summary.json`，均实现 `errors = 0`）：

| 序列 / 组别 | 模式 | 接受回环 | 滞后清洗帧 / 点数 | 驱逐半静态体素 | 提取地标 / 驱逐 | 星座提案 / 实采 | Online Umeyama 3D | **Final Umeyama 3D** | Final Z | 总耗时 / 单帧均耗时 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M3DGR Dynamic03`** (277 KFs) | `arm0_raw_v4_outdoor` | 7 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 4.2033 m | 1.7903 m | 0.0795 m | 112.538 s / 404.5 ms |
| **`M3DGR Dynamic03`** (277 KFs) | `arm1_b6_causal_only` | 4 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 4.5163 m | 2.0683 m | 0.0639 m | 175.003 s / 630.2 ms |
| **`M3DGR Dynamic03`** (277 KFs) | `arm2_b6_layer2_retro_prune` | 4 | 1,305 / 22,059 | 23,127 | 0 / 0 | 0 / 0 | 4.5301 m | 1.8727 m | 0.0684 m | 187.736 s / 676.2 ms |
| **`M3DGR Dynamic03`** (277 KFs) | **`arm3_b6_full_3layer`**（剪枝后） | 4 | 1,305 / 22,059 | 23,127 | 1,548 / 54 | 62 / 0 | 4.5301 m | **1.5387 m** | **0.0520 m** | 209.165 s / 753.5 ms |
| **`M3DGR Dynamic01`** (154 KFs) | `arm0_raw_v4_outdoor` | 36 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 1.4529 m | 0.9678 m | 0.0076 m | 15.364 s / 99.0 ms |
| **`M3DGR Dynamic01`** (154 KFs) | `arm1_b6_causal_only` | 55 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 1.7053 m | **0.1741 m** | 0.0041 m | 31.377 s / 202.9 ms |
| **`M3DGR Dynamic01`** (154 KFs) | `arm2_b6_layer2_retro_prune` | 55 | 1,080 / 22,435 | 2,990 | 0 / 0 | 0 / 0 | 1.1886 m | 0.2794 m | 0.0039 m | 35.531 s / 229.8 ms |
| **`M3DGR Dynamic01`** (154 KFs) | **`arm3_b6_full_3layer`**（剪枝后） | 55 | 1,080 / 22,435 | 2,990 | 106 / 2 | 1 / 0 | **1.1681 m** | 0.3015 m | 0.0040 m | 36.972 s / 239.1 ms |
| **`D1` 静态守卫** (219 KFs) | `d1_default_off`（默认全关） | 0 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 0.0316 m | 0.0211 m | 0.0164 m | 2.812 s / 12.5 ms |
| **`D1` 静态守卫** (219 KFs) | `d1_3layer_on`（三层全开） | 0 | 48 / 207 | 35 | 42 / 0 | 0 / 0 | 0.0318 m | **0.0207 m** | 0.0168 m | 12.197 s / 55.4 ms |

> **关键发现与性能边界诚实记录**：
> 1. **`Dynamic03` 核心收益来自 Layer 3 多视角静态表面回填**：在 `Dynamic03` 上虽然 `static_landmark_loops_accepted = 0`，但 `arm3` 仍将终图 Umeyama 3D ATE 从 `arm2` 的 `1.8727 m` 大幅压低至 **`1.5387 m`**（较 `arm1` 因果版降 **25.6%**、较 `arm0` 无过滤也优 **14.1%**），Z 误差降至 **`0.0520 m`**（四臂最优）——完全源自高持久静态地标表面点回填进既有回环子图提升了 ICP 与 BA 配准质量；
> 2. **$O(1)$ 预算剪枝降耗效果**：加装前置里程计空间预算剪枝与假说上限后，`Dynamic03` 星座提案从未剪枝前的 `655` 降至 `62`，总耗时从 `318.961 s` 降至 `209.165 s`（相对 `arm2` 额外开销从 `+473.6 ms/kf` 降为 **`+77.3 ms/kf`**，`Dynamic01` 仅 **`+9.3 ms/kf`**）；但剪枝前不加 `rmse <= 0.06` 早停时在 `Dynamic01` 曾额外采纳 `2` 条星座回环（Online `1.1568 m` / Final `0.2680 m`），后续可单独解耦调优；
> 3. **纯几何聚类在室外杂树场景的局限**：`Dynamic03` 室外人车与树枝杂簇产生 `1,548` 个纯几何地标，仍是产生 `+77.3 ms/kf` 检索开销的主因，须交由下一步接入 `B3/B4/B7` 语义实例滤波收口；
> 4. **静态 2 cm 守卫完美通过**：`D1` 默认全关精确维持 Init-SE3 `0.0324 m` / Umeyama `0.0211 m` 零变化；即使强制全开三层也在 `D1` 保持 **`0` 误回环** 与 Umeyama `0.0207 m`（Init-SE3 `0.0339 m`）。

### 4.2 向 `B3 / B4 / B7` 语义实例融合的演进路径

当前首版静态地标已按几何旋转不变特征跑通纯 LiDAR 无深度学习底座，并在 `StaticLandmarkObs` 预留了 `label` 与 `embedding` 接口。下一阶段与主线 2/4D（`B3 CausalMemoryLedger`、`B4 TreeGraphRetriever`、`B7 FourDObjectTracker`）汇合时：
1. 将视觉节点分割（`SAM 3 + SigLIP`）的类别标签与子图局部特征嵌入接入 `StaticLandmarkObs`，替代纯几何尺寸直方图完成跨楼层/相似结构消歧；
2. 把 `StaticLandmarkMap` 的多视角高持久融合表面与 `B3 HybridSceneStore` 的大平面片统一归口，避免记忆与 SLAM 后端重复聚类同一静物表面。
