# 多算法 LIO / VIO 基线统一横评与工业停靠测量边界

- **分支**: `exp/slam-baselines-benchmark`
- **评测批次**: `20261204-slam-baselines-benchmark`
- **数据与产物位置**: `$PROJECT_DATA_ROOT/embodied-navigation/runs/20261204-slam-baselines-benchmark/`（冻结输入缓存位于 `$PROJECT_DATA_ROOT/embodied-navigation/cache/slam_baselines/`）
- **统一评测入口**: `scripts/eval_slam_baselines.py` + `src/embodied_navigation/localization_mapping/backend/baseline_benchmark.py`

---

## 1. 背景与评测动机

工厂多车出货停靠标准已明确收紧至 **±10 mm（尺测验收）**。仅依靠自研后端与 `FAST-LIVO2` 纯前端内部对照，难以判断当前误差究竟受限于前端选型、动态扰动抑制，还是纯在线单次里程计本身的物理精度上限。因此本实验在严格冻结的数据与统一指标口径下，引入多套前沿开源 LIO / VIO / 纯激光里程计，与我方现有链路 (`fast_livo2_frontend`、`fast_livo2_post_vio`、`v4_planar_ba_final`、`b6_dynamic_3layer`、`dynanav_backend_online`) 同台对比。

---

## 2. 冻结数据集与同口径校验审计

| 数据集 | 场景特性 | 时长 (s) | 里程 (m) | GT 频率/类型 | 传感器实测审计与口径处理 |
|---|---|---:|---:|---|---|
| `M3DGR_Dynamic01` | 室内强动态行人绕行 | 175.15 | 72.22 | 52,134 帧 6-DoF VRPN | `/livox/mid360/imu` 实测均值模长为 `0.9986 g`，预处理生成 SI 单位 `/livox/mid360/imu_mps2`；传感器相对 GT 刚体系存在约 `178°` 固定安装旋转 `R_B`，当前评测用测试段极分解剥离，**外参待独立标定复核**。 |
| `M3DGR_Dynamic03` | 室外大尺度动态走廊/广场 | 284.42 | 223.84 | 2,594 帧纯位置 RTK | `/livox/mid360/imu` 实测均值 `0.9962 g`（已转 SI）；GT 四元数恒为单位占位 (`has_gt_rot=false`)，1m/5m 改为对齐后世界系位置增量误差（非 SE(3) 机体 RPE），姿态类指标为 `N/A`；直线起步段 5s 窗口呈共线退化，导致 `Init-SE3` 滚转不可观（可达 67 m），**主排名以 `Umeyama SE(3) ATE`、`Z-RMSE`、`PosInc` 与 `Revisit` 为准**。 |
| `Isaac_TwoFloor_Explore` | 仿真实测两层大厅+楼梯+二楼窄走廊 | 1805.04 | 174.12 | 90,306 帧 6-DoF 真值 | `/dynanav/imu` 实测 `9.8066 m/s²`；OS1-32 RTX 点云 12,840 帧。`kiss_icp` 默认读取 bag `log_time`（`1795364428.x`），已修正为读取 `msg.header.stamp`；`VoxelMap` 上游 `preprocess.cpp` 遗漏 `case OUSTER64:` 分支导致零输出，已打补丁重编验证。 |

> **外参发表前条件**：`Dynamic01` 约 `178°` 外参当前由测试段极分解估计，正式发表前必须由**独立标定段冻结标定并复跑验证**，严禁使用测试段 GT 拟合外参作为主结果；当前结果仅按“待独立标定复核”披露。

### 指标定义（全量统一为毫米 mm）

- **Umeyama ATE (mm)**：全轨迹刚体 SE(3) 对齐（无缩放）后的 3D 位置 RMSE；同时单独列示 `Z RMSE (mm)` 衡量跨层/高程漂移。
- **Init-SE3 ATE (mm)**：仅用前 `5.0 s` 窗口刚体对齐全轨迹，直接暴露开环累积漂移（`M3DGR_Dynamic03` 共线起步除外）。
- **RPE-1m / RPE-5m (mm)**：6-DoF GT 序列为 SE(3) 机体相对位姿误差；`M3DGR_Dynamic03` 无有效姿态，改报**世界系位置增量误差 PosInc_1m / PosInc_5m**（`rpe_frame="world_pos_increment"`），不可混称为机体 RPE。均按 GT 累计里程采样并过滤 `>1.5x` 断点跨度。
- **Revisit Consistency RMSE / P95 (mm)**：时间间隔 `≥ 20 s` 且 GT 空间距离 `≤ 0.5 m` 的重访点对相对偏移，仅表征**轨迹重访一致性**；不能直接换算为末端卷尺停靠精度或合格率。
- **Sim3 ATE (mm / scale)**：对纯单目 VIO（`openvins`）额外提供相似变换对齐以剥离全局尺度误差。

---

## 3. 隔离容器化基线与我方锚点说明

- `slam-bench-lio-vio-noetic:local`（ROS Noetic）：`fast_lio2`（ikd-Tree IEKF LIO）、`voxelmap`（自适应概率体素平面 IEKF LIO，已补齐 `OUSTER64` 分支）、`ig_lio`（增量 GICP + 体素紧耦合 LIO）、`openvins`（MSCKF 单目惯性 VIO，启用在线外参标定；补全 YAML 必选参数并处理进程退出 `class_loader` 析构异常）。
- `slam-bench-glim-kiss:local`（ROS 2 Jazzy）：`glim_odom`（CPU-VGICP 局部滑窗因子图里程计）、`glim_global`（CPU-VGICP + 全局回环因子图优化）、`kiss_icp`（纯激光点到点里程计）。
- 我方项目锚点：M3DGR 上提取自 `V4/B6` 同输入真值对比实验（`fast_livo2_frontend`、`v4_planar_ba_final`、`b6_dynamic_3layer`）；Isaac 上提取自 `Isaac_TwoFloor_Explore` 原生记录（`fast_livo2_frontend`、`fast_livo2_post_vio`、`dynanav_backend_online`）。

---

## 4. 三数据集全量横评结果

### 4.1 `Isaac_TwoFloor_Explore`（1805 s，两层上下楼，174.12 m）


**类型口径**：`Online` = 因果在线输出；`Final` = 使用未来帧的全局优化终轨。两者分表，不直接混比；`glim_global` 与我方 Final 锚点为 Final，因果在线算法为 Online，**最优加粗仅在各自组内独立评选**。以下情形标记 `diverged` 并保留原始数值：`Umeyama ATE RMSE > 10 m`；Sim3 尺度超出 `[0.1, 10]`；或 Umeyama ATE 或 Sim3 尺度非有限。

**Causal Online**

| 算法 | 状态 | 覆盖率 | Umeyama ATE (mm) | Z RMSE (mm) | Init-SE3 ATE (mm) | RPE-1m (mm) | RPE-5m (mm) | 重访一致性 RMSE/P95 (mm) | Sim3 ATE (mm / s) | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `glim_odom` | ok | 99.7% | **47.6** | **26.4** | 107.1 | 45.4 | 52.8 | 37.9 / 93.2 | — | 0.04x |
| `fast_lio2` | ok | 99.9% | 79.7 | 56.7 | **95.1** | **27.1** | **48.9** | **29.4** / **52.9** | — | 0.21x |
| `dynanav_backend_online` | ok | 99.9% | 87.2 | 80.7 | 122.7 | 54.6 | 74.8 | 85.9 / 66.6 | — | — |
| `ig_lio` | ok | 99.9% | 118.7 | 95.5 | 161.3 | 38.7 | 70.6 | 34.8 / 62.2 | — | 0.21x |
| `fast_livo2_post_vio` | ok | 99.9% | 419.3 | 414.6 | 1014.0 | 39.8 | 119.0 | 310.7 / 832.7 | — | — |
| `fast_livo2_frontend` | ok | 99.9% | 419.5 | 414.7 | 1014.1 | 41.2 | 119.2 | 310.4 / 832.3 | — | — |
| `kiss_icp` | ok | 99.9% | 557.5 | 170.1 | 595.6 | 332.7 | 341.5 | 189.8 / 304.0 | — | 0.02x |
| `openvins` | diverged | 97.3% | 127190.2 | 46313.4 | 160586.3 | 31448.3 | 65175.4 | 67396.0 / 140609.8 | 8395.7 (0.030) | 0.04x |
| `voxelmap` | diverged | 99.9% | 79051988.7 | 21494254.4 | 84410718.1 | 10283513.9 | 28756117.3 | 18983624.5 / 28090538.5 | — | 0.21x |
| `orbslam3_mono_imu` | build_blocked | 0.0% | — | — | — | — | — | — | — | — |

**Global Final**

| 算法 | 状态 | 覆盖率 | Umeyama ATE (mm) | Z RMSE (mm) | Init-SE3 ATE (mm) | RPE-1m (mm) | RPE-5m (mm) | 重访一致性 RMSE/P95 (mm) | Sim3 ATE (mm / s) | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `glim_global` | ok | 99.7% | **47.2** | **31.5** | **80.1** | **45.6** | **52.3** | **33.7** / **69.3** | — | 0.05x |

### 4.2 `M3DGR_Dynamic01`（175 s，室内多行人动态绕行，72.22 m）


**Causal Online**

| 算法 | 状态 | 覆盖率 | Umeyama ATE (mm) | Z RMSE (mm) | Init-SE3 ATE (mm) | RPE-1m (mm) | RPE-5m (mm) | 重访一致性 RMSE/P95 (mm) | Sim3 ATE (mm / s) | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `voxelmap` | ok | 99.2% | **117.7** | **3.9** | **254.1** | 69.2 | **173.8** | **94.7** / **197.4** | — | 0.56x |
| `ig_lio` | ok | 99.8% | 139.2 | 5.7 | 600.8 | **67.7** | 201.2 | 104.8 / 224.5 | — | 0.56x |
| `glim_odom` | ok | 98.1% | 148.9 | 9.5 | 349.9 | 74.1 | 219.8 | 115.1 / 243.0 | — | 0.05x |
| `kiss_icp` | ok | 99.9% | 162.9 | 25.9 | 2612.8 | 109.7 | 235.1 | 148.0 / 292.3 | — | 0.03x |
| `fast_lio2` | ok | 99.8% | 478.3 | 309.1 | 2330.4 | 101.9 | 320.2 | 774.4 / 1092.6 | — | 0.56x |
| `openvins` | ok | 99.2% | 1151.7 | 40.9 | 1588.6 | 247.8 | 530.7 | 1844.9 / 3236.7 | 1035.4 (0.805) | 0.17x |
| `fast_livo2_frontend` | ok | 98.4% | 2457.7 | 18.8 | 6082.8 | 489.3 | 1215.8 | 3739.0 / 6282.4 | — | — |
| `orbslam3_mono_imu` | build_blocked | 0.0% | — | — | — | — | — | — | — | — |
| `orbslam3_rgbd_imu` | build_blocked | 0.0% | — | — | — | — | — | — | — | — |

**Global Final**

| 算法 | 状态 | 覆盖率 | Umeyama ATE (mm) | Z RMSE (mm) | Init-SE3 ATE (mm) | RPE-1m (mm) | RPE-5m (mm) | 重访一致性 RMSE/P95 (mm) | Sim3 ATE (mm / s) | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `glim_global` | ok | 98.1% | **148.8** | 9.6 | **343.8** | **74.2** | **219.8** | **115.0** / **242.8** | — | 0.06x |
| `b6_dynamic_3layer` | ok | 98.4% | 301.6 | **4.0** | 851.6 | 322.6 | 429.2 | 402.8 / 848.3 | — | 0.21x |
| `v4_planar_ba_final` | ok | 98.4% | 967.9 | 7.6 | 3258.8 | 499.3 | 1027.8 | 1379.7 / 3051.8 | — | 0.09x |

### 4.3 `M3DGR_Dynamic03`（284 s，室外大尺度动态序列，223.84 m，纯位置 RTK GT）


**无姿态真值协议**：GT 四元数为恒等单位占位；下表 `PosInc_1m / PosInc_5m` 是世界系位置增量误差（非 SE(3) 机体 RPE），AOE / Tilt / Yaw / RPE-Rot 全部为 `N/A`。`Online` / `Final` 分表与组内加粗口径同 4.1。

**Causal Online**

| 算法 | 状态 | 覆盖率 | Umeyama ATE (mm) | Z RMSE (mm) | Init-SE3 ATE (mm) | PosInc_1m (mm) | PosInc_5m (mm) | 重访一致性 RMSE/P95 (mm) | Sim3 ATE (mm / s) | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ig_lio` | ok | 99.8% | **169.1** | **58.2** | 67201.5 | **58.5** | **101.6** | 115.8 / 325.2 | — | 0.54x |
| `kiss_icp` | ok | 100.0% | 200.1 | 68.6 | 67216.3 | 78.8 | 125.0 | 139.2 / 333.4 | — | 0.07x |
| `glim_odom` | ok | 98.9% | 387.0 | 70.4 | 67529.5 | 62.8 | 111.5 | 983.7 / 1026.8 | — | 0.08x |
| `voxelmap` | ok | 99.5% | 606.4 | 60.9 | 66859.3 | 145.8 | 395.3 | **102.6** / **278.2** | — | 0.54x |
| `openvins` | ok | 94.3% | 3268.0 | 551.2 | 3935.9 | 179.0 | 727.8 | 4276.1 / 6241.1 | 1766.2 (0.919) | 0.16x |
| `fast_lio2` | ok | 99.9% | 4167.4 | 2438.3 | 57595.2 | 324.5 | 1180.0 | 16137.1 / 18479.9 | — | 0.54x |
| `fast_livo2_frontend` | ok | 98.3% | 4616.7 | 114.6 | 69154.8 | 82.1 | 782.0 | 9717.4 / 9876.0 | — | — |
| `orbslam3_mono_imu` | build_blocked | 0.0% | — | — | — | — | — | — | — | — |
| `orbslam3_rgbd_imu` | build_blocked | 0.0% | — | — | — | — | — | — | — | — |

**Global Final**

| 算法 | 状态 | 覆盖率 | Umeyama ATE (mm) | Z RMSE (mm) | Init-SE3 ATE (mm) | PosInc_1m (mm) | PosInc_5m (mm) | 重访一致性 RMSE/P95 (mm) | Sim3 ATE (mm / s) | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `glim_global` | ok | 98.9% | **190.9** | **42.5** | 67560.3 | **62.6** | **106.6** | **178.6** / 340.0 | — | 0.09x |
| `b6_dynamic_3layer` | ok | 98.3% | 1560.8 | 55.1 | 66494.7 | 104.2 | 755.8 | 186.9 / **330.6** | — | 0.73x |
| `v4_planar_ba_final` | ok | 98.3% | 1767.5 | 81.9 | 66335.3 | 102.4 | 890.1 | 200.9 / 390.3 | — | 0.40x |


---

## 5. 我方 SLAM 算法历史阶段性分支实测指标演进

为避免将“未上线最新后端的在线录包”误判为我方算法上限，下表汇总关键历史里程碑分支在同一机身原点与 5 s 初窗 / Umeyama SE(3) 口径下的实测演进（统一折算为 mm）。

### 5.1 室内与跨两层核心演进（`D1 / D2 / D3 / D4_twofloor` 与 `343.7 m` 实机长轨）

> **跨序列口径**：`D4_twofloor` V4 锚点与 `Isaac_TwoFloor_Explore` **非同一输入序列**，其中 `D4_twofloor` 分别列示了 Causal Online 与 Global Final 两阶段指标；本节仅作历史参考，不作跨序列直接优劣排序。

| 阶段 / 分支（关键提交） | 核心机制与里程碑突破 | `D1` (219 KF) Final / UME | `D2` (1,567 KF) Final / UME | `D3` (876 KF) Final / UME | `D4_twofloor` (1,916 KF, 284 m) Online / Final / UME |
|---|---|---:|---:|---:|---:|
| 前端基线 (`FAST-LIVO2`) | 纯 LIO 前端（无后端闭环） | 192.3 / — | 77.2 / — | 208.5 / — | `Z=1057.3 mm` / `3091.7 max` |
| **Phase 4 底座 + 三路 v2** (`exp/slam-backend-stabilization @ 2b77a5d`, `v2-ms/sg/visual`) | 修复机身杆臂、精确 $\mathcal{J}_r^{-1}(e)$、ZUPT 原地抑制、软平面门/子图/AKAZE 检索 | **99.7 / 66.9** | **55.4 / 45.4** (`v2_sg_soft 60.8/44.4`) | 188.2 / 75.4 (`HBA 317.2`) | `stabilized`: 951.1 / — / 329.8 |
| **C++17 + V3 融合与跳变修复** (`perf/slam-backend-cpp-icp @ ffd7882`, `exp/slam-v3-combined @ 63d6975`) | C++ 热点加速（`D4` 308s→107s）、宽幅地面法向、X-ICP、保旋转 ICP 跳变修复 + Cauchy 核 | 98.8 / 63.9 | 117.2 / **38.8** (`XY 30.2`) | 94.0 / **53.3** (`fine`) | 130.0 / **121.2 / 85.2** (`XY 34.6`) |
| **V4a+V4b 重力校准与定向 Planar BA** (`exp/slam-v4-gravity-calibration @ e459e67`, `exp/slam-v4-oriented-planar-ba @ 6da00f3`) | 首帧 `kf_0` 重力校准 + 有向法向聚类（杜绝薄楼板压扁）+ Matrix-Free PCG（`D4` BA `1313.9s→1.82s`） | **33.7 / 20.8** (`Online 44.1`) | 83.7 / **25.7** (`Online 135.5`) | **36.4 / 13.5** (`Online 75.4`) | **46.0 / 17.0 / 13.4** (`fine`, Tilt `0.15°`, `105–115 ms/step`) |

- **超长轨实机带噪 IMU 统一目标函数验证**（`exp/live-v4-ba-sliding-window @ aada1f1`，`343.72 m / 2,460 KF` 两层架构）：修复“纯 PGO 与联合 Planar BA 乒乓拉扯”并统一 $E_{\text{PGO+BA}}$ 后，Online Umeyama ATE 从 `85.6 mm` 降至 **`26.8 mm`（↓68.7%）**，Final Umeyama ATE 达 **`20.2 mm`**（Init-SE3 `66.2 mm`），历史累计抖动从 `13.67 m` 压至 `1.52 m`（↓88.9%）。
- **与第 4.1 节 `dynanav_backend_online` 差异说明**：`Isaac_TwoFloor_Explore` 中录到的 `87.2 mm` 源自 Stage 1 `stabilized` 在线底座（尚未接线 V4 定向 Planar BA）；`D4_twofloor` 离线回放上 V4 分别达到 **Causal Online `46.0 mm`** 与 **Global Final Init-SE3 `17.0 mm` / Umeyama `13.4–13.9 mm`**。两者输入序列不同，且两阶段口径不同，仅作历史参考，不作跨序列直接优劣排序。

### 5.2 真实室外起伏与动态场景泛化演进（V4 室外分流 & B6 动态 3 层）

| 分支 / 方案 | 数据集（场景与里程） | 前端基线 | 我方优化结果（Online / Final） | 关键说明 |
|---|---|---:|---:|---|
| **`exp/slam-v4-oriented-planar-ba`** (`slam_combined_lidar_ba_outdoor.json`) | `R3LIVE hku_campus_seq_02` (332 m 校园) | 闭合 `282.3 mm` | **63.3 / 52.9 mm** (`Z 0.3 mm`) | 零代码改动关闭平地假设，闭合漂移 ↓81% |
| 同上（室外斜坡公园） | `R3LIVE hku_park_00` (209 m, 7.2 m 坡) | 闭合 `21.9 mm` | **25.2 / 32.5 mm** (`Z 0.6 mm`) | 消除室内平地先验导致的 `894 mm` 坡度发散 |
| 同上（长环斜坡公园） | `R3LIVE hku_park_01` (350 m, 8.1 m 坡) | 闭合 `1071.8 mm` (`Z 764.8`) | **532.9 / 533.9 mm** (`Z 1.2 mm`) | Z 轴漂移压降 >600×，消除 `3498 mm` 发散 |
| 同上（`arm0_raw_v4_outdoor`） | `M3DGR Dynamic01 / Dynamic03` | `2457.6 / 4609.6 mm` | Final **`967.8 / 1790.3 mm`** | 室外/动态下 3D ATE ↓60.6%–61.2% |
| **`exp/slam-dynamic-and-generalize` (`5555d55`, B6)** | `M3DGR Dynamic01` (`arm1/2/3`) | `2457.6 mm` | `arm1 174.1` / `arm3` **1168.1 / 301.5 mm** | 3 层半静态剔除 + 回溯剪枝 + 静态地标，↓87.7% |
| 同上 (`B6 arm3_b6_full_3layer`) | `M3DGR Dynamic03` (284 s 广场车流) | `4609.6 mm` | Online `4530.1` / Final **`1538.7 mm`** | 同口径 `baseline_benchmark` 复算为 `1560.8 mm` |

---

## 6. 参数调优情况与公平性说明

本次所有外部基线均严格遵循 **“仅做传感器物理适配 + 通用默认参数（Sensor-Adapted Defaults）”** 原则：**未针对任何单条序列 GT 做超参网格搜索或逐序列精调**；同一传感平台的两条 M3DGR 序列（`Dynamic01` 与 `Dynamic03`）严格共用同一份 YAML/JSON。

| 算法 | 是否调优 | 具体修改项（相对上游默认模板） | 未调优/保持默认项 |
|---|---|---|---|
| `kiss_icp` | **否（零调参）** | 无超参改动；仅将 `RosbagDataset` 时间戳读取由 `log_time` 改为 `msg.header.stamp` | 体素/阈值/运动补偿全部保持 pip 原版默认 |
| `fast_lio2` | **仅传感适配** | 基于上游 `mid360.yaml` / `ouster64.yaml` 填入外参、盲区（`0.5 / 0.35`）、降采样（`1 / 2`）及 IMU 噪声阶量级（M3DGR `0.05/0.01`，Isaac `0.2/0.01`） | 未针对 `Dynamic03` Z 漂移调整退化阈值或动态剔除；`Dynamic01/03` 共用同一份配置 |
| `glim_odom` / `glim_global` | **通用分辨率适配** | 按传感器填 `T_lidar_imu`、`perpoint_time_scale: 1e-9`、IMU 噪声，设通用室内体素（`downsample=0.25, vgicp=0.35, target=12000`）；`odom` 版仅关闭全局回环开关 | 未调局部滑窗深度、子图大小、回环分数门限或平台专属权重；`Dynamic01/03` 共用 |
| `ig_lio` | **通用分辨率适配** | 设外参、`scan/voxel=0.25/0.35`（上游 `avia.yaml` 为 `0.5/0.5`）及因 SI 换算关闭 `enable_acc_correct` | 保留上游默认约束增益（`gicp=100, point2plane=1000, iter=10`） |
| `voxelmap` | **仅场景网格适配** | 设中小场景网格（`voxel_size=0.5, down_sample=0.15, plannar_threshold=0.005`）并补齐 `OUSTER64` 分支 | 未针对 Isaac 二楼 1,380 s 发散调大平面噪声容限或重初始化 |
| `openvins` | **仅补全必选键** | 按手册填内外参、开 `try_zupt` 与在线外参标定、补全 `init_dyn_*` / `aruco` 等必需键 | 保留 `euroc_mav` 默认滑窗 (`max_clones=11, max_slam=50, num_pts=250`)，未针对发散调优 |
| **我方 V3/V4/B6** | **架构消融 + 场景分流** | 历史做过消融（如 `v2_sg_soft`、`fine` 体素、室内 `gravity_ba` vs 室外 `ba_outdoor` 双预设） | 同场景内锁定唯一预设统一跑分，禁止按单序列 GT 特调参数 |

> **公平性结论**：`FAST-LIO2` 与 `VoxelMap` 若针对动态剔除/平面协方差再精调，其 `M3DGR` / `Isaac` 指标仍有改进空间；但本横评的轨迹 ATE 与重访 RMSE **不能直接换算为 ±10 mm 卷尺停靠合格率**，也不能据此证明任何在线里程计能够或无法通过工位质检。

---

## 7. 失败与编译阻断诚实说明

1. **`ORB-SLAM3`（`orbslam3_mono_imu` / `orbslam3_rgbd_imu`）**：在 Ubuntu 24.04 GCC 13 下，Pangolin v0.6 缺失 `<cstdint>`，升级 Pangolin v0.8 后其 `epoxy/gl.h` GLSL 声明仍与上游 `ORB_SLAM3` Viewer 源码冲突。经 3 次构建尝试后按止损规则终止并记为 `build_blocked`，由 `OpenVINS` 承担 VIO 基线对比。
2. **`VoxelMap` 在 `Isaac_TwoFloor_Explore` 发散**：打通 `OUSTER64` 分支后，前 `1,230 s`（含一楼全遍历与完整爬楼梯至二楼）跟踪正常，但约 `1,380 s` 进入二楼窄走廊转角后概率体素平面滤波器发散（轨迹飞散至百公里级），属于退化几何下 IEKF 协方差坍缩的真实算法失败。
3. **`OpenVINS` 在 `Isaac_TwoFloor_Explore` 精度发散（状态 `diverged`，非 `ok`）**：进程退出成功不代表精度合格；Umeyama ATE 为 `127190.2 mm`（约 `127 m`），远超默认 `10 m` 发散阈值。单目 MSCKF 在弱纹理长走廊与静止重访过渡区无法稳定约束尺度（`Sim3 s = 0.030`，ZUPT 前速度估计已漂至 `3.67 m/s`），在 `M3DGR` 动态场景也受运动目标干扰呈米级误差（`1.15–3.27 m`）。
4. **`FAST-LIO2` 在 `M3DGR` 动态序列显式漂移**：无多帧面元/因子图约束时，单帧 ikd-Tree IEKF 在 `Dynamic01` 出现 `Z=309.1 mm` 漂移，在 `Dynamic03` 滑移至 `ATE=4167.4 mm / Z=2438.3 mm`（与纯前端 `fast_livo2_frontend` `4616.7 mm` 同量级）。

---

## 8. 核心结论与面向 ±10 mm 工业停靠的工程路线建议

1. **我方算法在静/动态两端的真实位置**：我方 V4 定向 Planar BA 在静态及跨两层室内基准已达成 **`13.4–25.7 mm` Umeyama ATE**（`343.7 m` 实机长轨 `20.2 mm`），B6 3 层在 `M3DGR Dynamic01 / Dynamic03` 上将纯前端分别压低 **87.7% / 66.2%**（`301.5 / 1538.7 mm`）；但因仍受限于 `FAST-LIVO2` 单扫描输入，动态与通用鲁棒性尚落后于基于滑窗 VGICP / 增量 GICP 的 `GLIM`（`47.2–190.9 mm`）和 `IG-LIO`（`118.7–169.1 mm`）。
2. **轨迹指标不能直接推算 ±10 mm 停靠合格率**：即便最强外部基线，重访一致性也处于 `29.4–115.8 mm`（P95 达 `52.9–325.2 mm`）。轨迹 ATE 不能直接换算为末端卷尺停靠精度，重访 RMSE 也不能证明尺测通过；需独立停靠台架与工位实测，报告各轴偏差、测量不确定度与通过率。
3. **达标 `±10 mm` 的分层工程架构**：
   - **全局导航层（15–40 mm 足够）**：将 V4 定向 Planar BA + B6 动态剔除正式接入主启动器（替代 Stage 1 `stabilized`），并吸收 `GLIM / IG-LIO` 的局部子图 VGICP/GICP 扫描匹配强化动态前端；固定产线优先采用先验高精点云图重定位。
   - **末端停靠层（冲击 ±5–10 mm 质检线）**：在工位前最后 `1–3 m` 脱离全局建图坐标系，切换至与**工位固定物理基准紧耦合**的局部精定位——如固定 V 形块/反光柱的局部点云 ICP 模板匹配，或工位工业靶标手眼视觉伺服 + 底盘闭环微调，彻底消除多车建图零点与跨车一致性误差。

## 9. 复现命令

```bash
source .env.local
# 1. 运行指定基线（如 GLIM / IG-LIO / VoxelMap / FAST-LIO2 / OpenVINS / KISS-ICP）
PYTHONPATH=src python3 experiments/slam-baselines-benchmark/run_baselines.py \
  --cache-dir "$PROJECT_DATA_ROOT/embodied-navigation/cache/slam_baselines" \
  --run-dir "$PROJECT_DATA_ROOT/embodied-navigation/runs/20261204-slam-baselines-benchmark" \
  --src-glim-cfg "$PROJECT_DATA_ROOT/embodied-navigation/cache/slam_baselines/src_repos/glim/config" \
  --datasets M3DGR_Dynamic01 M3DGR_Dynamic03 Isaac_TwoFloor_Explore \
  --algos fast_lio2 voxelmap ig_lio kiss_icp glim_odom glim_global openvins

# 2. 统一批量评测与图/表生成
PYTHONPATH=src python3 scripts/eval_slam_baselines.py batch \
  --batch-dir "$PROJECT_DATA_ROOT/embodied-navigation/runs/20261204-slam-baselines-benchmark" \
  --cache-dir "$PROJECT_DATA_ROOT/embodied-navigation/cache/slam_baselines"
```
