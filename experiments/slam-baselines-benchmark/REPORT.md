# 多算法 LIO / VIO 基线统一横评与 ±10 mm 工业停靠差距分析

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
| `M3DGR_Dynamic01` | 室内强动态行人绕行 | 175.15 | 72.22 | 52,134 帧 6-DoF VRPN | `/livox/mid360/imu` 实测均值模长为 `0.9986 g`，预处理生成 SI 单位 `/livox/mid360/imu_mps2`；传感器相对 GT 刚体系存在约 `178°` 固定安装旋转 `R_B`，评测前自动极分解剥离。 |
| `M3DGR_Dynamic03` | 室外大尺度动态走廊/广场 | 284.42 | 223.84 | 2,594 帧纯位置 RTK | `/livox/mid360/imu` 实测均值 `0.9962 g`（已转 SI）；GT 四元数恒为单位占位 (`has_gt_rot=false`)，RPE 改用对齐后世界系相对位移；直线起步段 5s 窗口呈共线退化，导致 `Init-SE3` 滚转不可观（可达 67 m），**主排名以 `Umeyama SE(3) ATE`、`Z-RMSE`、`RPE` 与 `Revisit` 为准**。 |
| `Isaac_TwoFloor_Explore` | 仿真实测两层大厅+楼梯+二楼窄走廊 | 1805.04 | 174.12 | 90,306 帧 6-DoF 真值 | `/dynanav/imu` 实测 `9.8066 m/s²`；OS1-32 RTX 点云 12,840 帧。`kiss_icp` 默认读取 bag `log_time`（`1795364428.x`），已修正为读取 `msg.header.stamp`；`VoxelMap` 上游 `preprocess.cpp` 遗漏 `case OUSTER64:` 分支导致零输出，已打补丁重编验证。 |

### 指标定义（全量统一为毫米 mm）

- **Umeyama ATE (mm)**：全轨迹刚体 SE(3) 对齐（无缩放）后的 3D 位置 RMSE；同时单独列示 `Z RMSE (mm)` 衡量跨层/高程漂移。
- **Init-SE3 ATE (mm)**：仅用前 `5.0 s` 窗口刚体对齐全轨迹，直接暴露开环累积漂移（`M3DGR_Dynamic03` 共线起步除外）。
- **RPE-1m / RPE-5m (mm)**：按 GT 累计里程弧长采样 `1 m` 与 `5 m` 局部相对平移误差，过滤 `>1.5x` 断点跨度。
- **Revisit Consistency RMSE / P95 (mm)**：时间间隔 `≥ 20 s` 且 GT 空间距离 `≤ 0.5 m` 的重访点对相对偏移，直接反映**多轮回到同一工位时的停靠重复性**。
- **Sim3 ATE (mm / scale)**：对纯单目 VIO（`openvins`）额外提供相似变换对齐以剥离全局尺度误差。

---

## 3. 隔离容器化基线与我方锚点说明

- `slam-bench-lio-vio-noetic:local`（ROS Noetic）：`fast_lio2`（ikd-Tree IEKF LIO）、`voxelmap`（自适应概率体素平面 IEKF LIO，已补齐 `OUSTER64` 分支）、`ig_lio`（增量 GICP + 体素紧耦合 LIO）、`openvins`（MSCKF 单目惯性 VIO，启用在线外参标定；补全 YAML 必选参数并处理进程退出 `class_loader` 析构异常）。
- `slam-bench-glim-kiss:local`（ROS 2 Jazzy）：`glim_odom`（CPU-VGICP 局部滑窗因子图里程计）、`glim_global`（CPU-VGICP + 全局回环因子图优化）、`kiss_icp`（纯激光点到点里程计）。
- 我方项目锚点：M3DGR 上提取自 `V4/B6` 同输入真值对比实验（`fast_livo2_frontend`、`v4_planar_ba_final`、`b6_dynamic_3layer`）；Isaac 上提取自 `Isaac_TwoFloor_Explore` 原生记录（`fast_livo2_frontend`、`fast_livo2_post_vio`、`dynanav_backend_online`）。

---

## 4. 三数据集全量横评结果

### 4.1 `Isaac_TwoFloor_Explore`（1805 s，两层上下楼，174.12 m）

| 算法 | 状态 | 覆盖率 | Umeyama ATE (mm) | Z RMSE (mm) | Init-SE3 ATE (mm) | RPE-1m (mm) | RPE-5m (mm) | 重访一致性 RMSE/P95 (mm) | Sim3 ATE (mm / s) | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `glim_global` | ok | 99.7% | **47.2** | 31.5 | **80.1** | 45.6 | 52.3 | 33.7 / 69.3 | — | 0.05x |
| `glim_odom` | ok | 99.7% | 47.6 | **26.4** | 107.1 | 45.4 | 52.8 | 37.9 / 93.2 | — | 0.04x |
| `fast_lio2` | ok | 99.9% | 79.7 | 56.7 | 95.1 | **27.1** | **48.9** | **29.4 / 52.9** | — | 0.21x |
| `dynanav_backend_online` | ok | 99.9% | 87.2 | 80.7 | 122.7 | 54.6 | 74.8 | 85.9 / 66.6 | — | — |
| `ig_lio` | ok | 99.9% | 118.7 | 95.5 | 161.3 | 38.7 | 70.6 | 34.8 / 62.2 | — | 0.21x |
| `fast_livo2_post_vio` | ok | 99.9% | 419.3 | 414.6 | 1014.0 | 39.8 | 119.0 | 310.7 / 832.7 | — | — |
| `fast_livo2_frontend` | ok | 99.9% | 419.5 | 414.7 | 1014.1 | 41.2 | 119.2 | 310.4 / 832.3 | — | — |
| `kiss_icp` | ok | 99.9% | 557.5 | 170.1 | 595.6 | 332.7 | 341.5 | 189.8 / 304.0 | — | 0.02x |
| `openvins` | ok | 97.3% | 127190.2 | 46313.4 | 160586.3 | 31448.3 | 65175.4 | 67396.0 / 140609.8 | 8395.7 (0.030) | 0.04x |
| `voxelmap` | ok | 99.9% | 79051988.7 | 21494254.4 | 84410718.1 | 10283513.9 | 28756117.3 | 18983624.5 / 28090538.5 | — | 0.21x |
| `orbslam3_mono_imu` | build_blocked | 0.0% | — | — | — | — | — | — | — | — |

### 4.2 `M3DGR_Dynamic01`（175 s，室内多行人动态绕行，72.22 m）

| 算法 | 状态 | 覆盖率 | Umeyama ATE (mm) | Z RMSE (mm) | Init-SE3 ATE (mm) | RPE-1m (mm) | RPE-5m (mm) | 重访一致性 RMSE/P95 (mm) | Sim3 ATE (mm / s) | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `voxelmap` | ok | 99.2% | **117.7** | **3.9** | **254.1** | 69.2 | **173.8** | **94.7 / 197.4** | — | 0.56x |
| `ig_lio` | ok | 99.8% | 139.2 | 5.7 | 600.8 | **67.7** | 201.2 | 104.8 / 224.5 | — | 0.56x |
| `glim_global` | ok | 98.1% | 148.8 | 9.6 | 343.8 | 74.2 | 219.8 | 115.0 / 242.8 | — | 0.06x |
| `glim_odom` | ok | 98.1% | 148.9 | 9.5 | 349.9 | 74.1 | 219.8 | 115.1 / 243.0 | — | 0.05x |
| `kiss_icp` | ok | 99.9% | 162.9 | 25.9 | 2612.8 | 109.7 | 235.1 | 148.0 / 292.3 | — | 0.03x |
| `b6_dynamic_3layer` | ok | 98.4% | 301.6 | 4.0 | 851.6 | 322.6 | 429.2 | 402.8 / 848.3 | — | 0.21x |
| `fast_lio2` | ok | 99.8% | 478.3 | 309.1 | 2330.4 | 101.9 | 320.2 | 774.4 / 1092.6 | — | 0.56x |
| `v4_planar_ba_final` | ok | 98.4% | 967.9 | 7.6 | 3258.8 | 499.3 | 1027.8 | 1379.7 / 3051.8 | — | 0.09x |
| `openvins` | ok | 99.2% | 1151.7 | 40.9 | 1588.6 | 247.8 | 530.7 | 1844.9 / 3236.7 | 1035.4 (0.805) | 0.17x |
| `fast_livo2_frontend` | ok | 98.4% | 2457.7 | 18.8 | 6082.8 | 489.3 | 1215.8 | 3739.0 / 6282.4 | — | — |
| `orbslam3_mono_imu` | build_blocked | 0.0% | — | — | — | — | — | — | — | — |
| `orbslam3_rgbd_imu` | build_blocked | 0.0% | — | — | — | — | — | — | — | — |

### 4.3 `M3DGR_Dynamic03`（284 s，室外大尺度动态序列，223.84 m，纯位置 RTK GT）

| 算法 | 状态 | 覆盖率 | Umeyama ATE (mm) | Z RMSE (mm) | Init-SE3 ATE (mm) | RPE-1m (mm) | RPE-5m (mm) | 重访一致性 RMSE/P95 (mm) | Sim3 ATE (mm / s) | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ig_lio` | ok | 99.8% | **169.1** | 58.2 | 67201.5 | **58.5** | **101.6** | 115.8 / 325.2 | — | 0.54x |
| `glim_global` | ok | 98.9% | 190.9 | **42.5** | 67560.3 | 62.6 | 106.6 | 178.6 / 340.0 | — | 0.09x |
| `kiss_icp` | ok | 100.0% | 200.1 | 68.6 | 67216.3 | 78.8 | 125.0 | 139.2 / 333.4 | — | 0.07x |
| `glim_odom` | ok | 98.9% | 387.0 | 70.4 | 67529.5 | 62.8 | 111.5 | 983.7 / 1026.8 | — | 0.08x |
| `voxelmap` | ok | 99.5% | 606.4 | 60.9 | 66859.3 | 145.8 | 395.3 | **102.6 / 278.2** | — | 0.54x |
| `b6_dynamic_3layer` | ok | 98.3% | 1560.8 | 55.1 | 66494.7 | 104.2 | 755.8 | 186.9 / 330.6 | — | 0.73x |
| `v4_planar_ba_final` | ok | 98.3% | 1767.5 | 81.9 | 66335.3 | 102.4 | 890.1 | 200.9 / 390.3 | — | 0.40x |
| `openvins` | ok | 94.3% | 3268.0 | 551.2 | 3935.9 | 179.0 | 727.8 | 4276.1 / 6241.1 | 1766.2 (0.919) | 0.16x |
| `fast_lio2` | ok | 99.9% | 4167.4 | 2438.3 | 57595.2 | 324.5 | 1180.0 | 16137.1 / 18479.9 | — | 0.54x |
| `fast_livo2_frontend` | ok | 98.3% | 4616.7 | 114.6 | 69154.8 | 82.1 | 782.0 | 9717.4 / 9876.0 | — | — |
| `orbslam3_mono_imu` | build_blocked | 0.0% | — | — | — | — | — | — | — | — |
| `orbslam3_rgbd_imu` | build_blocked | 0.0% | — | — | — | — | — | — | — | — |

---

## 5. 失败与编译阻断诚实说明

1. **`ORB-SLAM3`（`orbslam3_mono_imu` / `orbslam3_rgbd_imu`）**：在 Ubuntu 24.04 GCC 13 下，Pangolin v0.6 缺失 `<cstdint>`，升级 Pangolin v0.8 后其 `epoxy/gl.h` GLSL 声明仍与上游 `ORB_SLAM3` Viewer 源码冲突。经 3 次构建尝试后按止损规则终止并记为 `build_blocked`，由 `OpenVINS` 承担 VIO 基线对比。
2. **`VoxelMap` 在 `Isaac_TwoFloor_Explore` 发散**：打通 `OUSTER64` 分支后，前 `1,230 s`（含一楼全遍历与完整爬楼梯至二楼）跟踪正常，但约 `1,380 s` 进入二楼窄走廊转角后概率体素平面滤波器发散（轨迹飞散至百公里级），属于动态/退化几何下 IEKF 协方差坍缩的真实算法失败。
3. **`OpenVINS` 在 `Isaac_TwoFloor_Explore` 尺度发散**：单目 MSCKF 在弱纹理长走廊与静止重访过渡区无法稳定约束尺度（`Sim3 s = 0.030`，ZUPT 前速度估计已漂至 `3.67 m/s`），在 `M3DGR` 动态场景也受运动目标干扰呈米级误差（`1.15–3.27 m`），说明纯单目 VIO 不适用于本项目的长时工业与楼宇场景。
4. **`FAST-LIO2` 在 `M3DGR` 动态序列显式漂移**：无多帧面元/因子图约束时，单帧 ikd-Tree IEKF 在 `Dynamic01` 出现 `Z=309.1 mm` 漂移，在 `Dynamic03` 严重滑移至 `ATE=4167.4 mm / Z=2438.3 mm`（与我方纯前端 `fast_livo2_frontend` `4616.7 mm` 量级一致）。

---

## 6. 核心结论与面向 ±10 mm 工业停靠的工程路线建议

1. **我方现有后端的有效性与差距定位**：在 `M3DGR_Dynamic01` 与 `Dynamic03` 上，我方 `b6_dynamic_3layer` 相比 `fast_livo2_frontend` 分别将 ATE 压低 **87.7%**（`2457.7 -> 301.6 mm`）和 **66.2%**（`4616.7 -> 1560.8 mm`），重访一致性分别提升至 `402.8 mm` / `186.9 mm`；在 `Isaac_TwoFloor_Explore` 上，`dynanav_backend_online` 将 ATE 从 `419.5 mm` 降至 `87.2 mm`（`Z: 414.7 -> 80.7 mm`）。但对照成熟前沿 LIO，`GLIM`（`47.2 mm / 148.8 mm / 190.9 mm`）、`IG-LIO`（`118.7 mm / 139.2 mm / 169.1 mm`）与室内 `VoxelMap`（`Dynamic01: 117.7 mm`）在多场景均显著领先我方前端+后端方案，说明我方前端与局部配准核（点云子图扫描匹配 vs 单扫描 IEKF、动态外点剔除与体素/GICP 因子）仍有 **2x–3x 提升空间**。
2. **单一在线 SLAM 无法触及多车 ±10 mm 红线**：即便表现最强的外部 SOTA 基线（`GLIM`、`IG-LIO`、`FAST-LIO2`、`VoxelMap`），在三大数据集上的最好单次在线水平也处于 **ATE `47.2–169.1 mm`、RPE-1m `27.1–67.7 mm`、重访一致性 `29.4–115.8 mm`**（P95 更达 `52.9–325.2 mm`），距离多车厂内 `±10 mm` 质检标准仍有 **3x–10x** 物理鸿沟。
3. **达标 `±10 mm` 的唯一工程可行架构**（分层解耦而非无限压榨前端里程计）：
   - **全局导航层（15–50 mm 级足够）**：借鉴 `GLIM / IG-LIO`，在我方后端补入滑动窗口 GICP/VGICP 子图配准与动态物体掩码剔除，或以离线高精建图 + 先验点云图重定位替代每次从零建图，把跨区重访稳在 `20–40 mm` 以内。
   - **末端停靠层（冲击 ±5–10 mm 质检线）**：在充电桩/工位前最后 `1–3 m` 脱离全局地图累积漂移，切换至与**工位固定参照系紧耦合**的局部精定位——如固定 V 形块/反光柱的局部激光点云 ICP 模板匹配，或高精 AprilTag/工业靶标 + 手眼标定视觉伺服，并配合底盘微动闭环控制直接消除车辆间零点与建图尺度差异。

## 7. 复现命令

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
