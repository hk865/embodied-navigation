# Stage 4 统一前端地图与单一先验 19D 联合估计器实验报告（`refactor/unified-map-live-frontend`）

## 1. 架构重构与删除清单

本分支依据 `${PROJECT_ROOT}/docs/architecture/07-unified-frontend-teardown-and-design.md` 彻底拆除了 `live_frontend_core` 原有分裂式前端地图（`VoxelOctoTree` + `VisualPoint*`）与串联 `LIO -> UpdateVoxelMap -> VIO` 路径，以统一物理表面 + 可逆纹素地图（`UnifiedFrontendMap`）和单一先验 19 维右扰动 L+V+IMU 联合估计器（`UnifiedFrontendEstimator`）替代，并接入 `LIVMapper::runUnifiedEstimationAndCommit` 及仓内四标尺评测入口（`${PROJECT_ROOT}/scripts/score_frontend_four_rulers.py`）。

- **已删除旧骨架（共 20 个文件）**：
  - `include/fast_livo2_core/core/`（9 个）：`feature.h`、`multicamera_joint.h`、`multicamera_native.h`、`plane_retirement.hpp`、`surface_pipeline_hook.hpp`、`surface_support_diagnostics.h`、`surface_validity.h`、`visual_point.h`、`visual_snapshot.h`。
  - `src/`（11 个）：`lio_iekf.cpp`、`multicamera_native.cpp`、`vio_iekf.cpp`、`vio_map_points.cpp`、`vio_retrieve.cpp`、`vio_warp_retrieve.cpp`、`visual_point.cpp`、`visual_snapshot.cpp`、`voxel_map_internal.hpp`、`voxel_map_viz.cpp`、`voxel_octree.cpp`。
- **核心设计落点与范围边界**：
  - `UnifiedFrontendMap`：五态生命周期（`Candidate -> Active -> Verified <-> Disputed <-> Archived`）、10 标量关键帧集群、`SupportMask` 与稳定切基、`DeskewedReturn` 原生扫描头去重与遮挡穿空保护、`SurfaceTexelPatch` COW 视图、非 `Verified` 物理来源 `1-ring` 有界分组（轴向跨度 `<= 1.5 m`、对角线 `<= 1.8 m`），以及基于基版/水位/参考帧核验的可逆 `apply_backend_delta` 与 `trigger_reset`。
  - `UnifiedFrontendEstimator`：严格保留 `rot_converge_deg = 0.01°` / `trans_converge_cm = 0.015 cm` 终态无阻尼步长门控；共享 L+V 共面仅一次 3-DoF Schur 消元；引入 `solve_plane_nuisance_huber` 对齐真实 $C^1$ Huber 边缘化代价与线方程梯度；锁定抛光活跃面子集；经 `estimate_frame` 产出 `Bootstrap / Tracking / Reject` 原子提交批并发布世界系后验位置协方差 `P_final[3:6, 3:6]`。
  - **未联调边界**：本次在线 ROS 2 回放仅测试纯净前端（`pre_dyn_box=0` 无外部动态框、`zupt_enabled=false`、`surface_observation_enabled=false`），未接入后端关键帧图修订回环，亦未开展 Isaac 物理闭环验证。

## 2. 终审修复与本机复验

2026-12-15 在 `refactor/unified-map-live-frontend` 的 `3f4555a` 加工作树改动上复验。ROS 2 Jazzy 环境使用 CMake 构建 `unified_map_core`、`live_frontend_core` 与 `live_frontend_ros`，两个核心包均启用 `BUILD_TESTING=ON`。构建根记为 `${BUILD_ROOT}`。

| 验证项 | 命令或入口 | 实测结果 |
|---|---|---|
| 可逆地图核心 | `ctest --test-dir ${BUILD_ROOT}/build/unified_map_core --output-on-failure --repeat until-fail:3` | 1 套 × 3 轮，3/3 通过，0.86 s |
| 统一前端 | `ctest --test-dir ${BUILD_ROOT}/build/live_frontend_core --output-on-failure -V --repeat until-fail:3` | 6 套 × 3 轮，18/18 通过，2.45 s。每轮地图结构 811 项、射线与重置 325 项、终审专项 230 项 |
| 数学与长廊 | `unified_frontend_estimator_math_test`、`unified_frontend_estimator_joint_test`、`unified_frontend_corridor_test` | 联合系统 `max_dense_err=5.63887e-11`。纯激光与联合估计 X 误差分别为 0.180000、0.005793 m，方差为 0.090000、0.001237 m²，联合提交 `observed_texels=31` |
| Python 3.12 | `/usr/bin/python3 -B -m unittest tests/unit/test_architecture_guards.py tests/unit/test_frontend_four_ruler_eval.py tests/regression/test_dynanav_lio_launcher.py`，`PYTHONPATH` 首项为 `src` | 架构 7 项、评测 3 项、启动器 34 项，共 44/44 通过，10.210 s |
| 追加兼容性回归 | `/usr/bin/python3 -B -m unittest -v tests/unit/test_lvft_fusion.py tests/unit/test_unified_reversible_map_core.py` | 4/4 通过，32.963 s，覆盖共享内存外部因子和独立编译的 C++17 可逆地图 |
| 规模与删除 | 逐文件按行数与字节数盘点，`nm -CD` 检查已安装的前端动态库 | 31 个受控模块最大 892 行、82,348 字节。39 个 Python 脚本最长 289 行。20 个旧文件保持删除，库中 `VoxelOctoTree`、`VisualPoint`、`SurfacePipelineHook`、`PlaneRetirement` 匹配数均为 0 |

### 2.1 D03 前 20 秒在线冒烟

分别使用第 3.3 节数据目录里的 `sensors_livo_10hz_mcap` 与运行目录里的 `stage4_unified_lio`、`stage4_unified_livo` 配置。临时副本仅重定向已停用的观测流文件路径。LIVO 载入 `camera.yaml` 并启动 `parameter_blackboard`。两臂串行运行，`ROS_DOMAIN_ID=228`、`OMP_NUM_THREADS=4`、`OMP_WAIT_POLICY=PASSIVE`、`FASTLIVO_REPLAY_RELIABLE=1`，`ros2 bag play` 使用各臂的 `qos.yaml` 和 `--rate 0.5 --playback-duration 20`。下列两行依次为 LIO、LIVO 的前端输出。

```text
[UNIFIED_FRONTEND] perf calls=196 bootstrap=2 tracking=194 rejected=0 commit_fail=0 solve_mean_ms=21.443 solve_p95_ms=32.474 solve_max_ms=35.509 rss_hwm_mb=616.0
[UNIFIED_FRONTEND] perf calls=197 bootstrap=2 tracking=194 rejected=1 commit_fail=0 solve_mean_ms=39.051 solve_p95_ms=52.112 solve_max_ms=64.625 rss_hwm_mb=862.2
```

LIO 前端和播放器、LIVO 参数节点、前端和播放器均返回 0，两臂 `sync_warnings=0`，仅启动时各一次 `Reset ImuProcess` 告警。两次调用总数都等于初始化、跟踪、拒帧之和。LIVO 拒绝 1/197 次（0.51%），未见集中拒帧或跟踪崩溃，平均求解 39.051 ms 仍超过 30 ms 目标。临时目录已清理。本次短测未覆盖全包漂移、后端在线修订或 Isaac 物理闭环。

### 2.2 终审问题与对应验证

| 项目 | 修复与验证 |
|---|---|
| P0-2 | 未就绪的 IMU、缺失或过期命令、非零命令及控制未许可都会清空连续静止计数。每帧仅在终态推进一次，以实际选中激光和有效视觉行的归一化信息矩阵最小特征值判定可观性。覆盖中断序列和选中集秩亏。 |
| P0-3 | 重放按修订位姿、当时地图和原始回波重建射线。穿空改为命中后占据值为 3.40，与完整重建一致。旧基版、未知参考帧、错误水位与篡改摘要均原子拒绝。兼容不携带摘要的旧提案时，从当前基版记录核验依赖。 |
| P1-1 | 静态 LVFT 平面独立于动态框。逐轮用当前状态投影和含额外点方差的创新门重验，覆盖无框、平移 0.25 m 后剔除及有效行 NIS 上界。 |
| P1-2 | 点与射线共享关键帧和原始扫描去重。首次双扫描仅计一次、占据值 0.85、保持候选态，同一非零扫描的跨帧切片不能补票。 |
| P1-3 | 视角以真实发射原点和面中心确定。相隔 5.6° 的同源光束只算一个视角，另测原点位移、旋转杠杆臂与掠射裕量。 |
| P1-4 | 激光拒绝的来源贯穿视觉选点、缓存复核、联合组装、运动匹配与提交。连续同号反证才能升级，缺帧或符号反转打断累计。 |
| P1-5 | 定位行与首见证据统一饱和、梯度门。大位移且仍有抛光预算时最多重选一次定位行，首见证据保持原身份。覆盖 64×64 渐亮图、饱和及零梯度投影。 |
| P1-6 | 每面最多保留 16 个补丁，保留默认补丁，按最近观测淘汰并记水位。连续 300 批验证容量及过期依赖拒绝。 |
| P1-9 §6.4 | 以完整三维整数坐标排序分组，验证正负格隔离及超过 100 mm 的离群比例。返回搜索半径，并复算第 3 节八条历史轨迹。 |
| P2-2 与遗留文件范围 | 架构文档、双前端协方差预检及体量守护说明已同步。历史 `src/preprocess.cpp` 与 `3f4555a` 一致，1,178 行、42,805 字节。 |

## 3. ROS 2 全包在线回放与四把尺子对照

下表基于第二轮终审修复全部落地后的最终代码实测：2026-12-15 使用第 2 节最新构建产物在 `M3DGR_Dynamic01` 与 `M3DGR_Dynamic03` 上全包重跑 `stage4_unified_{lio,livo}`，并与未修改 `third_party/fast_livo2` 的 `baseline_fast_livo2_{lio,livo}` 缓存轨迹一同采用修正后的无碰撞三维体素分组评测器（`score_frontend_four_rulers.py`）重新生成 `scores_4rulers.json`（含全包壁厚指标）。

### 3.1 回放配置、实时性与帧账本

- **环境与协议**：ROS 2 Jazzy + SHM/UDPv4 确定性暂停启动（`FASTLIVO_REPLAY_RELIABLE=1`）。基线可执行文件为 `$PROJECT_DATA_ROOT/embodied-navigation/build_cache/dynanav_complete_scan_20261110T231145Z/install/ros/lib/fast_livo2_ros/fastlivo_mapping`（历史缓存回放，`-r 0.8`）；候选为本分支 `live_frontend_mapping`（在 P 核 `taskset -c 0-3` / `4-7` 绑定 `OMP_NUM_THREADS=4` 与 `OMP_WAIT_POLICY=PASSIVE` 下以 `-r 0.5` 运行，先前 `-r 0.8` 未限 OpenMP 线程时观察到 `LIVMapper` 硬上限 `lidar_cloud_queue=8` 溢出失败 `LiDAR buffered source capacity`）。
- **冻结参数**：`voxel_size=0.5 m`、`local_window_radius_m=45.0 m`、`max_active_surfaces=8000`、`free_ray=1`、`selection=1`、`max_selected=320`、`chi2_gate=16.0`、`max_iter=8`、`visual_budget=8+24`、`zupt=0`。全 4 路 Stage 4 均以 `rc=0` 完跑，**`sync_warnings=0`、`mapping_failures=[]`、`commit_fail=0`**。

| 序列 / 实验臂 | `calls` | `bootstrap` | `tracking` | `rejected` (拒帧率) | 求解延迟 Mean / P95 / Max (ms) | RSS 峰值 (MB) | 终态表面 (`ver / act / disp / arch`) | 输出轨迹条数 (`valid_cov`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| D01 `baseline_fast_livo2_lio` | N/A | N/A | N/A | N/A | N/A (`logged_avg_time=null`) | N/A | N/A | 1749 (`0` 有效, `1749` 全零) |
| D01 `baseline_fast_livo2_livo` | N/A | N/A | N/A | N/A | N/A (`logged_avg_time=null`) | N/A | N/A | 1747 (`0` 有效, `1747` `1e12` 占位) |
| D01 `stage4_unified_lio` | 1749 | 2 | 1747 | 0 (`0.00%`) | 28.474 / 38.386 / 58.978 | 1411.1 | `4185 / 2063 / 27 / 80` (`kfs=1735`) | 1747 (`1747`) |
| D01 `stage4_unified_livo` | 1748 | 2 | 1680 | 66 (`3.78%`) | 46.067 / 61.130 / 80.483 | 1754.6 | `3963 / 2462 / 23 / 270` (`kfs=1682`) | 1680 (`1680`) |
| D03 `baseline_fast_livo2_lio` | N/A | N/A | N/A | N/A | N/A (`logged_avg_time=null`) | N/A | N/A | 2843 (`0` 有效, `2843` 全零) |
| D03 `baseline_fast_livo2_livo` | N/A | N/A | N/A | N/A | N/A (`logged_avg_time=null`) | N/A | N/A | 2842 (`0` 有效, `2842` `1e12` 占位) |
| D03 `stage4_unified_lio` | 2843 | 2 | 2840 | 1 (`0.04%`) | 27.735 / 43.410 / 61.023 | 1354.0 | `3463 / 954 / 7 / 0` (`kfs=306`) | 2840 (`2840`) |
| D03 `stage4_unified_livo` | 2842 | 2 | 2671 | 169 (`5.95%`) | 43.217 / 60.139 / 91.730 | 1717.8 | `3364 / 879 / 5 / 0` (`kfs=330`) | 2671 (`2671`) |

### 3.2 `M3DGR_Dynamic01` 四把尺子（6DoF 真值；`strict` 使用跨序列独立标定 + `historical_fit` 对照）

- 数据集路径：`$PROJECT_DATA_ROOT/embodied-navigation/cache/slam_baselines/M3DGR_Dynamic01/{sensors_livo_10hz_mcap,gt.tum}`；结果：`$PROJECT_DATA_ROOT/embodied-navigation/runs/unified-map-live-frontend/m3dgr_d01/scores_4rulers.json`。
- `strict` 协议使用 `$PROJECT_DATA_ROOT/embodied-navigation/runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib/dynamic02_vrpn_calib.json`（标定源 `M3DGR_Dynamic02`，评测目标 `M3DGR_Dynamic01`，常偏角 `178.781°`）；`historical_fit` 拟合旋转常偏角约 `178.10°–178.23°`，故两协议下位置 Umeyama ATE 完全一致，而 `AOE` 与机体系相对位姿 `RPE`（`se3_body`）存在区别。下表同时保留 `trajectory_type="causal_online"` 的时间/路径覆盖率（指首末匹配时段覆盖率，不能替代上表逐帧拒帧对账）：

| 实验臂 (`protocol`) | 匹配点数 / 时长 / 路径覆盖 | Umeyama ATE / XY / Z (mm) | AOE (deg) | `init_se3` ATE (mm) | RPE 1m (mm, %) | RPE 10m (mm, %) | 重访 RMSE (mm) | 闭合误差 (mm) | 归一化 3DoF NEES (`95%` 合规) | 留出扫描壁厚 中位 / 均值 / p90（mm），匹配率及 >100 mm 占比 |
|---|---|---|---:|---:|---|---|---:|---:|---|---|
| `baseline_lio (strict)` | 1749 / 99.80% / 98.81% | **141.36** / **141.32** / **3.58** | 1.551 | **284.89** | 67.71 (6.62%) | 285.75 (2.85%) | 105.06 | 290.07 | N/A (全零) | **10.15** / **22.40** / 47.70（84.96%，78840/92800），4.10% |
| `baseline_lio (hist_fit)` | 同上 | 141.36 / 141.32 / 3.58 | **0.217** | 284.89 | **67.35** (6.59%) | **268.15** (2.68%) | 105.06 | 290.07 | N/A | 同上 |
| `stage4_lio (strict)` | 1747 / 99.69% / 98.78% | 142.27 / 142.13 / 6.30 | **1.519** | 395.01 | **67.36** (6.59%) | 287.35 (2.87%) | **103.20** | **281.85** | **756.21** (`0.00%`) | 11.23 / 22.94 / **46.61**（85.17%，79040/92800），**4.05%** |
| `stage4_lio (hist_fit)` | 同上 | 142.27 / 142.13 / 6.30 | 0.236 | 395.01 | 67.19 (6.57%) | 270.80 (2.70%) | 103.20 | 281.85 | 同上 | 同上 |
| `baseline_livo (strict)` | 1747 / 99.76% / 98.75% | 145.38 / 145.31 / **4.37** | 1.592 | 1126.91 | 70.06 (6.85%) | 294.31 (2.94%) | 107.97 | 315.28 | N/A (`1e12`) | **10.60** / 23.42 / 48.43（83.03%，77049/92800），4.51% |
| `baseline_livo (hist_fit)` | 同上 | 145.38 / 145.31 / 4.37 | 0.247 | 1126.91 | 69.78 (6.82%) | 276.45 (2.76%) | 107.97 | 315.28 | N/A | 同上 |
| `stage4_livo (strict)` | 1680 / 99.70% / 98.79% | **143.94** / **143.82** / 5.85 | **1.558** | **368.69** | **69.66** (6.80%) | **290.17** (2.89%) | **105.15** | **291.65** | **1044.14** (`0.00%`) | 11.26 / **23.22** / **47.18**（82.77%，74824/90400），**4.18%** |
| `stage4_livo (hist_fit)` | 同上 | 143.94 / 143.82 / 5.85 | **0.237** | 368.69 | **69.67** (6.80%) | **273.25** (2.73%) | 105.15 | 291.65 | 同上 | 同上 |

### 3.3 `M3DGR_Dynamic03` 四把尺子（户外 `223.84 m` 往返，3DoF RTK 真值 `has_gt_rot=False`）

- 数据集路径：`$PROJECT_DATA_ROOT/embodied-navigation/cache/slam_baselines/M3DGR_Dynamic03/{sensors_livo_10hz_mcap,gt.tum}`；结果：`$PROJECT_DATA_ROOT/embodied-navigation/runs/unified-map-live-frontend/m3dgr_d03/scores_4rulers.json`。因无旋转真值，RPE 使用 `world_pos_increment`，`strict` 与 `historical_fit` 数值完全相同，`AOE` 记为 `N/A`。

| 实验臂 | 匹配点数 / 时长 / 路径覆盖 | Umeyama ATE / XY / Z (mm) | `init_se3` ATE (mm) | RPE 1m (mm, %) | RPE 10m (mm, %) | 重访 RMSE (mm) | 闭合误差 (mm) | 归一化 3DoF NEES (`95%` 合规) | 留出扫描壁厚 中位 / 均值 / p90（mm），匹配率及 >100 mm 占比 |
|---|---|---|---:|---|---|---:|---:|---|---|
| `baseline_fast_livo2_lio` | 1422 / 99.89% / 99.99% | **174.16** / **160.80** / 66.91 | 67208.76 | **58.18** (5.30%) | **140.52** (1.39%) | **144.21** | **230.37** | N/A (2843 全零) | 13.83 / 25.98 / 45.51（34.61%，52332/151200），4.78% |
| `baseline_fast_livo2_livo` | 1437 / 99.86% / 99.97% | **177.26** / **164.89** / **65.04** | 67426.66 | 66.25 (6.04%) | 154.30 (1.53%) | **145.55** | **207.45** | N/A (2842 `1e12`) | 12.10 / **24.19** / **41.15**（33.92%，50468/148800），4.60% |
| `stage4_unified_lio` | 1420 / 99.82% / 99.98% | 317.88 / 252.48 / 193.15 | 67486.82 | 60.62 (5.53%) | 149.93 (1.49%) | 823.16 | 969.26 | **4103.54** (`0.00%`) | **8.23** / 27.18 / 60.02（28.19%，42629/151200），7.58% |
| `stage4_unified_livo` | 1348 / 99.79% / 99.85% | 305.79 / 252.99 / 171.77 | **67031.57** | 68.21 (6.17%) | 157.91 (1.56%) | 773.95 | 925.89 | **4205.64** (`0.00%`) | **8.21** / 26.16 / 59.21（28.76%，40269/140000），7.33% |

> 八条轨迹均按 `offline_causal_traj_scan_split_not_build_time_holdout` 评测。每三帧抽一次，再每五次留出一次，训练与留出只在离线拟面时分开。体素边长 0.5 m，最近邻搜索半径 0.4 m，超过 500 mm 的匹配残差在该半径下必然为零。表中 >100 mm 比例仅以匹配成功的留出点为分母，须结合匹配率解读。

完整发布协方差统计与 NEES 真值配对分母不同。D01 候选 LIO/LIVO 的 NEES 有效对数为 1747/1680，D03 为 1420/1348（受约 5 Hz RTK 真值匹配限制）。原包 D01、D03 分别有 1752、2846 次扫描，与候选估计器调用相差 3–4 帧。初始化与同步前的差额未逐帧归因，只能确认 `calls = bootstrap + tracking + rejected`。分方向 RPE、下一帧投影误差及后端最终轨迹仍待验证。

## 4. 全包实测改进、退步与待验证项

1. **已验证改进**：
   - **严格门限下实现真实包高通过率与有效协方差闭环**：LIO 拒帧率仅 `0.00%`（D01）/ `0.04%`（D03），全 4 路 100% 发布 SPD 6x6 后验位姿协方差（相对基线 LIO 全零、基线 LIVO `1e12` 占位）；
   - **室内 D01 联合视觉微胜与 D03 内部 L+V 收益**：D01 `stage4_unified_livo` 在严格 ATE（`143.94 vs 145.38 mm`）、`init_se3`（`368.69 vs 1126.91 mm`，`-67.3%`）、RPE 1m/10m、重访与闭合误差及 `wall p90` 上优于 `baseline_livo`；D03 上 `stage4_unified_livo` 相对 `stage4_unified_lio` 将 ATE 从 `317.88` 压低至 `305.79 mm`、Z 误差从 `193.15` 压低至 `171.77 mm`、重访与闭合误差亦略降，且两路 D03 留出壁厚中位数（`8.23 / 8.21 mm`）优于基线（`13.83 / 12.10 mm`）。
2. **明确退步与局限（不可掩饰）**：
   - **户外大尺度往返全局漂移明显高于基线**：D03 Stage 4 轨迹 ATE 达 `317.88 / 305.79 mm`（基线 `174.16 / 177.26 mm`）、闭合误差 `969.26 / 925.89 mm`（基线 `230.37 / 207.45 mm`）、重访 RMSE `823.16 / 773.95 mm`（基线 `~145 mm`），且留出壁厚 `p90`（`60.02 / 59.21 vs 45.51 / 41.15 mm`）及 `>100 mm` 占比（`7.58% / 7.33% vs 4.78% / 4.60%`）更高、匹配覆盖率更低（`28.19% / 28.76% vs 34.61% / 33.92%`），具体根因见第 4.1 节时序/源码取证。
   - **室内 D01 局部细项轻微退步**：`stage4_lio` 的 `init_se3` ATE（`395.01 vs 284.89 mm`）、D01 LIO/LIVO 的 Z 轴 RMSE（`6.30 / 5.85 vs 3.58 / 4.37 mm`）及壁厚中位数（`11.23 / 11.26 vs 10.15 / 10.60 mm`）均略逊于基线。
   - **后验协方差过自信与 LIVO 拒帧/算力瓶颈**：4 路归一化 3DoF 位置 NEES 达 `756.21–4205.64`（95% 卡方合规均为 `0.00%`），不可将单帧 `P_final[3:6, 3:6]` 当作长程无漂移全局不确定度；LIVO 在严格 `0.01° / 0.015 cm` 门控与缓存质量门下存在 `3.78%`（D01）与 `5.95%`（D03）拒帧，且平均求解 `43.2–46.1 ms`（P95 `60.1–61.1 ms`、Max `80.5–91.7 ms`）、RSS 约 `1.72–1.75 GB`，超过平均求解 30 ms 目标。回放倍速与 OpenMP 线程限制同时改变，未隔离倍速对队列溢出的影响。

### 4.1 量化根因取证与后续独立分支待办

基于 D03/D01 轨迹因果时序对比与源码逐行取证，已排除“仅因开启局部滑窗导致回起点失锁”的误判，定位出以下 5 项根因并列入后续 `fix/` / `perf/` 独立小分支待办：

1. **系统性 Z/俯仰单调下沉（D03 主因，`~ -2.7 mm/m`）**：基线 `third_party/fast_livo2` 同样开启了 `map_sliding_en=true`（`half_map_size=100`、`0.5 m` 体素即 `±50 m` 立方窗）并在 `97.12 m` 折返点清除了起点体素，但往返 Z 闭合差仅 `+56 mm`；Stage 4 在去程 `115 m` 与返程 `109 m` 分别单调下沉 `-309 mm` 与 `-303 mm`（累计 `-612 mm`；D01 室内 Z-RMSE 亦从 `3.58/4.37 mm` 升至 `6.30/5.85 mm`）。代码根因为：① `max_selected_lidar_pts=320` 贪心选点按整面 $\log\det$ 未除以面内点数 `npts`，近场大地面簇吃满配额、饿死远场俯仰长力臂面；② `Cluster10d` 等权 `1.0` 拟合叠加 `freeze_min_points=50` 在远距浅掠射角下过早置 `is_converged=true` 永久锁死偏斜法向；③ `compute_sigma_pi` 中 `var_h = sigma2/n + 1e-4` 硬底限封顶单面高程信息量，且单层 `0.5 m` 分簇缺少 `0.5->0.25->0.125 m` 自适应细分（成面壁厚中位数更薄 `8.21 vs 12.10 mm`，但户外成面匹配率降至 `28.8% vs 33.9%`）。
2. **户外 `Candidate` 触顶引发窗内 `Verified` 静态面误裁（D03 返程重访放大器）**：`prune_surfaces_if_needed` 突破 `max_active_surfaces=8000` 后按 `target=6000` 滞回裁剪，`remove_stale_or_oldest(2, true, 6000)` 会淘汰 `45 m` 窗内超过 `2.0 s` 未命中的 `Verified` 面（D03 终态 `rev_kfs=306–330`，而未触顶的 D01 保留 `1735` 帧故重访优于基线）。
3. **LIVO 零星 `1–2` 帧毛刺拒帧（D01 `3.78%` / D03 `5.95%`）与连坐丢弃**：拒帧全部为孤立 `1–2` 帧（`max_streak=2`，纯 LIO 仅 `0.00%/0.04%`），源于单纹素双线性采样跨像素网格梯度跳变 + 每轮迭代重跑硬布尔遮挡/饱和/卡方门掉行，导致第 8 轮末无阻尼 `delta_final` 略超 `0.01° / 0.015 cm`；`LIVMapper` 在 `CommitMode::Reject` 时连同本帧有效 LiDAR 更新与写图一并整帧丢弃。
4. **LIVO 求解延迟瓶颈（平均 `43.2–46.1 ms > 30 ms`）**：单帧最多执行 9 次全图 `build_shared_foreground_depth_grid` 软件 Z-buffer 栅格化（初选 + 每轮 GN 迭代 + 终态运动反证），叠加 `acquire_read_view()` 按值深拷贝整张 `FrozenFrontendMapView` 及每帧全量 `rebuild_published_view` / DSU。
5. **3DoF 位置 NEES 过自信（`756–4206`）**：单帧 $P_{\text{final}} = H^{-1}$ 假设冻结地图面为世界系无偏独立锚点，仅度量毫米级单帧对局部子图配准方差，未传递地图-历史位姿交叉协方差或里程计链式累积方差。
6. **后续分立分支计划**：以本提交作为 Stage 4 干净拆旧基线封存，后续分别在独立 `fix/` 与 `perf/` 分支按单变量消融推进（单位点数增益选点与远场分桶、取消早冻结与窗内 `Verified` 误裁、共享快照 `shared_ptr` 零拷贝与深度网格迭代复用、双三次平滑插值与视觉未收敛回退 LIO）。

## 5. 本轮修改文件

按修复开始时的工作树内容与验收时逐文件比对，含当时已存在的未跟踪文件。路径相对仓库根目录，`L` 表示 `src/embodied_navigation/localization_mapping`，`F` 表示 `L/live_frontend/live_frontend_core`，`U` 表示 `L/unified_map_core`。

| 文件 | 行数 | 字节数 |
|---|---:|---:|
| `docs/architecture/07-unified-frontend-teardown-and-design.md` | 294 | 40166 |
| `experiments/unified-map-live-frontend/REPORT.md` | 161 | 24056 |
| `L/frontend_four_ruler_eval.py` | 415 | 16191 |
| `F/README.md` | 115 | 13727 |
| `F/include/fast_livo2_core/core/live_control.h` | 96 | 3082 |
| `F/include/fast_livo2_core/core/live_surface_frame.hpp` | 73 | 2836 |
| `F/include/fast_livo2_core/core/unified_frontend_estimator.hpp` | 187 | 8823 |
| `F/include/fast_livo2_core/core/unified_frontend_map.hpp` | 344 | 16880 |
| `F/src/LIVMapper.cpp` | 760 | 35317 |
| `F/src/live_control.cpp` | 186 | 8674 |
| `F/src/live_surface_frame.cpp` | 91 | 4912 |
| `F/src/unified_frontend_estimator.cpp` | 598 | 28249 |
| `F/src/unified_frontend_estimator_association.cpp` | 366 | 16475 |
| `F/src/unified_frontend_estimator_internal.hpp` | 325 | 16771 |
| `F/src/unified_frontend_estimator_joint.cpp` | 626 | 26510 |
| `F/src/unified_frontend_estimator_lidar.cpp` | 741 | 34206 |
| `F/src/unified_frontend_estimator_math.hpp` | 411 | 16826 |
| `F/src/unified_frontend_estimator_visual.cpp` | 776 | 35347 |
| `F/src/unified_frontend_map.cpp` | 834 | 39979 |
| `F/src/unified_frontend_map_commit.cpp` | 824 | 41507 |
| `F/src/unified_frontend_map_delta.cpp` | 299 | 15162 |
| `F/src/unified_frontend_map_internal.hpp` | 364 | 18698 |
| `F/tests/unified_frontend_estimator_joint_test.cpp` | 880 | 45499 |
| `F/tests/unified_frontend_remediation_test.cpp` | 892 | 82348 |
| `U/include/embodied_navigation/unified_map_core/reversible_voxel_map.hpp` | 481 | 19779 |
| `U/include/embodied_navigation/unified_map_core/selection_and_zupt.hpp` | 138 | 5937 |
| `U/src/multiview_normal_refine.cpp` | 261 | 11611 |
| `U/src/reversible_voxel_map.cpp` | 603 | 25476 |
| `U/src/selection_and_zupt.cpp` | 316 | 12671 |
| `tests/unit/test_frontend_four_ruler_eval.py` | 97 | 4656 |
