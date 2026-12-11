# 01 · 主线与 SLAM / 控制训练分支架构图谱（6 条分支）

> 2026-12-11 代码定位。在 `2e44f0b`，`localization_mapping/backend/backend.py` 已拆薄为 301 行编排入口（拆分前 2,560 行），`SlamBackend` 继承 `session.py` 中的 `MappingSession`，沿调用方向依次委托点云预处理 `scan_preprocessor.py`、回环提议 `loop_proposer.py`、验证 `verifier.py`；因子定义与优化分别在 `factor_graph.py`、`optimizer.py`，配置加载与轨迹评测辅助分别在 `config.py`（`BackendConfig`）与 `trajectory_metrics.py`。公共几何包 `common/geometry/` 包含 `camera.py`、`lie.py`、`pose_buffer.py`、`rigid.py`，原图中的 `wrap_angle` 与 `quaternion_matrix` 位于 `rigid.py`。以下保留 12-03 历史分支的符号、阈值与排障图。

> 覆盖分支：`main`（`2144e5f`）、`exp/live-v4-ba-sliding-window`（`aada1f1`）、`exp/slam-v4-oriented-planar-ba`（`6da00f3`）、`exp/slam-v4-gravity-calibration`（`e459e67`）、`exp/slam-dynamic-and-generalize`（`82f28b2`）、`exp/proprio-motion-observer-train`（`79530d0`）。
> 说明：在 `main` 仓库目录下，“控制逻辑”位于 `simulation/dynanav/capture/control.py` + `navigation/`，“启动编排”位于 `scripts/run_dynanav_native_exploration.sh` 等脚本中，不存在独立的 `src/embodied_navigation/control/` 或 `launch/` 目录。

---

## 一、`main`（`2144e5f`）：7 层 DynaNav / Isaac 主线

### 1.1 模块图

```mermaid
flowchart LR
  subgraph LAUNCH["启动编排 (scripts/)"]
    SH["scripts/run_dynanav_native_exploration.sh"]
    LIO_SH["scripts/run_dynanav_lio.sh"]
    EXP_PY["scripts/run_dynanav_experiment.py"]
    PCT_PY["scripts/run_dynanav_pct_scan.py"]
    CLI_PY["scripts/explore_waypoint_client.py"]
  end

  subgraph SIM["仿真层 (simulation/dynanav/)"]
    FRAMES["capture/frames.py :: FrameStream"]
    ROS_IF["capture/ros_interface.py :: RosInterface"]
    CTRL["capture/control.py :: ControlLoop"]
    TDESK["truth_deskew.py :: TruthPoseBuffer"]
    NAT_WP["native_waypoints.py :: NativeWaypointTracker"]
    PCT_WP["pct_scan_waypoints.py :: PctScanWaypointTracker"]
  end

  subgraph PERCEP["感知与公共层 (perception/ & common/)"]
    PV["perception/pose_velocity.py :: update_pose_velocity"]
    DEPTH["perception/depth.py :: depth_cloud_packet"]
    GEOM["common/geometry.py :: quaternion_matrix, wrap_angle"]
  end

  subgraph SLAM["定位建图层 (third_party/fast_livo2 & localization_mapping/)"]
    LIVO["third_party/fast_livo2 (0001..0011 patches)"]
    FL_SRC["localization_mapping/fast_livo2_source.py :: stage_fast_livo2_source"]
    BK_NODE["localization_mapping/backend/node.py :: BackendNode"]
    BK_CORE["localization_mapping/backend/backend.py :: SlamBackend"]
    BK_ADM["localization_mapping/backend/correction.py :: CorrectionAdmission"]
    SEM["localization_mapping/semantic_mapping/core.py"]
  end

  subgraph PLAN["规划层 (planning/ & simulation/dynanav/)"]
    WORKER["simulation/dynanav/pct_scan_worker.py"]
    TOMO["planning/pct/measured_tomogram.py :: MeasuredPctPlanner"]
    HANDOFF["planning/scan_handoff.py :: ReferenceHandoff"]
    SCAN_SRC["planning/scan_source.py"]
    SCAN_C["third_party/scan/plan_manage"]
  end

  subgraph NAV_ROB["导航跟踪与机器人执行层 (navigation/ & robot/)"]
    RT["navigation/robogauge/route_tracker.py :: RouteTracker"]
    YAW["navigation/yaw_action.py :: yaw_action_step"]
    RG_RT["robot/unitree/robogauge/runtime.py :: Runtime"]
    RG_CT["robot/unitree/robogauge/contract.py :: observation"]
  end

  SH --> LIO_SH & EXP_PY & PCT_PY & CLI_PY
  LIO_SH --> LIVO
  FL_SRC --> LIVO
  LIVO -->|"native_keyframes spool"| BK_NODE --> BK_CORE --> BK_ADM
  EXP_PY --> FRAMES & CTRL
  FRAMES --> DEPTH & TDESK & ROS_IF
  CTRL --> NAT_WP & PCT_WP & RT & RG_RT
  NAT_WP --> RT & YAW & PV
  PCT_PY --> WORKER --> TOMO & HANDOFF & SCAN_SRC & PV
  HANDOFF --> SCAN_C
  RG_RT --> RG_CT
  TDESK --> GEOM
```

### 1.2 端到端数据流图

```mermaid
flowchart TD
  SIM_STEP["Isaac PhysX 200 Hz 物理步 + RTX LiDAR + 10 Hz RGB-D (FrameStream)"]
  ROS_PUB["RosInterface 发布 /dynanav/lidar_rtx, /dynanav/imu, /dynanav/camera, /clock"]
  TRUTH_GATE{"启动参数 --truth-pose ?"}

  LIVO_FE["FAST-LIVO2 前端 (0007 same_pair_vio_handoff + 0008 complete_scan_watermark + 0011 imu_bias_cov)"]
  POST_VIO["发布 /dynanav/rtx_livo/post_vio_odometry (dynanav_lio_map -> go2_imu) 与 cloud_registered_full"]
  SPOOL["导出 native_keyframes spool"]
  BACKEND["BackendNode -> SlamBackend (ScanContext + Coarse/Fine ICP + PoseGraph)"]
  ADM_GATE{"CorrectionAdmission.propose 连续确认与跳变门控"}
  BK_OUT["发布 map -> camera_init TF 与 /dynanav/backend/corrected_odometry (失败保留上次 C)"]

  TRUTH_DESK["TruthPoseBuffer 200 Hz SLERP 去畸变 -> /dynanav/truth/cloud_deskewed + /dynanav/truth/control_odometry"]

  MAILBOX["交互邮箱 mailbox (request.json / observation.json)"]
  PCT_PLAN["pct_scan_worker -> MeasuredPctPlanner (体素上限 2_000_000) -> 3D 路径"]
  SCAN_HAND["ReferenceHandoff 校验 pid/nonce/consumed_odom -> 原生 SCAN Bspline"]
  CTRL_50["ControlLoop 50 Hz 站立门 (t>=2s stand_gate, t>=6s policy_stand_gate)"]
  TRACK_MODE{"跟踪模式与安全门"}
  YAW_CMD["yaw_action_step (体轴 IMU z 速率 + 驻留收敛 -> 零速)"]
  ROUTE_CMD["RouteTracker / PctScanWaypointTracker ([vx, vy, wz], 上限 <= 1.0 m/s)"]
  MOE["RoboGauge Runtime (TorchScript MoE-CTS, 10帧历史, 45D obs -> 12D q0+0.25*a)"]

  SIM_STEP --> ROS_PUB --> TRUTH_GATE
  TRUTH_GATE -->|"默认实测 SLAM"| LIVO_FE --> POST_VIO
  LIVO_FE --> SPOOL --> BACKEND --> ADM_GATE
  ADM_GATE -->|"通过或未确认均不退化"| BK_OUT
  TRUTH_GATE -->|"--truth-pose"| TRUTH_DESK

  POST_VIO --> PCT_PLAN
  TRUTH_DESK --> PCT_PLAN
  MAILBOX --> PCT_PLAN
  PCT_PLAN -->|"规划成功"| SCAN_HAND --> ROUTE_CMD
  PCT_PLAN -->|"失败/无 Bspline"| IDLE["零速度驻停 [0,0,0], 严禁直线回退"]
  MAILBOX -->|"active_action == yaw"| YAW_CMD
  POST_VIO --> CTRL_50 --> TRACK_MODE
  TRACK_MODE -->|"stand_gate 通过且样本新鲜"| ROUTE_CMD
  TRACK_MODE -->|"stand_gate 失败"| ABORT["断言中止: Refuse walking"]
  TRACK_MODE -->|"odom 超时/停滞"| IDLE
  ROUTE_CMD & YAW_CMD --> MOE
```

### 1.3 边界条件与排障速查表

| 边界条件 / 常见故障 | 触发条件与保护/回退机制 | 真实代码位置与诊断键名 |
|---|---|---|
| 启动站立门失败拒走 | `tcontrol >= 2.0` (`stand_gate`) 或 `tcontrol >= 6.0` (`policy_stand_gate`) 检查最近 100/200 步：`v95 < 0.02`、`omega95 < 0.05`、`xy_span_m < 0.02`、`body_contact_max == 0`、`support_fraction > 0.9`；失败直接抛 `AssertionError` 拒走。 | `src/embodied_navigation/simulation/dynanav/capture/control.py` (`ControlLoop`); `result["stand_gate"]`, `result["policy_stand_gate"]` |
| 后端回环跳变或重定位丢失 | 建图 `C = T_world_odom` 须经 `CorrectionAdmission.propose`（`confirmations=2`, `window_s=10.0`, `agree_translation_m=0.15`, `agree_rotation_rad=0.05`, `loop_max_jump_translation_m=3.0` / `max_jump_translation_m=1.0`）；重定位连失 `lost_after=3` 转全局检索并重置 `admission`，同时继续发布上次 `C` 不清零。 | `src/embodied_navigation/localization_mapping/backend/correction.py` (`CorrectionAdmission.propose`), `backend/backend.py`, `backend/node.py`; `event["loop_rejected"]`, `status["adopted"]`, `status["last_error"]` |
| 对称环境回环误匹配 | 粗/精 ICP（`min_fitness=0.7`, `max_rmse_m=0.1`）后校验里程计一致性预算：平移 `0.5 + 0.05*d`、旋转 `0.2 + 0.01*d`；超限拒边。 | `src/embodied_navigation/localization_mapping/backend/backend.py`; `event["loop_rejected"]` |
| SCAN 握手失配或放弃目标 | `ReferenceHandoff` 校验 `run_id`、`planner_epoch == seq`、`planner_pid`、`startup_nonce`、`source_frame_id`、`source_stamp_ns`；失配或 `target_abandoned` 锁定 `failure` 不复活，禁直线回退。 | `src/embodied_navigation/planning/scan_handoff.py` (`ReferenceHandoff`); `scan_reference_status/v1` |
| 航点跟踪卡滞 / 拐角漂移 | 向前 `8.0 s` 前进 `< 0.02 m` 触发 `route_low_progress_stall`；`brake` 阶段偏离 `> 0.40 m` 报 `corner_braking_drift` 或超时 `12.0 s`；`turn` 偏离 `> 0.45 m` 报 `corner_turn_drift`；输出零速度。 | `src/embodied_navigation/navigation/robogauge/route_tracker.py` (`RouteTracker`); `self.failure`, `self.events` |
| 策略权重校验失败或观测非有限 | `Runtime.__init__` 流式校验 `MODEL_SHA256`；`__call__` 强制 `[1,45]` 有限输入与 `[1,12]` 有限输出并裁剪 `[-100, 100]`。 | `src/embodied_navigation/robot/unitree/robogauge/runtime.py` (`Runtime`) |
| 四元数顺序混用（去畸变错误） | `TruthPoseBuffer` 与 `quaternion_matrix` 严格 `wxyz`；非法时间戳或非单位四元数（`abs(norm-1) > 1e-3`）抛 `ValueError`。 | `src/embodied_navigation/simulation/dynanav/truth_deskew.py` (`TruthPoseBuffer`) |

---

## 二、`exp/live-v4-ba-sliding-window`（`aada1f1`）：在线滑窗 + V4 全局图发布 + 防穿模相机 + Mesh 记忆

> 在 `exp/slam-v4-oriented-planar-ba` 基础上集成在线滑窗、`/dynanav/backend/global_map`、防穿墙悬臂相机与物体级 3D Surface Nets 记忆。

### 2.1 模块图

```mermaid
flowchart LR
  subgraph LIVO_CFG["FAST-LIVO2 滑窗配置 (configs/simulation/dynanav/)"]
    YAML["fastlivo_lio.yaml / fastlivo_livo.yaml / fastlivo_livo_noisy_imu.yaml (map_sliding_en: true, half_map_size: 60)"]
  end

  subgraph BK_PUB["后端全局地图发布 (localization_mapping/backend/)"]
    BNODE["backend/node.py :: BackendNode.publish_global_map & pack_pointcloud2_xyz"]
  end

  subgraph PLAN_WIN["PCT 局部滑窗与后端位姿接线"]
    RUN_SH["scripts/run_dynanav_native_exploration.sh (--local-map-radius-m 25.0)"]
    PCT_W["simulation/dynanav/pct_scan_worker.py (BACKEND_POSE_SOURCE='backend_corrected')"]
    TOMO_W["planning/pct/measured_tomogram.py (local_window_s / local_radius_m 裁剪)"]
  end

  subgraph VIZ["防穿模多机位可视化 (visualization/)"]
    SA_CAM["spring_arm_camera.py :: VoxelObstacleGrid + SpringArmCamera"]
    SA_NODE["spring_arm_node.py :: SpringArmNode"]
    REC["rviz_recorder.py + scripts/record_dynanav_rviz.py"]
  end

  subgraph OBJ_MEM["物体级 3D Surface Nets 记忆 (semantic_mapping/)"]
    MESH_MEM["object_mesh_memory.py :: CameraCalibration + ObjectMeshConfig + ObjectMemoryEntry"]
    MESH_CLI["scripts/build_object_mesh_memory.py"]
  end

  YAML --> BNODE
  BNODE -->|"/dynanav/backend/global_map (TRANSIENT_LOCAL)"| SA_NODE
  BNODE -->|"/dynanav/backend/corrected_odometry"| PCT_W & SA_NODE
  RUN_SH --> PCT_W --> TOMO_W
  SA_NODE --> SA_CAM & REC
  BNODE -->|"V4 MapStore + RGB"| MESH_MEM
  MESH_CLI --> MESH_MEM
```

### 2.2 端到端数据流图

```mermaid
flowchart TD
  LIVO["FAST-LIVO2 局部 ikd-Tree 滑窗 (half_map_size=60m, sliding_thresh=8.0m)"]
  PCT_SW["pct_scan_worker 接收点云 + --backend-pose -> 按 local_map_radius_m(25m) 与窗口年龄裁剪体素"]
  BN_LOOP{"BackendNode.poll 检测关键帧或 loop_count 增量?"}
  GM_PUB["MapStore.global_map(voxel_m=0.15) 去重 -> 发布 /dynanav/backend/global_map (0.5 Hz 或闭环强制触发)"]

  VIZ_GRID["SpringArmNode -> VoxelObstacleGrid.replace_points (零累计整图刷新, 0.25m, 上限 35万)"]
  SPHERE_CAST["SpringArmCamera 多射线球体探测 (probe_radius=0.35m) + 天花板软限幅"]
  CAM_OUT["遇障快收(tau=0.06s) / 离障慢弹(tau=0.65s) -> 发布 rviz_cam_* 与 /dynanav/viz/cutaway_map"]

  OFFLINE_MESH["build_object_mesh_memory 读 MapStore + 内外参 -> 剔除结构墙地 -> 3D 聚类 -> anchor_kf_key -> Surface Nets + Z-Buffer 着色 -> .ply"]

  LIVO --> PCT_SW & BN_LOOP
  BN_LOOP -->|"是或到周期"| GM_PUB --> VIZ_GRID --> SPHERE_CAST --> CAM_OUT
  BN_LOOP -->|"无变化"| SKIP_PUB["复用缓存并跳过发布"]
  GM_PUB --> OFFLINE_MESH
```

### 2.3 边界条件与排障速查表

| 边界条件 / 常见故障 | 触发条件与保护/回退机制 | 真实代码位置与诊断键名 |
|---|---|---|
| FAST-LIVO2 长期地图膨胀 | 配置启用 `map_sliding_en: true`、`half_map_size: 60`、`sliding_thresh: 8.0`。 | `configs/simulation/dynanav/fastlivo_livo.yaml`, `fastlivo_lio.yaml` |
| `global_map` 带宽过载 / 参数非法 | 拒绝非有限或 `<=0` 频率/体素；仅 `(n_kf, loops)` 变化且满周期或闭环时重聚；`--global-map-hz 0` 关闭发布。 | `src/embodied_navigation/localization_mapping/backend/node.py` (`publish_global_map`); 话题 `<namespace>/global_map` |
| 历史漂移残影成 PCT 假障碍 | `--local-map-radius-m 25.0`；`measured_tomogram.py` 裁剪超距/超龄体素并清旧重影 Z 层。 | `scripts/run_dynanav_native_exploration.sh`, `pct_scan_worker.py`, `planning/pct/measured_tomogram.py` |
| RViz 穿墙与累计残影 | `replace_points` 整图替换零累计；`SpringArmCamera` 最低收缩至 `min_arm_length_m=0.95`；上限 `350_000` 体素。 | `src/embodied_navigation/visualization/spring_arm_camera.py` (`VoxelObstacleGrid`, `SpringArmCamera`) |
| Mesh 随回环失效或穿墙误着色 | 绑定 `anchor_kf_key` 刚性重投影；着色用 Z-Buffer + 距离门 `0.55..7.0 m`；网格轴封顶 `mesh_max_grid_dim=44`。 | `src/embodied_navigation/localization_mapping/semantic_mapping/object_mesh_memory.py` (`ObjectMemoryEntry`) |

---

## 三、`exp/slam-v4-oriented-planar-ba`（`6da00f3`）：定向 3D 平面 BA 与即时滑移修复

### 3.1 模块图

```mermaid
flowchart LR
  CFG_BA["configs/localization_mapping/slam_combined_lidar_*ba*.json"] --> BK["backend/backend.py :: SlamBackend"]
  BK -->|"全局 / 滑窗子图"| PBA["backend/planar_ba.py :: refine_poses_oriented_planar_ba / refine_window_oriented_planar_ba"]
  BK -->|"odom_repaired 本地增量"| ADM["backend/correction.py :: CorrectionAdmission.propose_immediate"]
  PBA --> ACCEL["backend/accel.py :: cpp_run_oriented_planar_ba"] --> CPP["backend/_cpp/slam_backend_accel.cpp (BALM2 + Matrix-Free Schur PCG LM)"]
```

### 3.2 端到端数据流图

```mermaid
sequenceDiagram
  participant KF as "关键帧入口"
  participant ADD as "_add_node"
  participant LOOP as "_find_loop"
  participant BA as "refine_planar_ba / window_planar_ba"
  participant ADM as "CorrectionAdmission"

  KF->>ADD: "传入 keyframe + T_odom_body"
  ADD-->>KF: "返回 (zupt_mode, delta_use, odom_repaired)"
  KF->>LOOP: "ScanContext + Coarse/Fine ICP + Surface/Odom Gate"
  alt "闭环触发且开启 online_global_ba"
    opt "loop_dt > 0.35*voxel 或 loop_dr > 0.10"
      KF->>KF: "先跑纯 PGO 拉近初值"
    end
    KF->>BA: "联合求解 refine_planar_ba (里程计 + 回环 + 重力 + Z + 平面簇)"
    alt "clusters_used > 0"
      BA-->>KF: "更新 graph.poses 与 MapStore (消除 PGO/BA 振荡)"
    else "无有效簇且未跑过粗 PGO"
      KF->>KF: "回退 graph.optimize"
    end
  else "常规触发 planar_ba_global_every 或 planar_ba_every"
    KF->>BA: "全局(固定首帧) 或 滑窗(固定前4帧及跨窗回环锚点)"
  end
  alt "odom_repaired 为真"
    KF->>ADM: "propose_immediate(C_local_repair, 仅局部 ICP 增量)"
    opt "同帧亦有全局优化且差 > 1e-4"
      KF->>ADM: "全局部分仍走 _propose 多帧确认"
    end
  else "常规帧"
    KF->>ADM: "_propose(C_graph) / ZUPT _propose_anchored"
  end
```

### 3.3 边界条件与排障速查表

| 边界条件 / 常见故障 | 触发条件与保护/回退机制 | 真实代码位置与诊断键名 |
|---|---|---|
| 薄楼板/隔墙双面误合压扁 | 聚类前强制法向朝观测传感器（`n · (-ray) > 0`），使楼板上下表面 dot 约为 `-1`，由 `min_normal_cos=0.85` 天然隔离。 | `src/embodied_navigation/localization_mapping/backend/planar_ba.py` (`refine_poses_oriented_planar_ba`) |
| PGO 与 BA 交替振荡 | 仅残差超阈值才先跑粗 PGO 进吸引域，随后同一帧转联合 BA 并跳过冗余纯 `gravity_optimize_every`。 | `src/embodied_navigation/localization_mapping/backend/backend.py` (`SlamBackend._map_step`) |
| 滑窗 BA 撕裂历史回环边 | `refine_window_oriented_planar_ba` 固定窗前 4 帧及所有跨窗回环邻居进 `fixed_set`；节点不足时安全返回空更新。 | `src/embodied_navigation/localization_mapping/backend/planar_ba.py` (`refine_window_oriented_planar_ba`) |
| 即时滑移通道夹带未确认全局跳变 | `odom_repaired` 单独计算 `C_local_repair` 走 `propose_immediate`，与全局图优化严格拆分。 | `src/embodied_navigation/localization_mapping/backend/backend.py`, `correction.py`; `event["odom_repaired"]` |
| 非有限位姿绕过跳变门 | `_within_jump_gate` 强校验 `(4,4)` 形状与 `np.isfinite`。 | `src/embodied_navigation/localization_mapping/backend/correction.py`; `reason="non_finite_pose"` |
| 室外禁用地板先验 | `slam_combined_lidar_ba_outdoor.json` 显式关闭 `floor_plane_enabled` 与重力世界标定。 | `configs/localization_mapping/slam_combined_lidar_ba_outdoor.json` |

---

## 四、`exp/slam-v4-gravity-calibration`（`e459e67`）：首帧重力标定 + 周期水平校准

### 4.1 模块图

```mermaid
flowchart LR
  CFG_V4["slam_combined_*gravity*.json"] --> BK["backend.py :: SlamBackend (_gravity_world, _gravity_world_calibrated, _check_gravity_tilt)"]
  FP["floor_plane.py :: detect_floor_plane (近距直方图种子 + 4轮扩展)"] --> BK
  SUB_SURF["submaps.py & surfaces.py & visual_retrieval.py"] --> BK
  BK -->|"calibrated g_w"| PG["pose_graph.py :: set_gravity_world"]
  BK -->|"target_up_world"| REG["registration.py :: icp_point_to_plane"]
  PG & REG --> CPP["accel.py & _cpp/slam_backend_accel.cpp"]
```

### 4.2 端到端数据流图

```mermaid
flowchart TD
  KF_IN["输入关键帧 (points_body, T_odom_body)"] --> HINT["R_floor_hint 仅作近距(r<=5m) 4cm Z直方图众数种子"]
  HINT --> FP_DET["detect_floor_plane: 1..15m body系4轮迭代扩充地面内点"]
  FP_DET --> CALIB{"floor_gravity_world_calibration 且未标定?"}
  CALIB -->|"首帧或 loop_count==0 首次平地"| SET_GW["g_w = normalize(R_wb @ normal_body) -> 更新 _gravity_world & PoseGraph"]
  CALIB -->|"无平地/已标定"| KEEP_GW["维持既有 _gravity_world (默认 [0,0,1])"]
  SET_GW & KEEP_GW --> ZUPT{"_detect_zupt 静止/原地转向?"}
  ZUPT -->|"是"| ZP["锁 _zupt_anchor_kf; 退出触发 _estimate_anchor_exit_delta"]
  ZUPT -->|"否"| OD["可选 _repair_odometry_icp + 共面Z约束 + 添加 floor_normal 先验"]
  ZP & OD --> LOOP["_find_loop: 传入 target_up_world=_gravity_world -> _check_gravity_tilt 倾角校验"]
  LOOP --> TRIG{"闭环 或 floor_gravity_priors_added >= gravity_optimize_every?"}
  TRIG -->|"是"| OPT["graph.optimize 周期开环水平校准 -> 更新 MapStore"]
  TRIG -->|"否"| PROP["CorrectionAdmission"]
```

### 4.3 边界条件与排障速查表

| 边界条件 / 常见故障 | 触发条件与保护/回退机制 | 真实代码位置与诊断键名 |
|---|---|---|
| 机器狗 6–8 deg 俯仰截断远场地面 | 仅用 hint 寻近距种子再在 body 系扩充；若本体倾斜超 `14.0 deg`、世界倾斜超 `6.0 deg` 或残差 MAD `> 0.015 m` 拒收返回 `None`。 | `src/embodied_navigation/localization_mapping/backend/floor_plane.py` (`detect_floor_plane`); `_stats["floor_planes_detected"]` |
| 非水平起步或斜世界系 | `kf_0` 或闭环前首个平地标定 `g_w` 并同步至 ICP 与 PoseGraph。 | `src/embodied_navigation/localization_mapping/backend/backend.py`, `pose_graph.py` |
| 开环长距 Roll/Pitch 漂移 | 每 `gravity_optimize_every`（如 `10`）条重力先验自动 `graph.optimize`。 | `src/embodied_navigation/localization_mapping/backend/backend.py` |
| 退化区 ZUPT 锚点误拉或 ICP 伪修复 | 退出静止估计位移 `> 2.0 m` 清锚点；X-ICP `min_translation_observability=0.02`；滑移修复需中值残差降 `>= 0.04 m`。 | `src/embodied_navigation/localization_mapping/backend/backend.py`; `_stats["odometry_icp_repaired"]` |

---

## 五、`exp/slam-dynamic-and-generalize`（`82f28b2`）：动态滤除 + IMM + 切向光度更新 + 泛化框架

### 5.1 模块图

```mermaid
flowchart LR
  DLF["perception/dynamic_lidar_filter.py :: PerPointDynamicLidarFilter + Se3Trajectory"] -->|"static_points_ref"| BK["backend/backend.py :: SlamBackend.ingest & localization_health()"]
  DLF -->|"dynamic_points_world (10 Hz)"| IMM["perception/dynamic_track_estimator.py :: DynamicTrackIMMTracker"]
  IMM <-->|"30 Hz predict & 2-DoF 切向 I_3x3"| TPU["perception/dynamic_track_estimator.py :: TangentialPhotometricUpdater"]
  BK -->|"localization_health()"| AG["agent/runtime (EmbodiedAgentRuntime + OpenCodeToolChatClient 3态熔断器)"]
  AG --> SH["agent/adapters/habitat_scene_pool.py"]
  AG -.->|"HTTP"| VTS["perception/vision_tool_server.py"]
```

### 5.2 端到端数据流图

```mermaid
flowchart TD
  IN["10 Hz 扫描 (points_lidar, point_times_s) + trajectory.causal_view(scan_t)"] --> DSK["逐点 SLERP 去畸变"]
  DSK --> SEED{"命中历史 ever_free 且非 static_confirmed ?"}
  SEED -->|"是"| CLUS["_expand_dynamic_clusters (radius=0.35m, min_seed=2, min_pts=4)"]
  CLUS --> RAY["_update_ever_free_rays: 扣除容差 + 32线步态角锥护栏 r_guard 后清除射线内体素"]
  CLUS --> ST{"静态点 >= 8 ?"}
  ST -->|"是"| MAP["SlamBackend._map_step / _relocalize_step"]
  ST -->|"否"| SKP["跳过入图 skipped_reason='insufficient_static_points'"]
  CLUS -->|"dynamic_points_world"| IMM["DynamicTrackIMMTracker (10 Hz 匈牙利匹配 + CV/Static 双模)"]
  IMM -->|"30 Hz 预测 + 光度更新"| ZB["_build_static_zbuffer 遮挡图 + 2-DoF 切向基 (零径向)"]
  ZB --> G4{"4重拒止门: 像素遮挡 / grad>=25 / cond<=50 / 残差下降 & chi2<=9.21"}
  G4 -->|"通过"| OK["注入 3x3 切向信息矩阵到 IMM"]
  G4 -->|"拒止"| REJ["保持纯运动学预测, vision_reject_count+=1"]
```

### 5.3 边界条件与排障速查表

| 边界条件 / 常见故障 | 触发条件与保护/回退机制 | 真实代码位置与诊断键名 |
|---|---|---|
| 32 线稀疏间隙或步态俯仰误擦静态墙 | `_spherical_guard_ranges` 在 `(1.5 deg, 2.5 deg)` 护栏锥取最小距并扣除步态裕度；连续命中 `>=2` 锁定 `static_confirmed_voxels`。 | `src/embodied_navigation/perception/dynamic_lidar_filter.py` (`PerPointDynamicLidarFilter._update_ever_free_rays`) |
| 未来时间戳 / 乱序帧 | `filter_scan` 校验 `point_times_s <= scan_t + 1e-9` 否则抛 `ValueError`；`IMMTracker` 忽略晚到乱序 LiDAR 帧。 | `dynamic_lidar_filter.py`, `dynamic_track_estimator.py` |
| 静态点枯竭 | `static_count < 8` 时保持既有 `_correction` 并上报跳过。 | `backend/backend.py`; `skipped_reason="insufficient_static_points"` |
| 遮挡/弱纹理/光照变化诱导视觉发散 | 四重门任意失败立即零更新回退纯预测，记录 `reject_reason`。 | `perception/dynamic_track_estimator.py` (`TangentialPhotometricUpdater`) |
| LLM 限流与长上下文超限 | `_SharedCircuitState` 熔断切备站；`http_400:context_length` 强制压缩；`content_filter` 不重放。 | `agent/runtime/llm_transport.py`, `agent/runtime/runtime.py` |

---

## 六、`exp/proprio-motion-observer-train`（`79530d0`）：冻结 MoE-CTS 多地形采数与本体观测器

### 6.1 模块图

```mermaid
flowchart LR
  CLI_C["scripts/collect_proprio_observer_isaac.py"] --> COL["simulation/proprio_collection.py (50 Hz 采数 + 接触状态)"]
  COL --> SCN["simulation/proprio_scene.py (6地形 + 冰面/斜坡摩擦网格)"]
  COL --> BP["proprio_observer/batch_policy.py (冻结 BatchMoeCtsPolicy + PolicyMixtureSampler)"]
  COL --> DS["proprio_observer/dataset.py (write_episode + MotionWindowDataset)"]
  CLI_T["scripts/train_proprio_observer.py"] --> TRN["proprio_observer/training.py (_epoch, INIT_MODES)"]
  TRN --> DS & MOD["proprio_observer/model.py (HeteroscedasticProprioNet + 异方差 NLL)"] & RIO["proprio_observer/run_io.py"]
  MOD --> CT["proprio_observer/contract.py (49D 特征 + 6D SE3 + slip/zupt)"] --> B6["proprio_observer/b6_bridge.py (马氏门权重 -> Se3Trajectory)"]
```

### 6.2 端到端数据流图

```mermaid
flowchart TD
  CFG["proprio_observer_train.json (6地形配比 + 55%MoE/10%Student/20%Noisy/15%ZUPT + 噪声)"] --> ENV["Isaac Lab 200 Hz PhysX + Go2HV + 4腿接触传感器"]
  ENV --> STEP["50 Hz 冻结策略推理 (按契约重排关节) -> 采集 49D 特征 + GT 速度/位姿/滑移/ZUPT"]
  STEP --> TERM{"倾覆/跌落/出界/满 256 步?"}
  TERM -->|"未结束"| STEP
  TERM -->|"结束"| WRITE["write_episode 先写 .partial 再原子 rename + 更新 manifest.json"]
  WRITE --> LOAD["MotionWindowDataset 拒载 running/failed -> 按 policy & terrain 分层整轨划分 -> 计算 6D SE(3) 窗口增量"]
  LOAD --> MODE{"init_mode 检查?"}
  MODE -->|"from_scratch / from_airio_backbone"| TRAIN["因果空洞 TCN (可选冻结 BN 的 AirIO 编码器) -> NLL + detach 校准 + ZUPT/slip 损失 -> 保存 best.pt"]
  MODE -->|"joint_rl_finetune_planned"| STOP_E["立即抛 NotImplementedError 防止联合微调作弊"]
  TRAIN --> BRIDGE["b6_bridge.adapt_imm_or_lidar_prior: 马氏门控加权 -> 输出 Se3Trajectory"]
```

### 6.3 边界条件与排障速查表

| 边界条件 / 常见故障 | 触发条件与保护/回退机制 | 真实代码位置与诊断键名 |
|---|---|---|
| 联合微调刷低误差作弊 | 冻结策略权重量化 SHA256；`joint_rl_finetune_planned` 直接 `NotImplementedError`。 | `localization_mapping/proprio_observer/training.py`, `batch_policy.py` |
| 采数中断产生残片污染 | `.partial-*` 原子重命名；Dataset 拒绝读取 `status in ("running", "failed")` 目录。 | `proprio_observer/dataset.py`, `simulation/proprio_collection.py` |
| AirIO BatchNorm 短窗统计崩坏 | 有预训练 `imu_encoder` 时重写 `train()` 锁死 `BatchNorm1d` 为 `eval()` 并做 SHA256 校验。 | `proprio_observer/model.py` (`HeteroscedasticProprioNet`) |
| 方差校准诱导均值退化 / 梯度爆炸 | `calibration` 项对 `errors.detach()` 计算；`logvar` 限幅 `[-12, 8]`；梯度裁剪 `5.0`。 | `proprio_observer/model.py`, `training.py` |
| 失效先验 / 时间倒流接入 B6 | 拒收 `valid=False` 或时间戳倒流，强制写盘到 `$PROJECT_DATA_ROOT/embodied-navigation/runs/proprio-observer/`。 | `proprio_observer/b6_bridge.py`, `run_io.py` |
