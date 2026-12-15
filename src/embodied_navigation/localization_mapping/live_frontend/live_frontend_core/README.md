# live_frontend_core

2026-12-15 分支 `refactor/unified-map-live-frontend` 将旧版分离的激光地图、视觉点表和中途写图收口为统一前端：
`UnifiedFrontendMap` 负责同格多槽物理表面、有限支撑与切平面平行输运、五态生命周期、自由穿空、参考图像/纹素池与可重放后端修订/重置；
`UnifiedFrontendEstimator` 以唯一传播先验执行 19 维右扰动联合求解（关联门控 → 10 标量矩压缩与 Woodbury 消元/选点 → 弱子空间视觉选点 → L+V+ZUPT 单次 Schur 求解）。
`third_party/fast_livo2` 保留为历史基线，设计与验收规范见[统一前端设计和验收规范](../../../../../docs/architecture/07-unified-frontend-teardown-and-design.md)。

## 实现状态与五态生命周期

当前 `live_frontend_core` 已实装 `UnifiedFrontendMap` 与 `UnifiedFrontendEstimator`，并经 `LIVMapper::runUnifiedEstimationAndCommit` 作为唯一求解与终态原子写图入口；旧版 `VoxelOctoTree`、`VisualPoint*` 与串联 LIO→VIO 管线已删除。当前状态以 CTest 套件与架构守护自验，真实包验证范围见 [live_frontend_ros](../live_frontend_ros/README.md) 与下方“输入和运行边界”。

物理表面生命周期为五态（默认参数）：

| 状态 | 进入/退出条件 |
|---|---|
| `Candidate` | 新分簇未见面的首次独立扫描命中；只积累候选证据，不参与跟踪查询 |
| `Active` | `Candidate` 取得 `active_min_hits=2` 次独立扫描命中且几何合格；跟踪方差按 `active_cov_inflation=4` 放大；首次晋升即关闭初始化 |
| `Verified` | `Active` 达到 `verify_min_hits=3` 次独立命中、`verify_span_ns=5e8` 时间跨度、跨视角支撑且无穿空冲突；方差缩放回归 1，可作初始化锚点并优先跟踪 |
| `Disputed` | `Active/Verified` 收到独立自由穿空（默认 `dispute_passes=1`）后立即移出跟踪；确认计数清零，保留扫描去重记录，新独立命中重新达标可恢复 `Active` |
| `Archived` | `Disputed` 累计 `archive_passes=2` 次独立穿空且覆盖至少 2 个真实不同视角（真实发射原点平移 >= 0.10 m 或从原点指向同一面中心的方向夹角 >= 5°）后归档；新独立命中可重置回 `Candidate` |

自由穿空仅在 `lio.ray_max_range_m` 与 `lio.ray_angular_resolution_rad` 同时为正时启用，并强制近景遮挡、掠射角、支撑域与波束足迹保护；同扫描多切片只计一次，点命中与 `is_hit=true` 射线共用占据去重账本（每面每关键帧至多 `+0.85`，同一扫描头跨帧至多一次），`capture_count` 仅由点命中递增。禁止将同一物理扫描或重复关键帧编号冒充独立视角。

### 审计后返修要点

- 终态只接受配置阈值内的收敛步长，外层 LM 采用实际非线性代价线搜索；预算耗尽或未收敛帧进入 `Reject`，不再放宽终态验收。ZUPT 要求 IMU 就绪、控制许可、命令新鲜且为零，且最终选中激光与视觉行的归一化信息矩阵最小特征值严格超过阈值。证据中断即清空连续计数，零速约束不能单独支撑定位。
- 后端修订核对当前基版、代际、水位、几何摘要、参考帧与关键帧位姿，按重放时的表面与修订位姿重新判交，过期提案原子拒绝；`reset` 清理代际与修订元数据，旧 `FrozenFrontendMapView` 保持不变。
- 平面角协方差由 PCA 切向基旋转到稳定切基；终态重新关联与压缩使诊断与实际法方程一致；候选点不得附着 `Active/Verified` 静态面。
- 外部静态平面独立于动态框查询。激光整组拒绝的来源同时退出视觉选点、联合求解及纹素提交。选点与缓存重采样对历史和首见纹素统一执行饱和、梯度和遮挡检查。仅连续同号的光度异常累计为运动反证。
- 每面最多 16 个补丁，保留默认补丁，按最近观测帧淘汰其他补丁。重放窗口最多 256 帧，依赖已淘汰补丁的旧观测修订会被拒绝。
- `LIVMapper` 析构打印 `[UNIFIED_FRONTEND] perf calls=... bootstrap=... tracking=... rejected=... commit_fail=... solve_mean_ms=... solve_p95_ms=... solve_max_ms=... rss_hwm_mb=...`；峰值常驻内存取自 Linux 运行时伪文件 `/proc/self/status` 的 `VmHWM`（kB 换算为 MB）。

## 入口与数据流

| 入口 | 职责 |
|---|---|
| `src/runner.cpp`、`src/liv_config_init.cpp` | 初始化、配置校验、ROS 2 注册和退出 |
| `src/liv_ingress_sync.cpp`、`src/IMU_Processing.cpp` | 顺序交接、IMU 初始化与传播、逐点补偿、保留实测束起止点与扫描头 |
| `src/LIVMapper.cpp` | LIVO 激光阶段冻结先验与回波，图像阶段消费同一目标时刻；Bootstrap/Tracking 共用单一终态提交入口；ONLY_LIO 直接交接 |
| `include/fast_livo2_core/core/common_lib.h` | `StatesGroup` 依次存放右乘旋转、位置、逆曝光、速度、陀螺与加计零偏、重力的 19 维误差 |
| `src/unified_frontend_map.cpp`、`unified_frontend_map_query.cpp`、`unified_frontend_map_commit.cpp`、`unified_frontend_map_delta.cpp` | 统一地图、查询/遮挡/纹理候选、原子 commit、后端修订重放/COW 与重置 |
| `src/unified_frontend_estimator.cpp`、`unified_frontend_estimator_lidar.cpp`、`unified_frontend_estimator_visual.cpp`、`unified_frontend_estimator_joint.cpp` | 单先验估计入口、激光关联与选点、视觉选点与联合求解 |
| `src/liv_publishers.cpp`、`src/liv_backend_bridge.cpp` | 终态发布（含世界系位姿协方差）与可选异步后端静态点快照外送 |
| `tests/unified_frontend_*_test.cpp` | CTest 目标：地图多槽/切基/冷启动、穿空/reset、矩压缩与联合求解对拍、走廊退化消融、P0/P1 反例回归（`unified_frontend_remediation_test`） |

## ROS 2 参数

旧 YAML（`lio.*`、`vio.*`、`imu.*`、`publish.*` 等）无需新增键即可加载。下表参数均有默认值，启动时校验有限性、下限及相互约束，非法值抛出 `std::invalid_argument`。

| 参数 | 默认值 | 语义与校验 |
|---|---|---|
| `lio.voxel_size` | `0.5` | 地图体素边长，必须为正且 `>= 0.05`（m） |
| `lio.ray_max_range_m` | `0.0` | 穿空清理最大量程（m），非负有限；`0` 表示未知并关闭穿空 |
| `lio.ray_angular_resolution_rad` | `0.0` | 单波束角采样间隔（rad），非负有限；与量程任一为 `0` 时整体关闭穿空并打印日志 |
| `unified_map.max_slots_per_voxel` | `8` | 单个体素槽数上限，`>= 1` |
| `unified_map.max_active_surfaces` | `8000` | 活跃表面裁剪上限，`>= 1` |
| `unified_map.local_window_radius_m` | `45.0` | 局部活窗半径（m），非负有限 |
| `unified_map.min_plane_points` | `5` | 平面最少点数，`>= 3` |
| `unified_map.max_plane_thickness_m` | `0.08` | `sqrt(lambda_0)` 上限（m），为正 |
| `unified_map.min_second_span_m` | `0.05` | `sqrt(lambda_1)` 下限（m），非负 |
| `unified_map.min_spectral_gap` | `1e-4` | `lambda_1 - lambda_0` 下限，非负 |
| `unified_map.curvature_eps_m` | `0.01` | 曲率分裂容差（m），非负 |
| `unified_map.freeze_min_points` | `50` | 几何冻结最少累积点数，`>= 1` |
| `unified_map.support_margin_m` | `0.05` | 支撑域粗筛裕量（m），非负 |
| `unified_map.active_min_hits` | `2` | Candidate→Active 最少独立扫描命中，`>= 1` |
| `unified_map.verify_min_hits` | `3` | Active→Verified 最少独立命中，`>= active_min_hits` |
| `unified_map.verify_span_ns` | `500000000` | Verified 最小时间跨度（ns），`>= 0` |
| `unified_map.active_cov_inflation` | `4.0` | Active 面跟踪方差放大倍数，`>= 1.0` |
| `unified_map.occlusion_margin_m` | `0.25` | 穿空遮挡裕量下限（m），非负 |
| `unified_map.min_pass_cos` | `0.20` | 穿空最小入射余弦，`[0, 1]` |
| `unified_map.min_clear_range_m` | `0.30` | 穿空最小交点距离（m），非负；开启穿空时须小于 `ray_max_range_m` |
| `unified_map.dispute_passes` | `1` | Active/Verified→Disputed 独立穿空次数，`>= 1` |
| `unified_map.archive_passes` | `2` | Disputed→Archived 独立穿空次数，`>= dispute_passes` |
| `unified_map.max_texel_footprint_px` | `4.0` | 纹素最大像素足迹，非负 |
| `unified_map.min_texel_grid` / `max_texel_grid` | `8` / `64` | 纹素网格上下限，`1 <= min <= max` |
| `unified_map.max_iterations` | `8` | 联合求解最大外层迭代，`>= 1`（取代旧 `lio.max_iterations`） |
| `unified_map.rot_converge_deg` / `trans_converge_cm` | `0.01` / `0.015` | 收敛判据（度 / 厘米），非负 |
| `unified_map.scale_l0_m` | `2.0` | 诊断与选点白化尺度（m），为正 |
| `unified_map.chi2_gate` | `16.0` | 激光/视觉创新卡方门限，`> 0` |
| `unified_map.info_threshold` | `20.0` | 归一化弱特征值门槛，非负 |
| `unified_map.min_marginal_gain` | `1e-4` | 激光选点最小边际 log-det 增益，非负 |
| `unified_map.max_selected` | `320` | 激光选点预算，`>= 1` |
| `unified_map.max_selected_surfaces` | `64` | 最多选择表面数，`>= 1` |
| `unified_map.huber_delta_lidar_sigma` / `huber_delta_visual_sigma` | `3.0` / `3.0` | 激光/视觉 Huber 阈值（sigma 倍数），为正 |
| `unified_map.default_model_sigma_m` | `0.01` | 默认模型噪声 sigma（m），非负 |
| `unified_map.selection_enabled` | `true` | 是否启用激光选点；关闭时选全部候选组 |
| `unified_map.zupt_enabled` | `false` | 静止约束开关；须同时满足 `control.soft_zupt_enabled` |
| `unified_map.dynamic_split_enabled` | `true` | 前端动静点分流开关 |
| `unified_map.visual_min_grad_norm` | `2.0` | 视觉纹素最小梯度范数，非负 |
| `unified_map.visual_min_weak_score` | `1e-2` | 弱子空间得分下限，非负 |
| `unified_map.visual_base_budget` / `degeneracy_extra_budget` | `8` / `24` | 视觉纹素基础/退化追加预算，非负 |
| `unified_map.visual_grid_cell_px` | `64` | 像面网格去重单元（px），`>= 1` |
| `unified_map.visual_max_per_surface` | `4` | 单面视觉纹素上限，`>= 1` |

旧 `vio.*` 仍驱动相机内参与 `UnifiedVisualFrontConfig`；`lio.max_layer`、`lio.max_points_num`、`lio.min_eigen_value`、`local_map.*` 保留声明以兼容现有 YAML，不再参与统一前端求解。

## 位姿协方差与 post-VIO 输出契约

- `StatesGroup` 前 6 维排列为 `[右乘机体系旋转误差, 里程计世界系平移误差]`，记为 `C6 = [C_φφ C_φt; C_tφ C_tt]`。ROS `nav_msgs/Odometry.pose.covariance` 按标准 `(x, y, z, rx, ry, rz)` 顺序写入：先对旋转块做世界系换基 `diag(R, I) C6 diag(R^T, I)`，再交换旋转/平移块，即 `C_ros = [[C_tt, C_tφ R^T], [R C_φt, R C_φφ R^T]]`（`R = state.rot_end`，行优先）。`/aft_mapped_to_init` 与 `/post_vio_odometry` 使用同一换算。
- 协方差非有限、非对称（容差 `1e-6`）、非正定（LLT 失败）或姿态非正交时，回退为 `1e12` 对角占位；`/post_vio_odometry_status` 同时置 `pose_covariance_available=false`。
- 有效时 status 给出 `pose_covariance_available=true`、`pose_covariance_convention="trans_W_rot_W_left"`（x/y/z 平移在前、世界系固定轴转角在后）与 `pose_covariance_frame=<odom_frame>`；`twist_available=false`，`unavailable_covariance_diagonal=1e12`。
- post-VIO 图像阶段没有同步陀螺样本，twist 值保持零占位且协方差恒为 `1e12` 对角；普通里程计的 twist 有测量值但无方差，同样以 `1e12` 对角标记不可用。后端 `SnapshotBridge` 的 `PoseCovariance` 仍保留原生 `rot_B_trans_W` 右扰动约定，仅 ROS 消息换到世界固定轴。
- `scripts/run_dynanav_lio.sh` 对两个 LIVO 前端都检查 `publish.post_vio_odometry_en`。历史 `fast_livo2` 在 `post_vio_output_contract` 中声明 `pose_covariance_available=false`。统一前端 `live_frontend` 还必须提供 `pose_covariance_convention` 标记，预检要求世界系协方差约定 `trans_W_rot_W_left`。

## 文件体量守护范围

2026-12-15 盘点，`tests/unit/test_architecture_guards.py` 对本包 Stage 4 新增或重构的 31 个受控模块逐个执行 900 行、90,000 字节双上限。历史 Livox 驱动适配文件 `src/preprocess.cpp` 为 1,178 行、42,805 字节，沿用 `HEAD`（`3f4555a`）原样，位于该拆分规则范围之外。

## 输入和运行边界

- 通用点云使用 `preprocess.lidar_type=0`。Ouster 类型 3 需 `common.allow_ouster_lidar=true`、`common.require_complete_imu=true` 并关闭特征提取。无图像模式另需 `common.allow_lio_only=true`。两种入口均需 IMU，禁止开启 `common.use_gps`。
- LIVO 强制同对交接及 IMU 终点覆盖。`common.complete_scan_watermark` 仅适用于指定的完整扫描源。覆盖不能证明内部无丢样。接收缓存上限仍由 `common.max_buffered_images`、`common.max_buffered_imu`、`common.max_buffered_prop_imu` 控制。
- 图像源时间、校准目标时间和逆曝光分开保存。光度更新仅接收校正针孔灰图。标定缺失或模型未知时拒绝启动。射线量程和角采样间隔未知时不允许用穿空退役历史面。
- `src/live_control.cpp` 和 `src/live_surface_frame.cpp` 提供控制健康检查与 LVFT 候选。静止约束需要独立的可观位移证据。定位选择、写图、后端静态点导出与导航可见点各自有明确的准入条件。
- 运行产物使用 `run_log_directory.h` 解析的本次运行目录。安装时一同导出 `fast_livo2_core/` 和 `embodied_navigation/unified_map_core/` 头文件。独立核心仅依赖 C++17 和 Eigen；统一前端拆分件保持 <= 870 行且 <= 87,000 字节。
