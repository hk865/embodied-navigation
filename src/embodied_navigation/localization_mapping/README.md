# localization_mapping：定位建图

`localization_mapping` 是七层架构中的定位建图层：把 FAST-LIVO2 前端的关键帧变成回环闭合/先验地图重定位后的 map→odom 修正，并提供纯 CPU 的语义点层与只读查询。它不包含 FAST-LIVO2 算法本体（在 `third_party/fast_livo2`），也不做规划、控制或任务状态机。

中端地图和原生构建入口更新于 2026-12-20（`feat/slam-midterm-dynamic-track`，汇总 Wave 1–2A 干净基座、多时间尺度窗口、`ShadowMidtermTracker` 逐点实例 ID 导出与 `0013/0015/0016/0017` 补丁链；完整设计脉络与跨分支联动见 [wave2a-dynamic-occupancy-and-track.md](../../../docs/design/wave2a-dynamic-occupancy-and-track.md)）。其余条目沿用 2026-11-20 的 `refactor/06-clean-base @ 5b880b2` 盘点。

### 中端协同与只读出口

2026-12-24 本地评审分支 `feat/slam-wave3-integration`。原生启动器默认不开启动态过滤或退化投影。局部 BA 和换根由[独立回放入口](../../../experiments/slam-wave3-integration/REPORT.md)显式启用。审阅时将首发和末次窗口修订分开，走廊只有首末参考。

- 回放配置 `feedback.publication` 默认 `geometry`，只按 `geometry_revision` 更新局部平面和视觉引用。`regularized` 用六轴平面条件信息和里程计先验计算当前修订，发布给 `pose_revision` 消费者，不累积上一帧的左校正。
- 联合回放显式设置 `feedback.preserve_lio=true`。动态掩码筛选守卫谱和中端平面输入，保留原始里程计匹配行。一个关键帧区间内只要 2C 激活，或当前平面条件不足，同时冻结换根和坐标修订。`feedback.hot_swap` 与 `lio.guard.enabled` 可独立设置，热换需要 `feedback.optimize`。

- `continuous_surface/` 提供连续面几何、因果观测和惯性发布。`surface_trust.py` 将可见性、物理阻断和锚定资格分开。`midterm_map/optical_paths.py` 检查首交光路，`candidate_observation.py` 只给出视觉证据。
- `FineStructureProtector.select_static_matches` 按源点号传递本帧动态与确认移动掩码。`MidtermMapStore.read_observability_snapshot()` 读取已提交的退化状态与动态轨迹。`midterm_map/native/` 复用平面 BA，热换前过滤动态点和受污染的根。
- [帧边界只读接口](midterm_map/readout.py)由地图持有者调用。输入 `tracking` 是当前帧的 `ShadowStepOutput`，`revision` 使用 [修订接收端](midterm_map/revision_bridge.py) 已确认的 `latest`。上层的[适配器](../agent/adapters/midterm_revision.py)负责交给记忆和检索，不在定位层反向加载运行时。

```python
from embodied_navigation.localization_mapping.midterm_map import read_midterm_snapshot

view = read_midterm_snapshot(
    store, tracking, as_of_ns=stamp_ns, surface_ids=surface_ids, revision=link.latest,
)
ids = view.tracking.point_track_ids
occupied = tuple(t.occupied_voxel_keys for t in view.tracking.active_snapshots)
trust, status, revision = view.surface_trust, view.observability, view.pose_revision
```

逐点编号仅对应本帧点序。未知或失效面返回 `UNKNOWN`，尚无可用观测或修订时对应字段为空。读取不消耗热换队列，历史快照需由调用方留存。

### 动态面与视觉点的交接

- Wave 1 使用 `bind_visual_patch` 管理双向引用。几何更新保留最新绑定。温缓存按净增量逐出，复用原始帧的只读点云，字节上限只涵盖温缓存。
- Wave 2A 分裂混合面时先迁移仍有静态支撑的视觉点，再撤销动态子面。球面路径还要求独立关键帧在该点投影处确认穿空。重叠、缺测或证据不足时保留视觉点。
- Python 的 `publish_pending_hot_patch` 返回本帧增量。前端通过 `hot_buffer.consume()` 每次取走一个子图的累计变化。相同标识取最后状态，位姿序号和瞬时重锚提议取最新帧。
- FAST-LIVO2 的[构建期补丁](../../../third_party/fast_livo2/patches/0016-midterm-surface-identity.patch)按进程内面元 ID 关联视觉点。显式清退只对相应叶节点冷却，复拟合失去支撑时解绑并保留视觉点。同址重建分配新标识。跨会话引用还需记录会话身份。
- Wave 2B 接入时按子图、面元、视觉点和观测时刻传递证据。候选光流可独立观测，保持激光分类与轨迹确认独立。原生定向测试见 [test_surface_lifecycle.cpp](../../../tests/native/dynanav_lio/test_surface_lifecycle.cpp)。使用 [构建入口](../../../scripts/build_dynanav_fast_livo2.py) 的 `--with-tests` 运行。若 ROS 接口生成器截断中文挂载路径，可给 `--build-root` 传入指向数据卷的英文软链接下的新目录。

## 模块定位与架构层级

- 架构层级：第 3 层「定位建图」（见仓库根 `AGENTS.md` 第 2 节）。
- 输入：FAST-LIVO2 的 `snapshot_bridge` 写出的关键帧 spool（`$RUN/observer/native_keyframes/kf_<epoch>_<seq>/`）；先验地图目录（`PRIOR_MAP`）；语义层的观测点、mask 与位姿（由调用方提供）。
- 输出：TF `map → camera_init`、`/dynanav/backend/corrected_odometry`（`nav_msgs/Odometry`）、`/dynanav/backend/status`（`std_msgs/String` JSON）、`--save-map` 目录下的 `map.json` + 每关键帧 `.npz`；语义层输出 `layered_observed_map/v1` 快照与确定性查询结果。
- 上游/下游：由 `scripts/run_dynanav_native_exploration.sh` 在 FAST-LIVO2 就绪后启动；被 `scripts/reconstruct_dynanav_slam_map.py`、`scripts/query_scene_map.py`、`simulation/dynanav/capture/ros_interface.py`（只取 `STATIC` 常量）与测试使用。
- 边界：不改写前端里程计，只发布修正副本；导航当前仍订阅原始 odometry（启动脚本注释明确「Navigation below still consumes the raw odometry」）；语义层不做检测/分割推理、不读 ROS/Isaac、不授予控制权。

## 当前文件夹结构

```text
src/embodied_navigation/localization_mapping/
├── backend/                      # 点云 SLAM 后端（9 个 .py），见 backend/README.md
├── continuous_surface/           # 连续面图、逐束留出复核与惯性连续发布
├── surface_trust.py              # 物理首交面光学契约
├── midterm_map/                  # 中端局部时空地图、射线与球面占据、只读动态跟踪
├── proprio_observer/             # 本体动力学速度观测与 6D/9D/12D-OU 联合 EKF，见 proprio_observer/README.md
├── semantic_mapping/             # 纯 CPU 语义点层与查询，见 semantic_mapping/README.md
├── README.md                     # 本文件
├── __init__.py                   # 1 行：模块 docstring
└── fast_livo2_source.py          # 构建期暂存 vendored FAST-LIVO2 并应用 patches/（不原地改 third_party/）
```

> 注（2026-12-04 更新）：当前分支新增 `proprio_observer/` 子模块（物理主导 FK-EKF、`JointPvEkf6D`、`TightCoupledEkf9D`、`ColoredSlipEkf12D` 与 `b6_bridge.py` 动态前端桥接），具体逐文件职责与验证入口见 [proprio_observer/README.md](proprio_observer/README.md)。**只有 `backend/node.py` import ROS**（`git grep rclpy` 只命中该文件），核心滤波与语义模块可直接在纯 CPU 测试中导入。

## 逐文件职责

| 文件 | 核心职责 | 关键接口/入口 |
| --- | --- | --- |
| [README.md](README.md) | 本文件：模块定位、数据流、文件清单、测试与配置注意。 | — |
| [__init__.py](__init__.py) | 模块 docstring（1 行），无重导出、无副作用。 | 无 |
| [fast_livo2_source.py](fast_livo2_source.py) | 在外部构建目录暂存 `third_party/fast_livo2` 并依次应用 `0011`、`0012`、`0013`、`0015`、`0016`、`0017`，写出 `source_stage.json` 哈希收据。 | `FAST_LIVO2_BUILD_PATCHES`、`stage_fast_livo2_source(vendor_root, build_root, ...)` |
| [midterm_map/](midterm_map/__init__.py) | Wave 1–2A 中端局部时空地图底座：热/温/冷帧缓存、双向面元-视觉绑定、双缓冲通道、四态多时间尺度球面占据、早介入可观测子空间 `ShadowMidtermTracker`（含逐点 `point_track_ids` / `candidate_track_ids` 与 3D 占据体素键导出）。 | `MidtermSpatialMap`、`SphericalOccupancyEngine`、`ShadowMidtermTracker`、`HotMapDoubleBuffer`、`query_cross_leaf_support`、`trace_ordered_rays`、`query_covisible_keyframes` |
| [backend/README.md](backend/README.md) | 后端子模块文档：坐标约定、spool 数据流、配置加载、逐文件职责。 | — |
| [backend/__init__.py](backend/__init__.py) | 后端包 docstring（6 行），说明只 `node` 依赖 ROS、后端不写前端 odometry。 | 无 |
| [backend/backend.py](backend/backend.py) | 后端核心：建图（关键帧、回环、位姿图优化）与先验地图重定位，产出 `C = T_world_odom`。 | `BackendConfig`（含 `from_dict`/`from_json` 严格加载与 `anisotropic_information`）、`information`、`SlamBackend.ingest/save_map/T_world_odom` |
| [backend/correction.py](backend/correction.py) | map→odom 修正的时域准入：在本体位姿处比较候选、两次确认与跳变门。 | `CorrectionAdmission.propose/current` |
| [backend/keyframes.py](backend/keyframes.py) | 关键帧 spool 读取（`metadata.json` schema `livo_keyframe/v1` + ASCII PCD）与体素降采样。 | `Keyframe`、`ready_directories`、`read_keyframe`、`read_spool`、`voxel_downsample`、`transform_points` |
| [backend/map_store.py](backend/map_store.py) | 关键帧地图：子图/全局图与 save/load（schema `embodied_navigation_map/v1`）。 | `MapStore.add/update_poses/points_world/submap/global_map/save/load` |
| [backend/node.py](backend/node.py) | ROS 2 薄封装：轮询 spool、发布 TF/修正里程计/状态、退出时存图。 | `python -m embodied_navigation.localization_mapping.backend.node --spool … --namespace … --odometry-topic … [--prior-map …] [--save-map …] [--config …]`；`parse_args`、`main` |
| [backend/pose_graph.py](backend/pose_graph.py) | SE(3) 位姿图：稀疏法方程 LM、首节点固定、回环边 Cauchy 核。 | `PoseGraph.add_node/add_edge/pose/optimize`、`se3_exp/se3_log/adjoint/invert/pose_difference` |
| [backend/registration.py](backend/registration.py) | point-to-plane ICP（目标法向量用 k 近邻 PCA），由粗到细两级配准的基本单元。 | `icp_point_to_plane`、`IcpResult`（fitness/rmse/converged） |
| [backend/scan_context.py](backend/scan_context.py) | ScanContext 位置识别：描述子、列位移距离、yaw 换算、ring-key KD 树索引。 | `ScanContextConfig`、`descriptor`、`distance`、`shift_to_yaw`、`ScanContextIndex.query` |
| [semantic_mapping/README.md](semantic_mapping/README.md) | 语义点层子模块文档：来源绑定、掩码规则、查询入口、有界存储。 | — |
| [semantic_mapping/__init__.py](semantic_mapping/__init__.py) | 唯一门面：重导出 `Observation`/`PointMask`/`LayeredMap`/`SemanticScheduler`/`read_snapshot` 与三个状态常量。 | `__all__` 共 9 项 |
| [semantic_mapping/core.py](semantic_mapping/core.py) | 点层、对象关联、修订/重投影、快照与原子保存。 | `Observation`、`PointMask`、`LayeredMap.integrate/revise_mask/update_anchor/static_points/query/summary/snapshot/save`、`read_snapshot` |
| [semantic_mapping/query.py](semantic_mapping/query.py) | 只读、确定性的快照过滤与结构化上下文。 | `select`、`context_text`（schema `observed_scene_map_query/v1`） |
| [semantic_mapping/scheduler.py](semantic_mapping/scheduler.py) | 传感器时钟上的语义准入（周期/事件/epoch），不做推理。 | `SemanticScheduler.request/complete` |

## 输入输出与启动

```bash
python -m embodied_navigation.localization_mapping.backend.node \
    --spool "$RUN/observer/native_keyframes" --namespace /dynanav/backend \
    --odometry-topic /dynanav/rtx_livo/post_vio_odometry --save-map "$RUN/map" \
    [--prior-map "$PRIOR_MAP"] [--config <backend.json>]
```

- 后端每 `--poll-s`（默认 0.2 s）按数值序读取就绪 `kf_*` 目录，`SlamBackend.ingest` 之后删除该目录（确认路径在 `--spool` 之下），因此导出器的 `max_ready_directories` 不会被写满；解码失败的目录改名 `rejected_kf_*` 并记入状态。
- 输出话题与 TF、spool 文件格式、建图/重定位两种模式的判定流程见 [backend/README.md](backend/README.md)。
- 语义层的离线入口是 `scripts/reconstruct_dynanav_slam_map.py`（用录制的 LIO 估计重建点层）与 `scripts/query_scene_map.py`（读快照并过滤）；当前 HEAD 的 DynaNav 在线 `publish_cloud` 调用点传的是 `None` mapper，在线 adapter 未接线（`git grep oracle_mapper` 只命中参数与定义）。

## 验证与测试入口 / 配置注意

- 后端单测（合成世界，纯 numpy/scipy）：`tests/unit/` 下的 [test_slam_backend_backend.py](../../../tests/unit/test_slam_backend_backend.py)、[test_slam_backend_config_and_imu_patch.py](../../../tests/unit/test_slam_backend_config_and_imu_patch.py)、[test_slam_backend_correction.py](../../../tests/unit/test_slam_backend_correction.py)、[test_slam_backend_map_store.py](../../../tests/unit/test_slam_backend_map_store.py)、[test_slam_backend_pose_graph.py](../../../tests/unit/test_slam_backend_pose_graph.py)、[test_slam_backend_registration.py](../../../tests/unit/test_slam_backend_registration.py)、[test_slam_backend_scan_context.py](../../../tests/unit/test_slam_backend_scan_context.py)、[test_slam_backend_spool.py](../../../tests/unit/test_slam_backend_spool.py)，共用 [tests/unit/slam_backend_fixtures.py](../../../tests/unit/slam_backend_fixtures.py)（30 m × 20 m 合成房间与 360° 雷达）。
- 原生 spool 对接回归（需要 g++）：[tests/regression/test_snapshot_bridge.py](../../../tests/regression/test_snapshot_bridge.py) 编译并运行真实的 C++ `snapshot_bridge`，再用 `keyframes.read_keyframe` 解码。
- 语义层：[tests/unit/test_layered_mapping.py](../../../tests/unit/test_layered_mapping.py) 20 个用例；[tests/unit/test_dynanav_source_snapshot.py](../../../tests/unit/test_dynanav_source_snapshot.py) 用 AST 断言来源快照包含 `semantic_mapping/query.py` 与 `scripts/query_scene_map.py`。
- 全量 CPU 测试：`PYTHONPATH=src python3 -B -m unittest discover -s tests/unit`。
- 配置：后端阈值集中在 `BackendConfig`，可由 `node.py --config <json>` 经 `BackendConfig.from_json` 严格加载（未知键/非法值直接报错）。`scripts/run_dynanav_native_exploration.sh` 默认将 `configs/localization_mapping/slam_combined_lidar_gravity_ba.json`（室内平地重力校准 + 在线滑窗/全局定向平面 BA）冻结复制到 `$RUN/configuration/slam_backend_config.json` 并通过 `--config` 传入 `node.py`；可通过 `--backend-config <path>` 覆盖（如室外坡道场景使用 `configs/localization_mapping/slam_combined_lidar_ba_outdoor.json`）。开启 `--backend-pose` 时规划与采集改订阅 `/dynanav/backend/corrected_odometry`；仅传 `--truth-pose` 时不启动本模块，而 `--truth-pose --with-slam-observer` 仍会启动前端与后端。先验地图用环境变量 `PRIOR_MAP` 传给启动脚本，再由脚本转成 `--prior-map`；`--save-map` 指向 `$RUN/map`（`MapStore.save` 先写临时目录再原子替换），启动器退出时留足 `90s` 宽限等待排空、`finalize()` 与存图完成。
- 本机只做 `compileall` 与纯 CPU 测试：ROS 节点、真实 FAST-LIVO2 吞吐、回环正确性与先验重定位都需要 Linux + Isaac/ROS 环境，未在本次文档盘点中运行。
