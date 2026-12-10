# semantic_mapping：来源绑定的语义点层与关键帧场景图

本包是纯 CPU 的语义地图与场景图实现：包含两层互补能力——(1) `core.py` 持有静态/动态/未知点层、对象 ID 与可查询对象表；(2) `scene_graph.py` + `backend_adapter.py` 提供以 SLAM 关键帧位姿为锚点的层次化 3D 场景图（楼层、楼梯、房间、门洞、对象），支持回环位姿重投影、显式双图原子同步、流式 `MapStore` 构图与只读查询。本包**不含** ROS、模拟器、检测器、网络或模型加载依赖，导入即用、无副作用。

盘点日期 2026-11-29（分支 `feat/4d-memory-and-embodied-loop`）。

## 模块定位与架构层级

- 架构层级：第 3 层「定位建图」下的语义子包（隶属 [localization_mapping](../README.md)），同时属于 Agent 感知与控制介入层的只读数据面。
- 输入：
  - 点层侧：`Observation`（点、`T_map_sensor`、epoch/sequence、frame/标定、`pose_source`）与可选 `PointMask`（逐点 `UNKNOWN/STATIC/DYNAMIC`、instance ID、标签、provenance）；查询侧输入 `LayeredMap.save()` 写出的 JSON 快照。
  - 场景图侧：`MapStore` 或磁盘目录（`map.json` + `.npz`，含子目录相对路径如 `keyframes/kf_*.npz`）以及可选的 `interactive_frames/index.jsonl` RGB 索引（支持 `stamp_ns` / `source_time_s` / `stamp_s` 与 `rgb_path` / `path` / `image_path`，逐行容错跳过坏行并对迁移归档路径回退到索引同目录 basename）。
- 输出：
  - 点层：`integrate()` 返回导航点云与按状态切分的点/索引；`snapshot()`/`save()` 产出 schema `layered_observed_map/v1`。
  - 场景图：`save()` 产出 schema `keyframe_scene_graph/v1`；`query()` 产出 `keyframe_scene_graph_query/v1`；`compact_agent_summary()` 产出 `keyframe_scene_graph_summary/v1`。
- 上游/下游与**当前接线状态**：
  - 离线入口：`scripts/build_semantic_scene_graph.py`（流式读取 `MapStore` 目录构建场景图并输出紧凑摘要/JSON）、`scripts/reconstruct_dynanav_slam_map.py`（用录制的 LIO 估计重建点层）、`scripts/query_scene_map.py`（读快照查询）。
  - 在线接线状态：**当前仓库在线后端循环（`backend/backend.py`）只更新 `MapStore.update_poses`，尚未自动调用 `sync_backend_loop_update`**（`git grep -n 'sync_backend_loop_update(' -- src scripts` 只命中 `backend_adapter.py` 定义）；回环同步目前通过显式调用 `sync_backend_loop_update(...)` 触发，在线 `publish_cloud` 的 `oracle_mapper` 参数仍传 `None`。
- 边界：不做感知推理（不跑检测/分割、不读图像/ROS/Isaac），mask 与对象检测由调用方给出；不把 oracle 结果重标为 learned；查询只读，不授予导航/执行器权限。

## 当前文件夹结构

```text
src/embodied_navigation/localization_mapping/semantic_mapping/
├── memory_ir/           # 不可变事件日志、因果切片与按需物化视图
├── README.md            # 本文件
├── __init__.py          # 唯一门面：重导出核心、因果底账、混合存储、场景图与评测接口
├── core.py              # 点层、对象关联、修订/重投影、SE(3) 校验、快照与原子保存
├── causal_memory.py     # 不可变 observation_id 因果底账、SE(3) 不变过程链、推理先验与 16-bit 深度 PNG
├── four_d_tracking/     # 4D 物体分割与跨帧跟踪子包（__init__.py 门面、types.py 契约与类型、kinematics.py 几何与运动学、tracker.py FourDObjectTracker）
│   ├── __init__.py      # 统一重导出常量、dataclass、运动学函数与 FourDObjectTracker（显式 __all__）
│   ├── types.py         # Schema 常量、校验/几何辅助函数与 10 个核心 dataclass
│   ├── kinematics.py    # 背景平移剥离、3D Slab 射线穿空、Kabsch SE(3)、刚体/铰接拟合与门控行人骨架
│   └── tracker.py       # FourDObjectTracker：因果状态演化、交叉解歧与 DynamicOccupancyRecord 桥接
├── four_d_eval.py       # 同输入 4D 基准套件（15cm 平移防误报、穿空 vs 遮挡、交叉解歧、铰接门升格、停步行人）
├── four_d_memory_bridge.py # 4D 跟踪 ↔ Tree/Graph 记忆查改与 SceneDelta/DynamicOccupancy 因果桥接器
├── scene_delta.py       # 跨主线 SceneDeltaStream（严格区分 not_visible / observed_empty_at_old_pose / identity_swapped）与重排头
├── tree_graph_retrieval/# 分层树 + 4 边时空图检索子包（_common / indices / tree / graph / retriever / eval_smoke / __init__）
├── hybrid_store/        # 混合空间记忆子包（__init__ / types / planes / raycast_io / store，共 1,527 行）
│   ├── __init__.py      # 门面重导出 HybridSceneStore 及 5 类几何 dataclass
│   ├── types.py         # 锚点坐标变换与 PlanarMeshPatch / DetailPointResidual / HybridObjectRecord / SupportSurfaceMeta / SkeletonEdge
│   ├── planes.py        # 孔洞保留的平面四边网格分解与地板/天花板/墙体结构压片
│   ├── contact.py       # 有限三角面距离、细节残差与支撑多边形相交
│   ├── raycast_io.py    # 锚局部 BVH、双面射线首交与几何持久化
│   └── store.py         # HybridSceneStore 构图、骨架接入、回环刚性重投影与统计
├── occlusion_dataset.py # 观测局部点云、深度标定、候选可用时间和冻结位姿快照
├── occlusion_eval.py    # 离线因果遮挡重排对照（纯 Patch / 体素射线 / 深度重投影 / Mesh 首交）
├── offline_recon_assets/  # 离线连通 Mesh 派生、原型去重、Hunyuan3D 补全、重力锁定配准、PBR/COLMAP/2DGS 导出
│   ├── __init__.py        # 门面重导出
│   ├── _common.py         # schema 常量、串行 GPU 锁与公共几何/路径工具
│   ├── mesh_derivation.py # 连通 Mesh 清洗、法向一致、OBJ/MTL 与因果记忆派生
│   ├── completion_align.py# 原型库去重、Hunyuan3D 补全与重力锁定 4-DoF+3 尺度配准
│   ├── pbr_colmap_export.py # PBR/USDA 资产包、COLMAP 导出与 2DGS/PGSR 串行对照
│   └── smoke.py           # 纯 CPU 端到端冒烟基准
├── offline_recon_eval.py   # 离线 3D 几何评测器（3D Voxel IoU / 双向 Chamfer / F-score / Free-Space 侵入率）
├── scene_graph/         # 关键帧锚定 3D 场景图子包（models / topology / graph / __init__，共 1,810 行）
│   ├── __init__.py      # 29 行：门面重导出 7 个公开符号
│   ├── models.py        # 208 行：5 类图节点/边 dataclass 与几何/校验辅助
│   ├── topology.py      # 854 行：楼层聚类、房间分割、门洞与图拓扑重构
│   └── graph.py         # 719 行：KeyframeSceneGraph 增删改查、重投影、查询与序列化
├── hierarchical_memory/ # L0–L3 四层子地图检索、黑名单与前置 STOP 校验子包（types / retrieval / store / __init__，共 2,573 行）
│   ├── __init__.py      # 59 行：门面重导出（含全部外部引用 helper）
│   ├── types.py         # 524 行：常量、文本/向量 helper 与 5 个核心 dataclass
│   ├── retrieval.py     # 1,006 行：L0–L3 检索、粗到精扩散、摘要与 STOP 校验
│   └── store.py         # 984 行：HierarchicalMemoryStore 状态写入、黑名单与持久序列化
├── object_mesh_memory.py  # 纯 LiDAR Surface Nets 物体网格下界基线（L4 几何对照）
├── region_memory.py     # 几何连通 + 语义全局区域划分与事件驱动摘要归档
├── texture_keyframe_selector.py # 表面可见度增量纹理关键帧准入与延迟 Set-Cover 剪枝
├── backend_adapter.py   # MapStore 流式/内存构图、RGB 索引容错解析、净空估计与原子双图同步
├── query.py             # 只读确定性点层快照过滤与结构化上下文
├── scheduler.py         # 传感器时钟上的语义准入
└── tree_graph_retrieval/  # 分层树 + 4 边时空图检索子包（保持原导入路径与门面 __all__）
    ├── __init__.py        # 子包门面：重导出全部 21 个公开符号
    ├── _common.py         # 边类型/树层级常量与几何/文本辅助函数
    ├── indices.py         # AppearanceMatrixIndex（O(Nd) 精确外观矩阵）与 SubmapLocalVoxelIndex
    ├── tree.py            # HierarchicalMemoryTree（多父节点 + 全局永不失败回退）
    ├── graph.py           # SpatioTemporalMemoryGraph（4 类显式边 + 有界 h-hop 扩散）
    ├── retriever.py       # TreeGraphRetriever 统一检索、重排与 SceneDelta 发射
    └── eval_smoke.py      # 离线确定性 CPU smoke 套件与 paired eval 入口
```

含 `scene_graph/`、`hierarchical_memory/`、`hybrid_store/`、`tree_graph_retrieval/`、`offline_recon_assets/` 等子包与本 README。
34 个跟踪文件（14 个顶层 `.py` + `scene_graph/` 4 个 `.py` + `hierarchical_memory/` 4 个 `.py` + `four_d_tracking/` 4 个 `.py` + `tree_graph_retrieval/` 7 个 `.py` + 本 README）。

## 逐文件职责

| 文件 | 核心职责 | 关键接口/入口 |
| --- | --- | --- |
| [README.md](README.md) | 本文件：定位、文件清单、规则、显式同步契约、离线 CLI 与测试。 | — |
| [__init__.py](__init__.py) | 唯一门面：重导出 `LayeredMap`、`Observation`、`PointMask`、`KeyframeSceneGraph`、`RgbIndexReport`、`build_scene_graph_from_map_dir`、`build_scene_graph_from_map_store`、`sync_backend_loop_update` 等。 | `from embodied_navigation.localization_mapping.semantic_mapping import KeyframeSceneGraph, ...` |
| [core.py](core.py) | 点层与对象表：两个 frozen dataclass 与 `LayeredMap`；提供 `validate_rigid_pose` 校验有限刚体 SE(3) 矩阵。 | `Observation`、`PointMask`、`LayeredMap`、`read_snapshot`、`validate_rigid_pose` |
| [causal_memory.py](causal_memory.py) | 唯一权威因果记忆底账：`ImmutableObservation`、`SubmapPoseRevision`、`EpisodicTrajectoryEdge`（SE(3) 刚体不变步间位移链）、`ReasoningPrior`、`AppearanceRecord`（仅按 `observation_id` 索引，严禁拼世界坐标）、`InstanceObservationLink`（迟到视觉仅归属源 `frame_id`）、严格前缀查询（零未来泄漏）及 16-bit 毫米压缩深度 PNG 编解码。 | `CausalMemoryLedger`、`ImmutableObservation`、`EpisodicTrajectoryEdge`、`ReasoningPrior`、`save_depth_16bit_png`、`load_depth_16bit_png`、`backproject_depth_16bit_to_points` |
| [hybrid_store/](hybrid_store/__init__.py) | Mesh + 细部点云残差 + 支撑面/骨架混合存储子包：大面地板/墙体/天花板压缩为关键帧锚定 4 顶点平面 Mesh，前景物体构网并保留超容差残差点云，自动提取支撑平面与拓扑/运动学骨架边，回环复用各锚局部 BVH，更新受影响实体的位姿与支撑关系，以叶节点向量化 Möller–Trumbore 计算首交。 | `HybridSceneStore`、`PlanarMeshPatch`、`DetailPointResidual`、`HybridObjectRecord`、`SupportSurfaceMeta`、`SkeletonEdge` |
| [occlusion_eval.py](occlusion_eval.py) | 离线遮挡重排对比基准（纯 CPU）：同因果前缀对比纯 Patch、3D 体素射线、历史深度重投影与局部 Mesh 首交（孔洞显式输出 `unknown`），分别报告四项数值门槛以及 ADR-0005 留出验收资格。 | `evaluate_occlusion_rerank_benchmark`、`check_adr0005_mesh_occlusion_gate`、`CausalVoxelRaycaster`、`check_occlusion_mesh_first_hit` |
| [offline_recon_assets/](offline_recon_assets/__init__.py) | 纯离线旁路 3D 重建与资产出口子包（`_common.py`、`mesh_derivation.py`、`completion_align.py`、`pbr_colmap_export.py`、`smoke.py`）：从因果底账派生连通 Mesh（焊接/去噪/法向一致/$O(1)$ 重投影）、原型去重、`Hunyuan3D` 补全与重力锁定 4-DoF+3 尺度配准、PBR/USDA 资产包与 COLMAP / `2DGS`/`PGSR` 串行对照接口。 | `derive_connected_meshes_from_memory`、`ObjectPrototypeLibrary`、`Hunyuan3DCompletionBackend`、`GravityLockedSurfaceAligner`、`export_pbr_asset_bundle`、`export_colmap_dataset`、`TwoDGSComparisonRunner` |
| [offline_recon_eval.py](offline_recon_eval.py) | 纯 CPU 离线 3D 几何评测器：零坐标偏置 Voxel IoU（表面/闭合体素）、面积加权双向 Chamfer & F-score、Möller–Trumbore Free-Space 侵入率与存储/耗时统计。 | `OfflineReconEvaluator`、`compute_voxel_iou`、`compute_chamfer_metrics`、`compute_free_space_intrusion`、`FreeSpaceRay` |
| [four_d_tracking/](four_d_tracking/__init__.py) | 4D 物体分割、跨帧跟踪与因果状态演化包（`types.py`、`kinematics.py`、`tracker.py`、`__init__.py`）：用 `observation_id` 桥接 `track_id` ↔ `instance_id` 并拆存 `movable_class / current_motion_evidence / last_existence_evidence`；同一 `pose_revision` 下剥离静态背景平移 $\Delta t_{\text{bg}}$；3D Slab 自由射线穿空判定 `observed_empty_at_old_pose` vs `not_visible`；交叉遮挡 `pending_ambiguity -> identity_swapped`；Kabsch SE(3) 刚体、留出验证门控的铰接旋转/滑动模型及门控可选分段行人骨架。 | `FourDObjectTracker`、`FourDObservationInput`、`FourDTrackingConfig`、`evaluate_free_ray_visibility`、`fit_articulated_model_with_heldout_gate`、`fit_person_segmented_skeleton` |
| [four_d_eval.py](four_d_eval.py) | 同输入 4D 评测基准套件：对比 `naive_static_memory` 与 `causal_4d_tracking` 在 5 大场景（15 cm 回环平推防误报、家具搬移穿空 vs 遮挡保活、交叉遮挡解歧、铰接门升格 vs 静止半开门拒绝、停步行人防融墙与遮挡 ID 连续）的指标与 MOT/IDF1。 | `run_4d_benchmark_suite`、`eval_loop_shift_15cm`、`eval_moved_and_occluded`、`eval_crossing_ambiguity_swap`、`eval_articulated_door_vs_static`、`eval_stopped_pedestrian_and_occlusion` |
| [four_d_memory_bridge.py](four_d_memory_bridge.py) | 4D 跟踪 ↔ Tree/Graph 记忆查改与因果桥接器：将 `observed_empty_at_old_pose`、搬移、`identity_swapped`、`present_measured` 与回环修正同步刷新 `TreeGraphRetriever` 并发射因果对齐 `SceneDelta`（`not_visible`/`pending_ambiguity` 零误删）；并提供 `export_dynamic_occupancy_dicts` 严格按 `as_of_ns` 导出分支 6/7 动态占据契约。 | `FourDMemoryBridge`、`export_dynamic_occupancy_dicts`、`FOUR_D_MEMORY_BRIDGE_SCHEMA` |
| [scene_delta.py](scene_delta.py) | 轻量跨主线 `SceneDeltaStream` 与纯 CPU `InstanceRerankerHead`（支持 pairwise 逻辑回归拟合、同屋硬负例评测与因果前缀 `poll_causal`）。 | `SceneDelta`、`SceneDeltaStream`、`InstanceRerankerHead` |
| [tree_graph_retrieval/](tree_graph_retrieval/__init__.py) | 分层树 + 4 边时空图检索子包（按 `_common` / `indices` / `tree` / `graph` / `retriever` / `eval_smoke` 单向 DAG 拆分，支持回环零重算）。 | `AppearanceMatrixIndex`、`SubmapLocalVoxelIndex`、`HierarchicalMemoryTree`、`SpatioTemporalMemoryGraph`、`TreeGraphRetriever`、`run_tree_graph_eval` |
| [hybrid_store/](hybrid_store/__init__.py) | Mesh + 细部点云残差 + 支撑面/骨架混合存储子包（`types` / `planes` / `raycast_io` / `store` / `__init__`）：大面地板/墙体/天花板压缩为关键帧锚定 4 顶点平面 Mesh，前景物体构网并保留超容差残差点云，自动提取支撑平面与拓扑/运动学骨架边，支持回环 O(1) 刚性重投影与向量化 Möller–Trumbore 首交查询。 | `HybridSceneStore`、`PlanarMeshPatch`、`DetailPointResidual`、`HybridObjectRecord`、`SupportSurfaceMeta`、`SkeletonEdge` |
| [occlusion_eval.py](occlusion_eval.py) | 离线遮挡重排对比基准（纯 CPU）：同因果前缀对比纯 Patch、3D 体素射线、历史深度重投影与局部 Mesh 首交（孔洞显式输出 `unknown`），按 ADR-0005 四项预注册门槛自动判定是否接入检索重排。 | `evaluate_occlusion_rerank_benchmark`、`check_adr0005_mesh_occlusion_gate`、`CausalVoxelRaycaster`、`check_occlusion_mesh_first_hit` |
| [scene_graph/](scene_graph/__init__.py) | 关键帧锚定 3D 场景图子包（`models` / `topology` / `graph` / `__init__`）：按连续轨迹分段与局部纵坡 `\|dz/ds\|` 聚类楼层并做 Z 平移不变峰抑制（跨 epoch/时间断层不连楼梯）；用 `cKDTree` + 轨迹邻接/跨轨迹自由空间守卫与扇区视线检查分割房间；按瓶颈局部接触与轨迹穿越顺序建门洞（持久化 `bottleneck_anchor_ids`）；支持引用完整性校验、空间距离过滤查询与幂等/拓扑自愈重投影。 | `KeyframeSceneGraph`、`FloorNode`、`StairEdge`、`RoomNode`、`DoorwayEdge`、`ObjectNode` |
| [hierarchical_memory/](hierarchical_memory/__init__.py) | 四层子地图检索、认知账本与 Zone 覆盖度子包（`types` / `retrieval` / `store` / `__init__`，共 `2,573` 行）：`L0` 全局拓扑 → `L1` 房间/Zone 摘要（默认 `zone_radius_m=3.2` 球距聚类，`close_views >= 2` 标为 `inspected_closeup`，否则 `glimpsed`）→ `L2` 物体与失败黑名单（`map_revision`、`stale`、`epistemic_status=tentative\|confirmed\|refuted`、默认 `fusion_radius_m=0.75` 内抑制 `refuted_labels` 同位置重建、认知改标将 `producer` 改为 `agent_relabeled`）→ `L3` 按需关键帧 RGB；提供 `Attempt & Failure Ledger` 候选过滤与 `verify_stop_claim` 几何/生产者门控（具体拦截范围由调用方传入 `excluded_producers`）。 | `HierarchicalMemoryStore`、`ZoneCoverageMeta`、`AttemptRecord`、`StopVerificationResult`、`update_object_belief`、`record_zone_observation`、`zone_coverage_summary` |
| [object_mesh_memory.py](object_mesh_memory.py) | 纯 LiDAR Surface Nets 物体级 3D 网格与关键帧锚定空间记忆基线（L4 纯几何下界对照）。 | `build_object_mesh_memory` |
| [backend_adapter.py](backend_adapter.py) | 后端桥接：逐扇区净空估计（无有效点云返回 `None` 未知）；`load_rgb_index_report` 容错解析；`build_scene_graph_from_map_dir` 调用 `MapStore.iter_keyframes_from_dir` 逐帧流式构图；`sync_backend_loop_update` 显式双图原子同步。 | `estimate_keyframe_clearance_m`、`estimate_keyframe_clearance_profile`、`load_rgb_index_report`、`load_rgb_index`、`build_scene_graph_from_map_dir`、`build_scene_graph_from_map_store`、`sync_backend_loop_update` |
| [query.py](query.py) | 只读、确定性快照过滤：`select`/`context_text`（schema `observed_scene_map_query/v1`）。 | `select`、`context_text` |
| [scheduler.py](scheduler.py) | 传感器时钟上的语义准入（周期/事件/epoch）。 | `SemanticScheduler.request/complete` |

## 离线遮挡评测数据契约

`PYTHONPATH=src python3 scripts/eval_mesh_occlusion_rerank.py --dataset "$RUN/dataset.json"` 读取 `embodied_navigation.occlusion_dataset.v2`。顶层 `scenes` 按场景 ID 索引，`samples` 列出查询。可运行样例见 [专项测试](../../../../tests/unit/test_occlusion_snapshot_eval.py)。

- 场景声明 `split`（`held_out`、`development` 或 `smoke`）。每个 `observations` 条目保存采集与可用时刻、子图 ID、机身局部点和可选的配对深度。当前深度标定模型 `body_forward_axial_depth_m` 使用机身 +X 轴向米制深度、方形像素、水平视场角和相机高度。深度条目必须匹配观测 ID、采集时刻、标定 ID 和图像尺寸。
- 每个 `pose_snapshots` 条目保存发布时间和该次发布的观测位姿。样本记录 `as_of_ns`、`pose_snapshot_id`、源视点、局部视点坐标与查询 ID。候选记录源观测、局部表面采样点、几何及特征的可用时刻。四种方法在截断后共享候选与坐标。旧世界坐标数据仍可做诊断，报告标记 `unverified_world_geometry`。
- 一条射线的距离容差为基础容差加量程的 1%。有效射线覆盖至少二分之一、其中至少四分之三有提前首交时抑制候选。覆盖不足或结论混合时保留外观顺序。报告区分畅通视线与距离容差内的表面匹配。
- `visible_top1` 以全部已评查询为分母，`conditional_visible_top1` 以初始候选含可见真值的查询为分母。`metrics_pass` 使用未舍入的指标。`eligible_for_enable` 还要求至少三个留出场景、120 个唯一有效查询–视点对、完整证据与有效分母。同一场景内按查询 ID 和视点观测 ID 去重，内容冲突会报错。
- 查询延迟按前缀首次查询和复用查询分别统计。前缀构建耗时、进程峰值驻留内存和前缀几何数组峰值字节数分别报告。运行 `--smoke` 可验证同帧点云与深度的四法链路。

## 显式同步契约（`sync_backend_loop_update`）

调用方将后端回环位姿同步至 `KeyframeSceneGraph` 与可选 `LayeredMap` 时遵守以下契约：

- **批前原子校验**：先校验全部输入位姿为合法 SE(3)、合成目标传感器位姿，并核对所有匹配锚点的修订号；任意锚点遇到过期修订或同修订号冲突位姿时立即抛 `ValueError`，在修改任一图之前原子拒绝。
- **修订号规则**：未传 `revision`（默认 `None`）时，取 `LayeredMap` 当前最大锚点修订号 `+1` 单调递增；重复投递相同修订号且位姿一致时幂等跳过。
- **观测锚点映射与外参合成**：支持 `anchor_to_keyframe_map`（如将 `rgbd:{seq}` 映射到后端 `{epoch}:{seq}`）与 `T_keyframe_sensor`（默认单位阵，支持单矩阵或按锚点字典），按 `T_map_sensor = T_map_keyframe @ T_keyframe_sensor` 合成后更新 `LayeredMap`。关联与外参可随 `KeyframeSceneGraph` 持久化。

## 磁盘布局、离线 CLI 与查询入口

- **MapStore 磁盘布局（`localization_mapping/backend/map_store.py`）**：`map.json`（schema `embodied_navigation_map/v1`）允许平铺（`kf_1_0.npz`）或地图目录内子目录相对路径（`keyframes/kf_1_0.npz`），加载与流式读取（`MapStore.iter_keyframes_from_dir`）均校验路径位于地图目录内并保留子目录结构。
- **场景图离线构建 CLI**：

  ```bash
  PYTHONPATH=src python3 scripts/build_semantic_scene_graph.py \
      --map-dir "$RUN/map" \
      [--rgb-index-jsonl "$RUN/capture/interactive_frames/index.jsonl"] \
      [--output "$RUN/scene_graph.json"] [--summary]
  ```

  CLI 通过 `build_scene_graph_from_map_dir` 流式逐帧提取净空并立即释放点云，显著降低大规模地图的峰值内存；RGB 索引中的坏行号与跳过数会输出至 `stderr`。
- **点层离线 CLI**：`scripts/reconstruct_dynanav_slam_map.py` 与 `scripts/query_scene_map.py`。
- **Phase 1 & 2 因果记忆、混合存储与 Tree+Graph 检索模块（ADR-0005）**：
  - `causal_memory.py`：`CausalMemoryLedger` 统一不可变 `observation_id` 底账、`EpisodicTrajectoryEdge`（SE(3) 刚体不变过程链）、`ReasoningPrior`（推理先验）与版本化 `(submap_id, pose_revision)` 位姿修订。
  - `hybrid_store.py`：`HybridSceneStore` 大平面 Mesh 压缩 + 细部点云残差 + 关键帧锚定 + 骨架/支撑平面元信息与回环同步重投影。
  - `occlusion_eval.py` / `scripts/eval_mesh_occlusion_rerank.py`：局部 Mesh 首交遮挡过滤 vs 深度重投影/体素射线离线对比评测。
  - `tree_graph_retrieval/`（`_common.py` / `indices.py` / `tree.py` / `graph.py` / `retriever.py` / `eval_smoke.py`） / `scripts/eval_memory_tree_graph.py`：`AppearanceMatrixIndex`（严格 `observation_id` 索引、O(Nd) 精确矩阵乘、回环零外观重算）、`SubmapLocalVoxelIndex`、`HierarchicalMemoryTree`（多父节点 + 全局永不失败回退）与 `SpatioTemporalMemoryGraph`（4 类显式边 + 有界 `h`-hop 扩散 + 严格因果前缀零未来泄漏）。
  - `scene_delta.py`：轻量跨主线 `SceneDeltaStream`（`place_discovered` / `target_candidate` / `target_stale`，严格区分 `not_visible` / `observed_empty_at_old_pose` / `identity_swapped`）与纯 CPU `InstanceRerankerHead`（支持 pairwise 逻辑回归拟合、权重读写及同房间硬负例 / persistent-vs-cleared 配对评测）。
- **4D 物体分割与跟踪离线烟雾评测 CLI**：`PYTHONPATH=src python3 -B scripts/eval_4d_object_tracking.py --smoke`。
- **全栈 4D 具身闭环离线烟雾评测 CLI**：`PYTHONPATH=src python3 -B scripts/eval_4d_embodied_loop.py --smoke`。

## 验证与测试入口 / 配置注意

- 点层单测：[tests/unit/test_layered_mapping.py](../../../../tests/unit/test_layered_mapping.py)。
- 因果底账与混合存储单测：[tests/unit/test_causal_hybrid_memory_store.py](../../../../tests/unit/test_causal_hybrid_memory_store.py)。
- Tree+Graph 检索与 SceneDelta/Reranker 单测：[tests/unit/test_tree_graph_retrieval.py](../../../../tests/unit/test_tree_graph_retrieval.py)。
- 4D 物体跟踪与因果状态单测：[tests/unit/test_4d_object_tracking.py](../../../../tests/unit/test_4d_object_tracking.py)。
- 全栈 4D 闭环与因果桥接单测：[tests/unit/test_4d_embodied_loop.py](../../../../tests/unit/test_4d_embodied_loop.py)。
- 场景图与后端适配单测：[tests/unit/test_semantic_scene_graph.py](../../../../tests/unit/test_semantic_scene_graph.py)，覆盖斜坡/漂移平台楼层聚类、Z 平移不变性、跨 epoch/时间断层不连楼梯、门洞锚点持久化与重投影、房间拆分/迁移/幂等、走廊相邻建边、平行双走廊隔墙防穿墙、未知净空 `None`、流式子目录读取与路径越界拒绝、RGB 索引容错与归档解析、SE(3)/引用完整性校验、远距离空间查询过滤、代表图上限以及双图原子同步/外参合成。
- 全量 CPU 测试：`PYTHONPATH=src python3 -B -m unittest discover -s tests/unit`。
- 配置：本包**不读环境变量**、不写日志框架；所有阈值均为方法/构造器关键字参数默认值，调用方可显式覆盖。
