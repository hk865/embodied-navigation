# 05 · 四分支统一可信地图技术栈与冻结契约（2026-12-12）

> 本文档面向 `main @ 20019d7` 之上并行推进的四条特性分支——`feat/verified-map-core`、`feat/degeneracy-adaptive-slam`、`feat/map-derived-planning` 与 `feat/layout-topology-agent-tools`——系统梳理统一可信地图底座的**单向无环依赖架构**、**跨端冻结契约**、**各分支模块清单与实测边界**，以及合入 `main` 前仍待收口的真实联调缺口。
>
> **引用口径说明**：四条特性分支目前尚未合入 `main`（本分支 `docs/verified-map-architecture` 基于 `main @ 20019d7`）。因此本文档中仅存在于上述四分支的代码路径均以反引号标注，不创建相对 Markdown 链接；完整交付收据与原始日志存于 `$PROJECT_DATA_ROOT/embodied-navigation/runs/`。

---

## 1. 全局架构总览与单向无环依赖

统一技术栈在七层架构之上确立了**唯一权威地图写入者（`VerifiedMapCore`）**与**跨端不可变切片契约（`SnapshotKey`）**。所有几何与语义事实均以静态不变的局部观测（锚点帧坐标）写入追加日志，回环或重定位仅发布单调递增的 `pose_revision` 与锚点位姿映射；下游 SLAM 选点、规划衍生场、2.5D 布局拓扑与具身 Agent 工具一律消费同一原子切片，避免传统在线地图在回环重投影时产生鬼影残余或跨线程读写撕裂。

```mermaid
flowchart TD
  GEO["common/geometry (camera / lie / pose_buffer / rigid)"]
  TYPES["verified_map/types.py & contracts.py (SnapshotKey / EvidenceRef / LifecycleState / UnifiedMapView)"]
  MEMIR["semantic_mapping/memory_ir (SpatioTemporalMemoryLog / map_events.py / codec.py)"]
  CORE["Branch 1: VerifiedMapCore (core.py / moments.py / spatial_index.py / evidence.py / lifecycle.py / objects.py / projection.py / storage.py)"]

  SLAM["Branch 2: degeneracy-adaptive-slam (observability / information_selection / modality_scheduler / map_core_bridge / pose_health / adaptive_scan / fast_livo2 patch)"]
  PLAN["Branch 3: map-derived-planning (PlannerMapView / support_layers / distance_fields / dynamic_clearance / reachability / local_trajectory / habitat_unprivileged)"]
  LAYOUT["Branch 4: layout-topology-agent-tools (Layout25DView / partition / doorways / relations / skeleton / fingerprint / layout_floorplan)"]

  AGENT_ADAPT["agent/contracts & adapters & embodied_tools (LayoutWorldPort / query_layout / navigate_layout / AdvisoryFinishHook)"]
  AGENT_RT["agent/runtime (隔离纯运行时编排, 不导入下层)"]

  GEO --> TYPES
  TYPES --> MEMIR
  MEMIR --> CORE
  CORE --> SLAM
  CORE --> PLAN
  CORE --> LAYOUT
  SLAM -->|"PoseHealth & 锚点位姿修订"| CORE
  SLAM -->|"PoseHealth 协方差与退化谱"| PLAN
  LAYOUT -->|"AnchorConstellation & RoomFingerprint"| SLAM
  LAYOUT -->|"TargetResolution (D* / R* / 站位)"| PLAN
  PLAN -->|"RouteResult 五态报价与执行"| AGENT_ADAPT
  LAYOUT -->|"Layout25DView & compact_digest"| AGENT_ADAPT
  AGENT_RT -.->|"仅通过 ToolCall / ToolResult 与契约端口解耦"| AGENT_ADAPT
```

### 依赖隔离与施工红线

1. **单向无环边界**：`common/geometry` → `verified_map/{types,contracts}` → `semantic_mapping/memory_ir` → `VerifiedMapCore` → 下游三大消费/协同域（SLAM、规划、布局拓扑）→ `agent/` 适配器与工具；`agent/runtime` 保持严格隔离，不导入任何下层定位、规划或仿真实现；下层各包不反向导入 `agent/`。
2. **并行期结构化子类型兼容**：在四分支合入前，Branch 2/3/4 不触碰 `verified_map/*.py`，而是在各自边界通过 `typing.Protocol`（例如 `map_core_bridge.py`、`map_view.py`、`layout/models.py` 中的 `SnapshotKey` / `UnifiedMapView` / `VerifiedMapSnapshot` 协议）匹配字段名与签名，保证合入后零冲突直连。
3. **双时间轴与版本号隔离**：全部接口强制分离物理采样时间 `observed_ns` 与系统可知/发布时间 `learned_ns` / `published_ns`；位姿演进使用单调整数 `pose_revision`，禁止用墙钟或旧图索引替代。
4. **双 Python 版本与架构守卫**：全部生产代码兼容 Habitat Python 3.9.19 与系统 Python 3.12.3（`from __future__ import annotations` + `typing`），并保持 AST 模块导入环为 `0`、单 Python 文件 `<= 105,000` 字节、普通 CLI 脚本 `<= 290` 行。

---

## 2. 跨四分支统一冻结契约精要

### 2.1 `SnapshotKey`、`EvidenceRef` 与 `AnchorContribution`（10 标量点矩与精确重分桶）

1. **`SnapshotKey`（`frozen=True`）**：锁定 `(map_id, session_id, epoch, end_offset, as_of_ns, pose_revision, config_digest)` 七元组。其中 `end_offset` 锁定追加日志的完整事务边界，确保同一历史切片在后续帧或迟到事件到达后永不漂移。
2. **`EvidenceRef`（`frozen=True`）**：携带 `(event_id, observation_id, capture_id, anchor_id, observed_ns, learned_ns, source_kind, calib_ref, block_digest)`。每次传感采集分配唯一不可变 `capture_id`，同一捕获的多相机视角或重试共享同一 `capture_id`，对同一空间单元最多投一票，杜绝单帧重采样刷票。
3. **`AnchorContribution`（`frozen=True`）与 10 标量 `float64` 点矩**：
   - 将局部平面点簇的加权齐次外积 $\sum w_i [x_i, y_i, z_i, 1]^\top [x_i, y_i, z_i, 1]$ 压缩为固定顺序的 10 元组 `moment10`：`(Qxx, Qxy, Qxz, Qyy, Qyz, Qzz, qx, qy, qz, s)`。
   - **同桶 $O(1)$ 合同变换**（`moments.py` 中 `transform_moments(moment10, T_W_K)`）：当锚点位姿 $T_{W,K}$ 更新且贡献仍落于同一体素桶时，直接在 `float64` 上执行 $4 \times 4$ 矩阵合同变换 $T_{W,K} M T_{W,K}^\top$，计算量与点数无关。
   - **跨体素边界精确重分桶**（`spatial_index.py` 中 `project_contribution`）：若回环位姿修正导致原局部包围盒跨越目标世界体素边界，系统从不可变的成员块（`member_block` 与 `LocalSurfaceSupportEvent.members`）按成员点坐标重新分桶聚合，彻底消除体素跨越边界时的“切分重影”（如双锚 `0.30 m` 墙移重投）。

### 2.2 `LifecycleState`、截断对数几率与规划效果映射

在 `verified_map/types.py` 与 `verified_map/lifecycle.py`（`LifecycleConfig`）中冻结了四态生命周期与确定性转移规则：

- **四态枚举**：`LifecycleState = Literal["candidate", "verified", "tentative", "evicted"]`
- **截断对数几率（`log_odds`）**：区间截断于 `[-3.5, +3.5]`，初始 `0.0`；单个独立 `capture_id` 投票增量为 `l_hit = +0.85`、`l_clear = -1.20`、`l_occluded = 0.0`、`l_unknown = 0.0`（同捕获内同时命中与擦边穿空时以命中胜出）。
- **状态转移门槛**（全由冻结 `LifecycleConfig` 注入，严禁环境变量开关）：
  - `candidate -> verified`：自最近可靠穿空后，至少 `5` 个独立 `capture_id`（`verify_hits=5`）、时间跨度 `>= 500_000_000 ns`（`0.5 s`）、`log_odds >= 2.0`，且满足几何一致性。
  - `verified -> tentative`：可靠穿空后 `log_odds <= 1.5` 或自上次可靠命中起累计 `>= 2` 次独立可靠穿空。
  - `tentative -> evicted`：自最后可靠命中起累计 `>= 4` 次独立可靠穿空且 `log_odds <= -1.0`；`occluded` 与 `unknown` 不计入穿空，防止遮挡导致静态结构被误逐出。已逐出实体若重新获命中，重置为 `candidate` 并须完整重走准入窗口。
- **静态门控与穷举规划效果**：
  - `static_gate_weight(state)`：`verified -> 1.0`，其余三态（`candidate` / `tentative` / `evicted`）一律返回 `0.0`。
  - `planning_effect(state)` 穷举映射：
    - `verified -> "persistent_support_or_static_obstacle"`（可作持久行走支撑或静态障碍）
    - `candidate -> "immediate_obstacle_no_support"`（可作近场即时避障/制动，绝不授予持久通行支撑）
    - `tentative -> "immediate_obstacle_no_support"`（可作近场临时避障/制动，绝不授予持久通行支撑）
    - `evicted -> "revoke_old_static_handoff_4d"`（撤销旧静态支撑与占用贡献，并移交 4D 轨迹与变化历史）

### 2.3 `VerifiedSurfaceCluster`、`VerifiedObjectPrimitive` 与 `VerifiedVoxelState`

1. **`VerifiedSurfaceCluster`（`frozen=True`）**：承载多锚点合并的物理面组 `physical_group_id`、世界系拟合中心 `center_W`、指向观测侧的单位法向 `normal_W` 与截距 `offset_W`（满足 `normal_W · center_W + offset_W == 0`）、特征值 `scatter_eigenvalues`、3×3 切空间+法向距协方差 `plane_cov`、锚点局部有限多边形 `local_polygon` / `holes`、`role: SurfaceRole`（`floor` / `support_surface` / `wall` / `stair_tread` / `stair_riser` / `other`）、`map_role: MapRole`（`permanent` / `semi_static_aux`）、`state` 与 `static_prior`。
2. **`VerifiedObjectPrimitive`（`frozen=True`）**：
   - 表达 9-DoF 刚体基元（`T_K_object`、`half_axes_m`、`shape_kind: Literal["obb", "ellipsoid"]`、`orientation_observable: Tuple[bool, bool, bool]` 与重投影后世界系 `T_W_object`），按对称轴可观性（如球/圆柱旋转对称轴）对齐方向误差。
   - **Khronos 双时钟存在段**：以 `generation: int` 与 `[tau_first_ns, tau_last_ns]` 划分对象存在段（附加 `last_positive_ns`、`first_clear_ns`、`closed_learned_ns`），同一实例移走再出现时递增 `generation` 并保留可追踪 `track_ref`。
   - **对数域贝叶斯语义与静态软先验**（`objects.py` 中 `semantic_posterior` 与 `static_prior`）：同一 `capture_id` 内多视角取算术平均后再按相关权重 $\beta$ 在对数域累加，防止同一帧多角度图像重复放大似然；按类别稳定性表（结构面 `0.95`、可动家具/车辆 `0.25`、行人/动态体 `0.05`、未知默认中性 `0.5`）计算连续静态先验并与 `static_gate_weight(state)` 相乘形成联合权重 `SemanticFactors.weight`。
3. **`VerifiedVoxelState`（`frozen=True`）**：记录体素 `cell`、三态 `occupancy: Literal["unknown", "free", "occupied"]`、`log_odds`、`hit_captures`、`clear_since_hit`、`recent_obstacle_until_ns` 与完整 `evidence` 引用，保证“未观测未知”与“穿空自由”严格区分，近场 `candidate` 障碍不污染持久支撑但仍触发即时避障。

### 2.4 `PoseHealth`、6-DoF 白化尺度与三矩阵分离

在 `localization_mapping/backend/pose_health.py` 与 `observability.py` 中冻结：

1. **统一参考点与 6-DoF 白化尺度**：将所有旋转/平移扰动统一到机体原点与统一 `tangent_order`（默认 `"rot_B_trans_W"`、`perturbation_side="right"`），引入冻结白化尺度矩阵
   $$D = \operatorname{diag}(\ell_0^{-1} I_3, I_3), \quad \ell_0 = 2.0\text{ m}$$
   映射后构造统一量纲的信息矩阵 $\widetilde{H} = D^\top H_{\text{geom}} D$，使 `PoseHealth.normalized_eigenvalues` 与 `weak_directions` 具有米制与物理尺度一致的退化判据。
2. **共享物理面 3×3 Schur 消元与三矩阵严格分离**：
   - 对同一物理平面（切平面两角度 + 有向法距共 3 维潜变量），`observability.py` 中 `schur_plane` 通过 3×3 Schur 补消去面潜变量并计入历史面法向协方差传播（`normal_noise_coefficients`），产出真实反映永久几何可观测性的有效信息矩阵 $\widetilde{H}_{\text{geom,eff}}$。
   - 严格区分三套矩阵：**永久 `Verified` 消元信息 $\widetilde{H}_{\text{geom,eff}}$**、**固定面独立近似 $\widetilde{H}_{\text{independent}}$**，以及**叠加先验与模态调度后的求解总系统**。退化谱判定仅基于永久几何有效矩阵，防止“重复采点自嗨”或“临时动态物体伪装健康几何”。
3. **`PoseHealth` 契约**：同步携带双时间戳（`stamp_ns` / `available_ns` / `valid_until_ns`）、`pose_revision`、白化谱 `normalized_eigenvalues`、弱方向基 `weak_directions`、`permanent_geometry_status`（`well_conditioned` / `degenerate` / `insufficient_coverage`）、`tracking_status_after_aid`（`well_conditioned` / `aided` / `degraded` / `lost`）、分列贡献 `aid_gains`（`semi_static_aux` / `texture` / `proprio`）与溯源 `source_snapshot_key`。

### 2.5 `PlannerMapView` 与 `RouteResult` 五态契约

在 `planning/map_view.py`、`planning/support_layers.py`、`planning/distance_fields.py`、`planning/dynamic_clearance.py` 与 `planning/reachability.py` 中冻结：

1. **增量原子切片（`PlannerMapView`）**：订阅 `UnifiedMapView`，按 `anchor_id` 粒度局部撤换支撑与占据贡献，维护瓦片化增量 2.5D ESDF 与多层可通行支撑（区分 `floor`、`stair_tread` 与普通 `support_surface`，且 `candidate` / `tentative` 永不授予持久支撑）。
2. **`TargetAssessment` 与 `RouteResult` 五态集合**：
   - `status` 固定为 `{"reachable", "approach_only", "blocked", "unknown", "stale"}`。
   - **严禁伪造度量**：`blocked`（含 `reason` 细分 `unreachable` / `static_obstacle` / `dynamic_obstacle` / `non_walking_surface` / `localization_margin` / `localization_lost`）与 `unknown` / `stale` 状态下，`geodesic_m` 返回 `None`，绝不编造有限测地线长度。
   - **定位边界耦合**：沿局部距离场法向投影 `PoseHealth` 边缘协方差（`node_clearance` 与 `dynamic_clearance.py`），结合制动距离与动态预测轨计算方向安全余量。
   - **控制撤销链**：当执行期间 `pose_revision` 更新或出现新 `candidate` 障碍落入已下发扫掠体积时，DynaNav `planner_map_bridge.py` / `DiscreteFollower` / `ContinuousFollower` 在下发下一控制或离散动作前立即撤销残余样条并清零速度。

### 2.6 `Layout25DView`、`D*`/`R*` 导航工具与纯提醒契约

在 `semantic_mapping/layout/` 与 `agent/tools/embodied_tools/layout.py` 中冻结：

1. **`Layout25DView`（`layout/view.py` & `layout/models.py`）**：暴露同一切片下的 `floors`、`walls`、`support_surfaces`、`stairs`、`objects`、`doors`（`Doorway`）、`rooms`（`Room`）、`relations`（`SpatialRelation`，支持 `on_top_of`、`against_wall`、`next_to`、`inside_room`）、`id_migrations`（`IdMigration`，追踪房间合并或分裂）与 `snapshot_key`。
2. **跨端接口**：
   - `resolve_target(ref, snapshot) -> TargetResolution`：解析 `doorway_id` / `room_id` / `object_id`，对门洞依机器人当前观察侧区分 `near_anchor` 与 `far_anchor`；若 `intent="cross"` 但远侧尚未知则返回 `approach_only`（`reason="far_side_unknown"`），待补测远侧支撑后再返回 `resolved`。
   - `anchor_constellation(room_id)` & `room_fingerprint(room_id)`（`layout/fingerprint.py`）：输出同版房间锚点星座与几何指纹供 SLAM 粗重定位消费。
   - `compact_digest(max_bytes=5600)`（`layout/digest.py`）：同时受 ASCII JSON 长度与 UTF-8 字节数双重 `<= 5600` 硬预算约束。
3. **`D*` 与 `R*` 工具契约与纯提醒结束钩子**：
   - `LAYOUT_NAV_PROPERTIES` 约束 `doorway_id` 匹配 `^D[0-9]+$`、`room_id` 匹配 `^R[0-9]+$`；`selector_error` 严格禁止在同一调用中混用多个目标选择器，并限制 `intent`（`approach` / `cross`）仅可用于 `doorway_id`。
   - `navigate_layout` 在执行中途若发现 `SnapshotKey` 变更，最多自动在同代局部重试重报 `25` 次并核验 `doorway_crossed` 有向穿门几何。
   - **纯提醒无门禁**：`agent/tools/verifiers.py` 中 `AdvisoryFinishHook.__call__` 保持恒返回 `allowed=True`，零真值 `semantic_sensor` 读取；前置提醒统一由 `agent/tools/embodied_tools/advisories.py`（`build_reminders` / `layout_reminders`）写入工具回执 `reminders` 字段，`ReportFinishVerifier` 与 `agent/runtime/loop_clearance_gate.py` 各自保留原有职责。

---

## 3. 四分支模块清单、原生补丁与 diff 统计

四分支均基于 `main @ 20019d7` 并行开发，文件所有权互不重叠。以下全部文件数、增删行与 SHA 均实测自对应 worktree 的 `git diff --stat 20019d7..HEAD`。

| 分支与提交 SHA | diff 统计（vs `20019d7`） | 核心新增/修改模块 | 原生代码与补丁 | 数据卷验收收据 |
|---|---|---|---|---|
| `feat/verified-map-core`<br>`2893b73a905c3e823d8967f6623fff3548ceb07e` | `31 files changed, 4005 insertions(+), 132 deletions(-)` | `localization_mapping/verified_map/{__init__,types,contracts,moments,spatial_index,evidence,lifecycle,objects,projection,core,storage}.py`；`semantic_mapping/memory_ir/{__init__,events,log,views,values,codec,map_events}.py`；`semantic_mapping/{causal_memory,backend_adapter,four_d_memory_bridge}.py`；`four_d_tracking/{tracker,history}.py` | 无（纯 Python + NumPy/SciPy） | `$PROJECT_DATA_ROOT/embodied-navigation/runs/verified-map-core/stage2-MVZt5Lbo/RECEIPT.md` |
| `feat/degeneracy-adaptive-slam`<br>`9a4b8e35341323f542e412c5846fd6463030d57c`（含 `24b62c8..9a4b8e3`） | `50 files changed, 5438 insertions(+), 332 deletions(-)` | `localization_mapping/backend/{observability,information_selection,modality_scheduler,map_core_bridge,pose_health,consistency_metrics,adaptive_scan,odometry_output,raw_scan_spool,surfaces,baseline_benchmark,evaluation,backend,node,optimizer,loop_proposer,verifier,scan_preprocessor,planar_ba,keyframes,registration,static_landmarks,session,config,accel,map_store,factor_graph}.py`；`localization_mapping/fast_livo2_source.py`；`perception/dynamic_lidar_filter.py`；`proprio_observer/{b6_bridge,contract,joint_ekf}.py`；`scripts/eval_slam_{backend,baselines}.py` | `third_party/fast_livo2/patches/0013-adaptive-scan-evidence.patch`；`localization_mapping/backend/_cpp/{plane_information.hpp,plane_information.cpp,slam_backend_accel.cpp}` | `$PROJECT_DATA_ROOT/embodied-navigation/runs/degeneracy-adaptive-slam/20261212T202259Z-9a4b8e353/manifest.json` |
| `feat/map-derived-planning`<br>`1624f95` | `41 files changed, 5714 insertions(+), 423 deletions(-)` | `planning/{map_view,support_layers,distance_fields,dynamic_clearance,reachability,local_trajectory,scan_handoff,scan_source}.py`；`planning/pct/measured_tomogram.py`；`planning/exploration/{waypoint_candidates.py,habitat/occupancy_grid.py}`；`localization_mapping/rgbd_odometry.py`；`navigation/{continuous_follower,habitat_discrete,robogauge/route_tracker}.py`；`simulation/dynanav/{planner_map_bridge,native_waypoints,pct_scan_waypoints,pct_scan_worker}.py` 与 `operator_map/{accumulator,grid,snapshot_view}.py`；`agent/adapters/{habitat_unprivileged,habitat_multi_arm_pool,habitat_official_episodes,habitat_official_episodes_metrics}.py` 与 `habitat_runner/{runner,sim_helpers,stepping}.py`；`agent/tools/habitat_scorer.py`；`docker/{build_native,verify_native_sources}.py` | `third_party/pct/patches/directed_support_edges.patch`；`third_party/scan/patches/zz_planner_voxel_updates.patch` | `$PROJECT_DATA_ROOT/embodied-navigation/runs/map-derived-planning/20261212T193124Z/manifest.json`（及 `20261212T194925Z-native/manifest.json`） |
| `feat/layout-topology-agent-tools`<br>`2a54997` | `50 files changed, 5944 insertions(+), 119 deletions(-)` | `localization_mapping/semantic_mapping/layout/{__init__,models,view,surfaces,relations,skeleton,partition,fingerprint,doorways,wall_sections,digest,contact_union,geometry,rgbd_evidence,rgbd_objects}.py`；`semantic_mapping/hybrid_store/{types,contact,planes}.py`；`semantic_mapping/scene_graph/{models,graph,topology}.py`；`semantic_mapping/region_memory.py`；`hierarchical_memory/retrieval.py`；`tree_graph_retrieval/retriever.py`；`visualization/layout_floorplan.py`；`planning/exploration/habitat/floorplan.py`；`agent/contracts/world.py`；`agent/tools/observation_views.py`；`agent/tools/embodied_tools/{layout,builder,context,memory_vision,navigation,advisories}.py`；`agent/adapters/{dynanav_adapter,four_d_loop_wiring,habitat_daemon,habitat_daemon_causal,habitat_daemon_ingest}.py`；`agent/prompts/embodied_prompts.py`；`scripts/dynanav_exploration.py`；`.agents/skills/dynanav-explore/SKILL.md` | 无（纯 Python + 既有端口适配） | `$PROJECT_DATA_ROOT/embodied-navigation/runs/layout-topology-stage-two/20261212T193135Z/RECEIPT.md` |

### 各分支在独立 LF 检出上的已验证范围汇总

- **`feat/verified-map-core @ 2893b73`**：Python 3.12.3 架构守卫 `5/5`、全量单测 `1,478` 通过（`7` 跳过、`3` 缺 `torch` 错误——在 PyTorch 环境复核 `28` 通过 / `1` 跳过）、全量回归 `61` 通过（`3` 跳过）；Habitat Python 3.9.19 新增套件 `45/45` 通过。验证了 `0.30 m` 双锚墙重影消除、未动射线重放、历史快照不漂移、3 个持久化恢复中断边界、128 次单帧行人入骨架为 `0`、128 次遮挡误降权为 `0` 及完整窗口恢复 `128/128`。
- **`feat/degeneracy-adaptive-slam @ 9a4b8e3`**：双 Python 环境新增单测与回归均 `60/60` 通过、架构守卫 `5/5`；Python 3.12.3 全量单测 `1,492` 通过（`7` 跳过、`3` 缺 `torch` 导入错误，与 `20019d7` 一致）、全量回归 `62/65`（`3` 环境跳过、`0` 失败）；PyTorch 2.8.0 本体套件 `28` 通过（`1` 跳过）。后端加速库与 FAST-LIVO2 三个构建补丁在 ROS Jazzy + `g++ 13.3` 下实编通过（`libfast_livo2_core.so` SHA256 `4bcd0e2b7433576a817059f539d74837365ee98bf96064acebbde5b5a3dba237`）。已在真实 `2893b73` 上完成 8 帧 254 条射线交接、位姿修订 `6 -> 7` 恢复及先验读写前缀隔离联调。
- **`feat/map-derived-planning @ 1624f95`**：双解释器新增单测与回归 `43/43`、相关测试 `174/174`、架构守卫 `5/5`；Python 3.12 全量单测 `1,485` 项（仅既有 `3` 缺 `torch` 错误与 `7` 跳过）、回归 `62/65`（`3` 跳过）。验证了 1,000 次修订（含 250 次门框跨瓦片横移 `0.30 m`）增量 ESDF 与全量重建最大差值 `0 m`、10,000 次控制撤销重放零非零越权输出、真实 ROS 2 `candidate` 障碍撤销样条、`habitat_unprivileged.py` 对 `pathfinder`/真位姿/语义传感器越权调用为 `0`，以及 HM3D `00770` 同起点四臂实测与相邻特性分支真实切片/门洞目标 0.6 m 路线互联。
- **`feat/layout-topology-agent-tools @ 2a54997`**：双环境新增用例 `55/55`、架构守卫 `5/5`；Python 3.12.3 全量单测 `1,472` 通过（`7` 跳过、`3` 缺 `torch` 错误）、全量回归 `77` 通过（`3` 跳过）；PyTorch 复核 `28/29`（`1` 跳过）。`habitat_daemon_causal.py` 维持 `93,777 B`（低于 `96 KB` 上限），`scripts/dynanav_exploration.py` 维持 `124` 行。验证了走廊侧发现未知门、`approach_only -> reachable` 两阶段穿门、步进中换版安全制动与 `AdvisoryFinishHook` 恒放行回归。

---

## 4. 已验证进展与诚实边界（含 `exp/verified-map-integration @ 4fe5ae7`）

以下为当前联合集成工作树 `exp/verified-map-integration @ 4fe5ae7`（已合入 4 特性分支 + 文档分支，并纳入 `ffbb044` 与 `4fe5ae7` 联调修复；尚未并入 `main`）的真实状态：

1. **已打通的跨分支联调修复（`4fe5ae7`）**：
   - **增量投影与延迟 BVH**：`SpatialIndex` 延迟构建 BVH、`Projection.build` 与 `derived_updates` 改为基于脏锚点/脏栅格/脏实体/脏声明的写时复制增量更新，`M3DGR_Dynamic03` 第 59 帧单次提交耗时从 `3.296 s` 降至 `0.108 s`（30.5×）。
   - **Habitat 离散步进引导桥与原生 ROS 2 冒烟**：`SensorEpisodeStepper` 默认挂载 `VerifiedMapSliceProvider`，`make_sensor_episode` 新增 `step_duration_s=0.25` 离散时钟，`DepthCalibration.floor_visible_unprivileged()` 使 HM3D `00801` 解锁实移 `1.146 m`（`verified=9`）；`tests/native/dynanav_pct_scan/ros_smoke.py` 接入 `PlannerMapBridge` 快照，普通跟踪与紧急障碍制动均通过。
   - **真实数据量化验证**：1,916-KF V4 `18.4 / 14.2 mm`、`M3DGR Dynamic02 → Dynamic01` 独立交叉标定严口径 `b6_dynamic_3layer` `301.62 mm / Z 3.98 mm`、外参对齐后 `M3DGR Dynamic01/02` 静态保留 `93.7%–94.4%`、HM3D `00801` 导出 133 个连通 3D 实体与 4,000 点 COLMAP 均已完成（详见 `$PROJECT_DATA_ROOT/embodied-navigation/runs/20261213-verified-map-e2e-validation/REPORT.md`）。
2. **仍需继续攻克的诚实差距**：
   - **`evaluate_tum_against_gt` 的 `legacy_unversioned` 历史兼容兜底**：仅当所有协议/轨迹类型参数全缺省且被基线测试调用时触发，待合入收口阶段统一迁移。
   - **Habitat 广角 `hfov=160°` 里程计漂移**：在 `floor_visible_unprivileged()` 下 `RGBDOdometry` 第 10 步触发 `localization_lost`（`1.741 m`），且已转正面暂归为 `support_surface` 而非 `floor/wall`（`rooms=0`），后续须解耦窄视场里程计与广角地面检测。
   - **上游 `projection.py`/`map_view.py` 未转正地面光栅化**：`VerifiedMapSliceProvider` 暂通过归一化规避自阻塞，后续应在上游区分地面支持切片；`rgbd_evidence.py` 的 `12×12` 广角射线稀疏问题同理。
   - **Isaac Sim 动态行人全链路物理闭环与 GOAT/OVON 去特权大样本扩样**：即将开展本机 Isaac Sim 动态行人实时闭环，GOAT/OVON 未见建筑去特权扩样仍待补跑。
