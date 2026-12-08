# 04 · 记忆系统第一视角架构总览（工具接口 + 主动触发 + 因果演进）

> 如果只从“VLM 决策或仲裁循环”看，记忆很容易被误认为几个孤立的辅助工具。本文把**记忆系统作为一等公民**，完整串联从 **Phase 5 Base → B3（混合因果账本）→ B4（树图检索与 Delta 流）→ B7/B8（4D 动态追踪与具身闭环）** 以及 **B5（离线真值级重建导出）** 的四代演进、双出口交互契约（被动查询 vs 主动触发）与跨分支排障表。

---

## 1. 四代记忆系统演进模块图

```mermaid
flowchart LR
  subgraph G1["第一代 Phase 5 Base (B1 / SKG 在用)"]
    KFS["TextureKeyframeSelector"] --> HMS["HierarchicalMemoryStore (L0-L3 拓扑与物体)"]
    HMS --> GRM["GlobalRegionMemory (region_summaries 分区档案)"]
    SKG["backend_adapter.py + KeyframeSceneGraph (36扇区 LOS + 两阶段原子同步)"] -. "结构约束范式" .-> HMS
  end

  subgraph G2["第二代 B3: feat/memory-hybrid-store-build"]
    CML["CausalMemoryLedger (只追加幂等 + 单调 revision + 负存在3条件)"] --> HS["HybridSceneStore (极大矩形平面 + Surface Nets + DetailPointResidual)"]
    HS --> BVH["_AnchorBVH (回环仅改 T_world_anchor, 零重建射线求交)"]
    BVH --> OCCG["occlusion_eval (check_adr0005_mesh_occlusion_gate)"]
  end

  subgraph G3["第三代 B4: feat/memory-tree-graph-retrieval"]
    CML & HS --> TGR["TreeGraphRetriever"]
    TGR --> IND["AppearanceMatrixIndex (0重算) + SubmapLocalVoxelIndex (0.75m 局部体素)"]
    TGR --> TG["HierarchicalMemoryTree (5层多父) + SpatioTemporalMemoryGraph (4边扩散)"]
    TGR --> RNK["InstanceRerankerHead (7维无坐标重排)"]
    TGR --> SDS["SceneDeltaStream (strict因果订阅 + 驱逐检测)"]
  end

  subgraph G4["第四代 B7/B8: 4D 动态追踪与具身闭环 (接通 B2)"]
    FDT["FourDObjectTracker (自由射线清零 + 延迟消歧 + 关节运动学门)"] --> FMB["FourDMemoryBridge"]
    FMB <--> TGR
    FMB -->|"SceneDelta(target_stale/candidate)"| LOOP["FourDEmbodiedLoop + LoopClearanceGate + B2 EventDrivenTaskArbiter"]
  end

  G1 -->|"因果账本与网格升级"| G2 -->|"位姿无关树图检索与增量流"| G3 -->|"时序动态实例与反手抢占"| G4
  G2 -->|"离线派生 Mesh / PBR / 2DGS (B5)"| B5["offline_recon_assets (Hunyuan3D + GravityLockedSurfaceAligner + COLMAP)"]
```

---

## 2. 统一双出口数据流图（被动工具查询 + 主动事件触发）

> 记忆系统的核心设计在于**双出口**：一方面响应 Agent（B1）的显式检索、读写与停前校验（**被动工具出口**）；另一方面在 SLAM 后端回环、遮挡消除或动态体出现/移走时，通过 `SceneDeltaStream` 主动反推仲裁器（B2/B8）执行抢占、取消或 Fork 消歧（**主动触发出口**）。

```mermaid
flowchart TD
  IN["传感器输入 (RGB + Depth + LiDAR + OdomPose + SLAM pose_revision)"] -->|"写入前置"| GATE1["语义与因果入账门: 禁用真值源; system_learned_ns 延迟入队; observation_time_ns <= step_time_ns"]
  GATE1 --> VIS["L2 视觉与动态过滤: SAM3 + SigLIP(:8114) / PerPointDynamicLidarFilter + IMM"]
  VIS --> STORE["L3 记忆中枢: CausalMemoryLedger + HybridSceneStore + TreeGraphRetriever + FourDObjectTracker"]

  STORE -->|"出口 A1: query_world / retrieve"| PASS1["粗到细 + 5层树剪枝 -> 0.75m 局部体素 -> 4边图2跳扩散 -> 7维重排 -> Top-2 deferred 2D 框补扫"]
  STORE -->|"出口 A2: get_evidence / update_belief"| PASS2["get_evidence 附加 L3 原图/pose_xyz/区域档案; update_belief 写入 update_object_belief 状态笔记"]
  STORE -->|"出口 A3: finish_task -> verify_stop_claim / validate_stop_with_4d_memory"| PASS3["停前门控: 当前帧共识 + 混淆集过滤 + Mesh 遮挡门控(B3) + pose_revision 对齐(B8)"]
  PASS1 & PASS2 & PASS3 --> AGT["B1 Habitat VLM / 主干规划 Agent"]

  STORE -->|"回环重投影 on_loop_closure"| UPD["仅刷新 SubmapPoseRevision 与脏子图坐标 (外观/里程边 0 重算)"]
  UPD -->|"出口 B: FourDMemoryBridge / SceneDeltaStream"| CHK{"三条件 + causal_valid + pose_revision 检查"}
  CHK -->|"not_visible 或 pending_ambiguity"| NOOP["严格沉默 (仅更新元数据, 绝不取消导航)"]
  CHK -->|"observed_empty_at_old_pose (in_fov & !occluded & within_range)"| ACT1["emit target_stale -> Arbiter cancel(wake_main_agent=True)"]
  CHK -->|"target_candidate (observed 且 conf >= 0.75)"| ACT2["emit target_candidate -> Arbiter preempt 新目标"]
  CHK -->|"B8 活跃目标已消歧 identity_swapped"| PRE_SW["FourDEmbodiedLoop: identity_swapped_reroute -> Arbiter preempt"]
  CHK -->|"其余 identity_swapped / pending / junction_approaching"| ACT3["触发轻量 AsyncDecisionRunner Fork 消歧"]
  ACT1 & ACT2 & PRE_SW & ACT3 --> ARB["B2 DynaNavAdapter / B8 FourDEmbodiedLoop"]
```

---

## 3. 各分支记忆能力与当前断点对照矩阵

| 分支 | 记忆写入能力 | 记忆消费方式 | 当前尚未接通的断点（Gap） |
|---|---|---|---|
| **Base (`feat/static-memory-streaming`)** | `TextureKeyframeSelector` + `HierarchicalMemoryStore` (`L0-L3`) + `GlobalRegionMemory` | `memory_goal_candidates`, `coarse_to_fine_search`, `filter_candidates` | 无因果版本戳、`observed_empty` 误判防护较弱、世界坐标随回环整体漂移 |
| **B1 (`feat/agent-habitat-benchmarks`)** | 沿用 Base；`ingest_sensor_frame` 仅在 `run_baseline_vision` 对**前视 RGB** 跑 SAM 3，仅晋升的关键帧写 SigLIP embedding | Agent 显式调 `query_world` (`deferred_scan_keyframes` Top-2 仅返 L3 框与原图，不写 `ObjectNode`)、`get_evidence`、`update_belief`，并经 `finish_task` 内部触发 `verify_stop_claim` | ① 环视 left/right/rear 未入 SAM3 记忆库；② 前沿 `F*` 未用 SigLIP 打分；③ 尚未合入 B3 Mesh 遮挡与 B4 7维重排 |
| **B2 (`feat/agent-streaming-monitor`)** | 自身无独立 3D 记忆写入；可挂外部 `memory_store` | 调 `HierarchicalMemoryStore.filter_candidates` 与 `l0_global_topology`；通过 `scene_delta_provider` 消费 `SceneDelta` | `B4 TreeGraphRetriever` 未直接实现 `filter_candidates`/`l0_global_topology`；纯 B2 需外部注入 `scene_delta_provider` |
| **B3 (`feat/memory-hybrid-store-build`)** | `CausalMemoryLedger` + `HybridSceneStore`（平面片+Surface Nets+0.06m 残差） | `_AnchorBVH` 零重建射线求交、`check_adr0005_mesh_occlusion_gate` | 无在线动力学追踪，未接 DynaNav 执行器 |
| **B4 (`feat/memory-tree-graph-retrieval`)** | 复用 B3；索引完全绑定局部子图 `observation_id` 与 `0.75m` 体素 | `TreeGraphRetriever.retrieve`（树剪枝+体素+图扩散+7维重排）+ `SceneDeltaStream` | 仅静态语义增量流，尚缺 4D 自由射线擦除与运动学拟合 |
| **B5 (`exp/recon-3d-mesh-assets`)** | 只读消费 B3 `CausalMemoryLedger` 与 `HybridSceneStore` | 离线网格清洁、Hunyuan3D/原型补全、锁重力 7-DoF 对齐、导出 PBR / COLMAP / 2DGS | 严格离线链路，不进入在线控制环 |
| **SKG (`feat/semantic-keyframe-graph`)** | 流式消费 `MapStore`（`backend_adapter.py` 36 扇区 LOS + 斜坡 NMS 分层） | `sync_backend_loop_update` 两阶段原子同步与房间/门洞迁移 | 已沉淀为空间层次范式，B4/B8 沿用其局部坐标原则 |
| **B7 (`feat/4d-object-seg-tracking`)** | 动态点云 + B3 `CausalMemoryLedger`（缺子图自动补 `rev=0`） | `FourDObjectTracker`: 剥离回环平移、延迟消歧、3D Ray-AABB、铰接模型 | 无 Agent 邮箱决策闭环（输出至 `FourDInstanceSnapshot` 为止） |
| **B8 (`feat/4d-memory-and-embodied-loop`)** | 完整串联 B7 写入 + B4 `TreeGraphRetriever` 存储 | `FourDMemoryBridge` 发 `SceneDelta` 驱动 B2 `EventDrivenTaskArbiter` + `LoopClearanceGate` + `validate_stop_with_4d_memory` | 尚未与 Habitat VLM（B1）三榜评测框架双向统一 |

---

## 4. 跨分支记忆故障模式与定位速查表

| 故障症状 | 所属层与分支 | 根因检查点与真实符号 | 期望回退 / 修复依据 |
|---|---|---|---|
| **遮挡后目标被误删（假空置 `observed_empty`）** | B3 / B7 | ① `CausalMemoryLedger.evaluate_negative_existence(in_fov, occluded, within_range)` 3 布尔门；② `kinematics.py` (`evaluate_free_ray_visibility`): `clearing_rays>=3 and hitting_rays==0`，同时统计 `occluded_before_box_rays` 与遮挡时间窗 | 账本 3 布尔缺任一即降级 `not_visible`；4D 射线仅在满足自由清除且未处于 `dt <= 2.5s` 遮挡窗口时才判空置（否则退回 `not_visible` / `occluded_predicted`），严禁发 `target_stale` |
| **SLAM 回环跳变后目标误报“物体自己移动”** | B4 / B7 / B8 | `estimate_background_shift`（B7）与 `FourDMemoryBridge.sync_from_tracker`（B8 按**当前最新 `pose_revision=rev`** 解析前一观测子图 `prev.submap_id` 的 `T_ws_prev` 做重投影对比 `snap.world_center_xyz`；同子图直接比对 `local_center_xyz`） | 必须剥离回环整体位姿变化后真实位移 `>= move_threshold_m` 才触发 `moved_from_old_pose` |
| **未来观测/未提交推理污染历史记忆查询** | B3 / B4 / B7 | `observation_time_ns > step_time_ns` 违约；`system_learned_ns > step_time_ns`（入 `_deferred_observations`）；`TreeGraphRetriever` 边过滤 `is_stale_at(as_of_ns)` | B3/B7 前向时间抛 `ValueError`；延迟推理结果仅在 `step_time_ns >= system_learned_ns` 后刷新释放 |
| **B1 在环视看到目标却报告“记忆中找不到 / `no_matching_target_in_memory`”** | B1 | `HabitatWorldDaemon.ingest_sensor_frame` 仅跑前视 SAM3；`query_world` 仅通过 `deferred_scan_keyframes` 扫描 Top-2 L3 原图返回 2D 框，不补写入 `ObjectNode` | 在 B1 下靠 `query_world` + `goto_pixel` / 再靠近重认，或按 `E-MEM-2` 验证 B1 接入环视 SAM3 / B4 检索 |
| **B2 / B8 收到 `SceneDelta` 后误停或忽略抢占** | B2 / B8 | `arbiter.py` (`SceneDelta.is_valid`): 检查 `causal_valid`、`pose_revision >= segment.active_pose_revision`、`valid_until_s`；`target_preempt_confidence=0.75` | `not_visible` 严格跳过；`STOP` 在运行期降级为可恢复 `cancel`；过期 `revision` 静默丢弃 |
| **树剪枝过严导致跨层/多路径目标查不到** | B4 | `HierarchicalMemoryTree.prune_candidates` 若剪枝结果为空触发 `fallback_triggered=True` 转全局检索 | 检查软归属边界与 `min_branch_score`（默认 `0.15`）；回退全库不应吞异常 |
| **`SceneDeltaStream` 长期未消费发生丢帧** | B4 | `SceneDeltaStream` 环形缓冲区满驱逐已未读事件，严格消费者抛出 `SceneDeltaGapError`（暴露 `missing_seq` / `first_retained_seq`） | 消费方需按 `resync_cursor` + `poll_since` / `poll_causal` 补齐 `seq`，不得静默跳过断层 |
| **B5 离线网格导出混入多版本重叠点云** | B5 | `offline_recon_assets/mesh_derivation.py`: 若 `HybridSceneStore` 含混合前缀或 `requires_ledger_replay=True` | 自动拒绝直接切片，强制从 `CausalMemoryLedger` 按 `(as_of_ns, pose_revision)` 重放前缀 |
