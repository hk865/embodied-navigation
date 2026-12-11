# 03 · 4D 语义感知与主动 SLAM 分支架构图谱（4 条分支与串联边界）

> 2026-12-11 代码定位。Habitat 导航结束由 `agent/tools/verifiers.py` 的 `AdvisoryFinishHook` 放行，`ReportFinishVerifier` 仍校验报告摘要，前置提醒来自 `agent/tools/embodied_tools/advisories.py`；4D 具身闭环仍独立保留 `agent/runtime/loop_clearance_gate.py`（`LoopClearanceGate` 与 `validate_stop_with_4d_memory`）。历史图中由 `SlamBackend.ingest` 统一承接的后端实现已拆薄为 301 行 `backend/backend.py` + 6 个核心运行模块（`scan_preprocessor.py`、`loop_proposer.py`、`verifier.py`、`factor_graph.py`、`optimizer.py`、`session.py`）与 2 个辅助模块（`config.py`、`trajectory_metrics.py`），公共几何拆为 `common/geometry/`，4D 与因果账本共用 `semantic_mapping/memory_ir/` 时空记忆日志；详见[架构总索引](README.md)与[后端模块说明](../../src/embodied_navigation/localization_mapping/backend/README.md)。以下保留 12-03 历史分支的符号、阈值与排障图。

> 覆盖分支：`feat/4d-object-seg-tracking`（`01e45f5`）、`feat/4d-memory-and-embodied-loop`（`7941d3c`）、`feat/agent-preemptable-active-slam`（`8aebc95`）、`feat/semantic-keyframe-graph`（`46e0b48`）。

---

## 一、`feat/4d-object-seg-tracking`（`01e45f5`）

### 1.1 模块图

```mermaid
flowchart LR
  subgraph L2["L2 感知与动态前端 (perception/)"]
    DLF["dynamic_lidar_filter.py :: PerPointDynamicLidarFilter"]
    DTE["dynamic_track_estimator.py :: DynamicTrackIMMTracker + TangentialPhotometricUpdater"]
  end
  subgraph L3["L3 后端与 4D 语义建图 (localization_mapping/)"]
    SB["backend/backend.py :: SlamBackend"]
    CML["semantic_mapping/causal_memory.py :: CausalMemoryLedger"]
    FDT["four_d_tracking/tracker.py :: FourDObjectTracker"]
    FDK["four_d_tracking/kinematics.py :: Ray-AABB / Kabsch / Articulated"]
    HS["hybrid_store/ :: HybridSceneStore"]
  end
  DLF -->|"static_points_ref"| SB
  DLF -->|"dynamic_points_world"| DTE -->|"DynamicOccupancyRecord (track_id)"| FDT
  SB -->|"SubmapPoseRevision / localization_health()"| FDT
  FDT -->|"publish_submap_pose / record_observation / link_instance_to_observation"| CML
  FDT <-->|"estimate_background_shift / evaluate_free_ray_visibility / fit_*"| FDK
  FDT -->|"to_scene_deltas / query_state"| HS
```

### 1.2 端到端数据流图

```mermaid
sequenceDiagram
  participant L as "PerPointDynamicLidarFilter + IMM"
  participant S as "SlamBackend"
  participant T as "FourDObjectTracker"
  participant K as "kinematics.py"
  participant C as "CausalMemoryLedger"

  L->>S: "filter_scan(points_lidar, point_times_s, Se3Trajectory)"
  alt "static_count < 8"
    S-->>S: "跳过建图 skipped_reason=insufficient_static_points"
  else "static_count >= 8"
    S->>S: "_map_step / _relocalize_step(static_lidar)"
  end
  L->>T: "step_observations(FourDObservationInput)"
  Note over T: "因果门: observation_time_ns > step_time_ns 抛 ValueError"
  alt "system_learned_ns > step_time_ns"
    T-->>T: "压入 _deferred_observations, 零未来泄漏"
  else "system_learned_ns <= step_time_ns"
    T->>C: "缺 submap_id 时自动补发 publish_submap_pose(rev=0, eye(4))"
    T->>C: "record_observation + attach_appearance_embedding"
    T->>K: "estimate_background_shift 剥离回环平移 -> Hungarian 代价匹配"
    alt "近距同标签交错 (< 1.15m) 且代价差 < 0.14"
      T-->>T: "标记 pending_ambiguity, 待 submit_delayed_disambiguation (cos>=0.50 且差>=0.20) 改判 identity_swapped"
    end
    T->>K: "未匹配激活实例 -> evaluate_free_ray_visibility (3D Ray-AABB)"
    alt "in_fov & within_range & clearing_rays>=3 & hitting_rays==0 & occluded==0"
      T-->>T: "判 observed_empty_at_old_pose, 置信度衰减"
    else "遮挡或视野外"
      T-->>T: "not_visible (dt<=2.5s 为 occluded_predicted, 超窗转 unknown)"
    end
    T->>K: "fit_rigid_body_model / fit_articulated_model_with_heldout_gate"
  end
```

### 1.3 边界条件与排障速查表

| 边界条件 / 故障现象 | 触发门控 / 阈值 | 真实代码位置与类/函数名 | 契约字段与处理 / 回退 |
|---|---|---|---|
| 静态点过少 | `static_count < 8` | `localization_mapping/backend/backend.py` (`SlamBackend.ingest`) | 返回 `skipped=True, skipped_reason="insufficient_static_points"` |
| 独立运行缺子图位姿导致 B3 拒录 | `_owns_default_ledger` 且 `submap_id` 未注册 | `four_d_tracking/tracker.py` (`_ensure_observation_registered`) | 自动补发 `publish_submap_pose(..., rev=0, eye(4), source="standalone_default")` |
| 未来信息泄漏 / 乱序 | `observation_time_ns > step_time_ns` 或 `system_learned_ns > step_time_ns` | `four_d_tracking/tracker.py` (`step_observations`, `_flush_deferred_observations`) | 超前观测抛 `ValueError`；延迟推理入 `_deferred_observations` |
| 跨帧近距交错 ID 混淆 | `crossing_distance_m=1.15`, `ambiguity_margin=0.14`, `disambiguation_margin=0.20`, `min_disambiguation_cosine=0.50` | `four_d_tracking/types.py`, `tracker.py` (`submit_delayed_disambiguation`) | 先置 `pending_ambiguity`，达标后再翻为 `identity_swapped` 并同步账本 |
| 遮挡误判目标消失（假空置） | `min_clearing_rays=3`, `min_hitting_rays=1`, `core_box_scale=0.70`, `max_occlusion_gap_s=2.5` | `four_d_tracking/kinematics.py` (`evaluate_free_ray_visibility`) | 三条件+无遮挡同时成立才输出 `observed_empty_at_old_pose`，否则 `not_visible` / `occluded_predicted` |
| 关节运动学过拟合 | `min_articulation_samples=5`, `max_articulation_heldout_rmse_m=0.10`, `min_heldout_improvement_ratio=0.20` | `four_d_tracking/kinematics.py` (`fit_articulated_model_with_heldout_gate`) | 不达标拒绝升级铰接模型，回退 `rigid_6dof` 或 `static` |

---

## 二、`feat/4d-memory-and-embodied-loop`（`7941d3c`）

### 2.1 模块图

```mermaid
flowchart LR
  LF["PerPointDynamicLidarFilter"] --> IMM["DynamicTrackIMMTracker"] --> TRK["FourDObjectTracker"]
  TRK -->|"query_state / snapshots"| BR["four_d_memory_bridge.py :: FourDMemoryBridge"]
  BR <-->|"on_loop_closure / upsert / retrieve"| TGR["tree_graph_retrieval/ :: TreeGraphRetriever"]
  BR -->|"SceneDelta (3-condition & reason)"| SDS["scene_delta.py :: SceneDeltaStream"]
  BR & SDS --> LOOP["agent/runtime/four_d_embodied_loop.py :: FourDEmbodiedLoop"]
  WIRE["four_d_loop_wiring.py :: build_four_d_embodied_loop"] --> LOOP
  LOOP -->|"回环跳变/净空"| LCG["loop_clearance_gate.py :: LoopClearanceGate + validate_stop_with_4d_memory"]
  LOOP -->|"DynOcc + Health + SceneDelta"| ARB["agent/runtime/arbiter.py :: EventDrivenTaskArbiter"]
  LOOP <-->|"submit_goto/cancel/yaw + epoch"| AD["agent/adapters/dynanav_adapter.py :: DynaNavAdapter"]
```

### 2.2 端到端数据流图

```mermaid
sequenceDiagram
  participant L as "FourDEmbodiedLoop.step"
  participant B as "FourDMemoryBridge"
  participant S as "SceneDeltaStream"
  participant G as "LoopClearanceGate"
  participant A as "EventDrivenTaskArbiter"
  participant D as "DynaNavAdapter"

  L->>D: "read_observation() -> 拒收真值 pose_source"
  L->>B: "sync_from_tracker(pose_revision, submap_poses, action_epoch)"
  B->>B: "_sync_submap_loop_closures -> 更新 TreeGraphRetriever"
  alt "ev in (not_visible, pending_ambiguity)"
    B-->>B: "仅更新元数据, 严禁发 target_stale"
  else "ev == observed_empty_at_old_pose"
    B->>S: "emit target_stale (显式传 in_fov=True, occluded=False, within_range=True)"
  else "ev == identity_swapped"
    B->>S: "emit target_candidate(reason='identity_swapped')"
  else "ev == present_measured"
    B->>S: "emit target_candidate(reason='retrieval_hit'); 若重投影位移 >= move_threshold_m 再发 moved_from_old_pose + revisit_confirmed"
  end
  alt "pose_revision 推进且有活跃航点"
    L->>G: "evaluate(body-frame 跳变 & post_loop_clearance_m)"
    G-->>L: "返回安全 alt_goal 或触发 cancel"
  end
  L->>A: "evaluate (1.Health -> 2.DynOcc(排除目标自身track_id) -> 3.SceneDelta -> 4.Fork)"
  A-->>L: "TaskEvent(continue / preempt / cancel / yaw)"
  L->>D: "submit_goto(preempt=True) / submit_cancel / submit_yaw"
```

### 2.3 边界条件与排障速查表

| 边界条件 / 故障现象 | 触发门控 / 阈值 | 真实代码位置与类/函数名 | 契约字段与处理 / 回退 |
|---|---|---|---|
| `SceneDelta` 三条件契约报错 | `observed_empty_at_old_pose` 必传 `in_fov=True, occluded=False, within_range=True` | `semantic_mapping/scene_delta.py` (`SceneDelta.__post_init__`), `four_d_memory_bridge.py` | 缺少任一布尔抛 `ValueError`；桥接层显式透传三条件 |
| 回环修正误触发目标真位移 | 按前版本 `T_ws_prev` 重投影 `local_center_xyz` 后算真正位移 `>= move_threshold_m` | `semantic_mapping/four_d_memory_bridge.py` (`sync_from_tracker`) | 消除 SLAM 后端整体修正造成的虚假位移告警 |
| 回环备选航点仍被动态体堵死 | 选出 `alt_goal` 后同帧送 `Arbiter` 重校 `preempt_occs` | `agent/runtime/four_d_embodied_loop.py` (`FourDEmbodiedLoop.step`) | 若备选同样受阻则降级发 `cancel` |
| 在空处或错 ID 误停 | 4 重 `verify_stop` 门：非空/非歧义/非不可见 + `pose_revision` 对齐 + 距/FOV 达标 | `agent/runtime/loop_clearance_gate.py` (`validate_stop_with_4d_memory`) | 失败返回 `FourDStopValidationResult(allowed=False)` |
| 自身追踪目标触发动态障碍误取消 | 过滤 `track_id != f"4d_{self._active_target_instance_id}"` | `agent/runtime/four_d_embodied_loop.py` | 防止机器人靠近目标时把自己当成障碍物急停 |

---

## 三、`feat/agent-preemptable-active-slam`（`8aebc95`）

### 3.1 模块图

```mermaid
flowchart LR
  LLM["agent/runtime/sentinel_transport.py (FastSentinelClient + AsyncDecisionRunner + ActiveSlamSpinTracker)"] --> SC["sentinel_coordinator.py (SentinelCoordinator)"]
  SC -->|"submit(action, preempt, action_epoch)"| MB["waypoint_mailbox.py (flock + inbox + epoch)"]
  MB <-->|"observation / request.json"| NWT["simulation/dynanav/native_waypoints.py (NativeWaypointTracker)"]
  NWT --> YAW["navigation/yaw_action.py (yaw_action_step + gyro_z PD+I)"]
  NWT <-->|"request / cancel / epoch"| PCTW["simulation/dynanav/pct_scan_worker.py (PctPlanCoordinator)"]
  PCTW --> MPCT["planning/pct/measured_tomogram.py (MeasuredPctPlanner)"]
```

### 3.2 端到端数据流图

```mermaid
sequenceDiagram
  participant S as "SentinelCoordinator"
  participant R as "AsyncDecisionRunner (1-slot)"
  participant F as "FastSentinelClient (SSE)"
  participant M as "waypoint_mailbox (flock)"
  participant N as "NativeWaypointTracker"
  participant P as "PctPlanCoordinator + PCT"

  S->>R: "submit(obs, candidates, health, frame_seq, action_epoch)"
  Note over R: "新帧立刻强断在途 HTTP socket (RequestCancelToken) 并清 _latest_verdict"
  R->>F: "stream=True SSE 逐块读 JSON"
  alt "完整顶层 JSON 解析成功"
    F-->>R: "提前关闭连接返回 SentinelVerdict (CONT/STOP/PREEMPT/SPIN)"
  else "超时/格式错"
    F-->>R: "Fail-open 返回 CONT(fallback=True)"
  end
  S->>R: "poll_latest() -> 校验 frame_seq 与 action_epoch"
  alt "PREEMPT 或合法 SPIN"
    S->>M: "action_epoch += 1, flock 原子写入 inbox/{seq}.json"
    M->>N: "_handle_request 校验 seq 单调与 epoch"
    alt "preempt=True 且 epoch <= _action_epoch"
      N-->>M: "emit request_rejected(stale_action_epoch)"
    else "epoch 合法"
      N->>N: "_preempt_active(): 发射 action_preempted 回执"
      N->>P: "on_request_changed -> cancel_event.set() -> 20ms 轮询 terminate()/kill() 原生 PCT 进程"
    end
  end
```

### 3.3 边界条件与排障速查表

| 边界条件 / 故障现象 | 触发门控 / 阈值 | 真实代码位置与类/函数名 | 契约字段与处理 / 回退 |
|---|---|---|---|
| SSE 哨兵吐出过时帧决策回跳 | 1-slot 覆盖 + `RequestCancelToken` 断连 + `action_epoch` 校验 | `agent/runtime/sentinel_transport.py`, `sentinel_coordinator.py` | 丢弃并记 `stale_action_epoch` |
| Active-SLAM 连续重复原地 SPIN | `min_retry_travel_delta_m=5.0`, `min_retry_keyframe_delta=5`, `min_cooldown_s=10.0` | `agent/runtime/sentinel_transport.py` (`ActiveSlamSpinTracker.assess`) | 冷却或里程未达标时抑制并上报 `suppressed_reason` |
| 并发写邮箱读半截 JSON | `fcntl.flock(LOCK_EX)` + `atomic_write_json` | `planning/exploration/waypoint_mailbox.py` | 串行生成 `seq` 防踩踏 |
| 抢占后旧 PCT 进程继续占 CPU | `cancel_event.set()` + `20ms` 轮询 `terminate()`/`kill()` | `pct_scan_worker.py` (`PctPlanCoordinator`), `measured_tomogram.py` | 返回 `status="cancelled"` 后启动 `pending_job` |
| 转向过冲 / IMU 滞后 | `_read_fresh_measured_gyro_z`, 积分限幅 `0.08/ki`, `v_brake = sqrt(2*max_accel*brake_dist)` | `navigation/yaw_action.py` (`yaw_action_step`) | 抑制超调震荡 |

---

## 四、`feat/semantic-keyframe-graph`（`46e0b48`）

### 4.1 模块图

```mermaid
flowchart LR
  MS["backend/map_store.py (MapStore.iter_keyframes_from_dir 流式读与防穿越)"] --> BLD["semantic_mapping/backend_adapter.py (build_scene_graph_from_map_store / sync_backend_loop_update)"]
  CLI["scripts/build_semantic_scene_graph.py"] --> BLD
  RGB["load_rgb_index_report (max_dt=50ms)"] --> BLD
  BLD --> CLR["estimate_keyframe_clearance_profile (36扇区 5%分位)"]
  CLR --> SG["semantic_mapping/scene_graph.py (KeyframeSceneGraph: segment_floors -> partition_rooms -> ObjectNode)"]
  BLD -->|"两阶段原子同步"| LM["LayeredMap anchors"]
```

### 4.2 端到端数据流图

```mermaid
flowchart TD
  IN["MapStore 流式产出关键帧后即弃点云 (防大图 OOM)"] --> SEG["_continuous_segments: 按 epoch 与 max_trajectory_gap_s=15s 切段"]
  SEG --> PLT["_plateau_sample_indices 过滤斜率 > 0.03 爬坡帧 -> Shift-Invariant NMS (sep=1.8m) 得 FloorNode + StairEdge"]
  PLT --> RM["partition_rooms: cKDTree(2.5m) + _edge_free_space_ok (36扇区 LOS 视线门控)"]
  RM -->|"隔墙无 LOS"| CUT["切断非轨迹邻接边 (防平行走廊误合并)"]
  RM -->|"点云空/无效"| NONE["返回 None (绝不伪造 5.0m 畅通)"]
  RM -->|"瓶颈 clearance < 0.85m"| DOOR["多源 bottleneck BFS 分离走廊/房间并生成 DoorwayEdge"]
  SYNC["sync_backend_loop_update 阶段一: 校验 SE(3) + revision >= old_rev"] -->|"失败"| RB["抛 ValueError, 两图保持零修改"]
  SYNC -->|"通过"| RP["阶段二: reproject_from_poses (Z/连通变化重建并保留 room_id 迁移; 稳定则就地重投影)"]
```

### 4.3 边界条件与排障速查表

| 边界条件 / 故障现象 | 触发门控 / 阈值 | 真实代码位置与类/函数名 | 契约字段与处理 / 回退 |
|---|---|---|---|
| 平行走廊隔墙误合并 | `dist < 0.75*(cu+cv)` 且 36 扇区 `_los_unblocked_by_sectors` | `semantic_mapping/scene_graph.py` (`_edge_free_space_ok`) | 扇区被遮挡则切断建边 |
| 空点云误标为畅通 | `z_min_m=-0.1`, `z_max_m=1.2`, 有效距离 `>1e-3` | `semantic_mapping/backend_adapter.py` (`estimate_keyframe_clearance_profile`) | 返回 `(None, None)`，禁止跨未知区建边 |
| 闭环 `revision` 倒退 / 同 `rev` 冲突 | `target_revision < old_rev` 或 位姿不一致 (`atol=1e-9`) | `semantic_mapping/backend_adapter.py` (`sync_backend_loop_update`) | 第一阶段立即 `ValueError` 回滚，保证两图零污染 |
| 门洞两侧重投影合并过激 | 同层 + 无 `DoorwayEdge` 相隔 + 新质心距缩小 `>1e-3 m` | `semantic_mapping/scene_graph.py` (`reproject_from_poses`) | 避免跨越房门合并，保留 `merged_aliases` |
| 子目录路径穿越 | `is_relative_to(root)` 校验；RGB 时间差 `<= 50 ms` | `backend/map_store.py`, `backend_adapter.py` | 越界抛 `ValueError`；坏行计入 `skipped_lines` |

---

## 五、四分支串联契约总览

```mermaid
flowchart LR
  SKG["feat/semantic-keyframe-graph (KeyframeSceneGraph / 两阶段原子同步规范)"] -->|"空间层次与局部坐标范式"| MEM["feat/4d-memory-and-embodied-loop: FourDMemoryBridge + TreeGraphRetriever + SceneDeltaStream"]
  TRK["feat/4d-object-seg-tracking (FourDObjectTracker + CausalMemoryLedger)"] -->|"FourDInstanceSnapshot + pose_revision + existence_evidence"| MEM
  MEM -->|"SceneDelta(3-condition) + DynamicOccupancy"| LOOP["FourDEmbodiedLoop + LoopClearanceGate + EventDrivenTaskArbiter"]
  PRE["feat/agent-preemptable-active-slam (waypoint_mailbox + action_epoch + PCT 取消 + yaw)"] <-->|"TaskEvent(preempt=True, epoch) & observation.json"| LOOP
```
