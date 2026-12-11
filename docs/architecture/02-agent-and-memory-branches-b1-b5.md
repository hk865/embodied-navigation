# 02 · Phase 5 Base 与 B1–B5 Agent / 记忆分支架构图谱（6 条分支）

> 2026-12-11 代码定位。Habitat 导航结束在 `2e44f0b` 已取消阻塞式停前门禁，由 `agent/tools/verifiers.py` 的 `AdvisoryFinishHook`（保留 `ObjectNavFinishVerifier` 兼容别名，`allowed=True` 恒放行、零 GT `semantic_sensor` 读取）记录只读诊断，同文件 `ReportFinishVerifier` 仍校验报告摘要；前置提醒来自 `agent/tools/embodied_tools/advisories.py`；4D 动态防碰撞使用独立的 `agent/runtime/loop_clearance_gate.py`。下文 12-03 图谱中的 `_finalize_gate_result`、`target_surface_too_far` 阻塞门禁逻辑及后续曾引入的 `soft_confirmation.py`、`stop_pipeline/`、`runner_credentials.py`、`verifier_surface_checks.py` 均已于 `2e44f0b` 彻底删除。在现行 `habitat_official_episodes.py` 中，模式参数 `--stop-gate-mode` 经 `normalize_stop_gate_mode` 统一归一为 `"advisory"`。相邻布尔参数 `--pre-stop-sensor-gate` 则固定置为 `pre_stop_sensor_gate = False`。此外，Wave 2/3 新增跨平台契约 `agent/contracts/`（`world.py`、`tools.py`、`benchmark.py`）、共享视觉缓存 `agent/adapters/scene_vision_cache.py` 与统一时空记忆日志 `localization_mapping/semantic_mapping/memory_ir/`（`events.py`、`log.py`、`views.py`）；历史图中的哨兵与异步客户端已迁至 `agent/runtime/sentinel_transport.py`；旧 `planning/exploration/habitat_memory_runner/` 已退役，现行评测入口为 `scripts/run_habitat_agent_eval.py`、`scripts/run_habitat_official_benchmark.py` 与 `scripts/run_shared_scene_ablation_pool.py`。以下保留 12-03 历史分支的符号、阈值与排障图。

> 覆盖分支：`feat/static-memory-streaming`（Phase 5 Base，`e46b718`）、**B1** `feat/agent-habitat-benchmarks`（12-03 工作区状态）、**B2** `feat/agent-streaming-monitor`（`815c81d`）、**B3** `feat/memory-hybrid-store-build`（`4a0ca70`）、**B4** `feat/memory-tree-graph-retrieval`（`3c19618`）、**B5** `exp/recon-3d-mesh-assets`（`4febc3d`）。
> 派生关系：`Base -> B1`、`Base -> B2`、`Base -> B3 -> B4`、`Base -> B3 -> B5`。

---

## 一、Phase 5 Base (`feat/static-memory-streaming`)

### 1.1 模块图

```mermaid
flowchart LR
  subgraph L2["感知与视觉工具 (perception/)"]
    VT["vision_tools.py (VisionToolClient / ground_mask_with_depth / suppress_overlapping_detections)"]
    VTS["vision_tool_server.py (Sam3Backend / YoloeBackend / GroundingDinoBackend / HfSiglipEmbedder)"]
  end

  subgraph L3["语义与空间记忆 (localization_mapping/semantic_mapping/)"]
    SG["scene_graph/ (KeyframeSceneGraph / FloorNode / RoomNode / DoorwayEdge / StairEdge / ObjectNode)"]
    HM["hierarchical_memory/ (HierarchicalMemoryStore / L0-L3 / AttemptRecord / verify_stop_claim)"]
    TKS["texture_keyframe_selector.py (TextureKeyframeSelector / extract_rgbd_surface_voxels)"]
    GRM["region_memory.py (GlobalRegionMemory / RegionArchiveEntry)"]
    BA["backend_adapter.py (build_scene_graph_from_map_store / sync_backend_loop_update)"]
  end

  subgraph L4["规划与异步哨兵 (planning/exploration/)"]
    STA["streaming_task_agent.py (StaticStreamingTaskRunner / OpenCodeTaskPlanner)"]
    SC["sentinel_coordinator.py (SentinelCoordinator)"]
    LAC["llm_agent_client.py (FastSentinelClient / AsyncDecisionRunner / ActiveSlamSpinTracker)"]
    WM["waypoint_mailbox.py (submit / ReceiptCursor / wait_for_action)"]
    HMR["habitat_memory_runner/ (HabitatMemoryRunner / DepthOccupancyGrid)"]
  end

  subgraph L1["仿真算子地图 (simulation/dynanav/)"]
    OM["operator_map/ (OccupancyAccumulator / PosePairer / LevelTracker / LevelGrid / snapshot)"]
    NW["native_waypoints.py (NativeWaypointTracker)"]
  end

  OM -->|"measured snapshot + F*"| STA
  BA -->|"KeyframeSceneGraph"| HM
  VT -->|"HTTP :8114 /segment_text /embed_*"| VTS
  VT -->|"GroundedDetection"| HMR
  SG --> HM
  TKS & HM --> GRM
  HM --> STA --> SC --> LAC
  SC & STA -->|"goto/yaw/stop/cancel"| WM --> NW
```

### 1.2 端到端数据流图

```mermaid
flowchart TD
  S0["传感器输入 (pose_stamp_s + cloud_stamp_s + points + Extrinsic)"] --> G1{"operator_map: pose_source/cloud_source 非真值?"}
  G1 -->|"含 ground_truth 或 raw lidar_rtx"| R1["抛出 ValueError / mark_untrusted"]
  G1 -->|"合法实测源"| G2{"PosePairer |dt| <= 0.10s 且 Extrinsic 正交?"}
  G2 -->|"缺失"| R2["_refusal('pose_unavailable'/'extrinsic_missing', 网格不变)"]
  G2 -->|"成功"| G3{"LevelTracker band=0.30m, hyst=0.15m 唯一归属?"}
  G3 -->|"两层差 <= 0.15m"| R3["_refusal('ambiguous_level')"]
  G3 -->|"唯一"| G4{"_assess_floor_evidence 三路由成立 (pts>=50, standoff>=0.30m, span>=0.50m)?"}
  G4 -->|"未确认"| R4["_refusal('floor_evidence_unconfirmed', level_stale=True)"]
  G4 -->|"通过"| ACC["写入 LevelGrid + 射线雕刻 + 新鲜度检查 (sim<=0.25s, wall<=0.50s, pts>=200)"]

  ACC --> LOOP{"StaticStreamingTaskRunner.run"}
  LOOP -->|"pose.fresh=False 或 terminal"| EXIT1["终止: pose_unavailable_or_terminal"]
  LOOP -->|"有效位姿"| SYNC["memory.sync_poses (shift>=0.25m 作废黑名单)"]
  SYNC --> CAND["汇总 M* + F* -> filter_candidates"]
  CAND --> DEC["OpenCodeTaskPlanner.decide -> 校验 token_after == token_before"]
  DEC -->|"控制态漂移"| DISC["discarded_stale_epoch"]
  DEC -->|"query_memory"| QRY["coarse_to_fine_search -> Stage2 门控 (conf<0.65 / score<65 / margin<0.22) 触发 L3 核查"]
  DEC -->|"goto_*"| BLK{"match_blacklist?"}
  BLK -->|"命中"| BLKR["status='blacklisted_goal'"]
  BLK -->|"放行"| SEND["waypoint_mailbox.submit -> _wait_with_sentinel (Sentinel STOP 锁定或 PREEMPT 切换)"]
  DEC -->|"stop_claim"| STOP{"verify_stop_claim: 非 excluded, 非 stale, dz<=1.0m, dist<=stop_radius_m"}
  STOP -->|"失败"| REJ["premature_stop_rejects+=1"]
  STOP -->|"通过"| OK["verified_stop_success"]
```

### 1.3 边界条件与排障速查表

| 仓库相对路径 | 类名 / 函数名 | 关键阈值 / 边界条件 | 失败回退 / 诊断字段 |
|---|---|---|---|
| `simulation/dynanav/operator_map/accumulator.py` | `OccupancyAccumulator.add_frame` | `max_pair_dt_s=0.10`, `band_width_m=0.30`, `hysteresis_m=0.15`, `min_points=200`, `pose_sim_age<=0.25s` | 拒绝不改栅格；返回 `accepted=False`, `snapshot_freshness.stale_reasons` |
| `simulation/dynanav/operator_map/snapshot.py` | `_assess_floor_evidence` | `MIN_GROUND_SUPPORT_POINTS=50`, `MIN_BODY_SUPPORT_STANDOFF_M=0.30`, `MIN_GROUND_SUPPORT_SPAN_M=0.50` | 返回 `floor_evidence_unconfirmed`, `actionable=False`, `level_stale=True` |
| `localization_mapping/semantic_mapping/hierarchical_memory/store.py` | `HierarchicalMemoryStore` | `failure_invalidation_shift_m=0.25`, `default_blacklist_radius_m=0.65`, `same_floor_dz_m=1.0`, `fusion_radius_m=0.75` | 位姿未变不增 `map_revision`；`diagnostic_metrics()` 含 `repeat_failure_rate` |
| `localization_mapping/semantic_mapping/hierarchical_memory/retrieval.py` | `coarse_to_fine_search` / `verify_stop_claim` | `confidence_margin_threshold=0.22`, `confidence_min_score=65.0`, `top1_conf<0.65`, `spatial_nms_m=0.8` | 触发 `needs_l3_verification=True` 与 `l3_verify_rgb_paths`；计数 `premature_stop_rejects` |
| `perception/vision_tools.py` | `VisionToolClient` / `ground_mask_with_depth` | 默认限 loopback，响应上限 `16MB`，前景 25 分位深度锚定，`min_valid_pixels=16` | 非 loopback 未设 `allow_remote` 抛 `ValueError`；超时 fail-open 记 `last_error` |
| `planning/exploration/waypoint_mailbox.py` | `submit` / `ReceiptCursor` | `flock` 互斥写，`ttl_s in [1,120]`，`maneuver` 限 `\|lat\|<=0.05`, `\|yaw\|<=0.15` | 半行 JSON 进 `remainder` |

---

<a id="b1-featagent-habitat-benchmarks"></a>
## 二、B1 (`feat/agent-habitat-benchmarks`, 12-03 实现)

### 2.1 模块图

```mermaid
flowchart LR
  CLI["scripts/run_habitat_official_benchmark.py (--pre-stop-sensor-gate / --approach-profile / DeepSeek fallback)"] --> EPI["agent/adapters/habitat_official_episodes.py (解析 .json.gz / __dupN 去重 / episode_sha256 manifest / 并发调度)"]
  EPI --> POOL["agent/adapters/habitat_scene_pool.py (SharedHabitatSceneHost 单 EGL 场景池)"]
  EPI --> RUNNER["agent/adapters/habitat_runner/runner.py (HabitatAgentRunner)"]

  subgraph EXEC["Runner 与步进执行"]
    RUNNER --> STEP["habitat_runner/stepping.py (EpisodeStepper / _FOLLOWER_GOAL_RADIUS_BY_PROFILE)"]
    RUNNER --> SIMH["habitat_runner/sim_helpers.py (create_habitat_sim / eval_gt_proximity)"]
    RUNNER --> DAEMON["agent/adapters/habitat_daemon.py (HabitatWorldDaemon)"]
  end

  subgraph RT["Agent 运行时与前缀缓存"]
    RUNNER --> AGRT["agent/runtime/runtime.py (EmbodiedAgentRuntime)"]
    RUNNER --> CTX["agent/runtime/context.py (PrefixStableContextManager / deepseek_image_tokens)"]
    CLI --> TRN["agent/runtime/llm_transport.py (OpenCodeToolChatClient 熔断与切换)"]
    RUNNER --> PRM["agent/prompts/embodied_prompts.py (build_agent_system_prompt)"]
  end

  subgraph TOOLS["工具集、像素反投影与停前门控"]
    RUNNER --> BLD["agent/tools/embodied_tools/builder.py (build_agent_tools)"]
    BLD --> NAV["embodied_tools/navigation.py (navigate_to / goto_pixel / query_pixel_3d / traverse_stairs / maneuver)"]
    BLD --> MV["embodied_tools/memory_vision.py (inspect_vision / query_world / get_evidence / update_belief)"]
    NAV --> OV["agent/tools/observation_views.py (render_surround_images / backproject_pixel_3d / measure_detection_foreground_depth_m)"]
    OV --> OFS["agent/tools/observation_frames.py (ObservationFrameStore)"]
    RUNNER --> VER["agent/tools/verifiers.py (ObjectNavFinishVerifier / _finalize_gate_result)"]
  end

  DAEMON --> VT["perception/vision_tools.py (SAM3 + SigLIP :8114)"]
  DAEMON --> OCC["planning/exploration/habitat/occupancy_grid.py (swept_clearance / observed_support_height)"]
  EPI --> SCR["agent/tools/habitat_scorer.py (evaluate_subtask_parity / replay_run_directory)"]
```

### 2.2 端到端数据流图（含最新停前门控、贴近视点与对账链路）

```mermaid
flowchart TD
  LOAD["run_official_benchmark: 同 (scene_id, episode_id) 或路径冲突追加 __dup2..N -> 写入含 episode_sha256 与 run_config_sha256 的 manifest.json"] --> RESUME{"resume=True 且磁盘存在?"}
  RESUME -->|"run_config 与 eff_ep_id 一致"| SKIP["复用历史记录"]
  RESUME -->|"首次或变更"| SCENE["由去重后 art_path + 8位相对路径 sha256 派生唯一会话目录与 session_id -> 并发运行"]

  SCENE --> INIT["ingest_sensor_frame(force_keyframe=True) -> SAM3 + SigLIP (:8114) 前视分割与入库"]
  INIT --> REND["render_surround_images(separate4 / mosaic2x2) + ObservationFrameStore.bind"]
  REND --> MSG["PrefixStableContextManager: 请求成功且未省略时激活 frame_id (超限卸载历史图或折叠至 _milestone_msg)"]

  MSG --> TOOL{"Agent 调用工具"}
  TOOL -->|"navigate_to(M*) / goto_pixel"| PROF{"approach_profile 判断"}
  PROF -->|"stretch_viewpoint"| ST1["M*(按 dist_m) 与 goto_pixel 对齐: dist<=1.50m 用 0.15m 否则 0.25m standoff; Follower radius=0.08m"]
  PROF -->|"strict_viewpoint"| ST2["二阶段贴近: dist<=1.25m 收紧至 0.15m 否则 0.38-0.40m; Follower radius=0.12m"]
  PROF -->|"standard"| ST3["默认 standoff=0.60m; Follower radius=0.45m"]

  ST1 & ST2 & ST3 --> PIX{"goto_pixel / query_pixel_3d"}
  PIX -->|"resolve 失败/深度无效"| PERR["返回 unknown_or_unsent_frame_id 或 no_valid_depth_at_pixel"]
  PIX -->|"backproject_pixel_3d + PCA 法向"| MOVE["step_goal: ferr is None 且 residual_geo <= straight_thresh 才判 waypoint_reached"]

  TOOL -->|"finish_task"| V0{"target_label 与目标一致?"}
  V0 -->|"不一致"| VREJ0["allowed=False, target_label_mismatch + 恢复 hint (硬拒绝, 不计 pre_stop_rejects)"]
  V0 -->|"一致"| V1{"是否开启 stop_advances_subtask?"}
  V1 -->|"开启且未开 pre_stop_sensor_gate"| VPASS1["直接放行 subtask_stop (触发 on_attempt_cb)"]
  V1 -->|"开启且已达 max_pre_stop_rejects"| VPASS2["防死锁放行 subtask_stop (触发 on_attempt_cb, 记 pre_stop_bypassed_after_limit)"]
  V1 -->|"关闭或需走纯传感器停前门控"| V2["逐个筛选 near_matches: 任一检测通过 mirror/table 等混淆集且非 abstain 即保留 clean_matches"]
  V2 -->|"全部候选均被混淆集/abstain 否决"| VREJ1["allowed=False, confusable_class_override (_finalize_gate_result 在首停模式累加 pre_stop_rejects 且跳过 on_attempt_cb)"]
  V2 -->|"选中最高分 clean best_det"| V3{"score < min_req 且当前帧未 disambiguate?"}
  V3 -->|"是"| VREJ2["allowed=False, low_confidence_target_detection (由 _finalize_gate_result 统一处置)"]
  V3 -->|"否"| V4{"verify_stop_claim: 当前 KF SAM3 共识且在 stop_radius_m 内?"}
  V4 -->|"不通过 (透传 ver.reason 示例)"| VREJ3["allowed=False, 如 requires_current_frame_visual_confirmation / target_beyond_stop_radius / no_matching_target_in_memory 等"]
  V4 -->|"通过"| V5{"前景实测深度 > max_surface_distance_m (stretch=0.60, strict=0.92) 且前方可走?"}
  V5 -->|"过远"| VREJ4["allowed=False, target_surface_too_far (<=1.50/1.25m 提示 0.15m, 否则省略 standoff_m)"]
  V5 -->|"通过"| VOK["放行 STOP -> 触发唯一一次 on_attempt_cb 记录真实 first_stop_*"]
  VOK --> REPLAY["replay_run_directory: 核对 episode_sha256 与 run_config_sha256 (不符标 stale 并从汇总及 per_scene 剔除)"]
```

#### 2.2.1 B1 记忆系统读写与延迟回扫视角

> 本小节图示原 B1 分支 `feat/agent-habitat-benchmarks` 的记忆链路；该原分支尚未合入 B3（Mesh 遮挡账本）与 B4（7 维无坐标重排树图检索），但 B1+B3+B4 的集成工作已在 `feat/b1-b3-b4-memory-integration` 完成。以下从**记忆写入、多路消费与断链缺口**三个维度拆解真实数据流：

```mermaid
flowchart TD
  CAM["Habitat RGB-D (front + surround) & OdomPose"] --> ING["HabitatWorldDaemon.ingest_sensor_frame"]
  ING -->|"1.深度反投影"| OCC["DepthOccupancyGrid: swept_clearance / observed_support_height / 边界 F*"]
  ING -->|"2.纹理筛选晋升关键帧"| KFS["TextureKeyframeSelector.evaluate_voxels -> commit_candidate (建立 L1/L3 索引与图关键帧)"]
  KFS -->|"3.仅晋升关键帧做 SigLIP 编码"| SIG["VisionToolClient.embed_image (:8114) -> annotate_keyframe"]
  ING -->|"4.run_baseline_vision 前视 RGB"| SAM["SAM 3 segment_text(active_target/核心标签) -> _fuse_detections"]
  SUR["left/right/rear 环视画面"] -. "缺口1: 默认未跑 SAM3 入库与 SigLIP embedding" .-> ING

  KFS & SIG & SAM -->|"commit + add_or_fuse_object"| HMS["HierarchicalMemoryStore (L0-L3 拓扑/摘要/实体/关键帧原图)"]
  HMS -->|"sync_from_scene_graph"| GRM["GlobalRegionMemory (语义区域分区档案 region_summaries)"]

  HMS & OCC -->|"memory_goal_candidates + frontiers"| CAN["当前候选池 (M* + S* + F*)"]
  CAN -. "缺口2: 探索前沿 F* 尚未接 SigLIP 图文打分" .-> HMS

  AGT["VLM Agent 工具调用"] -->|"query_world(q)"| Q1["embed_text('a photo of a q') -> coarse_to_fine_search -> GRM.search_regions"]
  Q1 -->|"Top-2 历史关键帧"| DEF["deferred_scan_keyframes (仅 2D 框扫 L3 原图返回 hits/hit_rgbs, 不写 ObjectNode)"]
  AGT -->|"get_evidence(target)"| Q2["附加 L3 整帧原图 / pose_xyz / 区域档案供 VLM 确认"]
  AGT -->|"update_belief(...)"| Q3["写入 VLM 主观语义状态与笔记至 update_object_belief"]
  AGT -->|"finish_task -> verify_stop_claim"| VFY["ObjectNavFinishVerifier: 核查当前帧/记忆 consensus + stop_radius_m"]

  B3G["B3 CausalMemoryLedger / HybridSceneStore"] -. "原 B1 分支缺口3: 尚未合入 -> 无 Mesh 遮挡裁决" .-> VFY
  B4G["B4 TreeGraphRetriever (7维重排)"] -. "原 B1 分支缺口4: 尚未合入 -> 仅靠粗到细 + 延迟 Top-2 框扫" .-> Q1
```

### 2.3 边界条件与排障速查表

| 仓库相对路径 | 类名 / 函数名 | 关键阈值 / 边界条件 | 失败回退 / 诊断字段 |
|---|---|---|---|
| `agent/tools/verifiers.py` | `ObjectNavFinishVerifier` / `_finalize_gate_result` | `pre_stop_sensor_gate`, `max_pre_stop_rejects=2`, `_MIN_TARGET_SCORE={'table':0.45}` 默认 `0.35`, `mirror` 混淆集含 `window/glass/door/picture/tv/screen`, `max_surface_distance_m` (`stretch=0.60`, `strict=0.92`) | 逐候选检查混淆集防单噪声误杀；记忆校验未通过透传 `ver.reason`；过远仅在近距分界 `<=1.50/1.25 m` 内提示 `0.15 m`，远距提示不覆盖默认 `standoff_m`；达上限放行标 `pre_stop_bypassed_after_limit` |
| `agent/tools/embodied_tools/navigation.py` | `handle_navigate_to` / `handle_goto_pixel` | `stretch_viewpoint`: `<=1.50m -> 0.15m`, 否则 `0.25m`；`strict_viewpoint`: `<=1.25m -> 0.15m`, 否则 `0.38/0.40m`；`M*` 按真实 `dist_m` 判段；单步最大 `5.5m` | 提示引导 VLM 省略 `standoff_m` 让近/远距自动切换；记录 `effective_standoff_m`, `standoff_direction_source` |
| `agent/adapters/habitat_runner/stepping.py` | `EpisodeStepper.step_goal` | `_FOLLOWER_GOAL_RADIUS_BY_PROFILE`: `0.08/0.12/0.45`; `_STRAIGHT_THRESH_BY_PROFILE`: `0.18/0.25/0.65` | 到达判定强制 `ferr is None`，`GreedyFollowerError` 阻塞不误报 `waypoint_reached` |
| `agent/tools/observation_frames.py` | `ObservationFrameStore` | `bind -> _encoded -> _delivered` 三段激活；`mosaic2x2` 四象限自动解析 | 拦截未送达 `frame_id` 反投影 (`unknown_or_unsent_frame_id`) |
| `agent/adapters/habitat_official_episodes.py` | `run_official_benchmark` | 重复 `(scene_id, episode_id)` 分配 `__dupN`，用 `art_path + rel_tag(sha256[:8])` 彻底隔离跨目录同分隔符会话目录；`manifest` 带 `episode_sha256` 与 `run_config_sha256` | 防并发会话踩踏与覆盖写盘；`source_episode_id`, `occurrence_index` |
| `agent/tools/habitat_scorer.py` | `replay_run_directory` | 核对 `manifest.json` 键 `(benchmark, scene_id, episode_id, subtask_id)`、`episode_sha256` 与 `run_config_sha256`；`per_scene` 仅聚合同对账通过的记录 | 指纹不符记 `status='stale'` 并从总指标及 `per_scene` 剔除；全状态集 `read/stale/duplicate/corrupt/crashed/missing/unexpected` |

> 学术评测边界：当前 Habitat 评测使用 `privileged_navmesh_follower` 特权执行器与抽样 episode，定位为“官方数据抽样上的特权执行器高层决策研究”，不可直接与无特权官方榜单横向对比；`dual_gate_1_8m` 为内部诊断指标，ObjectNav 默认 profile 为 `hm3d_objectnav_v2`（`0.25 m`）。

---

## 三、B2 (`feat/agent-streaming-monitor`)

### 3.1 模块图

```mermaid
flowchart LR
  DYN["agent/adapters/dynanav_adapter.py (DynaNavAdapter / 邮箱驱动运行时)"] <-->|"1.下发/读回执"| WM["waypoint_mailbox.py (inbox/receipts/observation)"]
  WM <--> NW["native_waypoints.py (NativeWaypointTracker: action_epoch + run_continues)"]
  DYN -->|"2.构造 ActiveTaskSegment + fork_capture_time_s"| ARB["agent/runtime/arbiter.py (EventDrivenTaskArbiter / TaskEvent)"]
  ARB <-->|"3.按需 Fork 与水位线校验"| LAC["agent/runtime/sentinel_transport.py (AsyncDecisionRunner + completed_watermark)"]
  SC["sentinel_coordinator.py (stop_as_cancel + CANCEL)"] --> LAC
```

### 3.2 端到端数据流图

```mermaid
flowchart TD
  CMD["DynaNavAdapter.wait_for_action_with_arbiter(active_seq, expected_epoch)"] --> POLL["轮询 ReceiptCursor + read_observation"]
  POLL --> MATCH{"终态回执或并发接管?"}
  MATCH -->|"终态"| RET["推进 _motion_progress 返回结果"]
  MATCH -->|"obs.active_seq > expected_seq 或 epoch 增大"| SUP["返回 status='superseded_by_newer_action' 立即退出"]
  MATCH -->|"执行中"| EVAL["EventDrivenTaskArbiter.evaluate (按 1.Health -> 2.DynOcc -> 3.SceneDelta -> 4.Fork 顺序)"]
  EVAL --> FP{"pending fork 超 max_fork_in_flight_s=1.5s?"}
  FP -->|"超时"| RST["看门狗复位 _fork_in_flight=False 防死锁"]
  EVAL -->|"vio/lidar 退化或跳变 >= 0.75m"| CXL1["cancel(wake_main_agent=True)"]
  EVAL -->|"needs_active_loop 且安全冷却 >= 10s"| YAW["yaw 主动旋转"]
  EVAL -->|"动态阻挡 <= 1.5m"| ALT{"同系有安全备选?"}
  ALT -->|"是"| PRE["preempt 至备选"]
  ALT -->|"否"| CXL2["退回 cancel"]
  EVAL -->|"Fork 建议 STOP/CANCEL"| BRK{"brake/idle 且 turning_circle_safe=True?"}
  BRK -->|"是"| CONT["抑制误停 -> continue"]
  BRK -->|"否"| CXL3["降级为可恢复 cancel(recoverable=True)"]
  EVAL -->|"全部健康且无歧义/路口"| SIL["静默 continue ('nominal_corridor', 零 LLM 调用)"]
```

#### 3.2.1 B2 记忆事件流消费视角

> B2 采用双入口分工：`feat/static-memory-streaming` 是记忆与事件底座，`feat/agent-streaming-monitor` 是只读流式监控与事件仲裁消费端。与 B1 不同，B2 消费端自身不维护 3D 实体记忆，而是将记忆定位降格为“可选 `HierarchicalMemoryStore` 候选过滤 + 被动订阅上游 `SceneDelta` 事件流”（直到 **B8** 才把 B4 + B7 真正接进该通道；注意 B4 的 `TreeGraphRetriever` 未直接实现 `filter_candidates` / `l0_global_topology`）：

```mermaid
flowchart LR
  MEM["可选 memory_store (HierarchicalMemoryStore, Base 接口)"] -->|"filter_candidates + l0_global_topology"| AD["DynaNavAdapter (候选过滤与观测拼装)"]
  UP["上游记忆/4D 流 (B4 SceneDeltaStream / B8 FourDMemoryBridge)"] -->|"scene_delta_provider(obs)"| AD
  AD -->|"SceneDelta(kind, observation_id, pose_revision, causal_valid, valid_until_s)"| VAL{"delta.is_valid(now_s, active_pose_revision)?"}
  VAL -->|"causal_valid=False 或 rev 过期/超时"| DRP["静默丢弃过期事件"]
  VAL -->|"evidence_status == 'not_visible'"| IGN["严格忽略 (ADR-0005: 不可见绝不否定目标)"]
  VAL -->|"target_stale / observed_empty_at_old_pose (匹配目标)"| CXL1["Arbiter: cancel(wake_main_agent=True)"]
  VAL -->|"route_blocked"| CXL2["Arbiter: cancel(wake_main_agent=True)"]
  VAL -->|"target_candidate (observed 且 conf >= 0.75 且有 goal_xyz_m)"| PRE["Arbiter: preempt 切换目标航点"]
  VAL -->|"identity_swapped / pending / place_discovered / junction_approaching"| FRK["触发轻量 AsyncDecisionRunner Fork 消歧"]
```

### 3.3 边界条件与排障速查表

| 仓库相对路径 | 类名 / 函数名 | 关键阈值 / 边界条件 | 失败回退 / 诊断字段 |
|---|---|---|---|
| `agent/runtime/arbiter.py` | `EventDrivenTaskArbiter` / 数据结构 | `dynamic_block_distance_m=1.5`, `loop_jump_replan_m=0.75`, `target_preempt_confidence=0.75`, `max_fork_in_flight_s=1.5`, `max_future_skew_s=0.05` | 运行期任何 `STOP` 强制转可恢复 `cancel`；暴露 `ephemeral_cont_count`, `fork_triggers` |
| `agent/adapters/dynanav_adapter.py` | `DynaNavAdapter` | `max_verdict_age_s=1.2`, `step_timeout_s=20.0`, 禁读 `FORBIDDEN_POSE_SOURCES` | `index.jsonl` 未同步时暂扣 `rgb_live`；被抢占返回 `superseded_by_newer_action` |
| `agent/runtime/sentinel_transport.py` | `AsyncDecisionRunner` | `stale_policy='completed_watermark'`, `max_verdict_age_s`, `max_future_skew_s=0.05` | 丢弃统计 `expired_verdicts_dropped`, `future_verdicts_dropped`, `stale_completed_dropped` |
| `simulation/dynanav/native_waypoints.py` | `NativeWaypointTracker` | `run_continues=(action != "stop")` | 区分可恢复中断与终止停车 |

---

## 四、B3 (`feat/memory-hybrid-store-build`)

### 4.1 模块图

```mermaid
flowchart LR
  DAEM["habitat_daemon.py (16位深度 PNG + 双写)"] --> LEDGER["causal_memory.py (CausalMemoryLedger / SubmapPoseRevision / ImmutableObservation)"]
  LEDGER -->|"query_prefix(as_of_ns, pose_revision)"| HSTORE["hybrid_store/store.py (HybridSceneStore)"]
  HSTORE --> PLANES["hybrid_store/planes.py (极大矩形平面片保留门洞)"]
  HSTORE --> CONTACT["hybrid_store/contact.py (Sutherland-Hodgman 接触支撑)"]
  HSTORE --> RAYIO["hybrid_store/raycast_io.py (_AnchorBVH + npz/json 原子落盘)"]
  HSTORE & DS["occlusion_dataset.py"] --> OE["occlusion_eval.py (check_adr0005_mesh_occlusion_gate)"]
```

### 4.2 端到端数据流图

```mermaid
flowchart TD
  OBS["RGB + 16-bit 深度 PNG + SubmapPoseRevision"] --> L1["CausalMemoryLedger: 只追加幂等校验 + 版本单调检查"]
  L1 -->|"id 冲突或 rev 倒退"| ERR["抛出 ValueError"]
  L1 --> NEG{"existence_status == 'observed_empty_at_old_pose'"}
  NEG -->|"缺 in_fov / !occluded / within_range 任一"| NV["强制降级为 'not_visible'"]
  NEG -->|"全满足"| KEEP["保留负存在证据"]
  L1 --> BUILD["HybridSceneStore.build_from_causal_ledger(as_of_ns, pose_revision)"]
  BUILD --> PL["planes: 局部2D占据合并平面四边面 (保留门窗孔洞)"]
  BUILD --> OBJ["Surface Nets 网格 + 残差超 0.06m 存 DetailPointResidual + 接触支撑边 SkeletonEdge"]
  LOOP["回环重投影 reproject_from_ledger"] -->|"仅更新 T_world_anchor"| BVH["_AnchorBVH 零重建射线求交"]
  BVH --> EV["occlusion_eval: valid>=50% & 3/4 多数判 occluded; 无命中输出 unknown"]
  EV --> GATE["ADR-0005 门禁: vis_top1>=+5pp, occ_false_keep 降>=25%, p95<=50ms"]
```

### 4.3 边界条件与排障速查表

| 仓库相对路径 | 类名 / 函数名 | 关键阈值 / 边界条件 | 失败回退 / 诊断字段 |
|---|---|---|---|
| `semantic_mapping/causal_memory.py` | `CausalMemoryLedger` | 只追加幂等、`learned_ns >= timestamp_ns`、`evaluate_negative_existence` 3 条件 | 违约抛 `ValueError`；不满足降级 `not_visible` |
| `semantic_mapping/hybrid_store/store.py` | `HybridSceneStore` | `detail_residual_tol_m=0.06`, `min_plane_points=24`, 重投影校验 `rev >= previous` | 薄几何自动入 `detail_residuals`；输出 `plane_compression_ratio` |
| `semantic_mapping/hybrid_store/contact.py` | `contact_supported` | 高度间隙 `[-0.08, 0.18] m` 且支撑面重叠 `>= 50%` | 不满足不生成 `supports` `SkeletonEdge` |
| `semantic_mapping/occlusion_eval.py` | `check_adr0005_mesh_occlusion_gate` | `target_margin_m=0.30+1%`, `>=120 pairs / >=3 scenes / p95<=50ms` | 网格空洞显式报 `unknown`；输出 `adr0005_gate.enable_mesh_rerank` |

---

## 五、B4 (`feat/memory-tree-graph-retrieval`)

### 5.1 模块图

```mermaid
flowchart LR
  LD["CausalMemoryLedger"] & HS["HybridSceneStore"] --> RTR["tree_graph_retrieval/retriever.py (TreeGraphRetriever)"]
  RTR --> APP["indices.py :: AppearanceMatrixIndex (observation_id 索引, 0重算)"]
  RTR --> VOX["indices.py :: SubmapLocalVoxelIndex (0.75m 子图局部体素桶)"]
  RTR --> TREE["tree.py :: HierarchicalMemoryTree (5层多父树)"]
  RTR --> GRAPH["graph.py :: SpatioTemporalMemoryGraph (4类边扩散)"]
  RTR --> SD["scene_delta.py :: InstanceRerankerHead (7维无坐标重排) & SceneDeltaStream"]
```

### 5.2 端到端数据流图

```mermaid
flowchart TD
  LOOP["on_loop_closure(submap_poses, non_rigid_local_updates)"] --> RIG["刚性更新: AppearanceMatrix 与 odometry_temporal 边 0 次重算"]
  LOOP -->|"存在局部 BA"| DIRTY["仅重投影脏子图实体坐标"]
  RET["retrieve(query, hints, as_of_ns, pose_revision)"] --> PRUNE["Step1 5层多父树剪枝"]
  PRUNE -->|"候选为空"| GFB["触发全局回退 fallback_triggered=True"]
  PRUNE -->|"有候选"| ACT["剔除 identity_swapped / observed_empty 旧观测 -> 精确外观搜索 + 4.5m 体素查询"]
  ACT --> DIFF["Step3 四边图 max_hops=2 扩散 (过滤 stale 边与未来版本)"]
  DIFF --> RERANK["Step4 7维位姿无关特征重排 + 0.55*rerank + 0.45*graph_hit + 实例去重"]
  RERANK -->|"emit_deltas=True"| SDS["SceneDeltaStream.emit('target_candidate', reason='retrieval_hit')"]
```

### 5.3 边界条件与排障速查表

| 仓库相对路径 | 类名 / 函数名 | 关键阈值 / 边界条件 | 失败回退 / 诊断字段 |
|---|---|---|---|
| `tree_graph_retrieval/tree.py` | `HierarchicalMemoryTree.prune_candidates` | 5 层 `building->floor->room->trajectory_segment->leaf` 多父软归属 | 剪枝为空触发全局回退 `fallback_triggered=True` |
| `tree_graph_retrieval/indices.py` | `AppearanceMatrixIndex` / `SubmapLocalVoxelIndex` | 零绝对世界坐标；`voxel_size_m=0.75`；淘汰消歧废弃观测 | `recompute_count=0`, `rigid_loop_update_count`, `dirty_reprojected_count` |
| `tree_graph_retrieval/graph.py` | `SpatioTemporalMemoryGraph` | 4 类边 + `max_product/ppr` 扩散 + `is_stale_at(as_of_ns)` | 回环里程计与外观边零重算 |
| `semantic_mapping/scene_delta.py` | `SceneDeltaStream` / `InstanceRerankerHead` | 7 维重排 + strict 因果订阅 + 缓冲驱逐检测 | strict 遇未来事件阻塞；驱逐抛 `SceneDeltaGapError` |

---

## 六、B5 (`exp/recon-3d-mesh-assets`)

### 6.1 模块图

```mermaid
flowchart LR
  SRC["CausalMemoryLedger + HybridSceneStore (retain_point_evidence)"] & CC["camera_calibration.py (PINHOLE + 外参校验)"] --> MD["offline_recon_assets/mesh_derivation.py (derive_connected_meshes_from_memory)"]
  MD --> CA["completion_align.py (Prototype / Hunyuan3D + GravityLockedSurfaceAligner)"]
  MD & CA --> EXP["pbr_colmap_export.py (export_pbr_asset_bundle / export_colmap_dataset / TwoDGS)"]
  EXP --> EVAL["offline_recon_eval.py (Voxel IoU + Chamfer + FreeSpaceIntrusion)"]
```

### 6.2 端到端数据流图

```mermaid
flowchart TD
  CAL["resolve_camera_calibration: 强制 PINHOLE 无畸变 + 显式 T_body_cam_optical"] --> CHK{"HybridSceneStore 是否含未来/混合前缀或 requires_ledger_replay?"}
  CHK -->|"是"| REB["从 CausalMemoryLedger 因果重放前缀存储"]
  CHK -->|"在内存 point_evidence 内"| SLICE["仅切分前缀可见 obs + 单帧残差"]
  REB & SLICE --> CLN["clean_and_orient_mesh: 焊接(1e-4m) -> 删退化面 -> 连通分量 -> 朝向 camera_origins 定向 -> 跨帧合并"]
  CLN --> COMP{"Prototype 命中 (sim>=0.88, ratio_diff<=0.30)?"}
  COMP -->|"否"| HY["Hunyuan3D (gpu_serial_lock, VRAM<=14GB); 无权重/异常回退 CPU convex-hull/OBB"]
  COMP -->|"是"| ALN
  HY --> ALN["GravityLockedSurfaceAligner: 锁 Roll/Pitch 优化 7-DoF (平移+Yaw+对数尺度)"]
  ALN --> PEN["FreeSpaceRay 穿透检测 -> IRLS 铰链惩罚 + 强弱方向子空间投影"]
  PEN --> EXP["原子导出 PBR OBJ/MTL/USDA 或 COLMAP + 2DGS (VRAM<=16GB) -> OfflineReconEvaluator 评测"]
```

### 6.3 边界条件与排障速查表

| 仓库相对路径 | 类名 / 函数名 | 关键阈值 / 边界条件 | 失败回退 / 诊断字段 |
|---|---|---|---|
| `semantic_mapping/camera_calibration.py` | `resolve_camera_calibration` | 强制无畸变 `PINHOLE`、正焦距、显式 `T_body_cam_optical` | 不合规则直接抛 `ValueError` |
| `offline_recon_assets/mesh_derivation.py` | `clean_and_orient_mesh` | `weld_tol_m=1e-4`, `min_area_m2=1e-10`, `min_component_triangles=4` | 退化面剔除；存在多帧混合则回退账本重放 |
| `offline_recon_assets/completion_align.py` | `Hunyuan3DCompletionBackend` / `GravityLockedSurfaceAligner` | `visual_sim>=0.88`, `VRAM<=14GB`, 7-DoF 锁重力对齐 + 自由空间射线惩罚 | 无权重或异常 fail-safe 回退 CPU 网格；输出 `final_intrusion_rate`, `weak_directions` |
| `offline_recon_assets/pbr_colmap_export.py` | `export_pbr_asset_bundle` / `export_colmap_dataset` | `TWODGS_VRAM<=16GB`, `atomic_bundle` 防路径穿越，RGB/Depth 尺寸相等 | 缺相机/RGB 记入 `skipped_*`；`gpu_serial_lock` 防显存争抢 |
| `semantic_mapping/offline_recon_eval.py` | `OfflineReconEvaluator` | `voxel=0.05m`, `chamfer_samples=8000`, `f_score_tau=0.05m` | 同时判内部 `contains` 与 `first_hit` 入侵；空网格返回 `empty_prediction` |
