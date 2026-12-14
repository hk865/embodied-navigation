# 全分支架构图谱与数据流排障索引（2026-12-14 更新）

2026-12-14 本地实验 `exp/adaptive-voxel-surfaces` 在第 08 篇的基础上拆开网格编号与表面身份。[自适应分面与关联](../../experiments/adaptive-voxel-surfaces/REPORT.md#地图如何表示和匹配)说明同格多面、纹理验证和穿空射线归属。

2026-12-14 更新。第 08 篇[统一图的多帧可见性与纹理验证](08-temporal-visibility.md)说明同一表面如何接收延迟证据、静止与运动起步的前提、可视化与退化边界。仅在实验分支 `exp/temporal-visibility` 验证，见[同输入对照](../../experiments/temporal-visibility/REPORT.md)。

2026-12-13 更新。固定基线 `main @ 20019d7`（已完成 4-Wave 正交重构与停前门禁退役的合入）。01–04 篇为 12-03 分支图谱；第 05 篇 [05-verified-map-unified-stack.md](05-verified-map-unified-stack.md) 梳理 `main @ 20019d7` 之上并行开发的四分支统一可信地图技术栈；第 06 篇 [06-unified-live-map-slam.md](06-unified-live-map-slam.md) 确立“唯一活地图 + 共享内存 ABI”总体蓝图；**新增第 07 篇 [07-unified-reversible-voxel-livo-slam.md](07-unified-reversible-voxel-livo-slam.md) 收拢前后端数学统一、10 标量可逆体素与证据分离、多视角 `V+I+纹理` 共享面精化、防匀速 ZUPT、完整 6-DoF 视觉雅可比选点及原子 `MapSnapshot` 提交契约（C++17 核心已在 `unified_map_core/` 实现）**：

- **四分支统一可信地图技术栈总览（基于 `main @ 20019d7`，2026-12-12 冻结并行施工，详述见 [05-verified-map-unified-stack.md](05-verified-map-unified-stack.md)）**：
  - **单向无环底座（`feat/verified-map-core @ 2893b73`）**：`VerifiedMapCore` 作为唯一权威写入者，以追加日志 `SpatioTemporalMemoryLog` / `map_events.py` 与 `SnapshotKey` 不可变切片固定地图事实；10 标量 `float64` 点矩实现同桶 $O(1)$ 合同变换与跨体素边界精确重分桶；截断对数几率 `[-3.5, +3.5]` 驱动 `candidate`/`verified`/`tentative`/`evicted` 四态门控、`planning_effect` 映射及 9-DoF / Khronos 对象存在段。
  - **退化自适应 SLAM（`feat/degeneracy-adaptive-slam @ 9a4b8e3`）**：在 `localization_mapping/backend/` 落地 6-DoF 白化尺度 $D = \operatorname{diag}(\ell_0^{-1} I_3, I_3)$（$\ell_0=2.0\text{ m}$）、共享面 3×3 Schur 消元 $\widetilde{H}_{\text{geom,eff}}$ 与三矩阵分离、`PoseHealth` 契约、单次证据选点、弱向模态调度、原始射线建档及 FAST-LIVO2 原生自适应证据补丁（`0013-adaptive-scan-evidence.patch`）。
  - **地图派生规划与去特权执行（`feat/map-derived-planning @ 1624f95`）**：`PlannerMapView` 按锚点局部撤换瓦片化增量 2.5D ESDF 与多层可通行支撑，结合 `PoseHealth` 法向边缘协方差签发五态 `RouteResult`（`reachable`/`approach_only`/`blocked`/`unknown`/`stale`），联动 `DiscreteFollower` / `ContinuousFollower` / DynaNav 控制撤销链与 `habitat_unprivileged.py` 纯传感器执行器，及 PCT/SCAN 原生补丁。
  - **2.5D 布局拓扑与双世界导航工具（`feat/layout-topology-agent-tools @ 2a54997`）**：`Layout25DView` 在同一 `SnapshotKey` 下输出房间划分、孔洞、门洞 `Doorway`、空间关系与房间星座指纹；接通 `D*`/`R*` 目标解析与 `query_layout`/`navigate_layout`（最多 25 次同代重报与有向穿门校验），并维持 `AdvisoryFinishHook` 恒 `allowed=True` 纯提醒契约。

- **4-Wave 正交重构全貌（`95d3f6a` → `d806538` → `74884cc` → `94f8a63` → `2e44f0b`）**：
  - **后端可组合拆分与共享几何**：`localization_mapping/backend/backend.py` 由 2,560 行拆薄为 301 行编排入口，沿调用方向依次拆分出点云预处理 `scan_preprocessor.py`、回环提议 `loop_proposer.py`、验证 `verifier.py`、因子图 `factor_graph.py`、优化器 `optimizer.py`、会话状态 `session.py`、严格配置 `config.py` 与指标助手 `trajectory_metrics.py`；原 `common/geometry.py` 拆为 `common/geometry/`（`camera.py`、`lie.py`、`pose_buffer.py`、`rigid.py`，其中 `wrap_angle` 与 `quaternion_matrix` 位于 `rigid.py`）。[后端源码](../../src/embodied_navigation/localization_mapping/backend/)
  - **统一时空记忆日志与旧运行器退役**：新增 `localization_mapping/semantic_mapping/memory_ir/`（`events.py`、`log.py`、`views.py` —— `SpatioTemporalMemoryLog` + 6 个 `MemoryView`），同步退役旧 `planning/exploration/habitat_memory_runner/` 与 `static_task_suite.py`。
  - **跨平台契约、逐臂视觉缓存与去门禁纯提醒（`2e44f0b`）**：新增跨平台协议包 `agent/contracts/`（`world.py`、`tools.py`、`benchmark.py`）与跨会话共享视觉缓存 `agent/adapters/scene_vision_cache.py`；彻底删除停前门禁模块（`stop_pipeline/`、`soft_confirmation.py`、`runner_credentials.py`、`verifier_surface_checks.py`），改由 `agent/tools/verifiers.py` 的 `AdvisoryFinishHook`（保留 `ObjectNavFinishVerifier` 兼容别名，`allowed=True` 恒放行、零 GT `semantic_sensor` 读取；同文件 `ReportFinishVerifier` 仍校验报告摘要）配合 `agent/tools/embodied_tools/advisories.py` 前置 `reminders` 提示；4D 动态防碰撞仍独立使用 `agent/runtime/loop_clearance_gate.py`。 [现行 Agent 目录](../../src/embodied_navigation/agent/README.md)
  - **结构守护指标（由 `tests/unit/test_architecture_guards.py` 校验）**：生产与脚本模块多模块导入环 **`6 → 0`**（`cycles=0`）；实测最长 Python CLI 为 **289 行**（`scripts/run_shared_scene_ablation_pool.py`，守护普通脚本上限 **290 行**、仓库红线 300 行）；恢复 Habitat Python 3.9 兼容。

> 本目录系统梳理本仓库（D 路径 Isaac/DynaNav 主线、V4 SLAM 后端演进、本体运动观测器训练、Phase 5 Base 与 B1–B5 Agent/记忆支线、以及 4D 语义感知与主动 SLAM 分支）的**真实模块结构、端到端数据流、关键门控与边界回退路径**。所有符号、文件路径与阈值均核对自对应分支真实源码，便于故障定位与合入对齐。

---

## 1. 12-03 历史活跃分支谱系总览

```mermaid
flowchart LR
  MAIN["main 2144e5f (D路径 7层 DynaNav 主线)"] --> S1["feat/stage1-exploration-and-backend-wiring ce523f9"]
  MAIN --> V3["exp/slam-v3-combined 31214e8"]
  V3 --> G4["exp/slam-v4-gravity-calibration e459e67"]
  G4 --> P4["exp/slam-v4-oriented-planar-ba 6da00f3"]
  P4 --> V4["exp/live-v4-ba-sliding-window aada1f1"]

  S1 --> V4
  S1 --> SKG["feat/semantic-keyframe-graph 46e0b48"]
  S1 --> APAS["feat/agent-preemptable-active-slam 8aebc95"]

  V4 --> DYN["exp/slam-dynamic-and-generalize 82f28b2"]
  MAIN --> PROP["exp/proprio-motion-observer-train 79530d0"]
  PROP -. "Se3Trajectory 运动先验桥" .-> DYN

  V4 --> SMS["feat/static-memory-streaming e46b718 (Phase 5 Base)"]
  SKG --> SMS
  APAS --> SMS

  SMS --> B1["B1: feat/agent-habitat-benchmarks (Habitat 三榜闭环 + 本轮停前门控修复)"]
  SMS --> B2["B2 消费端: feat/agent-streaming-monitor (只读流式监控与 EventDrivenTaskArbiter)"]
  SMS --> B3["B3: feat/memory-hybrid-store-build (CausalMemoryLedger + HybridSceneStore)"]
  B3 --> B4["B4: feat/memory-tree-graph-retrieval (TreeGraphRetriever + 7维重排)"]
  B3 --> B5["B5: exp/recon-3d-mesh-assets (Surface Nets + Hunyuan3D + 2DGS 导出)"]

  DYN --> B7["feat/4d-object-seg-tracking 01e45f5"]
  B3 -. "内容同步/功能依赖（非 Git 祖先）" .-> B7
  B2 -. "内容同步/功能依赖（非 Git 祖先）" .-> B8["feat/4d-memory-and-embodied-loop 7941d3c"]
  B4 -. "内容同步/功能依赖（非 Git 祖先）" .-> B8
  B7 --> B8
```

> 关系口径：实线表示 Git 提交祖先/派生关系；虚线表示内容同步或功能依赖，不表示 Git 祖先。`feat/b1-b3-b4-memory-integration` 才是 B1+B3+B4 的真实 Git 集成活头。

---

## 2. 分篇文档导航（按领域与演进阶段划分）

| 文档 | 覆盖分支 | 核心看点与主要排查域 |
|---|---|---|
| [01-mainline-and-slam-branches.md](01-mainline-and-slam-branches.md) | `main`、`exp/live-v4-ba-sliding-window`、`exp/slam-v4-oriented-planar-ba`、`exp/slam-v4-gravity-calibration`、`exp/slam-dynamic-and-generalize`、`exp/proprio-motion-observer-train` | L1–L6 运行链路：`stand_gate` 拒走、FAST-LIVO2 滑窗、PGO-vs-BA 振荡、`propose_immediate`、`kf_0` 重力标定、32 线防误擦、切向光度四门控、冻结 MoE-CTS 多地形采数与异方差 TCN |
| [02-agent-and-memory-branches-b1-b5.md](02-agent-and-memory-branches-b1-b5.md) | `feat/static-memory-streaming` (Base)、**B1** `feat/agent-habitat-benchmarks`、**B2** `feat/agent-streaming-monitor`、**B3** `feat/memory-hybrid-store-build`、**B4** `feat/memory-tree-graph-retrieval`、**B5** `exp/recon-3d-mesh-assets` | `operator_map` 双路线地面证据、`pre_stop_sensor_gate`、`stretch_viewpoint` & `strict` 贴近、`manifest` 指纹与 `__dupN` 去重、B1 记忆延迟回扫、B2 记忆事件流消费、流式仲裁看门狗、混合 Mesh 遮挡门控、7 维无坐标重排、离线 PBR/2DGS 导出 |
| [03-4d-and-active-slam-branches.md](03-4d-and-active-slam-branches.md) | `feat/4d-object-seg-tracking`、`feat/4d-memory-and-embodied-loop`、`feat/agent-preemptable-active-slam`、 `feat/semantic-keyframe-graph` | 4D 延迟消歧与自由射线清除、`SceneDelta` 三条件契约、`LoopClearanceGate`、1-slot SSE 哨兵与 `action_epoch` 抢占、PCT 进程取消、`KeyframeSceneGraph` 隔墙防合并与两阶段原子同步 |
| [04-memory-perspective-overview.md](04-memory-perspective-overview.md) | Phase 5 Base、B1–B5、SKG、B7、B8（**第一视角贯穿全栈记忆**） | 四代记忆演进模块图、双出口数据流（被动查询 `query_world`/`retrieve`/`verify_stop_claim` vs 主动触发 `SceneDeltaStream`）、B1/B2 断点矩阵与跨分支记忆排障 |
| [05-verified-map-unified-stack.md](05-verified-map-unified-stack.md) | `feat/verified-map-core`、`feat/degeneracy-adaptive-slam`、`feat/map-derived-planning`、`feat/layout-topology-agent-tools`（基于 `main @ 20019d7`） | **四分支统一可信地图技术栈**：单向无环依赖图、`SnapshotKey` / 10 标量点矩 / 四态生命周期、`PoseHealth` 6-DoF 白化与 Schur 消元、`PlannerMapView` 五态 `RouteResult`、`Layout25DView` 与 `D*`/`R*` 工具、精准 diff 统计与未联调边界 |
| [06-unified-live-map-slam.md](06-unified-live-map-slam.md) | `exp/verified-map-integration`（Phase A–D 正式蓝图） | **Unified Live-Map SLAM 与连续低停顿导航架构**：唯一活地图与事件校正、`live_planner_local.shm` / `live_frontend_features.shm` 共享内存 ABI、可插拔 C++17 前端（`FAST-LIVO2` 克隆演进）、$u_t$ 软 ZUPT 防飞点、动态预测、两级纹理细化体素与视觉-稀疏 LIO 平面先验 |
| [07-unified-reversible-voxel-livo-slam.md](07-unified-reversible-voxel-livo-slam.md) | `feat/slam-unified-reversible-map`（`unified_map_core/`） | **统一可逆四态体素-纹素与 4D 记忆 LIVO SLAM 架构**：观测证据与融合表面分离、真实复杂度表、三轴体素状态与 `Active` 冷启动、多视角 `V+I` 法向精化、双矩阵 `Candidate/Selected` 诊断、$J_V D U_w$ 视觉选点、防匀速 ZUPT、原子 `MapSnapshot` 提交与 `PresenceEpisode` 4D 账本 |

> 各分支对应的**动态/记忆专项实验设计与三波次验证计划**见 [../plan/BRANCH_EXPERIMENTS.md](../plan/BRANCH_EXPERIMENTS.md)。

---

## 3. 跨层级依赖与核心集成边界总表

系统严格执行“**Layer 7 (`agent/`) 单向向下依赖**”与“**永不在线读取仿真真值驱动控制**”两条架构底线：

```mermaid
flowchart TB
  L7["Layer 7: agent/ (runtime + arbiter + prompts + tools + adapters)"]
  L4["planning/ (PCT + SCAN + exploration + mailbox)"]
  L3["localization_mapping/ (FAST-LIVO2 前端 + backend + semantic_mapping)"]
  L2["perception/ (depth + pose_velocity + dynamic_lidar_filter + vision_tools)"]
  L56["control/navigation + robot/unitree/robogauge"]
  L1["simulation/dynanav/ (Isaac RTX / TruthDeskew / operator_map / NativeWaypointTracker)"]

  L7 -->|"候选/记忆查询与动作下发"| L4
  L7 -->|"只读记忆检索/账本写入/状态查询"| L3
  L7 -->|"SAM3/SigLIP 检测与深度反投影"| L2
  L1 -->|"实测传感器流与邮箱观察"| L2 & L3 & L4
  L3 -->|"位姿修正与全局地图"| L4
  L4 -->|"参考轨迹与角速度门"| L56 -->|"12D 关节目标"| L1
```

| 边界名称 | 强制契约与防线 | 违约表现 / 常见报错 | 对应排查文档 |
|---|---|---|---|
| **真值物理隔离门** | 禁止在正式探索与闭环控制中输入 `ground_truth`、`truth_*`、`simulation_truth`、`lidar_rtx` 原始真值点云；停前校验器严禁读取 `semantic_sensor` | 直接抛出 `ValueError` 或测试 `AssertionError` | [01](01-mainline-and-slam-branches.md)、[02](02-agent-and-memory-branches-b1-b5.md) |
| **因果时间戳单调性** | 历史点云/特征 `learned_ns >= timestamp_ns`；查询 `observation_time_ns <= step_time_ns`；回环 `pose_revision` 单调非减 | `ValueError` 或压入 `_deferred_observations` / 标为 `stale` | [02](02-agent-and-memory-branches-b1-b5.md)、[03](03-4d-and-active-slam-branches.md) |
| **反手抢占与 `action_epoch` 一致性** | 所有 `preempt=True` 请求携带严格递增 `action_epoch`；邮箱旧 `epoch` 一律拒收并触发 `action_preempted` 与 PCT 子进程 `terminate()` | `request_rejected(stale_action_epoch)` 或 `superseded_by_newer_action` | [03](03-4d-and-active-slam-branches.md) |
| **运行期不发终止 `STOP` 原则** | 异步探索（B2 / 4D Loop）运行期即使哨兵建议 `STOP`，在仲裁侧也强制降级为可恢复 `cancel(recoverable=True)`；B1 正式评测在 12-03 历史版由 `ObjectNavFinishVerifier` 门控（`2e44f0b` 起已改为 `AdvisoryFinishHook` 恒放行、零 GT 读取并由 `advisories.py` 前置提醒） | `suppressed_stop_safe_brake_phase`（12-03 历史门禁另含 `target_surface_too_far`） | [02](02-agent-and-memory-branches-b1-b5.md)、[03](03-4d-and-active-slam-branches.md) |
| **评测分母与配置防篡改** | B1 使用 `manifest.json`（含 `episode_sha256`）与 `__dupN` 去重路径对账；`run_official_benchmark` 严格比对 `run_config` 后才允许断点续跑 | `replay_run_directory` 输出 `stale` / `duplicate` / `corrupt` / `missing` | [02](02-agent-and-memory-branches-b1-b5.md#b1-featagent-habitat-benchmarks) |

> 学术评测边界：当前 Habitat 评测使用 `privileged_navmesh_follower` 特权执行器与抽样 episode，定位为“官方数据抽样上的特权执行器高层决策研究”，不可直接与无特权官方榜单横向对比；`dual_gate_1_8m` 为内部诊断指标，ObjectNav 默认 profile 为 `hm3d_objectnav_v2`（`0.25 m`）。
