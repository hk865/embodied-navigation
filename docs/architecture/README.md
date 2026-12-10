# 全分支架构图谱与数据流排障索引（2026-12-10 说明）

> **时效同步说明（2026-12-10）**：本目录第 01–04 篇详文撰写于 `2026-12-03` 集成合龙前，保留各分支当时源码深度剖析与数据流排障图。截至 `2026-12-10`，图中 `V4-PlanarBA`、`B6`、`Proprio`、`B1–B8` 主干源码均已合入 `main @ 03189e4`，且候选分支 `feat/soft-confirmation-stop-gate` 已完成 `agent/` 目录与 `tests/unit/` 的模块拆分（最新目录树与文件行数见 [src/embodied_navigation/agent/README.md](../../src/embodied_navigation/agent/README.md) 与 [docs/plan/TASKS.md](../plan/TASKS.md)）。

> 本目录系统梳理本仓库（D 路径 Isaac/DynaNav 主线、V4 SLAM 后端演进、本体运动观测器训练、Phase 5 Base 与 B1–B5 Agent/记忆支线、以及 4D 语义感知与主动 SLAM 分支）的**真实模块结构、端到端数据流、关键门控与边界回退路径**。所有符号、文件路径与阈值均核对自对应分支真实源码，便于故障定位与合入对齐。

---

## 1. 全仓库活跃分支谱系总览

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

## 2. 分篇文档导航（按领域划分 16 条分支）

| 文档 | 覆盖分支 | 核心看点与主要排查域 |
|---|---|---|
| [01-mainline-and-slam-branches.md](01-mainline-and-slam-branches.md) | `main`、`exp/live-v4-ba-sliding-window`、`exp/slam-v4-oriented-planar-ba`、`exp/slam-v4-gravity-calibration`、`exp/slam-dynamic-and-generalize`、`exp/proprio-motion-observer-train` | L1–L6 运行链路：`stand_gate` 拒走、FAST-LIVO2 滑窗、PGO-vs-BA 振荡、`propose_immediate`、`kf_0` 重力标定、32 线防误擦、切向光度四门控、冻结 MoE-CTS 多地形采数与异方差 TCN |
| [02-agent-and-memory-branches-b1-b5.md](02-agent-and-memory-branches-b1-b5.md) | `feat/static-memory-streaming` (Base)、**B1** `feat/agent-habitat-benchmarks`、**B2** `feat/agent-streaming-monitor`、**B3** `feat/memory-hybrid-store-build`、**B4** `feat/memory-tree-graph-retrieval`、**B5** `exp/recon-3d-mesh-assets` | `operator_map` 双路线地面证据、`pre_stop_sensor_gate`、`stretch_viewpoint` & `strict` 贴近、`manifest` 指纹与 `__dupN` 去重、B1 记忆延迟回扫、B2 记忆事件流消费、流式仲裁看门狗、混合 Mesh 遮挡门控、7 维无坐标重排、离线 PBR/2DGS 导出 |
| [03-4d-and-active-slam-branches.md](03-4d-and-active-slam-branches.md) | `feat/4d-object-seg-tracking`、`feat/4d-memory-and-embodied-loop`、`feat/agent-preemptable-active-slam`、 `feat/semantic-keyframe-graph` | 4D 延迟消歧与自由射线清除、`SceneDelta` 三条件契约、`LoopClearanceGate`、1-slot SSE 哨兵与 `action_epoch` 抢占、PCT 进程取消、`KeyframeSceneGraph` 隔墙防合并与两阶段原子同步 |
| [04-memory-perspective-overview.md](04-memory-perspective-overview.md) | Phase 5 Base、B1–B5、SKG、B7、B8（**第一视角贯穿全栈记忆**） | 四代记忆演进模块图、双出口数据流（被动查询 `query_world`/`retrieve`/`verify_stop_claim` vs 主动触发 `SceneDeltaStream`）、B1/B2 断点矩阵与跨分支记忆排障 |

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
| **运行期不发终止 `STOP` 原则** | 异步探索（B2 / 4D Loop）运行期即使哨兵建议 `STOP`，在仲裁侧也强制降级为可恢复 `cancel(recoverable=True)`；B1 正式评测由 `ObjectNavFinishVerifier` 控制 | `suppressed_stop_safe_brake_phase` 或 `target_surface_too_far` | [02](02-agent-and-memory-branches-b1-b5.md)、[03](03-4d-and-active-slam-branches.md) |
| **评测分母与配置防篡改** | B1 使用 `manifest.json`（含 `episode_sha256`）与 `__dupN` 去重路径对账；`run_official_benchmark` 严格比对 `run_config` 后才允许断点续跑 | `replay_run_directory` 输出 `stale` / `duplicate` / `corrupt` / `missing` | [02](02-agent-and-memory-branches-b1-b5.md#b1-featagent-habitat-benchmarks) |

> 学术评测边界：当前 Habitat 评测使用 `privileged_navmesh_follower` 特权执行器与抽样 episode，定位为“官方数据抽样上的特权执行器高层决策研究”，不可直接与无特权官方榜单横向对比；`dual_gate_1_8m` 为内部诊断指标，ObjectNav 默认 profile 为 `hm3d_objectnav_v2`（`0.25 m`）。
