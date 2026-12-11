# Embodied Navigation · 具身导航

> Inventory Date: `2026-12-10` · Fixed Baseline `main @ 03189e4` · Candidate Integration Branch `feat/soft-confirmation-stop-gate` (shared-scene concurrency + hardened tool contracts + multi-observation soft-confirmation stop gate + oversized file split) · [中文简版入口](README_zh.md)

Unitree Go2 embodied navigation stack in **Isaac Sim / DynaNav** (with **Habitat-Sim HM3D** cognitive/memory benchmarks): simulated sensors → FAST-LIVO2 frontend + V1–V4 Planar BA / dynamic SLAM backend + proprioceptive joint EKF → PCT global + native SCAN local planning → RouteTracker → RoboGauge MoE-CTS locomotion, topped by a unified Embodied Agent runtime (`agent/`), 3D/4D hierarchical hybrid memory (`semantic_mapping/`), offline 3D mesh reconstruction (`offline_recon_assets/`), and multi-camera visualization (`visualization/`).

本文件面向“新开会话、快速讲透整个项目”的读者。阅读顺序：本文件 → [开发路线图 ROADMAP](docs/plan/ROADMAP.md) → [活体任务板 TASKS](docs/plan/TASKS.md) → [外部与内部基线总表 BASELINES](docs/plan/BASELINES.md) → [架构图谱](docs/architecture/README.md) → [协作规则 AGENTS](AGENTS.md) → 需要的模块 `README.md`。

## 1. 项目定位与端到端架构 / Overview & Architecture

项目唯一产品主线是 **D 路径：Isaac Sim / DynaNav**，唯一固定集成/发布基线是低频更新的 `main`。Gazebo 旧主线（A 路径，`start.py` / `launch/` / `control/` / 私有 Fast DDS）与 B/C Gazebo 基准源码均已从 `main` 工作树删除；审查前完整源码恢复点是附注 tag `archive/20261109-pre-review`（解析到 `7ef3cf6`），不要恢复。旧版动态行人参考点为 `ref/dynanav-dynamic-pedestrian @ f62c83c`；当前动态 SLAM 与 4D 场景图能力已通过全新实现集成至本统一底座。

### 主题分支进展（2026-12-11）

`refactor/orthogonal-core-and-perf` 从 `774eb76` 推进了四个阶段。Wave 0（`95d3f6a`）消除了在线混合地图重建并修正用量统计。Wave 1（`d806538`）统一停靠声明、证据与策略。Wave 2（`74884cc`）让检索和停门读取同一时空记忆切片。Wave 3 在该提交之上的工作树中接通传感、执行、空间记忆、回合宿主和工具插件契约。DynaNav 的默认邮箱工具与 Habitat 共享的记忆工具使用同一运行时。[Agent 契约](src/embodied_navigation/agent/contracts/)

官方基准可按臂选择视觉缓存，场景池按子任务动作预算之和优先运行长集。SLAM 后端由点云预处理、回环提议、验证和优化调度组成，因子图可接收相邻关键帧间的本体增量。原有航点、重建与审计命令仍从 `scripts/` 启动。真实 Habitat/EGL 缓存收益与导航成绩待固定场景冒烟验收。[因子图](src/embodied_navigation/localization_mapping/backend/factor_graph.py) · [工作树自验](tests/README.md#主题分支自验)

### 1.1 统一底座与 2026-12-10 最新演进现状

本地 `refactor/orthogonal-core-and-perf`（2026-12-11）的 Habitat Agent 自主决定何时调用 `finish_task`。导航与视觉工具返回的 `reminders` 提示候选身份、停靠距离及历史记忆来源。调用即结束子任务，`AdvisoryFinishHook` 将只读观测与首次停靠回调交给评分器。旧配置中的 `strict` 和 `soft_confirm` 按 `advisory` 运行。DynaNav 流式规划器调用 `stop_claim` 时也直接结束规划，并分别报告主动结束、记忆证据和执行器停机回执。[完成钩子](src/embodied_navigation/agent/tools/verifiers.py) · [提醒专项测试](tests/unit/test_advisory_finish_and_reminders.py)

Habitat 因果账本和四维跟踪共用[时空记忆日志](src/embodied_navigation/localization_mapping/semantic_mapping/memory_ir/)。`append_batch` 原子发布一批事实。`slice(as_of_ns, pose_revision)` 固定提交边界和两项查询上限，随后补录的旧帧只出现在新切片中。子图位姿更新后，读者用新的子图变换投影原有局部测量。检索、停门、拓扑、占用、轨迹和离线重建可以从同一切片读取。[内存契约测试](tests/unit/test_memory_ir_conformance.py) 覆盖并发失败、历史回放与重投影代价。

本分支的 Habitat 评测统一使用 [多轮 Agent 入口](scripts/run_habitat_agent_eval.py)。占据栅格、深度几何和评分接口集中于 [Habitat 工具包](src/embodied_navigation/planning/exploration/habitat/)。DynaNav 静态任务 CLI 继续提供单轮规划、独立视觉观察和哨兵控制，二者通过 [运行时决策传输](src/embodied_navigation/agent/runtime/llm_transport.py) 共用截止时间和流式决策读取。旧的 30 题离线套件可由 `d806538` 复现。

截至 `2026-12-10`，`main @ 03189e4` 已正式集成 Phase 1–5 全部 7 大主线模块与全套教程/架构/ADR 文档；其后在 `feat/soft-confirmation-stop-gate` 上完成了共享场景高并发、工具契约与传输加固、多观测软确认停门以及超大文件模块化拆分。必须严格区分**“源码与抽样实测已闭环”**与**“尚待独立复审 / 未见扩样 / Isaac 物理闭环”**：

| 模块域 | 已验证能力与实测基线 | 尚待闭环 / 后续门槛 |
| --- | --- | --- |
| **1. SLAM V4 Planar BA + C++ 加速 + 启动器**（已入 `main @ 03189e4`） | V1–V4 重力/定向 Planar BA、`_cpp/slam_backend_accel.cpp`、`run_dynanav_native_exploration.sh` 默认 V4 接线、PGID 隔离与原子 `MapStore` flock；Isaac `343.72 m / 2,460 KF` 实测 `2.68 cm` online / `2.02 cm` final + R3LIVE/M3DGR + D1–D4，Astra `AUDIT_GO` | **新启动器壳 1 次完整端到端 Isaac GUI 冒烟** |
| **2. 多算法 SLAM 统一基准**（已入 `main @ 03189e4`） | `backend/baseline_benchmark.py` + `scripts/eval_slam_baselines.py`，统一 Umeyama SE(3) Online vs Final 基准（`GLIM / IG-LIO / FAST-LIO2 / KISS-ICP / OpenVINS / ORB-SLAM3 / VoxelMap`） | 同步复核新加入数据的 Online/Final 与停靠边界 |
| **3. 动态 SLAM**（已入 `main @ 03189e4`） | 3 层半静态驱逐、回溯剪枝、`static_landmarks.py`；`M3DGR_Dynamic01` 仅因果滤除臂 Final `174.1 mm`（vs `glim_global 160.2 mm`） | **独立标定段冻结外参复跑**、同序列静态/动态消融与 Isaac 在线动态闭环 |
| **4. 本体联合 EKF**（已入 `main @ 03189e4`） | `localization_mapping/proprio_observer/` 6D/9D/12D-OU 联合 EKF，完成 Astra A1–A5 / B1–B7 修复（PyTorch 2.7 `13/13`） | **在线接入 FAST-LIVO2 / Isaac** 并与松耦合对照验收 |
| **5. 顶层 Agent + 高并发 + 工具契约 + 软门禁**（候选分支 `feat/soft-confirmation-stop-gate`，**Astra 审查：`BLOCK` 待修 P1**） | 合齐 `feat/shared-scene-high-concurrency @ 43c5b01`（多臂共享场景池）、`feat/agent-tool-contracts-and-stop-gate @ 8d76fab`（9 轮 Astra 审查硬契约）、`exp/validate-tool-contracts-32way @ dcbb2c6`（32 路汇合验证）、`8310573`（`soft_confirm` 二次确认软门禁）与 `0914143`（`<= 105 KB` 拆分）；`8310573` 24 路 3 共享场景 6 臂开发集（GOAT 3 栋 6 ep / 45 子任务；OVON 5 栋 20 ep）实测 `TE=0`，GOAT `vp@0.25m` **`75.56% / SPL 0.4255`**，OVON `r=0.9m` **`65.0% / 0.3002`**（Token 较 12-08 `152.31M` 降 `90.4%–94.1%`，较 12-10 `35.67M` 降 `59.0%–74.6%`） | **合入阻塞（P1-1..P1-5）**：`gpt-6.2-astra` 只读审查判 **`BLOCK`**（无令牌 `confirm=true` 绕过、`object_id=None` 挑战不可兑现、软门无有限重试退出、隐式声明重解析分叉、`r18_nogate` 实测仍走 `soft_confirm` 并触发 42 次 `modality_visual_check`）；另有 R9 5 处窄 `strict` 项；全系仍为特权 NavMesh 开发抽样（`comparable_to_unprivileged_leaderboard=false`），待修毕 P1、补齐拆分符号对照并扩样至未见场景 |
| **6. 离线 3D 网格重建与资产导出**（已入 `main @ 03189e4`） | `semantic_mapping/offline_recon_assets/`（Hunyuan3D 补全 + 7-DoF 对齐 + Chamfer/IoU + COLMAP/PBR 导出） | **保持离线旁路**；固定输入前缀、材质指标与 Isaac USD 导入验收 |
| **7. 4D 活体场景图与具身闭环 + B2 仲裁**（已入 `main @ 03189e4`） | `FourDMemoryBridge`、`FourDObjectTracker`、`LoopClearanceGate`、`EventDrivenTaskArbiter`、`FourDEmbodiedLoop` | **真实动态行人/目标搬移 Isaac 物理闭环**与动态重访存在率验收 |
| **8. 外部 Arena 与备份（未合入）** | `arena/memory-retrieval-openvocab @ eb46c0e`（EGL GOAT `73.33% / SPL 0.4565`）、`arena/mesh-anchor-reprojection @ e9617ac`、`arena/slam-dynamic-reactivation @ 4759890`；`backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` | Arena 候选待 Astra P1 审查/手术后按需摘取；`backup` 7 天 TTL 至 `2026-12-12`，禁止直接合入 |

阶段状态、验收门槛与完整分支台账见 [ROADMAP](docs/plan/ROADMAP.md) 和 [TASKS](docs/plan/TASKS.md)。

```mermaid
flowchart LR
  SIM["仿真层 simulation/<br/>Isaac Sim / DynaNav<br/>RTX RGB-D · RTX LiDAR · IMU"] --> CAP["感知层 perception/<br/>去畸变配对 · 健康门<br/>vision_tools (SAM3/SigLIP)"]
  CAP --> FRONT["定位前端 FAST-LIVO2<br/>post-VIO 或 --truth-pose"]
  FRONT --> BE["SLAM 后端 backend/<br/>V4 Planar BA · C++ 加速 · 动态逐出 · MapStore"]
  SIM --> PRO["本体 EKF proprio_observer/<br/>6D/9D/12D-OU 联合观测"]
  BE --> SEM["语义与 3D/4D 记忆 semantic_mapping/<br/>HybridStore · TreeGraph · 4DTracker · OfflineRecon"]
  BE --> PCT["全局规划 planning/pct/<br/>实测分层支撑 A*"]
  SEM --> AGENT["Agent 运行与介入层<br/>agent/ (Arbiter · LoopClearanceGate)<br/>explore_waypoint_client · dynanav-explore"]
  AGENT --> PCT
  PCT --> SCAN["局部规划 SCAN<br/>3D voxel 占用 + B 样条"]
  BE --> SCAN
  SCAN --> CTRL["控制跟踪 navigation/<br/>RouteTracker · yaw_action"]
  CTRL --> EXEC["机器人执行 robot/<br/>Go2 关节 + RoboGauge MoE-CTS"]
  EXEC --> SIM
  BE -.-> VIZ["可视化 visualization/<br/>SpringArm · RViz2 录制"]
```

核心数据流（D 路径）：

1. **仿真层（`simulation/`）**在 Isaac Sim 中渲染 RTX RGB-D、RTX LiDAR 与 IMU；`--truth-pose` 时额外提供仿真真值位姿与 200 Hz 真值去畸变点云；`operator_map/` 提供只读分层语义栅格。
2. **感知与通信层（`perception/` + `common/`）**完成传感器消息适配、时间同步、去畸变配对、健康门与视觉工具客户端/延迟服务；`common/` 提供几何、LLM 配置、运行时 IO、进程日志与遥测基础设施。
3. **定位建图层（`localization_mapping/`）**默认用 FAST-LIVO2 前端产出 post-VIO 位姿与实测点云，`backend/` 负责 V1–V4 Planar BA、C++ 加速、回环、原子 `MapStore`、动态半静态逐出与 `static_landmarks.py`；`proprio_observer/` 提供本体联合 EKF；`semantic_mapping/` 承载场景图、`hierarchical_memory/`、`hybrid_store/`、`tree_graph_retrieval/`、`four_d_tracking/` 与离线 `offline_recon_assets/`。
4. **规划层（`planning/`）**用实测分层支撑做 PCT 全局路线，原生 SCAN 在 3D voxel 占用上生成 B 样条局部轨迹（不含直线兜底），`exploration/` 提供探索候选与深度占用格网。
5. **控制跟踪与机器人执行层（`navigation/` + `robot/`）**由 `RouteTracker` / `PctScanWaypointTracker` 把路线转为身体速度命令，RoboGauge MoE-CTS 策略把命令转为 Go2 关节目标。
6. **Agent 运行与介入层（`agent/` + `scripts/explore_waypoint_client.py` + `.agents/skills/dynanav-explore/`）**提供顶层具身运行时、`EventDrivenTaskArbiter`、`LoopClearanceGate`、`FourDEmbodiedLoop`、Habitat 适配器及 DynaNav 航点客户端；它不写速度命令、不读仿真真值。**可视化层（`visualization/`）**提供 Spring-Arm 多机位与 RViz2 录制。

## 2. 顶层目录与职责总览 / Repository Layout

```text
embodied-navigation/
├── README.md · README_zh.md · AGENTS.md · CLAUDE.md   # 总览、中文入口、协作规则
├── pyproject.toml · requirements-*.lock/.txt          # 包元数据与 CPU/探索依赖
├── .env.example                                       # PROJECT_DATA_ROOT 等环境模板
├── .agents/skills/dynanav-explore/                    # Agent 自主探索 SOP（skill + 参考 + 脚本）
├── configs/                                           # 仿真/相机/LIO 前端/可视化 base 配置
├── docker/                                            # CPU / Native 镜像、原生源码 pin 校验与构建脚本
├── docs/                                              # 计划/ADR/调研、架构图谱、SLAM/Agent 教程、实验与依赖文档
├── experiments/                                       # 实验定义与结论报告（slam-backend-phase4 / baselines-benchmark / v4-launcher-wiring 等）
├── scripts/                                           # 薄 CLI 入口：启动、探索、Habitat/SLAM 评测、重建与训练
├── src/embodied_navigation/                           # 自有实现（九个一级子包：8 层 + common）
├── tests/                                             # unit / regression / native
└── third_party/                                       # vendored：FAST-LIVO2、SCAN、PCT、Livox 驱动、Vikit
```

Linux 检出还会有数据卷软链 `assets/`、`models/`、`runs/`，以及本地构建输出 `install/`；`dynanav/`、`history/`、`perception_history/`、`.dsh-subagents/` 是本地历史/协作材料，不进 Git、不进 Docker 输入。

| 顶层目录 | 职责 | 入口文档 |
| --- | --- | --- |
| `src/embodied_navigation/` | 自有代码：`simulation` / `perception` / `localization_mapping` / `planning` / `navigation` / `robot` / `agent` / `visualization` / `common` | [源码模块索引](src/embodied_navigation/README.md) |
| `scripts/` | 启动器与薄 CLI：默认探索入口、PCT/SCAN worker、Agent 客户端、SLAM/Habitat 评测、离线重建 | [scripts/README.md](scripts/README.md) |
| `configs/` | base 配置与契约数据；运行期以 run 目录冻结副本为准 | [configs/README.md](configs/README.md) |
| `third_party/` | vendored 开源算法与驱动，逻辑修改走 `patches/` | [third_party/README.md](third_party/README.md)、[依赖与构建](docs/dependencies/README.md) |
| `tests/` | 离线 CPU 单测与回归，以及原生 C++ fixture | [tests/README.md](tests/README.md) |
| `docs/` | 开发计划、ADR、专题调研、全分支架构图谱、SLAM/Agent 教程、实验历史、审查与验证回执 | [docs/README.md](docs/README.md) |
| `docker/` | CPU / Native 镜像构建、源码 pin 与 PCT 原生编译校验 | [依赖与构建](docs/dependencies/BUILD.md) |
| `.agents/skills/dynanav-explore/` | Agent 自主探索 SOP、参考接口与辅助脚本 | [SKILL.md](.agents/skills/dynanav-explore/SKILL.md) |

> 说明：仓库允许存放实验定义与不超过 300 行的 `experiments/<topic>/REPORT.md` 结论报告；原始产物、日志、点云、视频、bag 与逐帧回执一律落在 `$PROJECT_DATA_ROOT/embodied-navigation/runs/`（历史材料沿用其报告登记的数据卷路径）。仓库不保存运行产物，单个文件超过 200 KB 默认不提交。

## 3. 核心模块、架构图谱与教程导航 / Modules & Tutorials

### 3.1 源码模块导航

下表列出的活跃模块均有自己的 `README.md`，逐文件职责以该 README 为准。

| 层 | 模块 | 职责一句话 | 文档 |
| --- | --- | --- | --- |
| 包索引 | `embodied_navigation` | 九子包结构、依赖方向与端到端数据流 | [README](src/embodied_navigation/README.md) |
| 基础设施 | `common/` | 几何、LLM 配置、运行时 IO、进程日志、遥测、状态契约 | [README](src/embodied_navigation/common/README.md) |
| 仿真 | `simulation/` / `dynanav/` / `capture/` | Isaac / DynaNav 场景、传感器采集、真值去畸变、PCT/SCAN worker、`operator_map` | [simulation](src/embodied_navigation/simulation/README.md) · [dynanav](src/embodied_navigation/simulation/dynanav/README.md) · [capture](src/embodied_navigation/simulation/dynanav/capture/README.md) |
| 感知 | `perception/` | 深度包、位姿/速度契约、视觉工具客户端（SAM3/SigLIP）与延迟服务 | [README](src/embodied_navigation/perception/README.md) |
| 定位建图 | `localization_mapping/` | 前端接入、SLAM 后端、本体 EKF 与语义建图总入口 | [README](src/embodied_navigation/localization_mapping/README.md) |
| 定位建图 | `localization_mapping/backend/` | V1–V4 Planar BA、`_cpp/slam_backend_accel.cpp`、原子 `MapStore`、`static_landmarks.py`、多算法基准 | [README](src/embodied_navigation/localization_mapping/backend/README.md) |
| 定位建图 | `localization_mapping/proprio_observer/` | 本体 6D/9D/12D-OU 联合 EKF 观测器、训练与评测 | [README](src/embodied_navigation/localization_mapping/proprio_observer/README.md) |
| 定位建图 | `localization_mapping/semantic_mapping/` | 场景图、`hierarchical_memory/`、`hybrid_store/`、`tree_graph_retrieval/`、`four_d_tracking/`、4D 桥接、`offline_recon_assets/` | [README](src/embodied_navigation/localization_mapping/semantic_mapping/README.md) |
| 规划 | `planning/` / `pct/` / `exploration/` | PCT 全局、SCAN 局部、扫描交接、深度占用格网与探索航点候选 | [planning](src/embodied_navigation/planning/README.md) · [pct](src/embodied_navigation/planning/pct/README.md) · [exploration](src/embodied_navigation/planning/exploration/README.md) |
| 控制跟踪 | `navigation/` / `robogauge/` | `RouteTracker` 路线跟踪与 `yaw_action` 转向动作（纯策略，不依赖 ROS/Isaac） | [navigation](src/embodied_navigation/navigation/README.md) · [robogauge](src/embodied_navigation/navigation/robogauge/README.md) |
| 机器人执行 | `robot/` / `unitree/` / `robogauge/` | Go2 观测契约与 MoE-CTS 策略运行时 | [robot](src/embodied_navigation/robot/README.md) · [unitree](src/embodied_navigation/robot/unitree/README.md) · [robogauge](src/embodied_navigation/robot/unitree/robogauge/README.md) · [native](src/embodied_navigation/robot/unitree/policy/native/README.md) |
| 顶层 Agent | `agent/` | 多轮具身 Agent 运行时、`EventDrivenTaskArbiter`、`LoopClearanceGate`、`FourDEmbodiedLoop`、提示词、工具与 Habitat 适配 | [README](src/embodied_navigation/agent/README.md) |
| 可视化 | `visualization/` | Spring-Arm 防穿墙多机位相机与 RViz2 录制编排 | [README](src/embodied_navigation/visualization/README.md) |

### 3.2 教程、架构图谱与设计决策（2026-12-08 新增入库）

| 专题文档目录 | 内容概览 | 入口 |
| --- | --- | --- |
| **全分支架构图谱** | D 主线/V4 SLAM/本体 EKF/B1–B5/4D 跨层边界与排障图谱（4 篇分篇） | [docs/architecture/README.md](docs/architecture/README.md) |
| **SLAM 零基础至 V4 教程** | 01 FAST-LIVO2 前端 → 02 后端底座 → 03–06 V2/V3 演进 → 07 V4 重力与在线 Planar BA | [docs/slam-tutorial/README.md](docs/slam-tutorial/README.md) |
| **Agent 技能、视频流与记忆教程** | 01 Skill/Tool 控制闭环 → 02 流式视频控制与空间记忆 → 03 层次记忆与 6 分区上下文 | [docs/agent-tutorial/README.md](docs/agent-tutorial/README.md) |
| **架构决策记录（ADR-0001–0006）** | yaw 延迟边界、异步 Agent、流式 Fork、增量重建评测、因果/树图/4D 演进、非因果持久静态对象与 SLAM 反馈 | [ADR-0001](docs/plan/adr/0001-livo-yaw-pipeline-overlap.md) · [ADR-0002](docs/plan/adr/0002-embodied-agent-async-and-map-outlook.md) · [ADR-0003](docs/plan/adr/0003-streaming-fork-control-and-semantic-scene-graph.md) · [ADR-0004](docs/plan/adr/0004-incremental-mesh-3dgs-and-layered-backend-eval.md) · [ADR-0005](docs/plan/adr/0005-causal-keyframe-memory-hybrid-retrieval-and-4d-evolution.md) · [ADR-0006](docs/plan/adr/0006-noncausal-static-object-persistence-and-slam-feedback.md) |
| **专题调研与测试/实验计划** | 学术查重、VLN 评测总纲、3D/4D 表征 Trade-Off、测试计划与分组实验设计 | [docs/plan/TEST_PLANS.md](docs/plan/TEST_PLANS.md) · [docs/plan/BRANCH_EXPERIMENTS.md](docs/plan/BRANCH_EXPERIMENTS.md) · [docs/plan/research/four-directions-roadmap-and-blueprint.md](docs/plan/research/four-directions-roadmap-and-blueprint.md) |

## 4. 快速启动与验证入口 / Quick Start & Verification

### 4.1 前置条件

- Linux + ROS 2 Jazzy + Isaac Sim（默认路径由 `--isaac-root` 覆盖）；无 Isaac/ROS 时只能做 CPU 单测与文档工作。
- `cp .env.example .env.local`，填入 `PROJECT_DATA_ROOT`；数据卷布局与清理规则见 [AGENTS.md 第 6 节](AGENTS.md) 与数据根 `AGENTS.md`。
- Python 3.12，`PYTHONPATH=src`；原生构建需要 CMake 与 ROS Jazzy 环境。
- 需要数据卷软链时执行 `python3 scripts/configure_data.py --data-root <数据根目录> --link`。

### 4.2 默认自主探索（V4 Planar BA 后端 + FAST-LIVO2 前端 + PCT/SCAN + RoboGauge）

```sh
# 默认写入数据卷 runs/native-exploration/<UTC 时间戳>/，也可显式传一个不存在的新目录
bash scripts/run_dynanav_native_exploration.sh
bash scripts/run_dynanav_native_exploration.sh "$PROJECT_DATA_ROOT/embodied-navigation/runs/native-exploration/my-run"
```

启动器已默认接入 V4 Planar BA 后端、PGID 进程组隔离与原子 `MapStore` 文件锁，负责构建/装配原生 SCAN 闭包、起 FAST-LIVO2 与 PCT/SCAN worker、绑定采集与估计器进程，并打印 run 目录（新启动器壳尚待 1 次端到端 Isaac GUI 冒烟）。可选参数：`--until-stopped`、`--scan-prefix`、`--isaac-root`、`--pct-max-grid-cells`、`--overview-eye-base`、`--overview-focus-base`。完整边界见 [PCT/SCAN 说明](docs/dynanav-pct-scan.md)。

### 4.3 真值位姿调试模式

```sh
bash scripts/run_dynanav_native_exploration.sh --truth-pose
```

`--truth-pose` 跳过 SLAM，直接用 `simulation_truth` 的 `go2_imu` 位姿 + 200 Hz 真值去畸变 RTX 点云驱动 PCT + SCAN。它用于隔离规划问题，**不能**当作 SLAM 链路或实机可复现的证据。第一优先验证（地下室→二楼大厅 +3.25 m 净爬升）即在该模式下完成，见 [ROADMAP Phase 2](docs/plan/ROADMAP.md)。

### 4.4 Agent 交互探索

```sh
# 保持操作者心跳，然后下发一个航点
python3 scripts/explore_waypoint_client.py heartbeat --run-dir <RUN> --loop --duration 600
python3 scripts/explore_waypoint_client.py goto --run-dir <RUN> --x 3.0 --y -1.5 --z -3.3 --ttl 30
python3 scripts/explore_waypoint_client.py observe --run-dir <RUN>
python3 scripts/explore_waypoint_client.py map --run-dir <RUN> --pose-source lio_estimate
python3 scripts/explore_waypoint_client.py stop --run-dir <RUN>
```

子命令包括 `heartbeat`、`goto`、`yaw`、`maneuver`、`scan`、`observe`、`map`、`stop`；`goto`/`yaw`/`maneuver` 支持 `--wait --timeout` 阻塞等结构化结果。Agent 侧 SOP 见 [dynanav-explore skill](.agents/skills/dynanav-explore/SKILL.md) 与其 [原生接口参考](.agents/skills/dynanav-explore/references/native-interface.md)。

### 4.5 CPU 测试、回归与原生校验

```sh
# 语法编译检查
PYTHONPATH=src python3 -B -m compileall -q src scripts

# 单元测试与回归测试（`main @ 03189e4` 沿用 `52289fd` 基线：unit `1,330/1,340`、reg `57/60`；`0914143` 拆分：`1,466/1,476`、reg `57/60`；最新 `d36b173` 复跑见 `tests/README.md`）
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit
PYTHONPATH=src python3 -B -m unittest discover -s tests/regression

# 原生源码 pin 校验与 PCT CPU 编译冒烟（不联网、不加载模型）
python3 docker/verify_native_sources.py --compile-pct

# 原生闭包构建（默认只计划，--execute 才真正构建）
python3 docker/build_native.py --execute
```

测试边界：不覆盖 Isaac/ROS 图、GPU 推理与实机；`run` 成功只代表进程/计划成功，不代表物理到达。测试细节与 skip 语义见 [tests/README.md](tests/README.md)。

## 5. 开发计划、分支与数据管理 / Plans, Branches & Data

### 5.1 开发计划

| 文档 | 内容 |
| --- | --- |
| [docs/plan/ROADMAP.md](docs/plan/ROADMAP.md) | 唯一固定基线、架构边界、Phase 1–5 里程碑与已入库/待闭环边界、数据卷约定 |
| [docs/plan/TASKS.md](docs/plan/TASKS.md) | 活体任务板：已完成 / 进行中 / 待办队列、Arena 摘取优先级与分支台账 |
| [docs/plan/BASELINES.md](docs/plan/BASELINES.md) | 外部顶会标杆（`SuperNav` / `SuperMap` / `CGFM-Nav` / `GLIM`）与 2026-12-08 10 臂 EGL 实测总表及红线 |
| [docs/plan/TEST_PLANS.md](docs/plan/TEST_PLANS.md) · [BRANCH_EXPERIMENTS.md](docs/plan/BRANCH_EXPERIMENTS.md) | 验收测试计划与分组实验设计 |
| [AGENTS.md](AGENTS.md) | 硬规则、SHA 绑定测试基线、分支命名与生命周期、数据卷规则、README 维护要求 |
| [docs/README.md](docs/README.md) | 文档分类索引（权威说明 / 计划 / 教程 / 架构图谱 / 实验历史 / 审查 / 验证 / 依赖） |

### 5.2 分支管理（摘要，2026-12-10）

| 分支 | 状态 / 用途 |
| --- | --- |
| `main` / `origin/main` | 唯一固定集成与发布基线（`03189e4`，已包含原 `feat/unified-main-base` 全栈底座） |
| `feat/soft-confirmation-stop-gate` | **待修后合并候选**（当前 `gpt-6.2-astra` 审查 **`BLOCK`**）：汇总 `43c5b01`（并发池）与 `8d76fab`（9 轮 Astra 契约）至 `dcbb2c6`（32 路），再合 `8310573`（`soft_confirm`）与 `0914143`（拆分 `<= 105 KB`）；须先修复 `soft_confirm` P1-1..P1-5 与拆分兼容对照并重测，再审阅合入 `main` |
| `feat/shared-scene-high-concurrency @ 43c5b01` · `feat/agent-tool-contracts-and-stop-gate @ 8d76fab` · `exp/validate-tool-contracts-32way @ dcbb2c6` | 上述演进链的中间里程碑分支，现已完整收拢为 `feat/soft-confirmation-stop-gate` 的历史祖先 |
| 已完整并入 `main @ 03189e4` 的 24 条历史分支 | 含 `feat/unified-main-base`、`feat/v4-planar-ba-launcher-wiring @ 46b52a9`、`exp/slam-baselines-benchmark @ 2b3718f`、`exp/slam-dynamic-and-generalize @ 5555d55`、`exp/proprio-joint-ekf-tight-coupling @ b494469`、`fix/memory-retrieval-and-stop-gate @ 3a14185`、`exp/step5-habitat-nav @ ed5196c`、`exp/recon-3d-mesh-assets @ 4febc3d`、`feat/4d-memory-and-embodied-loop @ d334324` 等（`ahead_of_main=0`，待用户集中退役） |
| `backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` | 未决 WIP 本地备份，7 天 TTL 至 `2026-12-12`，禁止直接合并或清理 |
| 外部 Arena 待摘取候选 | `arena/memory-retrieval-openvocab @ eb46c0e`、`arena/mesh-anchor-reprojection @ e9617ac`、`arena/slam-dynamic-reactivation @ 4759890`、`arena/agent-reachability-feedback @ 830aac1`、`arena/tool-result-budget @ 6bd2dc7`、`arena/dynamic-history-consistency @ 4ca4aae`（均待 Astra P1 审查/手术后按需摘取） |

历史里程碑与归档 ref 统一收拢到 [TASKS.md 历史台账](docs/plan/TASKS.md)。完整命名、登记、归档与 TTL 制度见 [AGENTS.md 第 5 节](AGENTS.md)；agent 只提交本地分支，**合并、tag 发布、删除与推送由用户完成**。

### 5.3 数据卷

工程数据根：`$PROJECT_DATA_ROOT/embodied-navigation/`（由 `.env.local` 提供，缺失时脚本 fail-closed，不回退仓库内路径）。

| 路径 | 内容 |
| --- | --- |
| `runs/<批次>/<run-id>/` | 新原生运行与回放：冻结配置、`runtime_context.json`、日志、回执、`manifest.json` |
| `experiments/<run>/` | DynaNav / Isaac 历史实验产物（capture、observer、点云与逐帧回执） |
| `build_cache/` | 原生 SCAN / LIO 构建与安装前缀 |
| `runtime_assets/{assets,models,runs}/` | 仓库根 `assets/`、`models/`、`runs/` 软链指向的资产、权重与历史运行 |
| `reports/`、`deliverables/` | 整理后的报告与交付物 |

规则：运行产物不进仓库；单个文件 >200 KB 默认不提交；开跑前用 `findmnt -T` 与 `df` 核对挂载和容量。详见 [AGENTS.md 第 6 节](AGENTS.md)。

## 6. 边界与限制 / Boundaries

- 本仓库只做仿真与 CPU 离线验证；不包含实机安全后端，`REAL_SENSOR` 仅为保留类型。
- Isaac Sim 版本与场景资产需按配置另行提供，仓库不含权重、场景与运行数据。
- Fast DDS UDP 端口映射要求 `ROS_DOMAIN_ID` 在 `0..232`；启动器会拒绝越界值。
- 规划/SCAN 的原生输出、CPU 测试通过、CLI 退出 0 都不等于物理到达或完整探索覆盖；结论必须绑定 run 目录、时间轴与回执。
- 许可证与来源边界见 [docs/dependencies](docs/dependencies/README.md)，公开发布前需逐项核对。
