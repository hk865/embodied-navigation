# Embodied Navigation · 具身导航

> 2026-12-24 本地实验分支 `exp/slam-multiview-visual-surfaces` 的 [Wave 2B 收口清单](experiments/surface-navigation/CLOSURE_MANIFEST.md)分别列出视觉边界修复、只读发布器和可选规划换系的审阅范围。[连续面与因果位姿内核](src/embodied_navigation/localization_mapping/continuous_surface/)已从实验目录抽出。[四态可信契约](src/embodied_navigation/localization_mapping/surface_trust.py)、按实例裁剪光流和支廊回退已通过确定性离线验证，尚无新的实走成绩。原生启动器的[分段脚本](scripts/dynanav/)随入口一起使用，默认控制源不变。12 月 21–23 日的四批实验已保留报告和配套证据，原包已清理。

> 2026-12-23 本地 `exp/slam-multiview-visual-surfaces` 新增 [Isaac Sim 复访实走与独立地图对照](experiments/surface-navigation/REPORT.md)。[交互入口](experiments/surface-navigation/console.sh)只在显式表面实验中把固定历史面校正和 IMU 传播接给 PCT、SCAN 及 Go2 航点控制。默认启动方式保持不变。[离线复核](experiments/surface-navigation/evaluate.sh)与实走分离。两趟主对照和 60 个独立机位见数据卷 `runs/slam-multiview-visual-surfaces/20261223T045023Z/delivery/index.html`。

> 2026-12-23 本地 `exp/slam-multiview-visual-surfaces` 新增[连续表面、玻璃光路与在线定位实验](experiments/continuous-surface-feedback/REPORT.md)。按 [reproduce.sh](experiments/continuous-surface-feedback/reproduce.sh) 分阶段复核 Isaac Sim 台架、原始三路消息和隔离 ROS 发布。交互页位于数据卷 `runs/slam-multiview-visual-surfaces/20261222T161257Z/delivery/index.html`。实验使用既有走行记录，保持导航默认路径不变。

> 2026-12-22 本地实验分支 `exp/slam-multiview-visual-surfaces` 完成 [Go2 四趟实走与 FAST-LIVO2 重建对照](experiments/isaac-robot-reconstruction/REPORT.md)。Isaac Sim 中按项目里程计行走，停车后由 [rebuild.py](experiments/isaac-robot-reconstruction/rebuild.py) 读取实收激光、图像、IMU 与 MapStore。数据卷 `runs/slam-multiview-visual-surfaces/20261222T032514Z/showcase/index.html` 可逐束检查、回放与对比单趟 / 多趟模型。原生逐束归档默认关闭，离线重建与定位对照未写回导航。

> 2026-12-22 在本地 `exp/slam-multiview-visual-surfaces` 做了 [Isaac Sim 环境重建实验](experiments/isaac-surface-reconstruction/REPORT.md)。从单椅、八物体回环到办公室，分别检查连续扫描、几何精化、2DGS 外观、实例分离和 PhysX 接触。数据卷 `runs/slam-multiview-visual-surfaces/20261221T142140Z/showcase/index.html` 可离线查看。测量和生成候选分开保留，未接入导航主链。

> 2026-12-21 本地实验分支 `exp/slam-multiview-visual-surfaces` 已变基到 [Wave 2A](docs/design/wave2a-dynamic-occupancy-and-track.md) 的 `feat/slam-midterm-dynamic-track @ b8bc3c8`。[Wave 2B 首轮离线基准](experiments/slam-multiview-visual-surfaces/REPORT.md) 原始提交为 `27d4eb3`。[关联前的候选观测](experiments/slam-multiview-visual-surfaces/REPORT.md#关联前的候选观测)已独立复跑，`0018` 从原生去畸变过程导出采样射线。[动态归属和静态面元复核](experiments/slam-multiview-visual-surfaces/REPORT.md#动态归属与静态面元双线复核)覆盖四组公开激光序列、Isaac 八段回放与 M3DGR 固定位姿留出实验。附属点和面元评分只供离线评估。本地 `main` 为 `20019d7`。下方保留历史盘点。

> 2026-12-19 本地修复分支 `fix/midterm-surface-lifecycle` 以 `e7cadb7` 为父提交，改进[中端地图](src/embodied_navigation/localization_mapping/README.md)的视觉引用、动态面清退和帧间交付。与本地 `main @ 20019d7` 的关系见[任务板](docs/plan/TASKS.md)。下文保留历史盘点口径。

> 盘点日期 2026-12-11。固定集成基线为 `main @ 03189e4`。待审候选 `refactor/orthogonal-core-and-perf @ 2e44f0b` 从 `feat/soft-confirmation-stop-gate @ 774eb76` 继续开发。 [中文简版入口](README_zh.md)

Unitree Go2 embodied navigation stack in **Isaac Sim / DynaNav** (with **Habitat-Sim HM3D** cognitive/memory benchmarks): simulated sensors → FAST-LIVO2 frontend + V1–V4 Planar BA / dynamic SLAM backend + proprioceptive joint EKF → PCT global + native SCAN local planning → RouteTracker → RoboGauge MoE-CTS locomotion, topped by a unified Embodied Agent runtime (`agent/`), 3D/4D hierarchical hybrid memory (`semantic_mapping/`), offline 3D mesh reconstruction (`offline_recon_assets/`), and multi-camera visualization (`visualization/`).

本文件面向“新开会话、快速讲透整个项目”的读者。阅读顺序：本文件 → [开发路线图 ROADMAP](docs/plan/ROADMAP.md) → [活体任务板 TASKS](docs/plan/TASKS.md) → [外部与内部基线总表 BASELINES](docs/plan/BASELINES.md) → [架构图谱](docs/architecture/README.md) → [协作规则 AGENTS](AGENTS.md) → 需要的模块 `README.md`。

## 1. 项目定位与端到端架构 / Overview & Architecture

项目唯一产品主线是 **D 路径：Isaac Sim / DynaNav**，唯一固定集成/发布基线是低频更新的 `main`。Gazebo 旧主线（A 路径，`start.py` / `launch/` / `control/` / 私有 Fast DDS）与 B/C Gazebo 基准源码均已从 `main` 工作树删除；审查前完整源码恢复点是附注 tag `archive/20261109-pre-review`（解析到 `7ef3cf6`），不要恢复。旧版动态行人参考点为 `ref/dynanav-dynamic-pedestrian @ f62c83c`；当前动态 SLAM 与 4D 场景图能力已通过全新实现集成至本统一底座。

### 主题分支进展（2026-12-11）

两端共同祖先为 `03189e4`，候选领先 22 次提交，可由用户快进；`main..2e44f0b` 相差 256 个文件（`+38,985 / -24,009` 行），末次提交 `2e44f0b` 净减 `13,489` 行。Wave 0–3 正交重构与兼容修复引入跨平台协议（`agent/contracts/`）、统一时空记忆（`memory_ir/`）、可组合 SLAM 后端（`backend.py` 301L 拆出 `factor_graph.py` 等 6 个核心运行模块，并新增 `config.py` 与 `trajectory_metrics.py` 辅助模块，同包共新增 8 个 `.py`）、公共几何包（`common/geometry/` 4 模块）与逐臂视觉缓存（`agent/adapters/scene_vision_cache.py`），将运行时模块导入环从 `6` 降为 `0`（实测最长 Python CLI 289 行，架构守护普通脚本上限 290 行），并恢复 Habitat Python 3.9.19 全兼容。[架构定位](docs/architecture/README.md)

两轮真实 Habitat EGL 均跑在开发子集（GOAT 每臂 3 栋、6 集、45 个子任务；OVON 每臂 5 栋、20 集；四相机 360° 环视配合特权 NavMesh 跟随，`comparable_to_unprivileged_leaderboard=false`），且均配置 `workers=32 / scenes=4 / --max-llm-concurrency 24`：
- **Round 1（`runs/20261211-post-4wave-soft32/`，`536b12d`，6 臂，18,966s，`rc=0`，`CRASH=0`）**：各对应臂相对 12-10（`24 workers / 3 scenes`）观测到 GOAT 每轮工具耗时下降 **44.4%–70.0%**（44.4%、63.8%、66.9%、70.0%；重构的独立净贡献留待同配置对照），同时暴露超 6,000 字符截断丢失 `confirmation_token`（23 次）、`unbound_target_instance` 过杀及 210 个超时空轮；随后通过 `5a2426f`/`721dde9` 纠偏并在 `2e44f0b` 按用户裁决彻底取消导航停前门禁。
- **Round 2（`runs/20261211-advisory-no-gate-4arm/`，`2e44f0b`，4 臂，16,506s，`rc=0`，`CRASH=0`，`TE=0`，`pre_stop_gate_rejects=0`）**：`129/129` 次 `finish_task` 全部放行，**486 份工具回执共送达 `559` 条提醒**，观测 18 个空轮（两轮同时改变了代码、结束策略、实验臂组成与外部负载条件）。GOAT `@0.25m` 较 12-10 最佳软门从 `68.89% / 75.56%` 降至 `60.00% / 46.67%`（1.0m 成功但 0.25m 失败各有 `10 / 14` 条，其中曾进 0.25m 的有 `10 / 12` 条最终停在 `0.267–0.466m`），OVON 树图臂 `@0.25m SPL` 达该臂历次最高 `0.2685`（Token `-48.0%`）。无门禁下，`r09` 在双半径成功率（`60.00%/82.22%` vs `46.67%/77.78%`）、`0.25m SPL`（`0.2879` vs `0.2241`）、轮次（`464` vs `590`）与提示 Token（`69.33M` vs `86.80M`）上领先 `r18`，但 `@1.0m SPL` 是 `r18` 更高（`0.4012` vs `0.3517`）。[两轮成绩与收据](docs/plan/BASELINES.md)

后续重点已从 Habitat bench 局部贴脸拟合切回**真实 SLAM 基准回归 + 通用 2.5D/布局与房间拓扑空间理解**：优先用 12-04/05 真实 bag 回归拆分后的 `FactorGraph`（分表对照 Online 与 Final 轨迹），目前拆分后尚未复跑真包；V4 新启动器壳的 Isaac GUI 端到端冒烟、`Dynamic01` 独立外参标定与 Isaac 动态闭环、本体 EKF 在线接线、4D 行人及物体搬移物理闭环、非特权执行器与跨未见建筑扩样（分别核验去重建筑数/集数/子任务数）均仍待实测。

### 1.1 现行接口与模块状态（2026-12-11）

`refactor/orthogonal-core-and-perf @ 2e44f0b` 的 Habitat Agent 自主决定何时调用 `finish_task`。导航与视觉工具（`inspect_vision`/`navigate_to`/`goto_pixel`/`maneuver`）返回的 `reminders` 提示候选身份、停靠距离及历史记忆来源。调用即结束子任务，`verifiers.py`（243 行）仅对 Habitat 导航结束钩子（`AdvisoryFinishHook` / 兼容别名 `ObjectNavFinishVerifier`）恒返回 `allowed=True`（零真值 `semantic_sensor` 读取），将只读观测与首次停靠回调交给评分器；同文件 `ReportFinishVerifier` 仍保留报告摘要校验，4D 动态防碰撞门 `loop_clearance_gate.py` 完整保留。旧配置中的 `strict` 和 `soft_confirm` 由 `normalize_stop_gate_mode` 统一归一按 `advisory` 运行。DynaNav 流式规划器调用 `stop_claim` 时也直接结束规划，并分别报告主动结束、记忆证据和执行器停机回执。[完成钩子](src/embodied_navigation/agent/tools/verifiers.py) · [提醒专项测试](tests/unit/test_advisory_finish_and_reminders.py)

Habitat 因果账本和四维跟踪共用[时空记忆日志](src/embodied_navigation/localization_mapping/semantic_mapping/memory_ir/)。`append_batch` 原子发布一批事实。`slice(as_of_ns, pose_revision)` 固定提交边界和两项查询上限，随后补录的旧帧只出现在新切片中。子图位姿更新后，读者用新的子图变换投影原有局部测量。检索、停靠证据查询、拓扑、占用、轨迹和离线重建可以从同一切片读取。[内存契约测试](tests/unit/test_memory_ir_conformance.py) 覆盖并发失败、历史回放与重投影代价。

Habitat 评测按场景分别提供三类 CLI 入口：单臂普通 Agent 评测使用 [多轮 Agent 入口](scripts/run_habitat_agent_eval.py)，官方基准单臂评测使用 [官方基准入口](scripts/run_habitat_official_benchmark.py)，两轮多臂 EGL 并发消融则统一通过 [共享场景多臂池入口](scripts/run_shared_scene_ablation_pool.py) 调度；官方评分与双半径指标计算位于 [官方评分器](src/embodied_navigation/agent/tools/habitat_scorer.py)，占据栅格、深度几何与底层辅助集中于 [Habitat 工具包](src/embodied_navigation/planning/exploration/habitat/)。DynaNav 静态任务 CLI 继续提供单轮规划、独立视觉观察和哨兵控制，二者通过 [运行时决策传输](src/embodied_navigation/agent/runtime/llm_transport.py) 共用截止时间和流式决策读取。旧的 30 题离线套件可由 `d806538` 复现。

截至 `2026-12-11`，`main @ 03189e4` 已正式集成 Phase 1–5 全部 7 大主线模块与全套教程/架构/ADR 文档；待审候选 `refactor/orthogonal-core-and-perf @ 2e44f0b` 在此基础上完成共享场景高并发、Wave 0–3 正交重构与纯提醒去门禁。必须严格区分**“源码与开发集/离线测试已闭环”**与**“尚待真包回归 / 去特权扩样 / Isaac 物理闭环”**：

| 模块域 | 已验证能力与实测基线 | 尚待闭环 / 后续门槛 |
| --- | --- | --- |
| **1. SLAM V4 Planar BA + C++ 加速 + FactorGraph 拆分**（底座已入 `main @ 03189e4`，拆分在 `2e44f0b`） | V1–V4 重力/定向 Planar BA、`_cpp/slam_backend_accel.cpp`、`run_dynanav_native_exploration.sh` 默认 V4 接线、PGID 隔离与原子 `MapStore` flock；Isaac `343.72 m / 2,460 KF` 实测 `2.68 cm` online / `2.02 cm` final（Astra `AUDIT_GO`）；Wave 3 将 `backend.py` 拆薄为 301 行门面，拆出 `factor_graph.py` 等 6 个核心运行模块及 `config.py` / `trajectory_metrics.py` 辅助模块（共新增 8 个 `.py`） | **拆分后尚未重跑 12-04/05 真实 bag SLAM 基准**；**新启动器壳 1 次完整端到端 Isaac GUI 冒烟** |
| **2. 多算法 SLAM 统一基准**（已入 `main @ 03189e4`） | `backend/baseline_benchmark.py` + `scripts/eval_slam_baselines.py`，统一 Umeyama SE(3) Online vs Final 基准（`GLIM / IG-LIO / FAST-LIO2 / KISS-ICP / OpenVINS / ORB-SLAM3 / VoxelMap`） | 同步复核新加入数据的 Online/Final 与停靠边界 |
| **3. 动态 SLAM**（已入 `main @ 03189e4`） | 3 层半静态驱逐、回溯剪枝、`static_landmarks.py`；`M3DGR_Dynamic01` 仅因果滤除臂 Final `174.1 mm`（vs `glim_global 160.2 mm`） | **独立标定段冻结外参复跑**、同序列静态/动态消融与 Isaac 在线动态闭环 |
| **4. 本体联合 EKF**（已入 `main @ 03189e4`） | `localization_mapping/proprio_observer/` 6D/9D/12D-OU 联合 EKF，完成 Astra A1–A5 / B1–B7 修复（PyTorch 2.7 最新套件 `28/29`，1 skip） | **在线接入 FAST-LIVO2 / Isaac** 并与松耦合对照验收 |
| **5. 顶层 Agent + 高并发 + Wave 0–3 正交重构 + 纯提醒去门禁**（候选分支 `refactor/orthogonal-core-and-perf @ 2e44f0b`） | 汇合 `43c5b01`（多臂共享场景池）与 `8d76fab`（9 轮 Astra 硬契约），经 Wave 0–3 引入 `agent/contracts/`、`memory_ir/`、`agent/adapters/scene_vision_cache.py`；`2e44f0b` 移除停前门禁改用 `AdvisoryFinishHook` + `advisories.py`；Round 2 真实 EGL 4 臂（`workers=32, scenes=4, llm=24, rc=0, TE=0`）129/129 全放行、486 份工具回执送达 559 条提醒，GOAT `r09` `vp@0.25m 60.00% / vp@1.0m 82.22%`（turns `-28.8%`、tokens `-31.5%`、tool `-60.5%`），OVON 树图 `@0.25m SPL 0.2685`（tokens `-48.0%`）；（12-10 `feat/soft-confirmation-stop-gate @ 8310573` 软门历史最高 `75.56% / 0.4255` 曾因 P1-1..P1-5 判 `BLOCK`，已随 `2e44f0b` 退场） | **独立审阅 `main..2e44f0b` 差异**；**同输入隔离逐臂视觉缓存开关对照**；全系仍为特权 NavMesh 开发抽样（`comparable_to_unprivileged_leaderboard=false`），GOAT `@0.25m` 低于 12-10 软门（主因停在 `0.267–0.466m`），待分别按去重未见建筑数、集数（`GOAT 36+ ep` / `OVON 120+ 集`）与子任务数扩样及非特权控制复测，并推进通用 2.5D/房间拓扑理解 |
| **6. 离线 3D 网格重建与资产导出**（已入 `main @ 03189e4`） | `semantic_mapping/offline_recon_assets/`（Hunyuan3D 补全 + 7-DoF 对齐 + Chamfer/IoU + COLMAP/PBR 导出） | **保持离线旁路**；固定输入前缀、材质指标与 Isaac USD 导入验收 |
| **7. 4D 活体场景图与具身闭环 + B2 仲裁**（已入 `main @ 03189e4`） | `FourDMemoryBridge`、`FourDObjectTracker`、`LoopClearanceGate`、`EventDrivenTaskArbiter`、`FourDEmbodiedLoop` | **真实动态行人/目标搬移 Isaac 物理闭环**与动态重访存在率验收 |
| **8. 外部 Arena 与备份（未合入）** | `arena/memory-retrieval-openvocab @ eb46c0e`（EGL GOAT `73.33% / SPL 0.4565`）、`arena/mesh-anchor-reprojection @ e9617ac`、`arena/slam-dynamic-reactivation @ 4759890`；`backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` | Arena 候选待 Astra P1 审查/手术后按需摘取（并需与纯提醒基线正交评估）；`backup` 7 天 TTL 至 `2026-12-12`，禁止直接合入 |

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
| 基础设施 | `common/` | `common/geometry/`（`camera.py`/`lie.py`/`pose_buffer.py`/`rigid.py`）、LLM 配置、运行时 IO、进程日志、遥测、状态契约 | [README](src/embodied_navigation/common/README.md) |
| 仿真 | `simulation/` / `dynanav/` / `capture/` | Isaac / DynaNav 场景、传感器采集、真值去畸变、PCT/SCAN worker、`operator_map` | [simulation](src/embodied_navigation/simulation/README.md) · [dynanav](src/embodied_navigation/simulation/dynanav/README.md) · [capture](src/embodied_navigation/simulation/dynanav/capture/README.md) |
| 感知 | `perception/` | 深度包、位姿/速度契约、视觉工具客户端（SAM3/SigLIP）与延迟服务 | [README](src/embodied_navigation/perception/README.md) |
| 定位建图 | `localization_mapping/` | 前端接入、SLAM 后端、本体 EKF 与语义建图总入口 | [README](src/embodied_navigation/localization_mapping/README.md) |
| 定位建图 | `localization_mapping/backend/` | 拆薄门面 `backend.py`（301L）+ 6 个核心运行模块及 2 个辅助模块、V1–V4 Planar BA、`_cpp/slam_backend_accel.cpp`、原子 `MapStore`、`static_landmarks.py`、多算法基准 | [README](src/embodied_navigation/localization_mapping/backend/README.md) |
| 定位建图 | `localization_mapping/proprio_observer/` | 本体 6D/9D/12D-OU 联合 EKF 观测器、训练与评测 | [README](src/embodied_navigation/localization_mapping/proprio_observer/README.md) |
| 定位建图 | `localization_mapping/semantic_mapping/` | 场景图、`memory_ir/`（`SpatioTemporalMemoryLog` + 6 视图）、`hierarchical_memory/`、`hybrid_store/`、`tree_graph_retrieval/`、`four_d_tracking/`、4D 桥接、`offline_recon_assets/` | [README](src/embodied_navigation/localization_mapping/semantic_mapping/README.md) |
| 规划 | `planning/` / `pct/` / `exploration/` | PCT 全局、SCAN 局部、扫描交接、深度占用格网与探索航点候选 | [planning](src/embodied_navigation/planning/README.md) · [pct](src/embodied_navigation/planning/pct/README.md) · [exploration](src/embodied_navigation/planning/exploration/README.md) |
| 控制跟踪 | `navigation/` / `robogauge/` | `RouteTracker` 路线跟踪与 `yaw_action` 转向动作（纯策略，不依赖 ROS/Isaac） | [navigation](src/embodied_navigation/navigation/README.md) · [robogauge](src/embodied_navigation/navigation/robogauge/README.md) |
| 机器人执行 | `robot/` / `unitree/` / `robogauge/` | Go2 观测契约与 MoE-CTS 策略运行时 | [robot](src/embodied_navigation/robot/README.md) · [unitree](src/embodied_navigation/robot/unitree/README.md) · [robogauge](src/embodied_navigation/robot/unitree/robogauge/README.md) · [native](src/embodied_navigation/robot/unitree/policy/native/README.md) |
| 顶层 Agent | `agent/` | 52 个 `.py`：跨平台 `contracts/`、`adapters/scene_vision_cache.py`、`EventDrivenTaskArbiter`、`LoopClearanceGate`、`FourDEmbodiedLoop`、纯提醒 `advisories.py`、Habitat `AdvisoryFinishHook`、提示词与适配器 | [README](src/embodied_navigation/agent/README.md) |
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

# 单元测试与回归测试（`2e44f0b` 实测：Py3.9 `540/540`；Py3.12 `unit 1,437/1,447`、`reg 57/60`、`guards 5/5`；PyTorch 2.7 `28/29`；`main @ 03189e4` 基线见 `tests/README.md`）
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
| [docs/plan/BASELINES.md](docs/plan/BASELINES.md) | 外部顶会标杆（`SuperNav` / `SuperMap` / `CGFM-Nav` / `GLIM`）与截至 2026-12-11 的 EGL 对照及红线 |
| [docs/plan/TEST_PLANS.md](docs/plan/TEST_PLANS.md) · [BRANCH_EXPERIMENTS.md](docs/plan/BRANCH_EXPERIMENTS.md) | 验收测试计划与分组实验设计 |
| [AGENTS.md](AGENTS.md) | 硬规则、SHA 绑定测试基线、分支命名与生命周期、数据卷规则、README 维护要求 |
| [docs/README.md](docs/README.md) | 文档分类索引（权威说明 / 计划 / 教程 / 架构图谱 / 实验历史 / 审查 / 验证 / 依赖） |

### 5.2 分支管理（2026-12-11）

| 分支 | 状态 / 用途 |
| --- | --- |
| 本地 `main` / `origin/main` | 本地 `main @ 03189e4`（已合入原 `feat/unified-main-base` 全栈底座）；本地远端跟踪引用 `origin/main` 为 `16864a6` |
| `feat/soft-confirmation-stop-gate @ 774eb76` | 历史软门分支，`8310573` 的审查结论为 `BLOCK` |
| `refactor/orthogonal-core-and-perf @ 2e44f0b` | 用户待审的快进候选，结束钩子已改用纯提醒 |
| `feat/shared-scene-high-concurrency @ 43c5b01` · `feat/agent-tool-contracts-and-stop-gate @ 8d76fab` · `exp/validate-tool-contracts-32way @ dcbb2c6` | 上述演进链的中间里程碑分支，现已完整收拢为 `feat/soft-confirmation-stop-gate` 的历史祖先 |
| `git branch --merged main`（排除 `main`）共 25 条本地指针 | `ahead_of_main=0`：含 `feat/unified-main-base`、`feat/v4-planar-ba-launcher-wiring @ 46b52a9`、`exp/slam-baselines-benchmark @ 2b3718f`、`exp/slam-dynamic-and-generalize @ 5555d55`、`exp/proprio-joint-ekf-tight-coupling @ b494469`、`fix/memory-retrieval-and-stop-gate @ 3a14185`、`exp/step5-habitat-nav @ ed5196c`、`exp/recon-3d-mesh-assets @ 4febc3d`、`feat/4d-memory-and-embodied-loop @ d334324` 与 `docs/sync-20261207-status-and-baselines @ d9e1e64` 等（待用户集中退役） |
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
