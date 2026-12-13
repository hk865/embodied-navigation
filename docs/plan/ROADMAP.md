# 开发路线图（ROADMAP）

> 2026-12-13。固定集成基线为 `main @ 20019d7`（已快进合并原 `refactor/orthogonal-core-and-perf @ 2e44f0b` 与同步提交 `20019d7`）。四分支联合底座（`feat/verified-map-core @ 2893b73`、`feat/degeneracy-adaptive-slam @ 9a4b8e3`、`feat/map-derived-planning @ 1624f95`、`feat/layout-topology-agent-tools @ 2a54997`，跨文件重叠为 `0`）与 `docs/verified-map-architecture @ 0fb6ba0` 现已在集成试验分支 **`exp/verified-map-integration @ 4fe5ae7`** 完成 0 文本冲突合并、真实数据验证与三路修复，尚未合并入 `main`。

本文件是项目唯一固定基线的开发计划入口。阅读顺序：根 [README.md](../../README.md) → 本文件 → [TASKS.md](TASKS.md) → [BASELINES.md](BASELINES.md) → [全分支架构图谱](../architecture/README.md) → 架构决策记录（[ADR-0001](adr/0001-livo-yaw-pipeline-overlap.md)、[ADR-0002](adr/0002-embodied-agent-async-and-map-outlook.md)、[ADR-0003](adr/0003-streaming-fork-control-and-semantic-scene-graph.md)、[ADR-0004](adr/0004-incremental-mesh-3dgs-and-layered-backend-eval.md)、[ADR-0005](adr/0005-causal-keyframe-memory-hybrid-retrieval-and-4d-evolution.md)、[ADR-0006](adr/0006-noncausal-static-object-persistence-and-slam-feedback.md)）→ 各模块 `README.md`。协作、分支命名与生命周期以 [AGENTS.md](../../AGENTS.md) 为准。

> 下文 Phase 1–5 的成绩和分支登记保留当时的提交口径。

## VerifiedMapCore 四分支联合底座施工（2026-12-13，基于 `main @ 20019d7`）

围绕“可追溯多锚地图底座 → 退化感知自适应 SLAM → 地图派生安全规划与去特权执行 → 2.5D 房门拓扑与双世界工具”四端冻结契约，四条特性分支以严格互不重叠的文件所有权并行落盘提交：

| 分支 | SHA / 规模 | 核心交付边界与接口 |
| --- | --- | --- |
| `feat/verified-map-core` | `2893b73`（31 文件，`+4,005 / -132`） | `localization_mapping/verified_map/`（四态生命周期 `candidate` / `verified` / `tentative` / `evicted`、`static_gate_weight`、`planning_effect`、截断对数几率 `[-3.5, +3.5]` 与单 `capture_id` 一票制、10 元二阶矩 `AnchorContribution` 零重算重投影、`SnapshotKey` 事务边界）、`memory_ir/` 扩展、`causal_memory.py` 薄委托、`backend_adapter.py` 与 `four_d_tracking` 适配 |
| `feat/degeneracy-adaptive-slam` | `9a4b8e3`（`24b62c8..9a4b8e3`，50 文件，`+5,438 / -332`） | 共享面 Schur 消元、6-DoF 白化退化谱（`PoseHealth`）、前端选点与单次后验、弱向模态调度（`modality_scheduler.py`）、原始射线建档（`raw_scan_spool.py`）、位姿修订与 `ANEES` 一致性评分、`_cpp/plane_information.{cpp,hpp}` 与 FAST-LIVO2 补丁 `0013-adaptive-scan-evidence.patch` |
| `feat/map-derived-planning` | `1624f95`（41 文件，`+5,714 / -423`） | 统一规划切片 `PlannerMapView`（多层支撑、三态体素、增量 ESDF、动态净空）、五态路线报价 `RouteResult`（`reachable` / `approach_only` / `blocked` / `unknown` / `stale`）、DynaNav 控制撤销、`pct`/`scan` 补丁，以及无特权纯传感器执行器 `habitat_unprivileged.py` |
| `feat/layout-topology-agent-tools` | `2a54997`（50 文件，`+5,944 / -119`） | `semantic_mapping/layout/` 15 模块（`Layout25DView`、房门与空间关系、ID 迁移、房间指纹与 `anchor_constellation`、5,600 B `compact_digest`）、`visualization/layout_floorplan.py` 渲染、Habitat / DynaNav 布局拓扑工具与世界适配器接入（保持工具数不变及 `AdvisoryFinishHook` 恒放行契约） |

**已由各分支独立自验与跨分支契约联调项**：
- **四分支双 Python 与本体复核**：Python 3.12.3 与 Habitat Python 3.9.19 双环境 `compileall` 退出 0、架构守卫均 `5/5` 通过、`git diff --check` 通过且新增本机绝对路径为 `0`；PyTorch 本体套件复核均无新增失败，各分支全量单测与回归相对 `main @ 20019d7` 均保持零新增失败（具体数字见[测试入口](../../tests/README.md)与 [BRANCH_ACHIEVEMENTS.md](BRANCH_ACHIEVEMENTS.md)）。
- **C++ 实编与原生重放**：分支 2 后端加速库从空缓存编译加载，FAST-LIVO2 三项补丁应用后在 ROS Jazzy 容器由 `g++ 13.3` 完成链接（`libfast_livo2_core.so` SHA256 `4bcd0e2b7433576a817059f539d74837365ee98bf96064acebbde5b5a3dba237`）；分支 3 完成 1,000 次修订（含 250 次门框横移 30 cm 跨瓦片）增量 ESDF 零误差重放、10,000 次控制调用注入 2,500 次迟到样条零非零命令撤销、及真实 ROS 2 `candidate` 障碍候选撤销活动样条重放。
- **跨分支契约联调与无越权冒烟**：分支 2 在分支 1（`2893b73`）上跑通 8 次采集 254 条射线、修订 6→7 升级与先验读隔离；分支 3 消费相邻分支真实地图快照、`PoseHealth` 与布局门洞目标返回同版 `0.6 m` 路线，并在 HM3D `00770` 完成无越权（0 次访问 `pathfinder`/真位姿/语义传感器）四臂私有评分冒烟；分支 4 在 CPU 联测中跑通走廊侧发现未知门 → 穿门先返回 `approach_only` → 补测远侧支撑后返回 `reachable` 与换版步停控制。

**待收口与物理实测项**：
- **四分支联合审阅与顺序合入**：按契约边界与依赖顺序完成代码审阅、`main` 合并集成与全量联调复跑，并清理分支 2 中 `evaluate_tum_against_gt` 尚留存的 1 处 `legacy_unversioned` 兼容兜底（当前由冻结所有权外的 `test_constant_sensor_extrinsic_rotation_decoupled_rpe` 依赖）。
- **联合集成分支 `exp/verified-map-integration @ 4fe5ae7`（尚未并入 `main`）已验与尚存差距**：
  - **已验**：4 条特性分支 + 文档分支 0 文本冲突合并 + 夹具补齐 `ffbb044` + 3 项联调修复 `4fe5ae7`（增量 dirty-cell/lazy-BVH 投影使 `M3DGR_Dynamic03` `frame_59` 提交耗时 **`3.296 s → 0.108 s`**；`M3DGR Dynamic02 → Dynamic01` 独立外参严口径评分 `b6_dynamic_3layer` `301.62 mm / Z 3.98 mm`；原生 ROS 2 `ros_smoke.py` 普通跟踪与紧急避障均 PASS；HM3D `00801` 解锁前移至 `1.146 m` / `verified = 9`；Py3.12 单元 `1,613/1,623`、回归 `91/94`、守卫 `5/5` 全绿；1,916-KF V4 `18.4 / 14.2 mm` 与 3D 重建 `133` 实体均通过）。
  - **尚存差距**：HM3D `hfov=160°` 广角 `floor_visible_unprivileged()` 下 `RGBDOdometry` 第 10 步触发 `localization_lost`（`1.741 m` vs `90°` `0.032–0.073 m`），暂未提取出闭合 `rooms/doors > 0`；**Isaac Sim 动态行人实景物理闭环**即将于本集成工作树展开实跑；GOAT/OVON 未见建筑去特权大样本扩样仍待补跑。

## 主题分支里程碑（2026-12-11，已快进并入 `main @ 20019d7`）

| 阶段 | 工作树或提交 | 交付能力 |
| --- | --- | --- |
| Wave 0 | `95d3f6a` | 消除在线 `HybridSceneStore` $O(N^2)$ 重建与 `TreeGraphRetriever` 销毁重建；修复 `no_carryover` 多子任务 token 累加与 `publish_global_map` 缓存键；HTTP Keep-Alive 连接池、SAM3/SigLIP 拆锁、纯 PIL `floorplan.py`、向量化动态 LiDAR 滤波、虚拟时钟单测与架构守护 `test_architecture_guards.py` |
| Wave 1 → 纠偏 → 去门禁 | `d806538` → `5a2426f`/`721dde9` → `2e44f0b` | 由 `soft_confirm` / 令牌截断修正（6,000 字符截断丢 token 23 次）与拒停纠偏演进至按用户裁决彻底退役停前门禁：删 `runner_credentials.py`（2,025L）、`soft_confirmation.py`（302L）、`verifier_surface_checks.py`（1,180L）、`stop_pipeline/`（7 文件 699L）及 8 个门禁单测；`verifiers.py`（243L）仅对 Habitat 导航结束钩子（`AdvisoryFinishHook`/`ObjectNavFinishVerifier`）恒返回 `allowed=True`（零 GT 读取），同文件 `ReportFinishVerifier` 与 4D `loop_clearance_gate.py`（597L）保留；前置提醒抽至 `advisories.py`（117L）；`normalize_stop_gate_mode` 默认 `"advisory"` |
| Wave 2 | `74884cc` | 统一时空记忆日志 `memory_ir/`（`events.py`、`log.py`、`views.py` — `SpatioTemporalMemoryLog` + 6 个 `MemoryView`）；退役旧静态任务套件与记忆运行器（删 `eval_static_task_suite.py`、`run_habitat_memory_eval.py`、`habitat_memory_runner/`、`static_task_suite.py`、`test_static_task_suite.py`） |
| Wave 3 | `94f8a63` | 新增 `agent/contracts/`（`world.py`、`tools.py`、`benchmark.py`）、`common/geometry/`（4 模块）、`agent/adapters/scene_vision_cache.py`；将 `backend/backend.py`（2,560L）拆薄为 301L 门面，拆出 `factor_graph.py` 等 6 个核心运行模块并新增 `config.py` / `trajectory_metrics.py` 辅助模块（同包共新增 8 个 `.py`）；全仓导入环 `6 → 0`，实测最长 Python CLI `289` 行（`scripts/run_shared_scene_ablation_pool.py`，守护上限 `290` 行） |
| 兼容与传输 | `ff1af04`、`2213d7f`、`ac44fa0`、`536b12d` | 恢复 Habitat Python 3.9.19 全兼容、Pillow 8.4 位图字体、`hashlib`/Keep-Alive 复用及 `max_idle_s=10.0` + 陈旧 TLS socket 自动重连 |

两轮均配置 `workers=32 / scenes=4 / --max-llm-concurrency 24`，跑在真实 Habitat EGL 开发子集（GOAT 每臂 3 栋、6 集、45 个子任务；OVON 每臂 5 栋、20 集；四相机 360° 环视配合特权 NavMesh 跟随，`comparable_to_unprivileged_leaderboard=false`）：Round 1 `runs/20261211-post-4wave-soft32/`（`536b12d`，6 臂，18,966s，`rc=0`，`CRASH=0`）各对应臂相对 12-10（`24 workers / 3 scenes`）观测到 GOAT `tool_s/t` 下降 **44.4%–70.0%**（重构独立净贡献待同配置对照），并暴露 23 次令牌截断、硬拒过杀及 210 个超时空轮；Round 2 `runs/20261211-advisory-no-gate-4arm/`（`2e44f0b`，4 臂，16,506s，`rc=0`，`CRASH=0`，`TE=0`，`pre_stop_gate_rejects=0`）完成 `129/129` 放行，**486 份工具回执共送达 `559` 条提醒**，观测 18 个空轮（两轮同时改变代码、结束策略、实验臂组成及外部负载条件）。GOAT 两臂 `vp@0.25m` 从 12-10 软门的 `68.89% / 75.56%` 降至纯提醒的 `60.00% / 46.67%`（1.0m 成功但 0.25m 失败各有 `10 / 14` 条，其中曾进入 0.25m 的有 `10 / 12` 条，最终停在 `0.267–0.466m`）；纯提醒下，`r09` 在双半径成功率（`60.00%/82.22%` vs `46.67%/77.78%`）、`0.25m SPL`（`0.2879` vs `0.2241`）、轮次（`464` vs `590`）与提示 token（`69.33M` vs `86.80M`）上占优，`1.0m SPL` 则是 `r18` 较高（`0.4012` vs `0.3517`）。

**战略转向**：后续研发从 Habitat bench 局部贴脸拟合切回 **真实 SLAM 基准回归 + 通用 2.5D/布局与房间拓扑空间理解升级**。优先用 12-04/05 真实 bag 基准回归拆分后的 `FactorGraph`（分别比较同输入的 Online 与 Final 轨迹），目前拆分后尚未复跑真包；V4 新启动器壳的 Isaac GUI 端到端冒烟、`Dynamic01` 独立外参标定与 Isaac 动态闭环、本体 EKF 在线接线、4D 行人及物体搬移物理闭环、非特权执行器及跨未见建筑扩样（按去重建筑数/集数/子任务数分别验收）均仍待实测。[两轮实测](BASELINES.md) · [验收台账](TASKS.md)

## 1. 唯一固定基线与架构边界

项目唯一产品主线是 **D 路径：Isaac Sim / DynaNav + Unitree Go2 + RoboGauge MoE-CTS**（并包含 Habitat-Sim HM3D 认知与记忆评测支线），唯一官方集成/发布基线是 `main`。A 路径（Gazebo、`start.py → launch/main.py`、`control/`、私有 Fast DDS）与 B/C Gazebo 基准源码均已从 `main` 工作树删除；审查前完整源码恢复点是附注 tag `archive/20261109-pre-review`（解析到原 `archive/pre-review-20261109 @ 7ef3cf6`），不再恢复。旧版动态行人源码仍以 `ref/dynanav-dynamic-pedestrian @ f62c83c` 追证，当前动态 SLAM 与 4D 场景图已通过全新实现集成至本统一底座。

源码按九个一级子包组织，跨层只走显式接口，不越层直连（AST 单测守卫顶层 `agent/` 单向向下依赖）：

| # | 层 | 主要目录 / 入口 | 职责边界 |
| --- | --- | --- | --- |
| 1 | 仿真 | `src/embodied_navigation/simulation/` | Isaac Sim / DynaNav 场景、Go2 RGB-D / RTX LiDAR / IMU 采集、`--truth-pose` 真值模式、`operator_map`、仿真暂停与回执 |
| 2 | 感知与通信 | `src/embodied_navigation/perception/` + `common/` | 传感器消息适配、去畸变配对、健康门、视觉工具客户端（SAM3/SigLIP）与延迟服务；`common/geometry/`（4 模块）、LLM 配置、运行时 IO、进程日志与遥测 |
| 3 | 定位建图（前端 + 后端 + 本体 + 语义/4D/重建） | `localization_mapping/` + `third_party/fast_livo2/` | FAST-LIVO2 前端；`backend/`（`backend.py` 301L 门面 + 6 个核心运行模块及 2 个辅助模块、V1–V4 Planar BA、`_cpp/slam_backend_accel.cpp`、原子 `MapStore`、动态逐出、`static_landmarks.py`、多算法基准）；`proprio_observer/`（6D/9D/12D-OU 联合 EKF）；`semantic_mapping/`（场景图、`memory_ir/` 时空日志与 6 视图、`hierarchical_memory/`、`hybrid_store/`、`tree_graph_retrieval/`、`four_d_tracking/`、4D 桥接、`offline_recon_assets/`） |
| 4 | 规划 PCT + SCAN | `planning/` + `third_party/pct/` + `third_party/scan/` | PCT 实测分层支撑全局路线、原生 SCAN 局部轨迹、扫描交接、深度占用格网与探索航点候选 |
| 5 | 控制跟踪 | `navigation/` | `RouteTracker` / `ContinuousScanFollower` 跟踪、`yaw_action.py` 转向动作、RoboGauge 路线跟踪接口；输出到身体速度命令为止 |
| 6 | 机器人执行 | `robot/` | Go2 观测契约、RoboGauge MoE-CTS 策略运行时、策略原生观察与执行桥 |
| 7 | Agent 运行与介入层 | `agent/` + `scripts/explore_waypoint_client.py` + `.agents/skills/dynanav-explore/` | 顶层具身 Agent 运行时（`contracts/`、`adapters/scene_vision_cache.py`、`EventDrivenTaskArbiter`、`LoopClearanceGate`、`FourDEmbodiedLoop`、纯提醒 `advisories.py`、Habitat 恒放行 `AdvisoryFinishHook`、提示词与 Habitat 适配器）与 DynaNav 航点客户端；不写速度命令、不读仿真真值 |
| 8 | 可视化 | `visualization/` | Spring-Arm 防穿墙多机位相机与 RViz2 录制编排 |

默认端到端入口见 [根 README 的快速启动](../../README.md)；PCT/SCAN 时序与证据边界见 [PCT/SCAN 说明](../dynanav-pct-scan.md)。教程与架构图谱见 [docs/slam-tutorial/](../slam-tutorial/README.md)、[docs/agent-tutorial/](../agent-tutorial/README.md) 与 [docs/architecture/](../architecture/README.md)。

## 2. 阶段里程碑

### Phase 1 — 干净底座重构（已完成并合入 `main`）

- 历史分支：`refactor/06-clean-base @ f061a7e`（基于 `refactor/05-agents-rules`）。
- 合入里程碑：`88156de`，现已包含在 `main @ 2144e5f`。
- 成果：A 路径整块退役，P1/P2 死代码与废弃实验清理，动态行人源码移出主底座，七层边界与模块文档重建。
- 验收边界：保留当时的全量单测/回归失败名单记录；本次文档更新不重新宣称代码测试已复跑。

### Phase 2 — 第一优先真值闭环验证（已完成并合入 `main`）

- 分支：`exp/pct-scan-stairs-truth @ bb2eef2`，其成果随 Phase 1 合入 `main`。
- 方法：仿真真值位姿 + 200 Hz 真值去畸变 RTX 点云驱动通用 3D PCT + SCAN，跳过 SLAM 定位漂移干扰；不作为 SLAM 或实机验收证据。
- 结果：地下室至二楼大厅全链路，净爬升 **+3.25 m**，零撞墙/扶手、零 SCAN 失败、零楼梯特化规则。
- 复现：保留 `bb2eef2` 与运行报告身份；后续若撤分支指针，先创建附注 tag 并登记 [TASKS.md](TASKS.md)。

### Phase 3 — 干净基线收口与 yaw/IMU 修复（已完成并合入 `main`）

- SLAM 公共接口初步规范化：IMU 偏置协方差参数、各向异性信息矩阵、`BackendConfig.from_dict/from_json` 严格配置加载与 `node.py --config`。
- 默认 FAST-LIVO2 + PCT/SCAN + Agent 探索烟雾测试完成；全仓库计划与模块文档重建完成。
- 修复分支 `fix/livo-yaw-and-imu-patch @ 5049ec7` 已通过 `9b6dc85` 合入，当前 `main @ 2144e5f` 已包含。
- 结论：Phase 3 不再保留“待合 `main`”待办；测试数字按目标 SHA 单独记录，不把特性分支测试数升级为 `main` 基线。

### Phase 4 — SLAM 后端演进、V4 接线与统一基准（已合入统一底座，仅余 1 次 GUI 冒烟）

**演进脉络**：V1 三路独立对照 → V2 配置/在线加载/锚点与去重修复 → V3 组合、平面、颜色视觉与表面子图消融 → V4 重力校准、有向 Planar BA、滑窗与全局图 → C++ 热路径加速（`_cpp/slam_backend_accel.cpp`）→ 多算法统一基准与启动器接线。

| 工作线 | 当前状态（已并入 `feat/unified-main-base`） | 尚未完成的验收 |
| --- | --- | --- |
| V1/V2/V3 离线对照 | V2 `D1/D2/D3` 30/30 组、V3 `D1–D4` 离线对照已完成并保存报告 | 旧实验按 SHA/用途归档，不继续叠加；结论只适用于对应输入与预设 |
| V4 Planar BA + C++ 加速 + 启动器接线 | `feat/v4-planar-ba-launcher-wiring @ 46b52a9` 已合入 `a8472a1`（含 `49b0f5b` `MapStore` 原子 flock 修复）：`run_dynanav_native_exploration.sh` 默认 V4 接线 + PGID 隔离；Isaac `343.72 m / 2,460 KF` 长轨实测 `2.68 cm` online / `2.02 cm` final + R3LIVE/M3DGR + D1–D4，Astra `AUDIT_GO` | **仅余新启动器壳 1 次完整端到端 Isaac GUI 冒烟** |
| 多算法 SLAM 统一基准 | `exp/slam-baselines-benchmark @ 2b3718f` 已合入 `fd290fb`：`baseline_benchmark.py` + `eval_slam_baselines.py`，修复分阶段口径、无姿态真值防护与跨序列表述 | 后续新序列复测需同步遵守 Online/Final 分表与独立外参红线 |

### Phase 5（历史底座合龙与 12-10 软门快照；2026-12-11 现行纯提醒方案见页首）

> 历史边界说明：本节原表记录 `2026-12-10` 对 `feat/soft-confirmation-stop-gate @ 8310573 / 0914143` 的阶段验收快照；该软门禁及相关门禁模块已于 `2026-12-11` 在 `refactor/orthogonal-core-and-perf @ 2e44f0b` 彻底移除（不再执行 P1-1..P1-5 修复），现行状态见页首「主题分支里程碑（2026-12-11）」与第 3 节。

截至 `2026-12-10`，七大主线模块与 Phase 5 B1–B5 首轮主线修复已完成对 `main @ 03189e4` 的合入；历史分支 `feat/soft-confirmation-stop-gate`（基于 `exp/validate-tool-contracts-32way @ dcbb2c6`）曾推进 **R1–R9 工具契约 / P0 OVON `0.9 m` 基线 + `soft_confirm` 二次确认软门禁（`8310573`） + 超大源码/单测拆分（`0914143`）**。下表严格区分**“已在 CPU/单测/3–5 栋开发集 EGL 验证”**与**“尚待真包回归 / 去特权扩样 / Isaac Sim 在线物理闭环”**：

| 工作线 | 当前真实状态（2026-12-10） | 下一道门槛（审查 / 扩样 / 在线闭环） |
| --- | --- | --- |
| 动态 SLAM | 原 `exp/slam-dynamic-and-generalize @ 5555d55` 已合入 `main`：3 层半静态驱逐、回溯剪枝与 `static_landmarks.py`；`M3DGR_Dynamic01` 因果动态滤除臂 Final `174.1 mm`（vs `glim_global 160.2 mm`） | 独立标定段冻结外参并复跑、同序列静态/动态消融与 Isaac 在线动态闭环（外部 `arena/slam-dynamic-reactivation @ 4759890` 经 Astra P1 手术后待摘取） |
| 本体联合 EKF | 原 `exp/proprio-joint-ekf-tight-coupling @ b494469` 已合入 `main`：`localization_mapping/proprio_observer/` 6D/9D/12D-OU 联合 EKF 与 Astra A1–A5/B1–B7 修复（PyTorch 缺失环境下 `test_proprio_joint_ekf.py` 存在 3 条前置环境报错） | 与 FAST-LIVO2 / Isaac 在线联机接线，冻结松耦合对照、盲区与协方差口径后验收 |
| 顶层 Agent + B1 Habitat + B3/B4 记忆（12-10 软门历史节点，12-11 已改为 `2e44f0b` 纯提醒） | `main @ 03189e4` 已含 B1–B4 主线与 `a1f888e + 3a14185 + ed5196c + 49b0f5b` 首轮修复（**不含外部 `eb46c0e`**）；12-10 `feat/soft-confirmation-stop-gate`（`8310573 → 0914143`）曾测得 GOAT `75.56% / SPL 0.4255`、OVON `65.00% / SPL 0.3002` 并完成 `<= 105 KB` 拆分，因 Astra 判 `BLOCK` 与 12-11 `536b12d` 实测截断/过杀问题已于 `2e44f0b` 彻底移除停前门禁，改用纯提醒 `AdvisoryFinishHook` + `advisories.py` | 12-11 现行纯提醒基线（`2e44f0b`）尚待独立审阅 `main..2e44f0b` 差异、补跑同输入视觉缓存开关对照、以及按去重未见建筑数、集数（目标 `OVON 120+ 集`）与子任务数分别扩样和非特权复测（当前均为 `comparable_to_unprivileged_leaderboard=false`） |
| 离线 3D 重建与资产导出 | 原 `exp/recon-3d-mesh-assets @ 4febc3d` 已合入 `main`：`semantic_mapping/offline_recon_assets/`（Hunyuan3D 补全 + 7-DoF 对齐 + Chamfer/IoU + COLMAP/PBR 导出），**保持离线旁路** | 固定输入前缀与资产来源，完成材质指标和 Isaac USD 导入验证（外部 `arena/mesh-anchor-reprojection @ e9617ac` 经 Astra P1 手术后待摘取） |
| 4D 活体场景图 + 具身闭环 + B2 仲裁 | 原 `feat/4d-memory-and-embodied-loop @ d334324` 已合入 `main`：`FourDMemoryBridge`、`FourDObjectTracker`、`LoopClearanceGate`、`EventDrivenTaskArbiter`、`FourDEmbodiedLoop` | 真实动态行人/目标搬移的 Isaac 联机物理闭环与动态重访存在率验收 |
| 教程、架构图谱与工程治理 | `docs/slam-tutorial/`、`docs/agent-tutorial/`、`docs/architecture/`、`docs/plan/adr/0001–0006`、`docs/plan/research/` 已入 `main`；`0914143` 完成 `agent/` 与 `tests/unit/` 超大文件拆分（变动文件上限 `<= 105 KB`） | 持续随后续在线闭环与 `backup/b1-b3-b4-overaudited-20261205` TTL（`2026-12-12`）清理同步维护 |
| 未决备份与外部 Arena 候选 | `backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` 与旧分支 `feat/agent-streaming-monitor @ 815c81d`、`feat/static-memory-streaming @ e46b718` 仍未合入 `main` | `backup` 分支 7 天 TTL 至 `2026-12-12` 回收反例，禁止直接合并；剩余 Arena 候选先过 Astra 审查/手术再按门槛摘取 |

#### 学术评测红线

1. **特权执行器必须声明**：每份报告明确是否使用真值位姿、全局定位、Oracle 地图、特权动作/目标信息或其他非公开信息；不得把特权设置下的成绩写成普通在线策略成绩。
2. **Online 与 Final 分表**：Online 只使用决策时已到达的因果信息；Final 允许未来帧做全局优化。两者分别报告、分别排名，禁止混比，禁止把离线 Online 误称包含 ROS 发布延迟的在线闭环。
3. **`Dynamic01` 外参独立复核**：当前约 `178°` 安装旋转由测试段估计，正式结果须由独立标定段冻结外参并复跑；不得用测试段真值拟合外参作为主结果。
4. **±10 mm 停靠独立实测**：轨迹 ATE、重访一致性或在线里程计结果不能直接换算为卷尺停靠合格率；须在独立停靠台架/工位实测各轴偏差、测量不确定度与通过率。
5. **冻结评分器与分母**：固定任务、起点、种子、动作/时间预算、指标和异常处理；`crashed_inv_gt` 等异常同时给出全量任务结局，不能只保留成功样本。报告源码 SHA、工作树差异、配置、输入和运行收据。

#### 向 `main` 分批收口的准入门槛

- 固定来源 SHA、实际工作树差异、merge-base 与目标消费者；明确哪些是 Git 祖先、哪些只是内容提取。
- 在 LF 换行的独立克隆按目标 SHA 重跑全量单测/回归，失败名单相对基线不新增；不得靠删断言、加 skip 或调大超时通过。
- 达到该能力的证据层级：CPU/离线回放、在线接线、在线任务成绩分开写；导航结论必须绑定 run 目录、时间轴与回执。
- 完成独立审阅与逐行 diff 复核；学术结果满足上述红线，性能结果有同输入基准与数值等价。
- 更新 [README.md](../../README.md)、本文件与 [TASKS.md](TASKS.md)，把已合入能力与仍在研能力分开；由用户执行合并、tag 发布、删除和推送。

## 3. 分支归属与状态（2026-12-11）

2026-12-13 在工作树核对：本地 `main @ 20019d7`（本地远端跟踪引用 `origin/main @ 16864a6`）已快进并入原 `refactor/orthogonal-core-and-perf @ 20019d7`（含 Wave 0–3 正交重构、Py3.9/TLS 兼容修复及彻底退役停前门禁）以及原 7 大主线模块与首批 Agent 记忆修复；`git branch --merged main`（排除 `main`）共 31 条已合入本地指针待用户归档退役。当前在 `main @ 20019d7` 之上并行推进的 4 条 VerifiedMapCore 联合特性分支均保持 `merge-base = 20019d7` 且跨分支零文件重叠，另含正在同步中的文档分支 `docs/verified-map-architecture`。

| 分支 | SHA / 状态 | 职责 / 后续处置 |
| --- | --- | --- |
| `main` | `20019d7` | 唯一固定集成/发布基线（已吸收七大主线、Wave 0–3 正交重构与纯提醒无门禁方案） |
| `feat/verified-map-core` | `2893b73`（领先 `main` 1，**待审合入**） | 四态可追溯多锚地图核心、`memory_ir/` 扩展、`SnapshotKey` 事务边界与 10 元二阶矩重投影（31 文件，`+4,005 / -132`） |
| `feat/degeneracy-adaptive-slam` | `9a4b8e3`（`24b62c8..9a4b8e3`，领先 `main` 2，**待审合入**） | 共享面 Schur 消元、6-DoF `PoseHealth`、弱向模态调度、原始射线建档与 FAST-LIVO2 补丁 0013（50 文件，`+5,438 / -332`；尚余 `legacy_unversioned` 兼容兜底待合入后收敛） |
| `feat/map-derived-planning` | `1624f95`（领先 `main` 1，**待审合入**） | 统一规划切片 `PlannerMapView`、五态 `RouteResult`、控制撤销、无特权纯传感器执行器与 `pct`/`scan` 补丁（41 文件，`+5,714 / -423`） |
| `feat/layout-topology-agent-tools` | `2a54997`（领先 `main` 1，**待审合入**） | `Layout25DView` 15 模块、房门拓扑与 ID 迁移、`layout_floorplan.py` 与双世界工具/适配器接入（50 文件，`+5,944 / -119`） |
| `docs/verified-map-architecture` | `20019d7` 起步（工作树修改中） | 同步四分支联合施工基线、成果与三环境测试矩阵至 `ROADMAP.md`、`TASKS.md`、`BRANCH_ACHIEVEMENTS.md` 与 `tests/README.md` |
| `git branch --merged main`（排除 `main`）共 31 条已合入本地指针 | 含 `refactor/orthogonal-core-and-perf @ 20019d7`、`feat/soft-confirmation-stop-gate @ 774eb76`、`exp/validate-tool-contracts-32way @ dcbb2c6`、`feat/agent-tool-contracts-and-stop-gate @ 8d76fab`、`feat/shared-scene-high-concurrency @ 43c5b01`、`feat/unified-main-base @ 03189e4` 及 `docs/sync-20261207-status-and-baselines @ d9e1e64` 等 | 代码已全量进入本地 `main @ 20019d7`（`ahead=0`；`origin/main` 仍为 `16864a6`），清单见 [TASKS.md](TASKS.md)，待用户批量打 tag 归档或清理本地指针 |
| `feat/agent-streaming-monitor` / `feat/static-memory-streaming` | `815c81d` / `e46b718`（未合入） | 历史分叉遗留，待对照核实无独有增量后按规范归档 |
| `backup/b1-b3-b4-overaudited-20261205` | `36b83ef`（未合入） | 未决本地备份，7 天 TTL 至 `2026-12-12`（已到期，禁止直接合入，待用户按 TTL 规则转 tag 或回收） |
| 外部 Arena 候选（`arena/*`） | `eb46c0e`、`e9617ac`、`4759890`、`830aac1`、`6bd2dc7`、`4ca4aae` | **均未并入 `main`**；经 Astra P1 审查/手术后按需摘取（`4ca4aae` 保持 `EXPERIMENTAL-HOLD`） |

历史分支与清理条件统一见 [TASKS.md](TASKS.md)，不再在本文件复制全量名册。

## 4. 数据卷与产物约定

工程数据根统一为 `$PROJECT_DATA_ROOT/embodied-navigation/`（由 checkout 的 `.env.local` 提供，Linux 上解析到数据盘）。仓库可放实验定义和不超过 300 行的 `experiments/<topic>/REPORT.md`；原始产物、日志、点云、视频、bag、逐帧 JSON 与运行收据放数据卷。

| 路径 | 内容 |
| --- | --- |
| `runs/<批次>/<run-id>/` | 新原生运行与回放的完整产物：冻结配置、`runtime_context.json`、日志、回执、`manifest.json` 等 |
| `experiments/<run>/` | 数据卷中的 DynaNav / Isaac 历史实验产物（capture、observer、点云与逐帧回执） |
| `build_cache/` | 原生 SCAN / LIO 构建产物与安装前缀 |
| `runtime_assets/{assets,models,runs}/` | 仓库根 `assets/`、`models/`、`runs/` 软链指向的部署资产、权重与历史运行 |
| `reports/`、`deliverables/` | 整理后的报告与交付物 |

规则：运行产物不进仓库；单个文件 >200 KB 默认不提交；开跑前用 `findmnt -T` 与 `df` 核对挂载与容量；详细放置与清理规则见数据根 `AGENTS.md` 与仓库 [AGENTS.md 第 6 节](../../AGENTS.md)。

## 5. 推进原则

1. **一个固定基线**：只做 D 路径；仅 `main` 承担集成/发布，日常研发在主题分支推进，不恢复 A/B/C 源码。
2. **分支按主题与职责命名**：一个实验只验证一个假设；功能、修复、重构、性能与文档使用 [AGENTS.md 第 5 节](../../AGENTS.md) 规定的可读前缀。
3. **证据优先**：CPU / 合成测试 / 进程退出码 / 离线终图都不等于物理到达或在线任务收益；结论绑定 SHA、run 目录、时间轴、指标分母与回执。
4. **双基线区分**：Git merge-base、内容提取来源和目标集成分支分别记录；功能依赖或同步不得写成提交祖先。
5. **先验收再收口**：达到本文件门槛后按主题分批合入 `main`；出现回归、证据不足或用户搁置时保留结论并停止推广。
6. **用户执行发布操作**：agent 只提交到授权本地分支，合并、tag 发布、删除与推送由用户完成。
