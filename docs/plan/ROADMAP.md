# 开发路线图（ROADMAP）

> 盘点日期：`2026-12-10` · 固定主基线 `main @ 03189e4`（已合入 Phase 4 / Phase 5 七大主线模块及教程/架构文档）；当前待审候选分支 `feat/soft-confirmation-stop-gate`（含 R1–R9 契约、`soft_confirm` 二次确认软门禁 `8310573` 与 `0914143` 超大文件拆分） · 活体文档，随阶段推进更新。

本文件是项目唯一固定基线的开发计划入口。阅读顺序：根 [README.md](../../README.md) → 本文件 → [TASKS.md](TASKS.md) → [BASELINES.md](BASELINES.md) → [全分支架构图谱](../architecture/README.md) → 架构决策记录（[ADR-0001](adr/0001-livo-yaw-pipeline-overlap.md)、[ADR-0002](adr/0002-embodied-agent-async-and-map-outlook.md)、[ADR-0003](adr/0003-streaming-fork-control-and-semantic-scene-graph.md)、[ADR-0004](adr/0004-incremental-mesh-3dgs-and-layered-backend-eval.md)、[ADR-0005](adr/0005-causal-keyframe-memory-hybrid-retrieval-and-4d-evolution.md)、[ADR-0006](adr/0006-noncausal-static-object-persistence-and-slam-feedback.md)）→ 各模块 `README.md`。协作、分支命名与生命周期以 [AGENTS.md](../../AGENTS.md) 为准。

> 基线口径：七大主线模块已于 `main @ 03189e4` 完成合龙集成；`feat/soft-confirmation-stop-gate` 在其之上推进了 Habitat/Agent 工具契约、二次确认软停门禁与源码/单测模块拆分。**必须严格区分“CPU / 单测 / 3–5 栋开发集 EGL 局部验证”与“未见场景全量扩样 / 去特权控制闭环 / Isaac Sim 在线物理闭环”**：任何开发集高分或单测通过均不等于已完成全榜或实机验收。

## 主题分支里程碑（2026-12-11）

| 阶段 | 工作树或提交 | 交付能力 |
| --- | --- | --- |
| Wave 0 | `95d3f6a` | 复用在线混合地图索引，修复 token 与地图发布统计 |
| Wave 1 | `d806538` | 声明、同一实例证据与停靠策略，限定软确认预算 |
| Wave 2 | `74884cc` | 时空记忆日志、按时间和位姿修订查询的视图，迁移旧记忆消费者 |
| Wave 3 | `refactor/orthogonal-core-and-perf`，基于 `74884cc` 的未提交工作树 | 跨平台端口与工具能力、共用基准执行器、逐臂视觉缓存、可组合 SLAM 后端、公共几何及薄 CLI |

下一次真实 Habitat/EGL 冒烟应固定模型、清单、起点和臂配置，在同场景比较缓存开关，逐集核对评分、收据顺序与视觉输出，并记录吞吐、显存、外部调用数和失败。当前证据来自 CPU 测试与假宿主。该分支相对 `main` 的共同祖先为 `03189e4`。[分支台账](TASKS.md) · [工程自验](../../tests/README.md#主题分支自验)

## 1. 唯一固定基线与架构边界

项目唯一产品主线是 **D 路径：Isaac Sim / DynaNav + Unitree Go2 + RoboGauge MoE-CTS**（并包含 Habitat-Sim HM3D 认知与记忆评测支线），唯一官方集成/发布基线是 `main`。A 路径（Gazebo、`start.py → launch/main.py`、`control/`、私有 Fast DDS）与 B/C Gazebo 基准源码均已从 `main` 工作树删除；审查前完整源码恢复点是附注 tag `archive/20261109-pre-review`（解析到原 `archive/pre-review-20261109 @ 7ef3cf6`），不再恢复。旧版动态行人源码仍以 `ref/dynanav-dynamic-pedestrian @ f62c83c` 追证，当前动态 SLAM 与 4D 场景图已通过全新实现集成至本统一底座。

源码按九个一级子包组织，跨层只走显式接口，不越层直连（AST 单测守卫顶层 `agent/` 单向向下依赖）：

| # | 层 | 主要目录 / 入口 | 职责边界 |
| --- | --- | --- | --- |
| 1 | 仿真 | `src/embodied_navigation/simulation/` | Isaac Sim / DynaNav 场景、Go2 RGB-D / RTX LiDAR / IMU 采集、`--truth-pose` 真值模式、`operator_map`、仿真暂停与回执 |
| 2 | 感知与通信 | `src/embodied_navigation/perception/` + `common/` | 传感器消息适配、去畸变配对、健康门、视觉工具客户端（SAM3/SigLIP）与延迟服务；`common/` 提供几何、LLM 配置、运行时 IO、进程日志与遥测 |
| 3 | 定位建图（前端 + 后端 + 本体 + 语义/4D/重建） | `localization_mapping/` + `third_party/fast_livo2/` | FAST-LIVO2 前端；`backend/`（V1–V4 Planar BA、`_cpp/slam_backend_accel.cpp`、原子 `MapStore`、动态逐出、`static_landmarks.py`、多算法基准）；`proprio_observer/`（6D/9D/12D-OU 联合 EKF）；`semantic_mapping/`（场景图、`hierarchical_memory/`、`hybrid_store/`、`tree_graph_retrieval/`、`four_d_tracking/`、4D 桥接、`offline_recon_assets/`） |
| 4 | 规划 PCT + SCAN | `planning/` + `third_party/pct/` + `third_party/scan/` | PCT 实测分层支撑全局路线、原生 SCAN 局部轨迹、扫描交接、深度占用格网与探索航点候选 |
| 5 | 控制跟踪 | `navigation/` | `RouteTracker` / `ContinuousScanFollower` 跟踪、`yaw_action.py` 转向动作、RoboGauge 路线跟踪接口；输出到身体速度命令为止 |
| 6 | 机器人执行 | `robot/` | Go2 观测契约、RoboGauge MoE-CTS 策略运行时、策略原生观察与执行桥 |
| 7 | Agent 运行与介入层 | `agent/` + `scripts/explore_waypoint_client.py` + `.agents/skills/dynanav-explore/` | 顶层具身 Agent 运行时（`EventDrivenTaskArbiter`、`LoopClearanceGate`、`FourDEmbodiedLoop`、提示词、工具、Habitat 适配器）与 DynaNav 航点客户端；不写速度命令、不读仿真真值 |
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

### Phase 5 — 全模块合龙底座收口、物理闭环门槛与 Arena 择优摘取

截至 `2026-12-10`，七大主线模块与 Phase 5 B1–B5 首轮主线修复已完成对 `main @ 03189e4` 的合入；当前候选分支 `feat/soft-confirmation-stop-gate`（基于 `exp/validate-tool-contracts-32way @ dcbb2c6`）进一步推进了 **R1–R9 工具契约 / P0 OVON `0.9 m` 基线 + `soft_confirm` 二次确认软门禁（`8310573`） + 超大源码/单测拆分（`0914143`）**。下表严格区分**“已在 CPU/单测/3–5 栋开发集 EGL 验证”**与**“尚待独立审查 / 去特权扩样 / Isaac Sim 在线物理闭环”**：

| 工作线 | 当前真实状态（2026-12-10） | 下一道门槛（审查 / 扩样 / 在线闭环） |
| --- | --- | --- |
| 动态 SLAM | 原 `exp/slam-dynamic-and-generalize @ 5555d55` 已合入 `main`：3 层半静态驱逐、回溯剪枝与 `static_landmarks.py`；`M3DGR_Dynamic01` 因果动态滤除臂 Final `174.1 mm`（vs `glim_global 160.2 mm`） | 独立标定段冻结外参并复跑、同序列静态/动态消融与 Isaac 在线动态闭环（外部 `arena/slam-dynamic-reactivation @ 4759890` 经 Astra P1 手术后待摘取） |
| 本体联合 EKF | 原 `exp/proprio-joint-ekf-tight-coupling @ b494469` 已合入 `main`：`localization_mapping/proprio_observer/` 6D/9D/12D-OU 联合 EKF 与 Astra A1–A5/B1–B7 修复（PyTorch 缺失环境下 `test_proprio_joint_ekf.py` 存在 3 条前置环境报错） | 与 FAST-LIVO2 / Isaac 在线联机接线，冻结松耦合对照、盲区与协方差口径后验收 |
| 顶层 Agent + B1 Habitat + B3/B4 记忆与工具门禁 | `main @ 03189e4` 已含 B1–B4 主线与 `a1f888e + 3a14185 + ed5196c + 49b0f5b` 首轮修复（**不含外部 `eb46c0e`**）；`feat/soft-confirmation-stop-gate`（`43c5b01` 与 `8d76fab` 汇合于 `dcbb2c6` → `8310573` → `0914143`）推进 32 路 R1–R9/OVON `0.9 m`、24 路 `soft_confirm`（GOAT 3 栋 6 ep / 45 子任务 `75.56% / SPL 0.4255`；OVON 5 栋 20 ep `r=0.9m` `65.00% / SPL 0.3002`）及 `<= 105 KB` 拆分 | **`gpt-6.2-astra` 只读审查已判 `BLOCK`**：须先修复 `soft_confirm` **P1-1..P1-5**（无令牌绕过、`object_id=None` 不可兑现、软门无界重试、隐式声明重解析分叉、`r18_nogate` 实走 `modality_visual_check` 42 次），补齐拆分逐符号/旧调用方验证并收口 R9 5 项窄 `strict` 边缘；此后扩样至未见建筑与非特权控制（当前均为 `comparable_to_unprivileged_leaderboard=false`） |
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

## 3. 分支归属与状态（2026-12-10）

2026-12-10 在现场 worktree 核对：`main @ 03189e4` 已吸收原 7 大主线模块与首批 Agent 记忆修复（含 `a1f888e + 3a14185 + ed5196c`，早期 `SharedHabitatSceneHost` 已在 `main`），共 24 条已合入历史分支指针待用户归档退役；新增多臂调度链由 `feat/shared-scene-high-concurrency @ 43c5b01` 与 `feat/agent-tool-contracts-and-stop-gate @ 8d76fab` 并入 `exp/validate-tool-contracts-32way @ dcbb2c6`，再推进至当前候选分支 `feat/soft-confirmation-stop-gate`（`8310573 → 0914143` + 本轮文档同步，当前 **Astra 只读结论为 `BLOCK`**）。

| 分支 | SHA / 状态 | 职责 / 后续处置 |
| --- | --- | --- |
| `main` | `03189e4` | 唯一固定集成/发布基线（已吸收七大主线及前序 Agent 基线） |
| `feat/soft-confirmation-stop-gate` | `d36b173`（**Astra 审阅：`BLOCK`**） | `soft_confirm` 二次确认软门禁（`8310573`） + R1–R9/OVON `0.9 m` 基线（`dcbb2c6`） + 拆分（`0914143`）；须先修复 **P1-1..P1-5** 并重测，通过 Astra 复审后再合入 `main` |
| `exp/validate-tool-contracts-32way` | `dcbb2c6`（汇合 `43c5b01 + 8d76fab`） | 32 路 8 臂 R1–R9 工具契约与 OVON `--stop-radius-m 0.9` 对照基线 |
| `feat/agent-tool-contracts-and-stop-gate` | `8d76fab`（已汇入 `dcbb2c6`） | P0 OVON `0.9 m`、凭证门与提示词 R1–R9 对齐修复 |
| `feat/shared-scene-high-concurrency` | `43c5b01`（已汇入 `dcbb2c6`） | 新增 `habitat_multi_arm_pool.py` 多臂共享场景调度器（复用 `main` 既有 `SharedHabitatSceneHost`） |
| 已合入 `main @ 03189e4` 的 24 个历史指针 | 如 `feat/unified-main-base`、`feat/v4-planar-ba-launcher-wiring`、`exp/slam-baselines-benchmark` 等 | 代码已全量进入 `main`（`ahead=0`），清单见 [TASKS.md](TASKS.md)，待用户批量打 tag 归档或清理本地指针 |
| `feat/agent-streaming-monitor` / `feat/static-memory-streaming` | `815c81d` / `e46b718`（未合入） | 历史分叉遗留，待对照核实无独有增量后按规范归档 |
| `backup/b1-b3-b4-overaudited-20261205` | `36b83ef`（未合入） | 未决本地备份，7 天 TTL 至 `2026-12-12`，禁止直接合入或清理 |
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
