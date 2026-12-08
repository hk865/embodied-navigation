# AGENTS.md

所有 agent（Claude Code、Codex、DSH 及其子代理）在本仓库工作时必须遵守本文件。规则如果和某个任务书冲突，以本文件为准；需要改规则，先改本文件，并写明原因。详细的设计理由见 [docs/repo-hygiene.md](docs/repo-hygiene.md)。[docs/refactor/capability-map.md](docs/refactor/capability-map.md) 是 2026-11-20 之前的历史草案，只用于追证；当前能力分层以 [docs/plan/ROADMAP.md](docs/plan/ROADMAP.md) 为准。

**开发计划入口**：当前阶段目标、里程碑与分支归属见 [docs/plan/ROADMAP.md](docs/plan/ROADMAP.md)；活体待办、角色分工与验收标准见 [docs/plan/TASKS.md](docs/plan/TASKS.md)；外部顶会论文标杆（`SuperNav` / `SuperMap` / `CGFM-Nav` / `GLIM` 等）与我方 L1–L7 最新实测对照见 [docs/plan/BASELINES.md](docs/plan/BASELINES.md)。新会话先读这三份再动手。

## 1. 项目现状与推进顺序（2026-12-08）

- **唯一固定集成基线是 `main`，产品主线是 D 路径**：DynaNav / Isaac Sim。`main` 低频更新，只接收独立验证并审阅通过的成果；当前统一全模块基线位于 `feat/unified-main-base`（基于 `main @ 16864a6` 合入 7 大主线模块并完成多轮 Astra 合龙审计修复至代码头 `52289fd`，待用户快进合入 `main`），已包含 Phase 1–3、干净底座 `refactor/06-clean-base @ f061a7e`、真值闭环 `exp/pct-scan-stairs-truth @ bb2eef2`、`fix/livo-yaw-and-imu-patch @ 5049ec7`，以及下述 Phase 4 / Phase 5 全模块源码与教程/架构文档。日常研发在主题分支推进，不维护第二条“准主线”。默认入口是 `scripts/run_dynanav_native_exploration.sh`（已切 V4 Planar BA 默认接线、PGID 隔离与 `MapStore` 原子 flock），仿真侧代码在 `src/embodied_navigation/simulation/dynanav/`。
- **A 路径**（Gazebo 旧主线，`start.py → launch/main.py` 与私有 Fast DDS）、**B（Building）与 C（RoboGauge 的 Gazebo 基准）源码均已从 `main` 工作树删除**，不要恢复。审查前的完整 A/B/C 源码恢复点是附注 tag `archive/20261109-pre-review`（解析到原 `archive/pre-review-20261109 @ 7ef3cf6`）；`main` 的提交历史不是源码恢复快照。RoboGauge 的 MoE-CTS 运动策略运行时在 `robot/unitree/robogauge/` 中，D 在用，必须保留。
- **动态行人旧源码恢复点与当前动态 SLAM**：旧版行人源码恢复参考仍以 `ref/dynanav-dynamic-pedestrian @ f62c83c` 追证；当前三层半静态逐出、回溯剪枝与 `static_landmarks.py` 动态 SLAM 能力已自 `exp/slam-dynamic-and-generalize @ 5555d55` 合入本统一底座（`6417e91`），但独立标定外参与 Isaac 在线闭环仍在待验队列，不得把外部参考或未闭环项写成已完成物理验收。
- **“源码已入统一底座（CPU/离线已验）”与“在线物理闭环/默认晋升”必须分开陈述**：本统一底座已集成 FAST-LIVO2 前端、V1–V4 Planar BA + C++ 加速与启动器接线、多算法 SLAM 基准、动态 SLAM、本体 6D/9D/12D-OU 联合 EKF（`proprio_observer/`）、顶层 `agent/` + Habitat 评测 + B3/B4 混合记忆检索修复、离线 3D 重建（`offline_recon_assets/`，保持离线旁路）、4D 活体场景图与具身闭环（`FourDMemoryBridge`、`FourDObjectTracker`、`LoopClearanceGate`、`EventDrivenTaskArbiter`、`FourDEmbodiedLoop`），以及 `docs/slam-tutorial/`、`docs/agent-tutorial/`、`docs/architecture/`、`docs/plan/adr/`、`docs/plan/research/`；但新启动器壳 Isaac GUI 冒烟、`Dynamic01` 独立外参标定、本体 EKF 在线接线、4D 动态行人/搬移 Isaac 物理闭环、OVON `--stop-radius-m 0.9` 修复及去特权扩样仍属待验证/收口事项。外部 Arena 优胜臂（如 `eb46c0e`、`e9617ac`、`4759890`）尚未并入本底座。
- **Agent 感知与控制介入层**（`operator_map.py`、`semantic_mapping/`、`planning/exploration/`、`explore_waypoint_client.py`、`dynanav_exploration.py`、`native_waypoints.py`、`pct_scan_waypoints.py`、`.agents/skills/dynanav-explore/`）与顶层 `agent/` 运行时共同构成具身导航核心接口层，完整保留并持续清晰化；它不写速度命令、不读仿真真值。
- **运行环境**：Linux 主机已具备 Isaac Sim 与 ROS 2 环境，可直接进行仿真与原生验证；若在无 Isaac/ROS 的 Windows + WSL 环境工作，仅运行 CPU 单元测试与回归，仿真验证留待 Linux 主机。
- **当前推进顺序**：
  1. **守住统一固定基线**：`feat/unified-main-base` 经全量单测/回归签核后快进 `main`，作为低频集成/发布与独立验收入口。
  2. **完成已入库能力的在线与独立物理闭环**：依次收口 V4 新启动器壳 1 次完整 Isaac GUI 冒烟、`Dynamic01` 独立外参标定与 Isaac 动态闭环、本体 EKF 在线接线、4D 真实动态行人/搬移 Isaac 闭环，以及 P0 OVON `--stop-radius-m 0.9` 修复与 5 路并发 Habitat 扩样。
  3. **外部 Arena 优胜臂择优摘取**：对 `arena/memory-retrieval-openvocab @ eb46c0e`、`arena/mesh-anchor-reprojection @ e9617ac`、`arena/slam-dynamic-reactivation @ 4759890` 等先做 Astra P1 审查与手术，通过后按 [ROADMAP](docs/plan/ROADMAP.md) 准入门槛分批合入 `main`。

### 多 Agent 分工与协作（2026-11-20 确立）

本仓库采用多 Agent 协同模式，各角色职责明确，严禁越位或互相内耗：

| 角色 | 调用方式 | 定位与职责 |
|---|---|---|
| **主控 Agent（高配模型）** | 当前主会话 | **乐观、敢于做破坏性重构**。负责架构判断、推进大刀阔斧的旧代码清理与模块解耦、给出明确思路/数学公式/优化方案、拆立干净分支并驱动端到端闭环。 |
| **Codex** | 本机 `codex` CLI（如 `codex exec` / `codex exec review`） | **严谨审核器**。只负责审核工程规范、深挖隐含前提、找出设计与实现中的具体错误并将其细化为可执行的修正项，并防止低价执行引入错误（定位是查错与细化前提，而非评判重构是否“过于乐观”）。 |
| **DSH（DeepSeek Harness）** | 本机 DSH 子代理适配器（工作区必须绑定本仓库根目录） | **低成本执行 Worker**。适合按主控/Codex 给出的明确思路、公式、优化方法与验收标准执行批量修改、清理包与返工；**每次派单的 session 必须落在本项目工作区下方便用户核验**，完成后必须经 Codex 审核防错。 |
| **Flash 子代理** | `invoke_subagent(..., Model="flash")` | **高性价比编码帮手**。成本低且代码编写质量高，适合承接边界清晰的功能开发、模块拆分、定向清理与单元测试编写。 |

## 2. 分层与目录

代码按层放置。新代码先判断属于哪一层，再决定放进哪个目录：

| 层 | 目录 | 职责 |
|---|---|---|
| 仿真 | `simulation/` | 场景、资产、传感器仿真、真值模式与 `operator_map` |
| 感知 | `perception/` | 传感器消息适配：自车过滤、去畸变配对、健康门、视觉工具客户端与延迟服务 |
| 定位建图 | `localization_mapping/` | FAST-LIVO2 前端接入；`backend/` 负责 V1–V4 Planar BA、C++ 加速（`_cpp/slam_backend_accel.cpp`）、关键帧、回环、位姿图、原子 `MapStore`、`static_landmarks.py` 与多算法基准；`proprio_observer/` 负责本体 6D/9D/12D-OU 联合 EKF；`semantic_mapping/` 负责关键帧场景图、`hierarchical_memory/`、`hybrid_store/`、`tree_graph_retrieval/`、`four_d_tracking/` 与 4D 桥接、离线重建 `offline_recon_assets/` |
| 规划 | `planning/` | 全局路线（PCT）、局部规划（SCAN）、路径准入、探索候选与占用格网 `exploration/` |
| 控制 | `navigation/` | `RouteTracker`、停-转-稳、RoboGauge 路线跟踪接口；输出到速度命令为止（旧 `control/` 已退役） |
| 机器人执行 | `robot/` | 速度命令 → MoE-CTS 策略 → 关节目标 → 执行器 |
| Agent 运行与介入层 | `agent/`、`scripts/explore_waypoint_client.py`、`.agents/skills/dynanav-explore/` | 顶层具身 Agent 运行时（`EventDrivenTaskArbiter`、`LoopClearanceGate`、`FourDEmbodiedLoop`、提示词、工具与 Habitat 适配器）与 DynaNav 航点/状态交互接口（见 [architecture/README.md](docs/architecture/README.md)）；不写速度命令、不读仿真真值 |
| 可视化 | `visualization/` | Spring-Arm 防穿墙多机位相机与 RViz2 录制编排 |
| 基础设施 | `common/`、`scripts/` | 公共几何、LLM 配置与安全编码、运行时 IO、进程日志与遥测；`scripts/` 仅放薄 CLI 入口（不超过 300 行） |

- `scripts/` 只放薄的 CLI 入口：解析参数，再调用包内函数。业务逻辑放进 `src/`。不要新增超过 300 行的脚本。
- 地图管理、关键帧、回环属于**定位建图**，不属于感知。

## 3. 硬规则

1. **不用环境变量做功能开关。** 不要新增 `R88_*`、`R92_*` 这一类开关。验证通过的行为就是唯一实现，旧分支直接删除。需要排查问题时，开 `exp/<批次>` 分支，或者新建一份配置 overlay 来调阈值。
2. **标识符和配置键不带版本号、日期或批次名**（不要用 `_r85_`、`r109_speed_tier` 这种写法），一律按职责命名。批次号写在提交信息或实验记录里。
3. **诊断只能观察，不能改变决策。** 诊断代码不得把 `allowed=False` 改成 True，也不得跳过超时或业务门。不要再新增空的探针调用（`_observer_api(...)` 一类）。需要追踪时序时，用一个真正写盘的 Tracer，并用配置打开。
4. **不加没有依据的校验。** 防护外部输入（ROS 消息、文件、socket、CLI）的校验要保留。内部可信值、上游已经校验过的值、当前调用图里不可能出现的情况，都不写防御分支。新增一项检查前，先说清它防的是哪个真实会发生的场景。
5. **不复制已有的实现。** 写新函数前先 `git grep` 查有没有现成的；例如 `common/geometry.py` 里已有 `wrap_angle` 和 `quaternion_matrix`。确实要共用时，删掉旧副本，只保留一份。
6. **代码、配置和文档里不写本机绝对路径**（Linux 家目录、外挂数据盘的挂载点、Windows 盘符路径）。路径统一用 `${PROJECT_ROOT}`、`$PROJECT_DATA_ROOT` 或参数传入。这条只约束写进仓库的内容，不限制读取项目外的数据，见第 6 节。
7. **运行产物不进仓库**，包括日志、bag、点云、视频、逐帧 JSON、审计台账和 source snapshot。它们放在 `$PROJECT_DATA_ROOT/embodied-navigation/runs/<批次>/<run-id>/`。仓库只放实验定义和不超过 300 行的结论报告。单个文件超过 200 KB 默认不允许提交。
8. **`docs/experiments/`、`docs/review/` 不再新增文件。** 过程记录放进 `experiments/<批次>/REPORT.md`，或者留在数据卷。
9. **vendored 代码（`third_party/`）不原地改格式、不改注释。** 逻辑修改走 `third_party/<包>/patches/`。
10. **控制器只从启动器启动**，运行时配置只来自 run 目录里冻结的那一份。
11. **代码注释与 docstring 一律采用中文。** 新增或修改代码时，所有 `#` 行/块注释及模块、类、函数的 `"""docstring"""` 均须使用中文编写；代码标识符、文件路径、CLI 参数、配置/协议/报错键名以及工具指令注释（如 `# type: ignore`、`# noqa`、`# pragma: no cover`、`#!/usr/bin/env python3`）保持英文；`third_party/` 仍遵守第 9 条不原地改注释。

## 4. 测试

- 运行环境：WSL 或 Linux，Python 3.12，依赖只有 numpy 和 scipy。Windows Git Bash 里的 `python3` 是占位符，不能用。
- 命令（在仓库根执行）：

  ```bash
  PYTHONPATH=src python3 -B -m compileall -q src scripts
  PYTHONPATH=src python3 -B -m unittest discover -s tests/unit
  PYTHONPATH=src python3 -B -m unittest discover -s tests/regression
  ```

- 测试用 unittest。共用的 fixture 放在不以 `test_` 开头的模块里（例如 `tests/unit/slam_backend_fixtures.py`）。
- **不得为了让测试通过而删除或放松旧断言、加 skip、调大超时。** 某个旧测试只有改了才能通过时，停下来，写清楚冲突在哪。
- 验收标准是：全量单测和回归的失败名单，相对起点不能新增。测试基线必须绑定 SHA：统一全模块代码头 `feat/unified-main-base @ 52289fd` 实跑基线为 `compileall` exit 0、Python 3.12 `tests/unit` **`1,330 / 1,340` 通过（7 环境 skip，0 业务失败；另 3 条 `test_proprio_joint_ekf.py` 依赖 `torch`，已在含 PyTorch 2.7 的环境中实跑 `13/13` 全绿）**、`tests/regression` **`60 / 60` 通过（3 环境 skip）**。后续验收须同时记录命令、环境与 skip 名单。
- 删除一个包时，只测试被删代码的测试文件可以一起删掉，但必须在提交信息里点名。

## 5. 分支命名与生命周期治理规则

### 5.1 唯一固定基线与准入

- **仅 `main` 是官方集成、发布和独立验收入口**。它是低频更新的固定基线，不承载日常试验；研发在活跃特性/实验分支完成独立验证后，按主题分批合入 `main`。禁止长期维护第二条“准主线”，禁止用集成分支替代 `main` 的发布职责。
- 每个包交付前必须完成独立验收：在 LF 换行的克隆上按目标 SHA 重跑全量测试，逐行读完 diff，并核对实验报告与实际工作树差异。难包采用“主控/Flash 施工 + Codex 独立审核前提与错误（或独立写验收测试）”；低风险机械返工可交给 DSH 或 Flash。
- **合并与推送由用户执行**。agent 只在授权分支提交，不 push、不 force-push，不因测试数量较多或分支较新就推定可合入。

### 5.2 可读前缀规范

分支名全小写 kebab-case，按职责命名。长生命周期分支名**不得带版本号、日期、批次号或 B1–B8 编号**；这些信息写入提交信息、任务板和报告。现有历史活头沿用原名直至收口，新分支必须遵守：

| 前缀 | 用途 | 结项要求 |
| --- | --- | --- |
| `feat/<module>-<capability>` | 可持续合入的功能开发 | 独立验收后提交 `main` 合并审阅 |
| `exp/<topic>` | 带明确假设与对照的实验 | 输出 `experiments/<topic>/REPORT.md`（不超过 300 行），决策“转 `feat/` 集成”或“打 tag 归档” |
| `fix/<module>-<issue>` | 明确缺陷修复 | 复现用例、回归与目标 SHA 验收 |
| `refactor/<module>-<goal>` | 不改变外部行为的结构调整 | 行为等价、全量测试与逐行审阅 |
| `perf/<module>-<hotspot>` | 有基准的性能优化 | 同输入性能对比、数值等价与依赖检查 |
| `docs/<topic>` | 纯文档更新 | 链接、事实、SHA 与 `git diff --check` 校验 |

### 5.3 生命周期与归档

- **以附注 tag 替代长期归档分支**：废除新增长期 `archive/*`、`ref/*`、`wip/*` 分支。历史实验、负结果与恢复点统一使用 `git tag -a archive/<YYYYMMDD>-<short-name> <sha> -m "..."`，登记到 [TASKS.md 历史台账](docs/plan/TASKS.md) 后，由用户按核准清单删除分支指针。tag 不替代数据卷中的原始产物与复现材料。
- **`backup/*` 强制 7 天 TTL**：仅限本地临时快照，严禁推远端。创建时必须在 `docs/plan/TASKS.md` 登记分叉点、owner、恢复用途与到期日；到期须择优摘取，或转 `archive/` tag 并登记延期原因后清理。未决材料不得静默丢弃。
- **建支即登记**：新分支须在 [TASKS.md](docs/plan/TASKS.md) 登记一行，至少包含分支名、owner、Git merge-base SHA、目标/假设、验收产物、目标消费者与复盘日。依赖未合入能力时固定父提交，并明确最终集成去向。
- **双基线区分**：Git merge-base 记录共同祖先基线，是否互为祖先须另用 `git merge-base --is-ancestor` 判定；“从某分支摘了代码”“内容已同步”“功能依赖”必须另记来源 SHA 与提取范围，严禁写成 Git 分支祖先。
- **清理门槛**：已入 `main` 的普通指针在文档登记后可直接退役；未入 `main` 且值得复现的历史状态先打附注 tag；活头未验收、独有材料未回收、工作树/下游依赖未核清时不得清理。所有删除与远端操作均由用户执行。

### 5.4 活跃活头登记表（2026-12-08 现场核对）

统一全模块基线 `feat/unified-main-base`（基于 `main @ 16864a6`，已合入 7 大主线模块并含合龙审计修复 `49b0f5b`，待快进 `main`）已完成 Phase 4 / Phase 5 核心源码集成。以下列出合龙基线、仍保留的本地备份、已合入待归档的 7 大源分支，以及外部 Arena 待摘取候选；详细 merge-base、owner、合入前置条件与历史清理台账见 [TASKS.md](docs/plan/TASKS.md)。

| 分支 | 现场短 SHA / 合龙状态 | 职责与当前定位 |
| --- | --- | --- |
| `main` | `16864a6` | 固定集成/发布基线（代码底座 `2144e5f` + 治理/标杆文档），待快进至 `feat/unified-main-base` |
| `feat/unified-main-base` | `52289fd`（代码头）+ 文档提交 | 2026-12-08 全模块统一基线（含 7 大主线模块 + 教程/架构文档 + Astra 合龙审计修复 + 全量 1,340 单测/60 回归实测，待用户快进 `main`） |
| `feat/v4-planar-ba-launcher-wiring` | `46b52a9`（已合入 `a8472a1`） | V1–V4 Planar BA + C++ 加速 + 启动器接线（待新启动器壳 1 次端到端 Isaac GUI 冒烟） |
| `exp/slam-baselines-benchmark` | `2b3718f`（已合入 `fd290fb`） | 多算法 Umeyama SE(3) Online vs Final 统一基准与学术评测规范 |
| `exp/slam-dynamic-and-generalize` | `5555d55`（已合入 `6417e91`） | 动态 SLAM 三层逐出、`static_landmarks.py`（待 `Dynamic01` 独立外参标定与 Isaac 在线闭环） |
| `exp/proprio-joint-ekf-tight-coupling` | `b494469`（已合入 `1a33ad8`） | 本体 6D/9D/12D-OU 联合 EKF `proprio_observer/`（待 FAST-LIVO2/Isaac 在线接线） |
| `fix/memory-retrieval-and-stop-gate` + `exp/step5-habitat-nav` | `3a14185` / `ed5196c`（已合入 `a100531`，源自 `a1f888e`） | 顶层 `agent/` + Habitat 基准 + B3/B4 混合记忆检索修复 + `--base-url`（待 OVON `--stop-radius-m 0.9` 与去特权扩样） |
| `exp/recon-3d-mesh-assets` | `4febc3d`（已合入 `c91263b`） | 离线 3D 重建与 PBR/COLMAP 资产导出 `offline_recon_assets/`（保持离线旁路） |
| `feat/4d-memory-and-embodied-loop` | `d334324`（已合入 `2be8a9d`） | 4D 活体场景图、B2 事件仲裁与具身闭环（待真实动态行人/搬移 Isaac 物理闭环） |
| `backup/b1-b3-b4-overaudited-20261205` | `36b83ef`（未合入） | 未决 WIP 备份；7 天 TTL（至 **2026-12-12**），禁止直接合并或清理 |

外部 Arena 待摘取候选（均未合入 `feat/unified-main-base`）：`arena/memory-retrieval-openvocab @ eb46c0e`（头号优先摘取，经 Astra P1 审查）、`arena/mesh-anchor-reprojection @ e9617ac`、`arena/slam-dynamic-reactivation @ 4759890`、`arena/agent-reachability-feedback @ 830aac1`、`arena/tool-result-budget @ 6bd2dc7`、`arena/dynamic-history-consistency @ 4ca4aae`（`EXPERIMENTAL-HOLD`）。已合入清理的短期文档分支另含 `docs/sync-20261207-status-and-baselines @ d9e1e64`（经 `1e70feb` 并入）。历史分支不在这里长期展开，统一收拢到 [TASKS.md](docs/plan/TASKS.md) 的三档归档索引。

旧回环比较的设计见数据卷 `runs/20261117-loop-comparison/20261117T134243Z/REPORT.zh-CN.md`，同输入、同时间轴与同对齐结果见 `runs/20261119-hba-project-comparison/`。出现回归、证据不足或用户搁置时保留结论并停止推广；官方 `hku-mars/HBA` 是外部离线基线。

## 6. 数据在项目外

从所选 checkout 的 `.env.local` 读取 `PROJECT_DATA_ROOT`。Linux 上应解析到新加卷的 `6.project_data`，工程数据根是 `$PROJECT_DATA_ROOT/embodied-navigation/`。同时阅读该数据根的 `AGENTS.md`。

- **开跑前**用 `findmnt -T` 核对挂载设备，用 `df` 核对容量。录包、点云、图像、视频和密集诊断写到数据卷对应项目。挂载、容量或权限不满足时暂停新增采集，避免回退到 `/home`、`Documents/Codex` 或另一项目。工具放行在本机单独配置。
- **写入位置**默认新建 `runs/<批次>/<run-id>/`。旧入口确需 `experiments/` 或 `runtime_assets/runs/` 时沿用已配置路径并写入运行记录。缓存和资产按数据根规则放置。历史记录按其报告所列路径读取。
- **最小清单**使用 `manifest.json` 或等价收据。记录分支、commit 和实际工作树差异、冻结配置和外参、源 bag、真值、坐标系与时间基准、完整性或覆盖校验、结果和报告路径、复现入口、结束状态及备份位置。校验在归档或评测阶段完成。密集诊断限定容量、时间窗和所需信号。
- **何时清理**先确认评分和报告完成、复现材料归档、无进程占用或下游依赖，并核对用户明确批准的范围。原始包、真值、外参、时戳、基线及发布或复盘所需的唯一材料优先保留。可重建缓存、临时件和副本先验证重建来源或备份等价性。不可恢复的数据需用户针对具体对象当场确认。清理采用人工触发，记录对象、恢复来源和实际释放量。

## 7. README 维护

负责改动的 agent 在顶层目录及职责、主链路或启动入口、分支用途、数据入口改变时，同步维护根 `README.md` 并核实相关模块入口。布局和留存变化时同时更新项目数据根的 `AGENTS.md`。标明盘点日期并区分本地检出、远端分支、独立实验和归档。核对链接、实际路径及 `git diff --check`。

## 8. 沟通

- **汇报、进度、结论及代码注释（含 `#` 注释与 `"""docstring"""`）一律用中文。** 英文只用于代码标识符、路径、命令、配置/协议键名及静态检查指令注释（如 `# type: ignore`、`# noqa`）。
- 汇报时说清楚：改了什么、在本机验证到什么程度、哪些地方没有验证（例如本机跑不了 Isaac）、服务器上应该重点看什么。
- 否定性的结论（“没有调用方”“恒为关”）必须附上 `git grep` 的结果或者配置的取值，不能凭文件名下判断。
