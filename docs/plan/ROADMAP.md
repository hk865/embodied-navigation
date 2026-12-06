# 开发路线图（ROADMAP）

> 盘点日期：2026-12-07 · 固定集成基线 `main @ 16864a6`（`origin/main` 同 SHA，代码底座 `2144e5f`） · 活体文档，随阶段推进更新。

本文件是项目唯一固定基线的开发计划入口。阅读顺序：根 [README.md](../../README.md) → 本文件 → [TASKS.md](TASKS.md) → [BASELINES.md](BASELINES.md) → 架构决策记录（[ADR-0001](adr/0001-livo-yaw-pipeline-overlap.md)、[ADR-0002](adr/0002-embodied-agent-async-and-map-outlook.md)）→ 各模块 `README.md`。协作、分支命名与生命周期以 [AGENTS.md](../../AGENTS.md) 为准。

> 基线口径：`16864a6` 是当前 `main` 集成基线（代码底座 `2144e5f` + 三笔治理/标杆文档提交）。`main` 低频接收独立验收成果；活跃分支的在研能力不得写成 `main` 已交付能力。

## 1. 唯一固定基线与七层架构边界

项目唯一产品主线是 **D 路径：Isaac Sim / DynaNav + Unitree Go2 + RoboGauge MoE-CTS**，唯一官方集成/发布基线是 `main`。A 路径（Gazebo、`start.py → launch/main.py`、`control/`、私有 Fast DDS）与 B/C Gazebo 基准源码均已从 `main` 工作树删除；审查前完整源码恢复点是附注 tag `archive/20261109-pre-review`（解析到原 `archive/pre-review-20261109 @ 7ef3cf6`），不再恢复。动态行人源码也已移出 `main`，当前动态 SLAM 在活跃实验分支独立演进。

代码按七层边界组织，跨层只走显式接口，不越层直连：

| # | 层 | 主要目录 / 入口 | 职责边界 |
| --- | --- | --- | --- |
| 1 | 仿真 | `src/embodied_navigation/simulation/` | Isaac Sim / DynaNav 场景、Go2 RGB-D / RTX LiDAR / IMU 采集、`--truth-pose` 真值模式、仿真暂停与回执 |
| 2 | 感知与通信 | `src/embodied_navigation/perception/` + `common/` | 传感器消息适配、去畸变配对、健康门、位姿/速度契约；`common/` 提供几何、运行时 IO、进程日志与遥测基础设施 |
| 3 | 定位建图（前端 + 后端） | `localization_mapping/` + `third_party/fast_livo2/` | FAST-LIVO2 前端（post-VIO 位姿 / 实测点云）、SLAM 后端（关键帧、回环、位姿图、地图存取、先验重定位）、语义建图 |
| 4 | 规划 PCT + SCAN | `planning/` + `third_party/pct/` + `third_party/scan/` | PCT 实测分层支撑全局路线、原生 SCAN 局部轨迹、扫描交接与来源、Agent 航点候选 |
| 5 | 控制跟踪 | `navigation/` | `RouteTracker` / `ContinuousScanFollower` 跟踪、`yaw_action.py` 转向动作、RoboGauge 路线跟踪接口；输出到身体速度命令为止 |
| 6 | 机器人执行 | `robot/` | Go2 关节契约、RoboGauge MoE-CTS 策略运行时、策略原生观察与执行桥 |
| 7 | Agent 感知与控制介入层 | `simulation/dynanav/operator_map.py`、`localization_mapping/semantic_mapping/`、`planning/exploration/`、`scripts/explore_waypoint_client.py`、`.agents/skills/dynanav-explore/` | 目标下发、运行中干预、状态/地图查询、语义建图与稀疏航点决策；不写速度命令、不读仿真真值 |

默认端到端入口见 [根 README 的快速启动](../../README.md)；PCT/SCAN 时序与证据边界见 [PCT/SCAN 说明](../dynanav-pct-scan.md)。顶层 `agent/`、Habitat 官方 benchmark、混合记忆与 4D 闭环属于活跃分支在研能力，不是上述 `main` 目录视图的既交付内容。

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

### Phase 4 — SLAM 后端演进与统一基准（已完成离线验证，待按序收口）

**演进脉络**：V1 三路独立对照（实测子图、表面门、视觉检索）→ V2 配置/在线加载/锚点与去重修复 → V3 组合、平面、颜色视觉与表面子图消融 → V4 重力校准、有向 Planar BA、滑窗与全局图 → C++ 热路径加速 → 多算法统一基准与启动器接线。

| 工作线 | 当前证据 | 尚未完成的验收 |
| --- | --- | --- |
| V1/V2/V3 离线对照 | 历史分支与报告已保存；V2 完成 `D1/D2/D3` 30/30 组同输入、同时间轴、同对齐的离线对照 | 旧实验按 SHA/用途归档，不继续叠加；结论只适用于对应输入与预设 |
| V4 Planar BA | `exp/slam-v4-oriented-planar-ba @ 6da00f3`、`exp/live-v4-ba-sliding-window @ aada1f1` 等形成室外/长轨离线证据；与 `feat/sliding-window-and-backend-global-map @ 6f1bf63` 为补丁等价而非祖先 | 不得把补丁等价写成 Git 祖先；跨数据集指标不直接排名 |
| C++ 加速 | `perf/slam-backend-cpp-icp @ ffd7882` 提供 C++17/Eigen3 体素、ICP 与 SE(3) 位姿图热路径 | 与 Python 基线数值等价、性能收益和构建依赖需在目标 SHA 独立验收 |
| 学术评测规范 | `exp/slam-baselines-benchmark @ 2b3718f` 已修复分阶段口径、无姿态真值防护、裁剪/非有限指标与跨序列表述 | 本地头尚未推送；复现与合并前核对实际源码、冻结输入和报告 |
| 启动器工程接线 | `feat/v4-planar-ba-launcher-wiring @ 46b52a9` 已过工程接线审计与离线等价，显式冻结后端配置并补齐关停/落盘 | **待完整 Isaac 在线闭环**（实时 FAST-LIVO2 + V4 后端 + PCT/SCAN + RoboGauge）后晋升 `main` |

收口顺序：先验收 `feat/v4-planar-ba-launcher-wiring @ 46b52a9` 的在线闭环，再独立审阅 `exp/slam-baselines-benchmark @ 2b3718f` 的基准工具/文档；两者分开提交，不整支打包成第二条主线。

### Phase 5 — 多活头并行推进与分批合入 `main` 路线

Phase 5 不是“再建一条总集成分支”，而是多条职责单一的研究/功能线并行验证，达到准入门槛后分批合入固定基线 `main`。

| 工作线 | 真实状态（2026-12-07） | 下一道门槛 |
| --- | --- | --- |
| 动态 SLAM | `exp/slam-dynamic-and-generalize @ 5555d55`：逐点动态过滤、IMM、半静态驱逐、静态星座/表面回环；`M3DGR_Dynamic01` 仅因果动态滤除臂 Final UME `174.1 mm`、完整三层 `301.5 mm` | 固定序列与独立标定外参，做同前端静态/动态消融，报告 Online/Final、误擦/漏检与耗时；再安排 Isaac 在线闭环 |
| 本体 EKF | `exp/proprio-joint-ekf-tight-coupling @ b494469`：6D/9D/12D-OU 联合 EKF 与审计修复，已有训练/仿真轨迹证据 | 与 FAST-LIVO2/B6 在线接线，冻结松耦合对照、盲区与协方差口径，验收后再决定集成范围 |
| Agent + 记忆集成 | `feat/b1-b3-b4-memory-integration @ a1f888e` 已吸收 Habitat 学术评测协议修复（远端 `e9ac5df`，本地领先 6）；下游 `fix/memory-retrieval-and-stop-gate @ 3a14185` 完成 M1–M4 检索修复、S1 停前门控 fail-closed、`false_stops` 对齐与 E1–E2 校验（`1,161/1,161` + `60/60` 全绿）；`exp/step5-habitat-nav @ ed5196c` 推进 `--base-url` 与 `step-5` 真实 Habitat 验证 | 补齐 EGL `surround4` 对照与拒停阈值调优，扩至同 `CGFM-Nav`/`SuperNav` 口径（`36 ep` / `120` 题）、2×2 视野/入库解耦与去特权执行器闭环 |
| 4D 闭环 | `feat/4d-memory-and-embodied-loop @ d334324`：4D 桥、回环净空门、停前校验与具身循环，已有 smoke 证据 | 真实动态行人/目标搬移的 Isaac 联机物理闭环，并与记忆集成核对接口和评分口径 |
| 离线重建 | `exp/recon-3d-mesh-assets @ 4febc3d`：离线网格、Hunyuan3D 补全、7-DoF 对齐与资产导出；部分能力仍为计划/降级实现 | 固定输入前缀与资产来源，完成几何/材质指标和 Isaac 导入验证；保持离线旁路，不干扰在线帧率 |
| 未决备份 | `backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` 与记忆集成分叉，含 `#218` WIP、`1126/1127` 与 `crashed_inv_gt` 未决冲突 | 7 天 TTL 内逐项回收反例；禁止直接合并、禁止把测试数更多当作验收依据 |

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

## 3. 活跃分支归属

2026-12-07 在现场 worktree 用 `git rev-parse --short` 与 `git rev-list --left-right --count main...<ref>` 核对。以下 10 个活跃分支的 merge-base 均为 `2144e5f`，相对当前 `main @ 16864a6` 的 behind 均为 3；owner 未在审计中确认的事项在 [TASKS.md](TASKS.md) 标为“待确认”。

| 分支 | SHA | ahead / behind `main` | 职责 / 状态 |
| --- | --- | --- | --- |
| `main` | `16864a6` | 0 / 0 | 唯一固定集成/发布基线（代码底座 `2144e5f` + 治理/标杆文档） |
| `feat/v4-planar-ba-launcher-wiring` | `46b52a9` | 63 / 3 | V4 累计活头，待完整 Isaac 在线闭环 |
| `exp/slam-baselines-benchmark` | `2b3718f` | 6 / 3 | 多算法基准与学术评测规范修复（已同步 `origin`） |
| `exp/slam-dynamic-and-generalize` | `5555d55` | 93 / 3 | 动态 SLAM 平行活线 |
| `exp/proprio-joint-ekf-tight-coupling` | `b494469` | 100 / 3 | 本体联合 EKF 平行活线 |
| `feat/b1-b3-b4-memory-integration` | `a1f888e` | 151 / 3 | 记忆联合验收（已吸收 Habitat 学术协议修复；远端 `e9ac5df`，本地领先 6） |
| `fix/memory-retrieval-and-stop-gate` | `3a14185` | 152 / 3 | 记忆检索 M1–M4、停前门控 S1 fail-closed、`false_stops` 对齐与冻结清单校验 E1–E2（父基线 `a1f888e`；`1,161/1,161` + `60/60`（3 skip）全绿） |
| `exp/step5-habitat-nav` | `ed5196c` | 153 / 3 | 通用 `--base-url` 与 `step-*` 思考档位配置、`step-5` 真实 Habitat 具身导航验证（父基线 `3a14185`） |
| `feat/4d-memory-and-embodied-loop` | `d334324` | 157 / 3 | 4D 闭环合龙头 |
| `exp/recon-3d-mesh-assets` | `4febc3d` | 112 / 3 | 离线重建活线 |
| `backup/b1-b3-b4-overaudited-20261205` | `36b83ef` | 161 / 3 | 未决本地备份，7 天 TTL |

已合入清理的短期分支：`docs/repo-governance-and-roadmap` 与 `docs/external-baselines-registry` 已合入 `main @ 16864a6`，`fix/eval-habitat-academic-protocol` 已合入 `feat/b1-b3-b4-memory-integration @ a1f888e`；当前短期文档分支为 `docs/sync-20261207-status-and-baselines`（从 `main @ 16864a6` 切出）。历史分支与清理条件统一见 [TASKS.md](TASKS.md)，不再在本文件复制全量名册。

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
