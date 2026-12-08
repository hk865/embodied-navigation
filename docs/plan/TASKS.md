# 活体任务板（TASKS）

> 盘点日期：`2026-12-08` · 统一全模块基线 `feat/unified-main-base`（基于 `main @ 16864a6` 合龙 7 大主线模块并含合龙审计修复 `49b0f5b`，待快进 `main`） · 阶段目标见 [ROADMAP.md](ROADMAP.md)，基线对照见 [BASELINES.md](BASELINES.md)，协作与分支制度见 [AGENTS.md](../../AGENTS.md)。

## 使用说明

- 每次会话开始先核对 `git status --short --branch`、`git branch -avv`，再读 [ROADMAP.md](ROADMAP.md)；完成的任务移到「已完成里程碑」，不要删除决策痕迹。
- 角色约定：**主控** = 架构判断与破坏性重构；**DSH** = 低成本批量执行；**Codex** = 独立审核与前提查错；**Flash** = 边界清晰的功能开发 / 单测。
- 每条任务必须有可执行验收标准；「进程退出 0」「CPU 测试通过」不能单独作为导航验收。
- 状态标记：`[ ]` 未开始 / `[~]` 进行中 / `[x]` 已完成。所有测试数量必须绑定来源 SHA，不能把特性分支测试数写成 `main` 基线。
- **Habitat 实测并发规范**：后续 Habitat 多臂消融与扩样实测（如 OVON 复测、GOAT 36 ep 扩样）**默认按 5 路并发**调度（各自独立输出目录与工作树，并在 `:8114` 视觉推理侧做好显存/互斥保护与 API 速率观察），不再整批纯串行空等 LLM 网络往返。

## 已完成里程碑

| 任务 | 角色 | 对应模块 | 验收结果 / 证据身份 |
| --- | --- | --- | --- |
| 干净底座重构（P1+P2 死代码清理、A 路径退役、动态行人移出主线） | 主控 + DSH | 全仓库 | `refactor/06-clean-base @ f061a7e`；经 `88156de` 合入 `main` |
| 第一优先真值闭环验证（真值位姿 + 200 Hz 真值去畸变 RTX） | 主控 | 规划 / 仿真 | `exp/pct-scan-stairs-truth @ bb2eef2`：地下室→二楼大厅 +3.25 m，零撞墙/扶手、零 SCAN 失败；成果已入 `main` |
| 通用 3D PCT+SCAN 替换楼梯特化规则 | 主控 | `planning/` + `third_party/scan` | 参考 z 上包络 + PCT 起点脚印邻域实测支撑，零楼梯特化规则 |
| SLAM 公共接口初步规范化 | 主控 + Codex | `localization_mapping/backend/` + `third_party/fast_livo2/patches/` | IMU 偏置协方差、各向异性信息矩阵、严格配置加载与 `node.py --config`；已随 Phase 3 入 `main` |
| 全仓库计划与模块文档重建 | DSH | 根 `README.md`、`docs/plan/`、模块 `README.md` | 当时相对链接与 `git ls-files` 对齐；本次治理更新另行校验 |
| 默认 FAST-LIVO2 前端 + PCT/SCAN + Agent 探索烟雾测试 | 主控 | `scripts/run_dynanav_native_exploration.sh`、`simulation/dynanav/`、`navigation/` | `runs/20261120-main-smoke/livo-frontend-smoke-01`：平地 + 180° 折返爬楼梯（+0.53 m），`capture_exit=0`，零撞墙/扶手与躯干碰撞 |
| 修复 LIVO 独立 `yaw` 的 `rotation_space_stale` 并接入 IMU patch 原生构建链 | 主控 | `pct_scan_worker.py`、SCAN/LIO 补丁、原生构建脚本 | `fix/livo-yaw-and-imu-patch @ 5049ec7`；经 `9b6dc85` 合入，当前 `main @ 2144e5f` 已包含；原 `livo-yaw-04` 实跑结论见历史报告 |
| Phase 1–3 集成收口 | 用户 | 仓库 | `88156de` → `9b6dc85` → `2144e5f`；关闭“Phase 3 待合 `main`”与“yaw/IMU 修复待合”旧待办 |
| SLAM V1/V2/V3/V4 离线演进与 C++ 热路径 | 主控 + Codex | `localization_mapping/backend/` | V2 `D1/D2/D3` 30/30 组离线对照已完成；V4 重力/定向 BA 与 `perf/slam-backend-cpp-icp @ ffd7882` 已形成离线证据；详见 [ROADMAP Phase 4](ROADMAP.md) |
| 多算法 SLAM 基准学术口径修复 | 主控 + Codex | `experiments/slam-baselines-benchmark/` | `exp/slam-baselines-benchmark @ 2b3718f`：分阶段口径、无姿态真值防护、裁剪/非有限指标与跨序列表述已修复，并已同步 `origin` |
| Habitat 评测学术协议隔离修复 | 待确认 | Habitat 评测 | `fix/eval-habitat-academic-protocol @ a1f888e`：历史 profile 优先级、逐集/重放协议与学术声明修复；已快进合入 `feat/b1-b3-b4-memory-integration @ a1f888e` 并清理分支 |
| 治理、路线图与全栈基线总表合入 `main` | 主控 + DSH | `AGENTS.md`、`docs/plan/`、`README.md` | `docs/repo-governance-and-roadmap` 与 `docs/external-baselines-registry` 已合入 `main @ 16864a6` |
| 记忆检索、停前门控 fail-closed 与冻结清单校验（M1–M4 / S1 / E1–E2） | `gpt-6.2-astra` 施工 + 三轮复审 | `agent/`、`eval/`、`tests/` | `fix/memory-retrieval-and-stop-gate @ 3a14185`（`VERDICT: GO`）：GOAT `description` 透传、停用词/同义词、严格语义下限 + `semantic_matched` + abstain、软房间先验、停前门控 S1 fail-closed（经用户签核更新 `test_habitat_official_episodes.py:1560`）、`false_stops` 对齐与 E1–E2；实跑 **1,161/1,161 单测 + 60/60 回归（3 环境 skip）**全绿 |
| **全栈 7 大主线模块合龙至统一 `main` 底座** | 主控 + Codex/Astra | 全仓库（含 `agent/`、`proprio_observer/`、`semantic_mapping/`、`visualization/`、`docs/`） | `feat/unified-main-base`（含合龙 Astra P1 修复 `49b0f5b`、`eec6745`）：合并 V4 Planar BA + C++ 加速 + 启动器接线（`a8472a1`，含 `343.72 m / 2,460 KF` 实测 `2.68 cm / 2.02 cm` 与 Astra `AUDIT_GO`）、多算法 SLAM 基准（`fd290fb`）、动态 SLAM（`6417e91`）、本体联合 EKF（`1a33ad8`）、Agent + Habitat + B3/B4 + `3a14185`/`ed5196c`（`a100531`）、离线 3D 重建（`c91263b`）、4D 闭环 + B2 仲裁（`2be8a9d`）及全套教程/架构/ADR 文档（`1e70feb`），待父会话全量测试签核后快进 `main` |
| **2026-12-08 过夜 10 臂纯 GPU EGL Habitat 实测收官** | 主控 / Arena | `agent/`、`semantic_mapping/`、`backend/` | 10/10 `rc=0`、`replay=0`：基线 `3a14185`（`ds41`）GOAT `68.89% / 0.3882`（`vp@1.0m 91.11%`，`false_stops=4`）、OVON `55.0% / 0.3042`；`step-5 @ ed5196c` 纯 EGL GOAT `48.89% / 0.3420`（`7h31m`、`501.7m`、`description 28.6%`，落后 `ds41`）；产出新纪录候选 `arena/memory-retrieval-openvocab @ eb46c0e`（GOAT `73.33% / SPL 0.4565 / OSR 82.22%`，OVON `55.0% / SPL 0.3080`）及真实数据验证的 SLAM/重建候选 `e9617ac`、`4759890` |

## 分支与合龙状态登记表（2026-12-08）

口径：7 大主线模块源码已合并入 `feat/unified-main-base`（待全量测试验证后快进 `main`），以下区分**当前合龙基线**、**已合入源分支（待归档）**、**未决本地备份（TTL）**与**外部 Arena 候选队列**。

| 分支 | owner | 现场 SHA / 状态 | merge-base | 职责 | 当前状态 | 后续处置 / 前置条件 |
| --- | --- | --- | --- | --- | --- | --- |
| `main` | 用户 | `16864a6` | 自身 | 唯一固定集成/发布基线 | 代码底座 `2144e5f` + 治理/标杆文档，待快进至 `feat/unified-main-base` | 仅接收独立验证、审阅通过的成果；合并/推送由用户执行 |
| `feat/unified-main-base` | 主控 | `49b0f5b`（合龙当前分支） | `16864a6` | 2026-12-08 全模块统一基线 | 已合入 7 大主线模块 + 教程/架构/ADR + 4 项 Astra P1 修复（`MapStore` lock/manifest & `HybridSceneStore` 校验） | 父会话完成全量 CPU 单测/回归验证后快进 `main` |
| `feat/v4-planar-ba-launcher-wiring` | 待确认 | `46b52a9`（已合入 `a8472a1`） | `2144e5f` | V4 后端 + C++ 加速 + 启动器接线 | 已合入统一底座；`343.72 m / 2,460 KF` 实测 `2.68 cm / 2.02 cm` + R3LIVE/M3DGR + D1–D4，Astra `AUDIT_GO` | **仅余新启动器壳 1 次端到端 Isaac GUI 冒烟**；快进 `main` 后按第 5.3 节归档 ref |
| `exp/slam-baselines-benchmark` | 待确认 | `2b3718f`（已合入 `fd290fb`） | `2144e5f` | 多算法基准与学术评测规范 | 已合入统一底座，已同步 `origin @ 2b3718f` | 快进 `main` 后可归档 ref；后续新增数据守住 Online/Final 分表 |
| `exp/slam-dynamic-and-generalize` | 待确认 | `5555d55`（已合入 `6417e91`） | `2144e5f` | 动态 SLAM 三层逐出与 `static_landmarks.py` | 已合入统一底座；`M3DGR_Dynamic01` 仅因果滤除臂 `174.1 mm`（vs `glim_global 160.2 mm`） | **待独立标定段冻结外参复跑**、同序列静态/动态消融与 Isaac 在线动态闭环 |
| `exp/proprio-joint-ekf-tight-coupling` | 待确认 | `b494469`（已合入 `1a33ad8`） | `2144e5f` | 本体 6D/9D/12D-OU 联合 EKF | 已合入统一底座；Astra A1–A5/B1–B7 数学与评测修复已完成 | **待 FAST-LIVO2 / Isaac 在线接线**与松耦合公平对照验收 |
| `feat/b1-b3-b4-memory-integration` / `fix/memory-retrieval-and-stop-gate` / `exp/step5-habitat-nav` | 待确认（`gpt-6.2-astra` 参与） | `a1f888e` / `3a14185` / `ed5196c`（已合入 `a100531`） | `2144e5f` | 顶层 `agent/` + Habitat 基准 + B3/B4 记忆修复 + `--base-url` | 已合入统一底座；纯 GPU EGL GOAT `68.89%`（`vp@1.0m 91.11%`）、OVON `55.0% / 0.3042` | **待 P0 OVON `--stop-radius-m 0.9` 修复**、开放词表歧义提示词与 5 路并发扩样去特权 |
| `exp/recon-3d-mesh-assets` | 待确认 | `4febc3d`（已合入 `c91263b`） | `2144e5f` | 离线 3D 重建与 PBR/COLMAP 导出 | 已合入统一底座，保持离线旁路 | 固定输入前缀与资产来源、材质指标与 Isaac USD 导入验收 |
| `feat/4d-memory-and-embodied-loop` | 待确认 | `d334324`（已合入 `2be8a9d`） | `2144e5f` | 4D 活体场景图、B2 事件仲裁与具身闭环 | 已合入统一底座；已有 smoke 与 CPU 单测 | **待真实动态行人/目标搬移 Isaac 物理闭环**与动态重访存在率指标 |
| `backup/b1-b3-b4-overaudited-20261205` | 待确认 | `36b83ef`（**未合入**） | `2144e5f` | 回滚前未决 WIP 快照 | 与记忆集成分叉；`#218`、`1126/1127`、`crashed_inv_gt` 未决 | **禁止直接合并或清理**；7 天 TTL（至 **2026-12-12**）逐项回收或转 tag |
| `arena/memory-retrieval-openvocab` | Arena | `eb46c0e`（**外部候选**） | — | 记忆检索与开放词汇增强 | **2026-12-08 新纪录**：纯 EGL GOAT **`73.33% (33/45) / SPL 0.4565 / OSR 82.22%`**；OVON `55.0% / SPL 0.3080` | **头号优先摘取**：先经 Astra P1 审查与手术，通过后摘取入 `main` |
| `arena/mesh-anchor-reprojection` / `arena/slam-dynamic-reactivation` | Arena | `e9617ac` / `4759890`（**外部候选**） | — | Mesh 锚点重投影 / 静态区域重激活 | 真实数据已验：`e9617ac` 145 物体 RMSE `0.6057→0.1085 m`（`>0.5m` `68→0`）；`4759890` `static_recovery_rate 0.0569→0.8003`、`false_clear_rate 0.0000` | 经 **Astra P1 审查与手术**后择优摘取 |
| `arena/agent-reachability-feedback` / `arena/tool-result-budget` / `arena/dynamic-history-consistency` | Arena | `830aac1` / `6bd2dc7` / `4ca4aae`（**外部候选**） | — | 可达性反馈 / 工具预算 / 动态历史一致性 | `830aac1` / `6bd2dc7` 实测印证 Astra P1 警告（GOAT `0.25m` 跌至 `51.11%` / `57.78%`）；`4ca4aae` 暂留 | `830aac1` / `6bd2dc7` 仅在 Astra P1 手术修复后再评估；`4ca4aae` 保持 **`EXPERIMENTAL-HOLD`** |

**备份 TTL 登记**：`backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` 与记忆集成在 `5fc48a7` 分叉（backup 独有 17、integration 独有 3），owner 待确认，恢复用途为 `#218` 未提交修复回滚点，登记日 2026-12-05，到期日 **2026-12-12**。到期仍有唯一材料时，须先转附注 tag 或登记延期原因与新日期，再由用户决定清理；本单不删除该分支。

## 当前收口任务（统一底座入 `main` 后的在线闭环与 Arena 摘取队列）

| 状态 | 任务 | 角色 | 对应模块 / 分支 | 验收标准 |
| --- | --- | --- | --- | --- |
| `[~]` | 统一底座全量单测/回归签核与快进 `main` | 父会话 + 用户 | `feat/unified-main-base` → `main` | 在干净 worktree 现场跑通 `compileall`、`tests/unit` 与 `tests/regression`（失败名单相对起点不新增），记录目标 SHA 测试数后由用户快进 `main` |
| `[ ]` | V4 新启动器壳 1 次端到端 Isaac GUI 冒烟 | 主控 | `scripts/run_dynanav_native_exploration.sh` + `backend/` | 实时 FAST-LIVO2 + V4 后端 + PCT/SCAN + RoboGauge 在新启动器壳下完成 1 次端到端 Isaac GUI 冒烟与正常关停落盘（`343.72 m / 2,460 KF` 精度与 Astra `AUDIT_GO` 已在 `46b52a9` 验证） |
| `[ ]` | **P0 修复：OVON `--stop-radius-m` 口径对齐（`1.8 → 0.9`）与开放词表歧义提示词** | 主控 + `gpt-6.2-astra` | `scripts/run_habitat_official_benchmark.py` + `agent/prompts/` + 启动脚本 | 消除启动脚本传 `--stop-radius-m 1.8` 误导 VLM 在 `1.5m` 提前停（`00824:ep_3199` 实证）及擦出 `0.25m` 线的配置打架；代码侧按 `parity_profile` 自动约束默认停靠半径（OVON ≤ `0.9 m`，GOAT/ObjectNav 按官方口径），并在提示词中显式区分“独立块毯（area rug）vs 满铺地毯地板”“独立中岛 vs 靠墙橱柜”及楼梯停靠防踏出 NavMesh 边界 |
| `[~]` | **头号优先摘取：`arena/memory-retrieval-openvocab @ eb46c0e`（先过 Astra P1 审查）** | 主控 + Codex/Astra | `semantic_mapping/` + `agent/` | 过夜纯 EGL 已跑出 GOAT **`73.33% (33/45) / SPL 0.4565 / OSR 82.22%`**（`object 85.7%`、`description 57.1%`、`image 76.5%`）与 OVON `55.0% / SPL 0.3080`；经 Astra P1 审查并修复隐患后摘取并重跑 5 路并发复核 |
| `[ ]` | **SLAM/重建 Arena 真实数据优胜臂摘取（经 Astra P1 手术后）** | 主控 + Codex/Astra | `arena/mesh-anchor-reprojection @ e9617ac`、`arena/slam-dynamic-reactivation @ 4759890` | 先完成 Astra P1 审查与手术，再摘取 `e9617ac`（145 物体 RMSE `0.6057 → 0.1085 m`，`>0.5m` `68 → 0`）与 `4759890`（`static_recovery_rate 0.0569 → 0.8003`，`false_clear_rate 0.0000`）；`830aac1`、`6bd2dc7` 仅在 Astra P1 修复后才可再评估；`4ca4aae` 保持 `EXPERIMENTAL-HOLD` |
| `[ ]` | Habitat **5 路并发**扩样与去特权闭环（`SuperNav` / `CGFM-Nav` 对标） | 主控 + Codex | `agent/` + `scripts/run_habitat_official_benchmark.py` | 按 **5 路并发规范**完成 2×2 视野/入库解耦、GOAT `36 ep` / OVON `120 题` 冻结扩样、`--pre-stop-sensor-gate` 拒停换视角策略，以及非特权离散执行器闭环 |
| `[ ]` | 动态 SLAM 独立外参标定与 Isaac 在线闭环 | 主控 + Codex | `localization_mapping/backend/`（原 `5555d55`） | 独立标定段冻结 `Dynamic01` 外参并复跑、同序列静态/动态消融、误擦/漏检/耗时、Online/Final 分表与 Isaac 在线闭环 |
| `[ ]` | 本体联合 EKF 在线接线与公平对照 | 主控 + Codex | `localization_mapping/proprio_observer/`（原 `b494469`） | 冻结 6D/9D/12D-OU 与松耦合对照；在线接入 FAST-LIVO2/Isaac，报告轨迹、盲区、协方差与延迟 |
| `[ ]` | 4D 闭环真实动态场景 Isaac 物理闭环 | 主控 | `semantic_mapping/four_d_tracking/` + `agent/runtime/`（原 `d334324`） | 行人穿越、取消/恢复、目标搬移与 `LoopClearanceGate` 停前门；补齐动态重访存在率与 Isaac 物理闭环收据 |
| `[ ]` | 离线重建资产质量与 Isaac USD 导入验收 | 主控 + DSH | `semantic_mapping/offline_recon_assets/`（原 `4febc3d`） | 保持离线旁路；固定输入前缀、资产来源、Chamfer/watertight IoU、材质与 Isaac USD 导入验证 |
| `[~]` | 未决记忆备份回收 | 待确认 | `backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` | **2026-12-12 前**列出 `#218` 反例、回收去向与 `crashed_inv_gt` 决定；转 tag/延期或经用户批准清理 |
| `[ ]` | 按三档台账迁移历史分支与已合入 7 源分支清理 | 用户 | 历史分支与 tag | 先文档/tag、后删 ref；快进 `main` 并核对工作树与下游依赖后再由用户撤 ref；本单不执行删除 |

## 历史分支归档与清理台账

本台账登记审计中的 **48 个非活头历史分支名**（另 `docs/repo-governance-and-roadmap`、`docs/external-baselines-registry` 已合入 `main @ 16864a6`，`fix/eval-habitat-academic-protocol` 已合入 `feat/b1-b3-b4-memory-integration @ a1f888e` 并收口）；与当前 11 个活头（含 `main`）分开管理。以下只是处置登记，**不表示已删除或已推送**。所有 SHA 均已在现场用 `git rev-parse --short` 核对；仅远端存在的旧 ref 以审计记录的远端头为准。

### 第 1 档：已入 `main` 或同 SHA 重复，文档登记后可直接撤 ref（3）

| 分支 | SHA | 用途 | 处置与前置条件 |
| --- | --- | --- | --- |
| `fix/livo-yaw-and-imu-patch` | `5049ec7` | LIVO yaw 与 IMU patch 修复 | 已由 `9b6dc85` 合入；关闭旧待办后可直接删本地 ref |
| `feat/navigation-review-web` | `15d97fb` | 导航审阅页面 | 已入 `main`，与 `improve/module-docs-readability` 同 SHA；核对旧链接后删本地 ref |
| `improve/module-docs-readability` | `15d97fb` | 模块文档与阅读入口 | 已入 `main`；核对旧链接后可撤本地/远端 ref |

### 第 2 档：文档登记或附注 tag 归档后清理（30）

| 分支 | SHA | 用途 | 处置与前置条件 |
| --- | --- | --- | --- |
| `archive/pre-review-20261109` | `7ef3cf6` | 审查前 A/B/C 完整源码恢复点 | 已建附注 tag `archive/20261109-pre-review`；待用户撤分支 ref |
| `backup/exp-two-floor-demo-wip-20261120` | `3720814` | 拆分支前两层联调工作树快照 | 先 tag 并核对恢复材料，再删本地/远端 ref |
| `backup/slam-controlled-experiment-20261116` | `42fc6fa` | 受控 SLAM 追踪、评测与反向航点 | 先定位报告/运行数据并 tag，再删本地/远端 ref |
| `exp/loop-measured-submaps` | `d44356c` | 旧回环实测子图对照 | 仅远端；对应 `runs/20261117-loop-comparison/`，tag 后撤 ref |
| `exp/loop-surface-gate` | `f98372f` | 旧回环平面/表面门对照 | 仅远端；对应同轮比较，tag 后撤 ref |
| `exp/loop-visual-retrieval` | `2b4f01f` | 旧回环图像检索候选对照 | 仅远端；对应同轮比较，tag 后撤 ref |
| `exp/pct-scan-stairs-truth` | `bb2eef2` | 真值楼梯复现入口 | 已入 `main`；保留 +3.25 m 报告身份，建议 tag 后撤 ref |
| `exp/two-floor-demo` | `e378b8d` | 历史两层联调头 | 独有历史状态；与备份快照分别 tag 后清理 |
| `ref/dynanav-dynamic-pedestrian` | `f62c83c` | 动态行人/学习分割移出前参考 | 已是 `main` 祖先但源码不在 `main` 树；先 tag 保留提取入口 |
| `refactor/00-plan-docs` | `d44d6a1` | 初代计划文档栈 | 仅远端、已入 `main`；文档登记后撤 ref |
| `refactor/01-geometry-dedupe` | `1a937fb` | 几何去重包 | 仅远端、已入 `main`；文档登记后撤 ref |
| `refactor/02-dead-code` | `bc0e3f8` | 死代码清理包 | 仅远端、已入 `main`；文档登记后撤 ref |
| `refactor/03-remove-building-robogauge` | `0b74927` | B/C Gazebo 基准移除包 | 仅远端、已入 `main`；文档登记后撤 ref |
| `refactor/04-slam-backend` | `ff8db89` | SLAM 后端重构包 | 仅远端、已入 `main`；文档登记后撤 ref |
| `refactor/05-agents-rules` | `10de6cf` | 多 Agent 协作规则栈 | 已入 `main`；文档登记后撤 ref |
| `refactor/05-loop-evidence-base` | `d582b28` | 旧回环共同证据底账 | 仅远端；对应 `runs/20261119-hba-project-comparison/`，tag 后撤 ref |
| `refactor/06-clean-base` | `f061a7e` | 干净底座最终头 | 已入 `main`；与 `bb2eef2`、`5b880b2` 区分，文档登记后撤 ref |
| `wip/navigation-local-snapshot-20261115` | `b314337` | 旧本地导航在途快照 | 仅远端、已入 `main`；文档登记后撤 ref |
| `exp/slam-v2-measured-submaps` | `59c60a4` | V2 实测子图对照 | 历史 v2 独有 4 提交；tag 后清理 |
| `exp/slam-v2-surface-gate` | `0e98406` | V2 表面门对照 | 历史 v2 独有 4 提交；tag 后清理 |
| `exp/slam-v2-visual-retrieval` | `2aeea82` | V2 视觉检索对照 | 历史 v2 独有 4 提交；tag 后清理 |
| `exp/slam-v3-hybrid-color-visual` | `1c3fb8c` | V3 颜色视觉消融 | 独有 3 提交；tag 后清理 |
| `exp/slam-v3-plane-factors` | `e1ff826` | V3 平面因子消融 | 独有 6 提交；tag 后清理 |
| `exp/slam-v3-surface-submap-gate` | `ed54adc` | V3 表面子图门消融 | 独有 1 提交；tag 后清理 |
| `exp/slam-v4-oriented-planar-ba` | `6da00f3` | 室外有向 Planar BA 对照 | 与后续活头补丁等价、非祖先；tag 为复现入口后清理 |
| `feat/sliding-window-and-backend-global-map` | `6f1bf63` | 前端滑窗与全局图 | 与后续活头补丁等价、非祖先；tag 后清理 |
| `exp/slam-measured-submaps` | `5b300b0` | V1 实测子图对照 | 后续移植到稳定化基线；tag 后清理 |
| `exp/slam-surface-gate` | `958ec01` | V1 表面门对照 | 后续移植到稳定化基线；tag 后清理 |
| `exp/slam-visual-retrieval` | `16883d1` | V1 视觉检索对照 | 后续移植到稳定化基线；tag 后清理 |
| `feat/agent-streaming-monitor` | `815c81d` | 流式监控与事件仲裁 | 4D 闭环含同步内容但非祖先；消费者验收后 tag 清理 |

### 第 3 档：活头祖先，延后至消费者验收后归档（15）

| 分支 | SHA | 用途 | 消费者 / 延后条件 |
| --- | --- | --- | --- |
| `exp/live-v4-ba-sliding-window` | `aada1f1` | V4 滑窗长轨底座 | V/D/P/I/L/R/W 真祖先；相关活头验收后撤 ref |
| `exp/proprio-motion-observer-train` | `6501fe9` | 本体观测器训练 | P 真祖先；P 验收后归档 |
| `exp/slam-backend-stabilization` | `6e1a489` | SLAM 稳定化底座 | 多个 SLAM 活头真祖先；消费者验收后归档 |
| `exp/slam-v3-combined` | `31214e8` | V3 组合组 | 多个 SLAM 活头真祖先；消费者验收后归档 |
| `exp/slam-v4-gravity-calibration` | `e459e67` | V4 重力校准 | 多个 SLAM 活头真祖先；消费者验收后归档 |
| `exp/startup-walk-imu-bias` | `76138ba` | 起步与 IMU 偏置实验 | 多个 SLAM 活头真祖先；消费者验收后归档 |
| `perf/slam-backend-cpp-icp` | `ffd7882` | C++ 后端热路径 | 多个活头真祖先；性能/数值等价验收后归档 |
| `feat/stage1-exploration-and-backend-wiring` | `ce523f9` | 探索与后端接线 | 多个活头真祖先；消费者验收后归档 |
| `feat/agent-preemptable-active-slam` | `8aebc95` | 可抢占 Agent 与主动 SLAM | 多个活头真祖先；在线抢占验收后归档 |
| `feat/semantic-keyframe-graph` | `46e0b48` | 异步语义关键帧图 | 多个活头真祖先；语义/回环消费者验收后归档 |
| `feat/static-memory-streaming` | `e46b718` | 记忆与 Agent 公共底座 | 与 B1/B2/B3 共享 `c261eac`，tip 不是其祖先；按内容消费者验收后归档 |
| `feat/agent-habitat-benchmarks` | `e081696` | Habitat 官方基准 | 记忆集成/备份真祖先；协议与在线验收后归档 |
| `feat/memory-hybrid-store-build` | `4a0ca70` | B3 混合存储 | 记忆集成/重建/备份真祖先；存储与遮挡验收后归档 |
| `feat/memory-tree-graph-retrieval` | `3c19618` | B4 树图检索 | 记忆集成/备份真祖先；检索与在线消融后归档 |
| `feat/4d-object-seg-tracking` | `01e45f5` | 4D 对象跟踪 | 4D 闭环真祖先；真实动态闭环验收后归档 |

### 台账执行约束

1. 先文档、后清理；未入 `main` 且值得复现的状态先打附注 tag，并验证 tag 解析到预期提交。
2. 活头未验收前不删其祖先 ref；内容同步/补丁等价不得替代祖先与消费者检查。
3. `backup/b1-b3-b4-overaudited-20261205` 不在历史清理档内，按 7 天 TTL 单独管理。
4. 实际清理前重新核对本地/远端头、工作树、未提交状态、进程、下游依赖与外部复现材料；所有写操作用户执行。

## 已知限制（写任务前先读）

- 仿真、GPU 推理、ROS 图与实机验收不在 CPU 测试套件内；`run` 成功只代表进程/计划成功。
- Isaac Sim 版本与场景资产需按配置另行提供，仓库不含权重与场景。
- 本机若无 Isaac/ROS，只能做 CPU 单测与文档工作；仿真验证须在有 Isaac 的 Linux 主机执行。
- 数据卷路径由 `.env.local` 的 `PROJECT_DATA_ROOT` 提供；缺失时脚本 fail-closed，不回退到仓库内路径。
- 本单只做纯文档治理与 `compileall` 检查，不宣称复跑全量单测、Isaac、Habitat 或任何在线闭环。

## 当前基线快照

| 项 | 值 |
| --- | --- |
| 统一全模块基线 | `feat/unified-main-base`（基于 `main @ 16864a6`，已合入 7 大主线模块并含 Astra 合龙审计修复至代码头 `52289fd`，待用户快进 `main`） |
| 历史与分支测试记录 | `feat/unified-main-base @ 52289fd` 实跑：`compileall` exit 0；Python 3.12 `tests/unit` **`1,330 / 1,340` 通过（7 环境 skip，0 业务失败；另 3 条 `test_proprio_joint_ekf.py` 需 `torch`，已在 PyTorch 2.7 环境实跑 `13/13` 全绿）**；`tests/regression` **`60 / 60` 通过（3 环境 skip）** |
| 默认入口 | `scripts/run_dynanav_native_exploration.sh`（默认 V4 Planar BA + FAST-LIVO2 + PCT/SCAN + RoboGauge），`--truth-pose` 切真值模式 |
| 数据卷 | `$PROJECT_DATA_ROOT/embodied-navigation/` |
| 文档入口 | 根 [README.md](../../README.md)、[ROADMAP.md](ROADMAP.md)、本文件、[BASELINES.md](BASELINES.md)、[architecture/README.md](../architecture/README.md)、[slam-tutorial](../slam-tutorial/README.md)、[agent-tutorial](../agent-tutorial/README.md) |

## 新分支登记模板

建支时在「活跃分支登记表」新增一行；默认从 `main` 切出，依赖未合入能力时固定父提交并写明集成去向。

```markdown
| `<分支名>` | <owner> | `<git rev-parse --short HEAD>` | `<git merge-base main HEAD 的短 SHA>` | <ahead>/<behind> | <职责> | <当前状态> | <合入前置条件> |
```

目标/假设、验收产物与复盘日写在对应收口任务行；备份分支还必须登记分叉点、恢复用途与到期日。登记前自检：

1. 任务属于 D 路径七层中的哪一层？是否越层？
2. 分支名是否符合可读前缀，是否误带日期、版本或 B1–B8 编号？
3. 验收标准是否绑定源码 SHA、可复核证据、指标分母与 run 目录？
4. 是否与「已完成里程碑」冲突或重复？
5. 是否把内容提取/功能依赖误写成 Git 祖先？

## 会话交接清单

1. `git status --short --branch`、`git branch -avv` 核对实际分支与工作树；需要时用 `git ls-remote --heads origin` 只读核对远端。
2. 读根 [README.md](../../README.md) 与 [ROADMAP.md](ROADMAP.md)，区分 `main` 已有能力与活跃分支在研能力。
3. 按目标 SHA 跑 `PYTHONPATH=src python3 -B -m unittest discover -s tests/unit` 与 `... tests/regression`，记录实际数量、失败和 skip。
4. 按「活跃分支登记表」与「当前收口任务」逐项确认状态，更新勾选后再新增任务。
5. 需要仿真验证时确认 Isaac / ROS 环境与数据卷挂载；无环境时只做 CPU 与文档工作，并在汇报中说明未验证项。
