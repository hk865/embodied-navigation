# 活体任务板（TASKS）

> 盘点日期：2026-12-07 · 固定集成基线 `main @ 16864a6`（`origin/main` 同 SHA，代码底座 `2144e5f`） · 阶段目标见 [ROADMAP.md](ROADMAP.md)，基线对照见 [BASELINES.md](BASELINES.md)，协作与分支制度见 [AGENTS.md](../../AGENTS.md)。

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

## 活跃分支登记表

口径：SHA 由现场 `git rev-parse --short` 核对；ahead/behind 由 `git rev-list --left-right --count main...<ref>` 计算，格式为 ahead / behind。以下 10 个活跃分支的 Git merge-base 均为 `2144e5f`，相对当前 `main @ 16864a6` 均为 `behind 3`。owner 未在审计依据中确认，不编造负责人。

| 分支 | owner | 现场 SHA | merge-base | ahead / behind `main` | 职责 | 当前状态 | 合入前置条件 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `main` | 用户 | `16864a6` | 自身 | 0 / 0 | 唯一固定集成/发布基线 | Phase 1–3 与治理/标杆文档已合入；代码底座 `2144e5f` | 仅接收独立验证、审阅通过的成果；合并/推送由用户执行 |
| `feat/v4-planar-ba-launcher-wiring` | 待确认 | `46b52a9` | `2144e5f` | 63 / 3 | V4 后端累计与启动器接线 | 已过工程接线审计与离线等价 | 完整 Isaac 在线 FAST-LIVO2 + V4 + PCT/SCAN + RoboGauge 闭环；目标 SHA 全量测试与独立审阅 |
| `exp/slam-baselines-benchmark` | 待确认 | `2b3718f` | `2144e5f` | 6 / 3 | 多算法基准、历史指标与学术评测规范 | 已同步 `origin @ 2b3718f` | 冻结输入/报告；Online/Final 分表、外参与停靠边界复核 |
| `exp/slam-dynamic-and-generalize` | 待确认 | `5555d55` | `2144e5f` | 93 / 3 | 动态 SLAM 与泛化 | 已有离线动态序列结果（`M3DGR_Dynamic01` 仅因果滤除臂 `174.1 mm` / 三层 `301.5 mm`） | 独立标定段冻结外参并复跑、同序列静态/动态消融、误擦/漏检/耗时；Isaac 在线闭环 |
| `exp/proprio-joint-ekf-tight-coupling` | 待确认 | `b494469` | `2144e5f` | 100 / 3 | 本体 6D/9D/12D-OU 联合 EKF | 已有审计修复与训练/仿真轨迹证据 | 冻结松耦合对照与协方差口径；接入 FAST-LIVO2/B6 在线链路并验收 |
| `feat/b1-b3-b4-memory-integration` | 待确认 | `a1f888e` | `2144e5f` | 151 / 3 | B1+B3+B4 Agent/记忆联合验收 | 已吸收 Habitat 学术协议修复；远端 `e9ac5df`，本地领先 6；不含 B2/B5/B7/B8 全部能力 | 下游已在 `3a14185` / `ed5196c` 推进；需完成 2×2 解耦、36 ep / 120 题扩样与在线去特权闭环 |
| `fix/memory-retrieval-and-stop-gate` | 待确认（`gpt-6.2-astra` 施工） | `3a14185` | `2144e5f` | 152 / 3 | 记忆检索 M1–M4、停前门控 S1 fail-closed、`false_stops` 对齐与冻结清单校验 E1–E2 | 父基线 `a1f888e`；三轮复审 `VERDICT: GO`；`1,161/1,161` + `60/60`（3 skip）全绿；GOAT `front` EGL `64.4% / 36.3%` | 调优 `--pre-stop-sensor-gate` 拒停阈值；与 `feat/b1-b3-b4-memory-integration` 收口或按独立验收门槛入 `main` |
| `exp/step5-habitat-nav` | 待确认 | `ed5196c` | `2144e5f` | 153 / 3 | `--base-url`、通用 `step-*` 思考档位与 `step-5` 真实 Habitat 验证 | 父基线 `3a14185`；GOAT `surround4`（Mesa）`62.2% / 45.4%`、OVON `surround4`（EGL）`55.0% / 28.4%` | 补齐 EGL 下 GOAT `surround4`、思考档位消融与 `36 ep / 120 题` 扩样；决策“转 `feat/` 集成”或“打 tag 归档” |
| `feat/4d-memory-and-embodied-loop` | 待确认 | `d334324` | `2144e5f` | 157 / 3 | 4D 记忆与具身闭环 | 已有 smoke 与 1,123 CPU 单测；与记忆集成是内容同步而非分支祖先 | 真实动态行人/目标搬移 Isaac 物理闭环；核对与 B1/B3/B4 的接口、可见性和评分口径 |
| `exp/recon-3d-mesh-assets` | 待确认 | `4febc3d` | `2144e5f` | 112 / 3 | 离线重建与资产导出 | B3 真后代；部分生成能力仍为计划/降级实现 | 固定输入前缀与资产来源；几何/材质指标、Isaac 导入验证；保持离线旁路 |
| `backup/b1-b3-b4-overaudited-20261205` | 待确认 | `36b83ef` | `2144e5f` | 161 / 3 | 回滚前未决 WIP 快照 | 与记忆集成分叉；`#218`、`1126/1127`、`crashed_inv_gt` 未决 | **禁止直接合并或清理**；7 天 TTL 内逐项回收，到期择优摘取或转 tag 并登记延期 |
| `docs/sync-20261207-status-and-baselines`（短期） | 协调/文档同步 | `16864a6`（分叉基线） | `16864a6` | 0 / 0 | 2026-12-07 状态与基线文档同步 | 从 `main @ 16864a6` 切出，仅改 7 份核心治理/计划/入口文档 | `git diff --check` 与相对链接校验通过，提交后由用户审阅合入 `main` |

**备份 TTL 登记**：`backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` 与记忆集成在 `5fc48a7` 分叉（backup 独有 17、integration 独有 3），owner 待确认，恢复用途为 `#218` 未提交修复回滚点，登记日 2026-12-05，到期日 **2026-12-12**。到期仍有唯一材料时，须先转附注 tag 或登记延期原因与新日期，再由用户决定清理；本单不删除该分支。

## 当前收口任务（Phase 4 / Phase 5）

| 状态 | 任务 | 角色 | 对应模块 / 分支 | 验收标准 |
| --- | --- | --- | --- | --- |
| `[~]` | 完成 V4 启动器完整 Isaac 在线闭环 | 主控 | `feat/v4-planar-ba-launcher-wiring @ 46b52a9` | 实时 FAST-LIVO2 + V4 后端 + PCT/SCAN + RoboGauge；记录发布时延、回环峰值、退出落盘与运行收据；失败名单不新增 |
| `[ ]` | 复现并独立复核多算法 SLAM 基准 | 用户 + Codex | `exp/slam-baselines-benchmark @ 2b3718f` | 已同步 `origin`；复现统一基准报告、Online/Final 分表、外参与停靠边界复核 |
| `[ ]` | 动态 SLAM 同条件消融与在线验收 | 主控 + Codex | `exp/slam-dynamic-and-generalize @ 5555d55` | 固定序列、独立标定段外参、前端与时间轴；报告动态收益、误擦/漏检、耗时和 Online/Final；补齐 Isaac 在线闭环 |
| `[ ]` | 本体 EKF 在线接线与公平对照 | 主控 + Codex | `exp/proprio-joint-ekf-tight-coupling @ b494469` | 冻结 6D/9D/12D-OU 与松耦合对照；报告轨迹、盲区、协方差和延迟；确认目标消费者 |
| `[~]` | 记忆联合验收：`step-5` EGL 对照、门控调优与扩样闭环 | 主控 + Codex + `gpt-6.2-astra` | `feat/b1-b3-b4-memory-integration @ a1f888e` + `fix/memory-retrieval-and-stop-gate @ 3a14185` + `exp/step5-habitat-nav @ ed5196c` | `a1f888e` 协议修复与 `3a14185` M1–M4/S1/E1–E2 已过复审（纯 EGL 下 GOAT `surround4` 已达 `68.89%` / `vp@1.0m` `91.11%`）；下一步调优 `--pre-stop-sensor-gate` 拒停换视角策略、2×2 解耦、36 ep / 120 题扩样与去特权执行器闭环 |
| `[ ]` | **P0 修复：OVON `--stop-radius-m` 口径对齐（`1.8 → 0.9`）与开放词表歧义提示词** | 主控 + `gpt-6.2-astra` | `scripts/run_habitat_official_benchmark.py` + `agent/prompts/` + 启动脚本 | 消除启动脚本传 `--stop-radius-m 1.8` 误导 VLM 在 `1.5m` 提前停（`00824:ep_3199` 实证）及擦出 `0.25m` 线的配置打架；代码侧按 `parity_profile` 自动约束默认停靠半径（OVON ≤ `0.9 m`，GOAT/ObjectNav 按官方口径），并在提示词中显式区分“独立块毯（area rug）vs 满铺地毯地板”“独立中岛 vs 靠墙橱柜”及楼梯停靠防踏出 NavMesh 边界 |
| `[ ]` | 4D 闭环真实动态场景联机验收 | 主控 | `feat/4d-memory-and-embodied-loop @ d334324` | 行人穿越、取消/恢复、目标搬移与停前门；与记忆集成接口/评分对账；Isaac 物理闭环收据 |
| `[ ]` | 离线重建资产质量与导入验收 | 主控 + DSH | `exp/recon-3d-mesh-assets @ 4febc3d` | 输入前缀、资产来源、Chamfer/watertight IoU、材质与 Isaac 导入；区分实测与计划项 |
| `[~]` | 未决记忆备份回收 | 待确认 | `backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` | 2026-12-12 前列出 `#218` 反例、回收去向与 `crashed_inv_gt` 决定；转 tag/延期或经用户批准清理 |
| `[ ]` | 按三档台账迁移历史分支 | 用户 | 历史分支与 tag | 先文档/tag、后删 ref；活头祖先延后；核对工作树、未提交状态、下游依赖与恢复材料；本单不执行删除 |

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
| 固定集成基线 | `main @ 16864a6`（`origin/main` 同 SHA，代码底座 `2144e5f`） |
| 历史与分支测试记录 | `main @ 16864a6`（代码底座 `2144e5f`）沿用 646/650 级别单测、60 条回归（本机 3 条按环境 skip）历史记录；`fix/memory-retrieval-and-stop-gate @ 3a14185` 实跑 1,161/1,161 单测 + 60/60 回归（3 环境 skip）全绿（特性分支测试数不作为 `main` 基线） |
| 默认入口 | `scripts/run_dynanav_native_exploration.sh`（默认 FAST-LIVO2 + PCT/SCAN + RoboGauge），`--truth-pose` 切真值模式 |
| 数据卷 | `$PROJECT_DATA_ROOT/embodied-navigation/` |
| 文档入口 | 根 [README.md](../../README.md)、[ROADMAP.md](ROADMAP.md)、本文件、[BASELINES.md](BASELINES.md)、各模块 `README.md` |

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
