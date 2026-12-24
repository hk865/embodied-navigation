# 活体任务板（TASKS）

## 2026-12-21 多视角视觉面元实验

| 分支 | 负责人 | 与本地 main 的共同祖先 | 固定父提交 | 假设及验收产物 | 消费者与去向 | 复盘日 |
|---|---|---|---|---|---|---|
| `exp/slam-multiview-visual-surfaces` | Codex | `20019d7` | `feat/slam-midterm-dynamic-track @ b8bc3c8` | 冻结相机配对和评分分母，检验视觉能否补回漏检并控制静态误报。见 [实验报告](../../experiments/slam-multiview-visual-surfaces/REPORT.md) | 2A 动态占据、2C 静态特征选择、后续 2D 窗口优化。独立验收后再决定是否转功能分支 | 2026-12-21 |

- [x] 首轮离线基准以 `e7cadb7` 为父提交，1,000 扫复跑的 112 个数组和六组评分一致。原始提交 `27d4eb3` 由本地附注标签 `archive/20261220-multiview-visual-baseline` 保留，数据卷记录为 `runs/slam-multiview-visual-surfaces/20261219T155122Z/`。
- [x] 将首轮补丁变基到 `b8bc3c8` 得到 `ffd9d12`，已包含 `9199867` 的面元生命周期修复、`C_multi10` 和 `0017` 早介入跟踪。首轮基准继续使用原有激光判决。
- [x] 统一逐束原点、束时和曝光时间口径，分离质心点序和原始射线切片。关闭诊断复跑多时间窗与早介入跟踪，关联前的续跟候选覆盖 459 个可见漏检点，双窗光流核验 19 个。见[关联前的候选观测](../../experiments/slam-multiview-visual-surfaces/REPORT.md#关联前的候选观测)。
- [x] [双线离线复核](../../experiments/slam-multiview-visual-surfaces/REPORT.md#动态归属与静态面元双线复核)记录 1,000 扫可见漏检、四组公开序列共 1,997 帧、交会与贴墙反例、共享视觉编码以及 M3DGR 两套位姿的留出与扰动对照。实验收据位于数据根 `runs/slam-multiview-visual-surfaces/20261221T045810Z/`。
- [x] 2026-12-22 [Isaac Sim 环境重建实验](../../experiments/isaac-surface-reconstruction/REPORT.md)从单体到多物体回环和不同方向的办公室路线，分别对照首帧锚定轨迹、逐束去畸变、共享顶点精化、2DGS、全屋实例、生成补全与接触。数据卷 `runs/slam-multiview-visual-surfaces/20261221T142140Z/` 存放原始观测、验证和交付文件。
- [x] 2026-12-22 [Go2 实走与 FAST-LIVO2 联调](../../experiments/isaac-robot-reconstruction/REPORT.md)。固定上轮 `fedb931`，同办公室完成三趟返回和一次通道折返，复测原生逐束数据、扫内补偿、回环轨迹、跨趟平面、网格与 2DGS，复现并修正前向视觉更新的补丁采样越界。数据卷 `runs/slam-multiview-visual-surfaces/20261222T032514Z/`。现有控制使用在线里程计，重建及旧图定位为离线验证。
- [x] 2026-12-23 [连续面、透明与反射候选、定位反馈](../../experiments/continuous-surface-feedback/REPORT.md)。固定 `35de7ab` 和 2C 选择器来源 `e9c4e1c`，16 组台架检验分层和拒判，已完成三趟复访的原生估计、弱方向选择和隔离 ROS 发布对照。2D 为原型。保留固定历史面与独立位姿发布，逐次切换的内部漂移不可接受。
- [x] 2026-12-23 [连续面复访与原生导航实走对照](../../experiments/surface-navigation/REPORT.md)。`f5775ec`，Isaac Sim 同一办公室八趟实走，五趟正常收尾，三趟异常记录纳入报告。原包已按授权清理，后续审阅见 [12 月 24 日收口清单](../../experiments/surface-navigation/CLOSURE_MANIFEST.md)。两趟主对照行走控制时刻位置 RMSE 83.44 / 8.24 mm，独立视角的网格质量改善，到点与环视仍有限制。保留原生关键帧和 BA，不改默认控制。数据卷 `runs/slam-multiview-visual-surfaces/20261223T045023Z/`。
- [ ] 在弱支撑、回波空白与支廊末端核对保持旧校正的误差，按相同传输补原生位姿加 IMU 传播驱动对照。分开检查转向空间新鲜度、末端执行、位姿估计与建模贡献。
- [ ] 在独立建筑与真实多回波输入上复查材质边界、晚到与传感器误差。若推进原生重锚，同一运行分别验收滤波后验、局部单步、对外实时位姿、地图一致性与失去历史面的回退。
- [ ] 下一次独立验收用不同建筑、独立标定和真实 IMU 检验连续采集。2B 对接稳定 `surface_id`、图块引用和观测来源，2C 先检验留一重建，2D 按独立轨迹比较反馈。将测得表面、未知空间、显示补层与物理支撑分开，生成候选不进入占据与通行决策。
- [ ] 动态侧核对原生切片与图像配对。单独测建轨前的弱候选与建轨后的实例归属，在多目标交会、遮挡、地面和贴墙片段评估错号、拒判、首检、无人段误报和静态体素保留。
- [ ] 静态侧核对前端位姿与外部参考的时空标定，按面元生命周期绑定图块及共视帧。2C 独立检验逐扫留一稳定性与可观测性，2D 分开验证局部优化、在线与最终轨迹后再决定是否写回。

## 2026-12-19 中端表面生命周期修复

| 分支 | 负责人 | 与 `main` 的共同祖先 | 固定父提交 | 目标与验收产物 | 消费者与去向 | 复盘日 |
|---|---|---|---|---|---|---|
| `fix/midterm-surface-lifecycle` | Codex | `20019d7` | `exp/slam-midterm-lidar-recall-refinement @ e7cadb7` | 修复重绑、分裂、连续发布和同格撤面，核对单测、回归与同输入回放，见数据卷 `runs/midterm-surface-lifecycle/` | Wave 1 地图桥、2A 动态占据和后续 2B 视觉，随底座经独立验收后交用户审阅合入 `main` | 2026-12-20 |

下文为历史计划。

> 2026-12-11。固定集成基线为 `main @ 03189e4`。待审候选 `refactor/orthogonal-core-and-perf @ 2e44f0b` 从 `feat/soft-confirmation-stop-gate @ 774eb76` 继续开发。两端共同祖先为 `03189e4`，候选领先 22 次提交，可由用户快进。两端相差 256 个文件，增加 38,985 行、删除 24,009 行。末次提交净减 13,489 行。

## 使用说明

- 每次会话开始先核对 `git status --short --branch`、`git branch -avv`，再读 [ROADMAP.md](ROADMAP.md)；完成的任务移到「已完成里程碑」，不要删除决策痕迹。
- 角色约定：**主控** = 架构判断与调度集成；**DSH** = 低成本实现、拆分与代码风格自审；**Codex (`gpt-6.2-astra`)** = 独立只读审查与前提查错；**Flash** = 边界清晰的功能开发 / 单测。
- 每条任务必须有可执行验收标准；「进程退出 0」「CPU 测试通过」不能单独作为导航验收。
- 状态标记：`[ ]` 未开始 / `[~]` 进行中 / `[x]` 已完成。所有测试数量必须绑定来源 SHA，不能把特性分支测试数写成 `main` 基线。
- **Habitat 实测并发规范**：通过共享 EGL 场景池（`scripts/run_shared_scene_ablation_pool.py`）运行多臂消融时，单卡 `16 GB VRAM` 推荐稳态为 **24 路并发 / 3 共享场景**（`:8114` 约 7.3 GB + 3 场景总显存约 10.2–10.7 GB，留 5+ GB 余量且远程网关 `TE=0`；实测 32 路本机显存不爆但远程长上下文超时增多），全局 LLM 并发信号量与 `/dev/shm` scratch 并行隔离。

## 已完成里程碑

| 任务 | 角色 | 对应模块 | 验收结果 / 证据身份 |
| --- | --- | --- | --- |
| 干净底座重构（P1+P2 死代码清理、A 路径退役、动态行人移出主线） | 主控 + DSH | 全仓库 | `refactor/06-clean-base @ f061a7e`；经 `88156de` 合入 `main` |
| 第一优先真值闭环验证（真值位姿 + 200 Hz 真值去畸变 RTX） | 主控 | 规划 / 仿真 | `exp/pct-scan-stairs-truth @ bb2eef2`：地下室→二楼大厅 +3.25 m，零撞墙/扶手、零 SCAN 失败；成果已入 `main` |
| 通用 3D PCT+SCAN 替换楼梯特化规则 | 主控 | `planning/` + `third_party/scan` | 参考 z 上包络 + PCT 起点脚印邻域实测支撑，零楼梯特化规则 |
| SLAM 公共接口初步规范化 | 主控 + Codex | `localization_mapping/backend/` + `third_party/fast_livo2/patches/` | IMU 偏置协方差、各向异性信息矩阵、严格配置加载与 `node.py --config`；已随 Phase 3 入 `main` |
| 全仓库计划与模块文档重建 | DSH | 根 `README.md`、`docs/plan/`、模块 `README.md` | 当时相对链接与 `git ls-files` 对齐；随阶段同步更新 |
| 默认 FAST-LIVO2 前端 + PCT/SCAN + Agent 探索烟雾测试 | 主控 | `scripts/run_dynanav_native_exploration.sh`、`simulation/dynanav/`、`navigation/` | `runs/20261120-main-smoke/livo-frontend-smoke-01`：平地 + 180° 折返爬楼梯（+0.53 m），`capture_exit=0`，零撞墙/扶手与躯干碰撞 |
| 修复 LIVO 独立 `yaw` 的 `rotation_space_stale` 并接入 IMU patch 原生构建链 | 主控 | `pct_scan_worker.py`、SCAN/LIO 补丁、原生构建脚本 | `fix/livo-yaw-and-imu-patch @ 5049ec7`；经 `9b6dc85` 合入，当前 `main` 已包含 |
| Phase 1–3 集成收口 & 统一底座快进 `main @ 03189e4` | 用户 | 全仓库 | 原 `feat/unified-main-base`（7 大主线模块 + 文档/教程 + `49b0f5b` 修复）已快进合入 `main @ 03189e4` |
| SLAM V1/V2/V3/V4 离线演进、C++ 热路径与多算法基准口径 | 主控 + Codex | `localization_mapping/backend/` | V4 长轨 `343.72 m / 2,460 KF` 实测 `2.68 cm / 2.02 cm`（Astra `AUDIT_GO`）；多算法分阶段/无真值口径修复，均已并入 `main @ 03189e4` |
| 记忆检索、停前门控 fail-closed 与冻结清单校验（M1–M4 / S1 / E1–E2） | `gpt-6.2-astra` | `agent/`、`eval/`、`tests/` | `fix/memory-retrieval-and-stop-gate @ 3a14185`（`VERDICT: GO`）：已并入 `main @ 03189e4` |
| 2026-12-08 过夜 10 臂纯 GPU EGL 实测 + 深度审计 + 5×DSH CoT 取证 | 主控 + Swarm + 5×DSH | `agent/`、`runs/20261208-ablation-5way/` | 10/10 `rc=0`：修正 `build_scorecard.py:57` GOAT 分模态口径（`31/45` / `23/45`）、对账 19 条历史 TE 38/38 OSR、146 条异常子任务 CoT 取证锁定 6 大工程病灶 |
| 共享 EGL 场景 20–32 路高并发多臂池 | 主控 + Swarm | `agent/adapters/habitat_multi_arm_pool.py`、`scripts/run_shared_scene_ablation_pool.py` | `feat/shared-scene-high-concurrency @ 43c5b01`：20 路 2 场景提速 `3.65x`（显存 `9.7 GB`）、`8/8` GOAT 断点续跑一致、默认 `fallback_model="deepseek-flash"` |
| 工具契约、停前门、Prompt/Skill 与严格同模型传输加固（R1–R9） | 4 Swarm Builders + `gpt-6.2-astra` | `agent/`、`hierarchical_memory/`、`causal_memory.py` | `feat/agent-tool-contracts-and-stop-gate @ 8d76fab`：9 轮 Astra 只读审查签认 `P0-1`、`P1-1..P1-13`（13 项）、`P2-1..P2-6`（6 项）、楼梯平台与对账（另余 R9 所列 5 处极窄 `strict` 边缘边界）；全量单测 `1,438/1,448`；32 路硬门压测（`dcbb2c6`）将 OVON `bounded_gate2` 拉升至 `50% / 0.2196`（`-76.6%` tokens），并实锤暴露 GOAT 硬凭据门过杀（`73.3%–80.0%` OSR 仅 `20%–24.44%` SR） |
| 多观测证据包 + 二次确认软门禁 & 24 路零错误实测（12-10 历史快照，已由 `2e44f0b` 退役） | 主控 + DSH Web + `gpt-6.2-astra` | `soft_confirmation.py`（已删）、`runner.py`、`verifiers.py`、`runtime.py`、`embodied_prompts.py` | `feat/soft-confirmation-stop-gate @ 8310573`（`runs/20261210-soft-confirm-24way/`，6 臂 64 集 / 220 子任务，3 共享场景池含 GOAT 3 栋 / OVON 5 栋开发建筑，`pool_rc=0`）：`TE=0`、强杀 `0`，GOAT `75.56%` `vp@0.25m` / `0.4255` SPL，OVON `r=0.9m` `65.0%` / `0.3002` SPL；`r18_nogate` 实测仍走 `soft_confirm`，且 Astra 检出 P1-1..P1-5 判 `BLOCK`（该软门已于 12-11 `2e44f0b` 退场移除） |
| **超大源码与单测文件模块化拆分（1:1 用例守恒）** | DSH Web + 主控 | `runner*`、`habitat_daemon*`、`habitat_official_episodes*`、`verifiers*`、`tests/unit/` | `feat/soft-confirmation-stop-gate @ 0914143`：全部触达源码与单测均压降至 `<= 105 KB`（消除 224 KB / 242 KB 超限文件）；`0914143` 实测 `tests/unit` `1,466/1,476`（7 skip + 3 缺 `torch`），并与 `8310573` 逐 test ID 1:1 守恒（53 对拆分转移 0 丢失 0 新增重复）；`tests/regression` `60 条中 57 通过、3 跳过、0 失败` |
| **Wave 0–3 正交重构 + Py3.9/TLS 兼容修复 + 彻底退役停前门禁** | 主控 | `agent/contracts/`、`memory_ir/`、`backend/`、`common/geometry/`、`agent/adapters/scene_vision_cache.py`、`advisories.py`、`verifiers.py` | `refactor/orthogonal-core-and-perf @ 2e44f0b`（领先 `main` 22 次提交：相对 `main @ 03189e4` 累计 256 文件 `+38,985 / -24,009`、净增 **14,976** 行，其中末次提交 `2e44f0b` 单独净减 **13,489** 行）：消除 `HybridSceneStore` $O(N^2)$ 重建，建立 `SpatioTemporalMemoryLog` + 6 视图，将 `backend.py`（2,560L）拆薄为 301L 门面并拆出 `factor_graph.py` 等 6 个核心运行模块及 2 个辅助模块（同包共新增 8 个 `.py`），导入环 `6 → 0`，实测最长 Python CLI `289` 行（守护上限 `290` 行）；删 `runner_credentials.py`/`soft_confirmation.py`/`verifier_surface_checks.py`/`stop_pipeline/` 及 8 个门禁测试，改用纯提醒 `advisories.py` + Habitat 恒放行 `AdvisoryFinishHook`（保留 `ReportFinishVerifier` 与 4D `loop_clearance_gate.py`）；三环境已核验：Py3.9 `540/540`、Py3.12 单元 `1,437/1,447`（7 skip + 3 缺 `torch` 错误，0 断言失败）/ 回归 `57/60`（3 USD skip）/ 守护 `5/5`、PyTorch 2.7 `28/29`（1 skip） |
| **2026-12-11 两轮真实 Habitat EGL 对照实测** | 主控 | `agent/`、`runs/20261211-post-4wave-soft32/`、`runs/20261211-advisory-no-gate-4arm/` | 两轮均配置 `workers=32, scenes=4, --max-llm-concurrency 24`（`surround4` + 特权 NavMesh，`comparable_to_unprivileged_leaderboard=false`）。Round 1 `536b12d`（6 臂，18,966s，`rc=0, CRASH=0`）各对应臂相对 12-10（`24 workers / 3 scenes`）观测到 GOAT 每轮工具耗时 `tool_s/t` 降 **44.4%–70.0%**（重构独立净贡献待同配置对照），并暴露 >6000 字符截断丢失 token 23 次、硬拒过杀及 210 个超时空轮；Round 2 `2e44f0b`（4 臂，16,506s，`rc=0, CRASH=0, TE=0, pre_stop_gate_rejects=0`）`129/129` 放行，**486 份工具回执共送达 559 条提醒**，观测 18 个空轮；GOAT `r09` `60.00%/82.22%`（`0.2879/0.3517`）、`r18` `46.67%/77.78%`（`0.2241/0.4012`），OVON 树图 `@0.25m SPL 0.2685`（`-48.0%` token） |

## 分支与合龙状态登记表（2026-12-11）

> **Wave 1 实施分支登记（2026-12-19）**：`feat/slam-midterm-map-bridge`（owner：主控，merge-base：`main @ 20019d7`，状态：`[~]` 进行中）——实现中端局部时空地图底座 `localization_mapping/midterm_map/`、三类核心查法（跨叶连续支撑查、物理误差死区有序射线遍历、锚点保护共视关键帧反查）、构建期补丁 `0013-midterm-bridge-hooks.patch`（`SnapshotBridge::on_lio_with_rays` + `HotSwapChannel` + 默认关闭 `ReanchorStateHook`）及预留 `semantic_movability_prior` / `DegeneracyStatus` / `DynamicTrackSnapshot` 轻量字段；验收门槛为单测/回归/架构守护零新增失败及 C++17 补丁联测通过。

口径：本地 `main @ 03189e4` 已快进合入原 `feat/unified-main-base`（本地远端跟踪引用 `origin/main` 仍为 `16864a6`）；以下区分**当前固定基线、当前待审快进候选与 4 条历史演进祖先链**、**3 条历史未合入旧分支**、`git branch --merged main`（排除 `main`）现场 **25** 条已并入本地 `main` 指针，以及**外部 Arena 候选队列**。

| 分支 | owner | 现场 SHA / 状态 | merge-base | 职责 | 当前状态 | 后续处置 / 前置条件 |
| --- | --- | --- | --- | --- | --- | --- |
| `main` | 用户 | `03189e4` | 自身 | 唯一固定集成/发布基线 | 已含 Phase 1–5 统一全模块底座（7 大主线模块 + 教程/架构） | 仅接收独立验证、审阅通过的成果；合并/推送由用户执行 |
| `feat/shared-scene-high-concurrency` | 主控 | `43c5b01`（领先 `main` 5） | `03189e4` | 共享 EGL 场景高并发多臂池（新增 `habitat_multi_arm_pool.py`） | 复用 `main` 既有 `SharedHabitatSceneHost`，新增多臂并发调度 + `/dev/shm` scratch + 默认 `deepseek-flash` | 已汇入 `dcbb2c6 → feat/soft-confirmation-stop-gate`，随候选合入 `main` 后退役 |
| `feat/agent-tool-contracts-and-stop-gate` | 主控 + Swarm | `8d76fab`（领先 `main` 1） | `03189e4` | 停门/工具契约/因果账本/严格同模型 | 9 轮 Astra 只读审查签认 `P0-1` + 13 项 P1（`P1-1..P1-13`）+ 6 项 P2；1,438/1,448 单测 + 57/60 回归（3 跳过）；R9 遗留 5 处极窄 `strict` 边界 | 已汇入 `dcbb2c6 → feat/soft-confirmation-stop-gate` |
| `exp/validate-tool-contracts-32way` | DSH Web | `dcbb2c6`（领先 `main` 7） | `03189e4` | 32 路汇合压测（`43c5b01 + 8d76fab` + `store.py:__setstate__`） | 8 臂 104 集 / 260 子任务（`pool_rc=0`）：OVON `bounded_gate2` 50%/0.2196，GOAT 暴露硬门过杀 | 已包含在 `feat/soft-confirmation-stop-gate` 内，实验结项后可按规则 tag 归档 |
| `feat/soft-confirmation-stop-gate` | 主控 | `774eb76` | `03189e4` | 保存 12-10 软门开发集与 `8310573` 的历史阻断结论 | 已成为当前候选的祖先 | 按原 SHA 追溯 |
| `refactor/orthogonal-core-and-perf` | 主控 | `2e44f0b`（领先 `main` 22） | `03189e4` | 四阶段正交重构与纯提醒去门禁（基于 `774eb76` 继续开发） | `main..2e44f0b` 256 文件 `+38,985/-24,009`（累计净增 `14,976` 行，末次 `2e44f0b` 单独净减 `13,489`）；三环境已核验（Py3.12 含 3 项已知缺 `torch` 错误，0 断言失败）与两轮真实 EGL 已落盘 | **当前待审快进候选**：待独立审阅 `main..2e44f0b` 差异与真包 SLAM 回归，由用户决定快进至本地 `main @ 03189e4`（当前 `origin/main` 为 `16864a6`） |
| `backup/b1-b3-b4-overaudited-20261205` | 待确认 | `36b83ef`（**未合入**） | `5fc48a7` | 回滚前未决 WIP 快照 | 提前 `main` 17 提交；`#218`、`crashed_inv_gt` 备份 | **禁止直接合并或清理**；7 天 TTL（至 **2026-12-12**）逐项回收或转 tag |
| `feat/agent-streaming-monitor` / `feat/static-memory-streaming` | 待确认 | `815c81d` / `e46b718`（各领先 `main` 1） | — | 早期 B2 / Phase 5 Base 遗留文档同步提交 | 仅余 1 条纯文档提交未入 `main`，代码内容已被统一底座覆盖 | 核清后按规则退役 |
| **已完整并入 `main @ 03189e4` 的 25 条本地指针** | — | `ahead_of_main=0` | 自身 | 含 `feat/unified-main-base`、7 大源分支、历史 Phase 3/4/5 祖先分支及 `docs/sync-20261207-status-and-baselines @ d9e1e64` | `git branch --merged main`（排除 `main`）共 25 条（均已是本地 `main @ 03189e4` 祖先） | 经用户按清单核准后统一清理分支指针与对应闲置 worktree |
| `arena/memory-retrieval-openvocab` / `e9617ac` / `4759890` | Arena | `eb46c0e` / `e9617ac` / `4759890`（**外部候选**） | — | 开放词汇检索 / Mesh 重投影 / 动态重激活 | 均未合入 `main` | 先经 **Astra P1 审查与手术**后择优摘取（`830aac1`/`6bd2dc7` 需先修退化，`4ca4aae` 保持 `EXPERIMENTAL-HOLD`） |

**备份 TTL 登记**：`backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` 与记忆集成在 `5fc48a7` 分叉（backup 独有 17、integration 独有 3），owner 待确认，恢复用途为 `#218` 未提交修复回滚点，登记日 2026-12-05，到期日 **2026-12-12**。到期仍有唯一材料时，须先转附注 tag 或登记延期原因与新日期，再由用户决定清理；本单不删除该分支。

## 当前收口任务（统一底座入 `main` 后的在线闭环与 Arena 摘取队列）

| 状态 | 任务 | 角色 | 对应模块 / 分支 | 验收标准 |
| --- | --- | --- | --- | --- |
| `[x]` | 统一底座快进 `main @ 03189e4` | 用户 | `feat/unified-main-base` → `main` | `03189e4` 已快进入 `main`，成为最新固定底座 |
| `[x]` | **工具契约、P0 OVON `0.9m`、`soft_confirm` 首轮试验与大文件拆分** | Swarm + DSH Web + `gpt-6.2-astra` | `feat/soft-confirmation-stop-gate @ 8310573 / 0914143` | 完成 32 路 R1–R9（`dcbb2c6`）、24 路 `soft_confirm` 首轮 6 臂对比（`8310573`）与 `<= 105 KB` 模块化拆分（`0914143`，1,476 单测 1:1 守恒） |
| `[x]` | 退役 Habitat 停前门禁并完成两轮真实 EGL 对照 | 主控 | `refactor/orthogonal-core-and-perf @ 2e44f0b` | Round 2 4 臂 EGL（`workers=32, scenes=4, llm=24, rc=0, CRASH=0, TE=0`）`129/129` `finish_task` 全放行、`pre_stop_gate_rejects=0`、**486 份工具回执共送达 `559` 条前置 `reminders`** |
| `[ ]` | **独立审阅 `main..2e44f0b` 差异与测试证据** | 用户 + Codex | `refactor/orthogonal-core-and-perf @ 2e44f0b` | 核对 `74884cc` 至 `2e44f0b` 接口契约、去门禁边界，按 [TEST_PLANS.md 第 0 节](TEST_PLANS.md)全量命令与判据逐项比较相对起点（`main @ 03189e4`）与候选的失败名单无新增失败/异常（Py3.9 `540/540`、Py3.12 单元 `1,437/1,447`/回归 `57/60`/守护 `5/5`、PyTorch 2.7 `28/29`），由用户决定是否快进合入 `main` |
| `[ ]` | **Wave 3 `FactorGraph` 拆分后真实 bag SLAM 回归 + 2.5D/房间拓扑理解** | 主控 | `localization_mapping/backend/` + 空间记忆 | **优先重跑 12-04/05 真实 bag 基准**，分表核对拆分前后的 Online 与 Final 轨迹等价（拆分后尚未复跑真包）；随后推进通用 2.5D/布局与房间拓扑空间理解升级 |
| `[ ]` | 隔离逐臂视觉缓存开关的同输入对照 | 主控 / DSH | `agent/adapters/scene_vision_cache.py` + `scripts/run_shared_scene_ablation_pool.py` | 固定 GOAT/OVON 清单同输入对比缓存开/关，核对收据、得分、错误、资源释放、并发吞吐与实际视觉调用数 |
| `[ ]` | Habitat **24 路稳态**扩至未见建筑抽样与非特权执行器对比（`SuperNav` / `CGFM-Nav` 对标） | DSH + Astra | `agent/` + `scripts/run_shared_scene_ablation_pool.py` | 分别登记**去重未见建筑数**、**集数**与**子任务数**三项独立门槛（目标扩跑至 `GOAT 36+ ep`、`OVON 120+ 集`跨多栋全新未见建筑），补跑 `2x2` 视野/入库解耦，并实测非特权局部规划器掉点 |
| `[ ]` | V4 新启动器壳 1 次端到端 Isaac GUI 冒烟 | 主控 / DSH | `scripts/run_dynanav_native_exploration.sh` + `backend/` | 实时 FAST-LIVO2 + V4 后端 + PCT/SCAN + RoboGauge 在新启动器壳下完成 1 次端到端 Isaac GUI 冒烟与正常关停落盘 |
| `[ ]` | **优先级摘取：外部 Arena 优胜臂（先过 Astra P1 审查/手术）** | `gpt-6.2-astra` + DSH | `eb46c0e`、`e9617ac`、`4759890` | 先经 Astra P1 审查与手术，再评估摘取 `eb46c0e`（开放词汇增强，需与当前纯提醒基线正交对比）、`e9617ac`（145 物体 RMSE `0.1085 m`）与 `4759890`（`static_recovery_rate 0.8003`） |
| `[ ]` | 动态 SLAM 独立外参标定与 Isaac 在线闭环 | 主控 + Codex | `localization_mapping/backend/`（已入 `main @ 03189e4`） | 独立标定段冻结 `Dynamic01` 外参并复跑、同序列静态/动态消融、误擦/漏检/耗时、Online/Final 分表与 Isaac 在线闭环 |
| `[ ]` | 本体联合 EKF 在线接线与公平对照 | 主控 + Codex | `localization_mapping/proprio_observer/`（已入 `main @ 03189e4`） | 冻结 6D/9D/12D-OU 与松耦合对照；在线接入 FAST-LIVO2/Isaac，报告轨迹、盲区、协方差与延迟 |
| `[ ]` | 4D 闭环真实动态场景 Isaac 物理闭环 | 主控 | `semantic_mapping/four_d_tracking/` + `agent/runtime/` | 行人穿越、取消/恢复、目标搬移与 `LoopClearanceGate` 停前门；补齐动态重访存在率与 Isaac 物理闭环收据 |
| `[ ]` | 离线重建资产质量与 Isaac USD 导入验收 | 主控 + DSH | `semantic_mapping/offline_recon_assets/` | 保持离线旁路；固定输入前缀、资产来源、Chamfer/watertight IoU、材质与 Isaac USD 导入验证 |
| `[~]` | 未决记忆备份回收与已并入本地分支清理 | 用户 | `backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` + 25 merged refs | **2026-12-12 前**对 `backup` 转 tag/回收；核清后由用户撤除 `git branch --merged main`（排除 `main`）共 **25** 条已入本地 `main @ 03189e4` 的指针及对应闲置 worktree |

> **12-11 EGL 实测关键约束提醒**：两轮均为真实 Habitat EGL 开发子集（GOAT 每臂 3 栋/6 集/45 子任务，OVON 每臂 5 栋/20 集，四相机 360° + 特权 NavMesh，`comparable_to_unprivileged_leaderboard=false`）。纯提醒下 GOAT `@0.25m` 从 12-10 软门的 `68.89% / 75.56%` 降至 `60.00% / 46.67%`（1.0m 成功但 0.25m 失败各有 `10 / 14` 条，其中曾进入 0.25m 的有 `10 / 12` 条，最终停在 `0.267–0.466m`）；`r09` 在双半径成功率、`0.25m SPL`、轮次与提示 token 上占优，`1.0m SPL` 则是 `r18` 较高（`0.4012` vs `0.3517`）。详情见 [BASELINES.md](BASELINES.md)。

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
| 固定集成基线 | `main @ 03189e4`（已含原 `feat/unified-main-base` 7 大主线模块与文档/教程） |
| 最新功能候选 | `refactor/orthogonal-core-and-perf @ 2e44f0b`（Py3.9 `540/540`；Py3.12 `compileall` exit 0、`guards 5/5`、`unit 1,437/1,447` 7 skip + 3 缺 `torch` 错、`reg 57/60` 3 skip；PyTorch 2.7 `28/29` 1 skip；详表见[测试入口](../../tests/README.md)） |
| 12-10 及以前测试基线 | ① `main @ 03189e4`（沿用 `52289fd`）：`tests/unit` `1,330/1,340`（7 skip，3 缺 `torch`；含 PyTorch 2.7 `13/13`）、`tests/regression` `60 条中 57 通过 / 3 skip`；<br>② `0914143`：`tests/unit` `1,466 / 1,476`（7 skip，3 缺 `torch`）、`tests/regression` `57/60`（3 skip）；<br>③ **`d36b173` 当日复跑**：`compileall` exit 0；`tests/unit` `1,465 / 1,476`（7 skip，3 缺 `torch`，另有未改动文件 `test_planar_ba_launcher_wiring` `grace_window` 锁释放报错）；`tests/regression` **`60 条中 57 通过、3 skip、0 失败`** |
| 默认入口 | `scripts/run_dynanav_native_exploration.sh`（默认 V4 Planar BA + FAST-LIVO2 + PCT/SCAN + RoboGauge），`--truth-pose` 切真值模式；Habitat 高并发入口 `scripts/run_shared_scene_ablation_pool.py` |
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
3. 按 [TEST_PLANS.md 第 0 节](TEST_PLANS.md)与目标 SHA 执行 `compileall`、`tests/unit` 与 `tests/regression`，记录实际总数、失败、skip 与环境错，并**按测试标识逐项核对相对起点的失败名单无新增失败**。
4. 按「活跃分支登记表」与「当前收口任务」逐项确认状态，更新勾选后再新增任务。
5. 需要仿真验证时确认 Isaac / ROS 环境与数据卷挂载；无环境时只做 CPU 与文档工作，并在汇报中说明未验证项。
