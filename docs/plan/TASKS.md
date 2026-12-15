# 活体任务板（TASKS）

> 2026-12-14。固定集成基线为 `main @ 20019d7`（已快进合并原 `refactor/orthogonal-core-and-perf @ 2e44f0b` 与同步提交 `20019d7`）。当前在 `main @ 20019d7` 之上并行推进 VerifiedMapCore 四分支联合底座施工（`feat/verified-map-core @ 2893b73`、`feat/degeneracy-adaptive-slam @ 9a4b8e3`、`feat/map-derived-planning @ 1624f95`、`feat/layout-topology-agent-tools @ 2a54997`），共同祖先 `20019d7`，跨分支文件重叠为 `0`（总计 172 文件，`+21,101 / -1,006`）。统一表面观测 Stage 0 已提交于 `refactor/slam-frontend-and-surface-core @ 3f4555a`（父提交 `5e841c5`，`main` merge-base `20019d7`，`gpt-6.3-astra` 签认 `APPROVE`）；Stage 1（复盘日 `2026-12-14`）已在 `exp/unified-surface-observation` 工作树基于 `3f4555a` 完成 Wave 3 代码整改与 `M3DGR_Dynamic01` 复跑。第 4 轮工作树签认 `APPROVE`（P0、P1 均为 0），详见[报告](../../experiments/unified-surface-observation/REPORT.md)。`deepseek-flash` 中文注释与架构防臃肿巡检已通过（`PATROL_VERDICT: PASS`，`VIOLATIONS: 0`），已在本分支基于 `3f4555a` 干净提交（可直接从本分支 `HEAD` 分叉第二阶段 4 条并行实验分支）。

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
| `refactor/orthogonal-core-and-perf` 快进合入 `main @ 20019d7` | 用户 | 全仓库 | 原 `2e44f0b` 与同步提交 `20019d7` 已快进并入本地 `main @ 20019d7` |
| **分支 1：可追溯多锚地图底座** | 并行施工 | `localization_mapping/verified_map/`、`memory_ir/`、`causal_memory.py` | `feat/verified-map-core @ 2893b73`（31 文件，`+4,005/-132`）：四态生命周期、截断对数几率、10 元二阶矩与 `SnapshotKey` 事务边界；Py3.9 新增 `45/45`、Py3.12 单元 `1,478`（7 skip, 3 缺 `torch`）/ 回归 `61`（3 skip）/ 守护 `5/5`、PyTorch `28/29`（1 skip），0.30 m 双锚墙重影与 128 次遮挡/单帧干扰防护全通过 |
| **分支 2：退化感知自适应 SLAM** | 并行施工 | `localization_mapping/backend/`、`perception/`、`proprio_observer/`、`third_party/fast_livo2/patches/` | `feat/degeneracy-adaptive-slam @ 9a4b8e3`（`24b62c8..9a4b8e3`，50 文件，`+5,438/-332`）：6-DoF `PoseHealth`、弱向模态调度、原始射线建档与补丁 0013；双环境新增 `60/60`、Py3.12 单元 `1,492/1,502`（7 skip, 3 缺 `torch`）/ 回归 `62/65`（3 skip）/ 守护 `5/5`、PyTorch 2.8.0 `28/29`；`libfast_livo2_core.so` 实编与分支 1 真模块联调 254 射线/修订 6→7 隔离通过（尚余 1 处 `legacy_unversioned` 兼容兜底待合入后收敛） |
| **分支 3：地图派生规划与无特权执行** | 并行施工 | `planning/`、`navigation/`、`simulation/dynanav/`、`agent/adapters/habitat_unprivileged.py` | `feat/map-derived-planning @ 1624f95`（41 文件，`+5,714/-423`）：`PlannerMapView`、五态 `RouteResult`、控制撤销与纯传感器执行器；双环境新增 `43/43` 与相关 `174/174`、Py3.12 单元 `1,485`（7 skip, 3 缺 `torch`）/ 回归 `62/65`（3 skip）/ 守护 `5/5`；1,000 次 ESDF 零误差、ROS 2 候选撤销重放及 HM3D `00770` 私有无越权冒烟通过 |
| **分支 4：2.5D 房门拓扑与双世界工具** | 并行施工 | `semantic_mapping/layout/`、`agent/tools/embodied_tools/`、`agent/adapters/`、`visualization/layout_floorplan.py` | `feat/layout-topology-agent-tools @ 2a54997`（50 文件，`+5,944/-119`）：`Layout25DView` 15 模块、ID 迁移、房间指纹与双世界工具接入；双环境新增 `55/55` 与守护 `5/5`、Py3.12 单元 `1,472`（7 skip, 3 缺 `torch`）/ 回归 `77`（3 skip）、Py3.9 零新增失败、PyTorch `28/29`；CPU 跨分支穿门 `approach_only → reachable` 与换版步停通过 |
| **Stage 1：统一表面观测挂钩与四路留出预测评测（`exp/unified-surface-observation`，复盘日 `2026-12-14`，Wave 3 复跑、第 4 轮终审与防臃肿巡检通过）** | DSH + 主控 | `unified_map_core/`、`live_frontend_core/`、`verified_map/observation_eval.py`、`scripts/eval_unified_surface_observations.py`、`tests/unit/` | `exp/unified-surface-observation`（基于 `3f4555a` 已干净提交）：Wave 3 闭环流关闭/摘要收尾传播、消费/在线有限体素穿空校验、逐射线标定、`in_progress`/清单强制绑定、严格 `scan_seq`/原生 GT、`max_surfaces` 有界化与 `d0=0,d1!=0` 去畸变。第 4 轮补齐了重关联前的标定核对与底图原始点簇的有限体素校验，`gpt-6.3-astra` 签认 `APPROVE`（`P0=0, P1=0`）且 `deepseek-flash` 注释/防臃肿巡检通过（`VIOLATIONS=0`）。`unified_map_core` CTest `2/2`、`live_frontend_core` CTest `1/1`（13 场景）、`test_unified_surface_observation` + `test_architecture_guards` `38/38 OK`。全量单测 1,762 条，基线和终审均为 3 项缺 `torch` 导入错误、7 跳过、0 断言失败，三项已在张量环境通过。回归 94 条，91 通过、3 跳过。`M3DGR_Dynamic01` ATE_3D_RMSE（mm，`aft_mapped_to_init` / `post_vio_odometry`）：Stage 0 `142.270 / 143.432`、hook=0 `142.302 / 143.544`、hook=1 `142.325 / 143.600`；hook=1 vs hook=0 同戳差 LIO max `29.386 mm`/RMSE `3.011 mm`、VIO max `23.381 mm`/RMSE `4.130 mm`。四路 `E_prediction_joint`：online `2.0841 / 2.3568`（同容量 `6000/30m` `2.0841 / 2.3568`），ref `6.2717 / 6.6404`（同容量 `6.2706 / 6.6395`）。摘要：1,748 观测、1,747 写出、1 aborted、0 失败；`persistent_surface_id_pct=100.0%`、16,795,469 LiDAR 点、40,776 Patch、80,886 射线（3,062 自由射线）、退役事件 983（前台 412 次、235 个表面，送达 411 次，挂起 1 次。台账 571 次、228 个表面）、退役视觉点 1,084；报告 [REPORT.md](../../experiments/unified-surface-observation/REPORT.md)，归档 `$PROJECT_DATA_ROOT/embodied-navigation/runs/unified-surface-observation/m3dgr_d01/` |

## 分支与合龙状态登记表（2026-12-14）

口径：本地 `main @ 20019d7` 已快进合入原 `refactor/orthogonal-core-and-perf @ 20019d7` 与前序统一底座（本地远端跟踪引用 `origin/main` 仍为 `16864a6`）；以下区分**当前固定基线、四条并行特性分支（`merge-base = 20019d7`）与文档同步分支**、**3 条历史未合入旧分支**、`git branch --merged main`（排除 `main`）现场 **30** 条已并入本地 `main` 指针，以及**外部 Arena 候选队列**。本轮同时登记统一表面观测 Stage 0/1（`refactor/slam-frontend-and-surface-core @ 3f4555a` 与其下游 `exp/unified-surface-observation`）以及已解锁、待建支的第二阶段 4 条并行实验分支（尚未创建）。

| 分支 | owner | 现场 SHA / 状态 | merge-base | 职责 | 当前状态 | 后续处置 / 前置条件 |
| --- | --- | --- | --- | --- | --- | --- |
| `main` | 用户 | `20019d7` | 自身 | 唯一固定集成/发布基线 | 已含 Phase 1–5 统一底座、Wave 0–3 正交重构与纯提醒无门禁方案 | 仅接收独立验证、审阅通过的成果；合并/推送由用户执行 |
| `exp/live-map-astra-hardening` | Codex | 父提交 `f136d54`，本地实验 | `20019d7` | 验证无关联新锚复用几何，修复共享内存、前端与规划撤销 | [审计、回放和复现命令](../../experiments/live-map-astra-hardening/REPORT.md)，复盘日 2026-12-13 | 供 DynaNav 前端、后端与规划器使用，待 LIVO 真包与 Isaac 闭环后转入功能分支审阅，最终由用户合入 `main` |
| `feat/verified-map-core` | 并行施工 | `2893b73`（领先 `main` 1） | `20019d7` | 四态多锚地图核心、`memory_ir/` 与 10 元二阶矩重投影 | 31 文件 `+4,005/-132`；双环境/PyTorch/架构守护全通过，128 次抗干扰测试全通过 | 待四分支联合审阅与顺序合入 `main` |
| `feat/degeneracy-adaptive-slam` | 并行施工 | `9a4b8e3`（领先 `main` 2） | `20019d7` | 共享面 Schur 消元、6-DoF `PoseHealth`、模态调度与 FAST-LIVO2 补丁 0013 | 50 文件 `+5,438/-332`；C++ `libfast_livo2_core.so` 实编、双环境及与分支 1 联调通过 | 待联合合入后收敛 `evaluate_tum_against_gt` `legacy_unversioned` 兜底并重跑真实 bag 基准 |
| `feat/map-derived-planning` | 并行施工 | `1624f95`（领先 `main` 1） | `20019d7` | `PlannerMapView`、五态路线报价、控制撤销与纯传感器执行器 | 41 文件 `+5,714/-423`；ESDF 重放、ROS 2 撤销重放、跨分支路由与 `00770` 无越权冒烟通过 | 待联合合入、向旧 CLI 开放 `executor_kind` 并补跑 Isaac 闭环与扩样 |
| `feat/layout-topology-agent-tools` | 并行施工 | `2a54997`（领先 `main` 1） | `20019d7` | `Layout25DView` 15 模块、房门拓扑、5,600 B 摘要与双世界工具 | 50 文件 `+5,944/-119`；双环境新增 `55/55`、守卫 `5/5` 及穿门 `approach_only → reachable` 通过 | 待联合合入并补跑 Habitat 未见建筑与 Isaac 物理闭环 |
| `docs/verified-map-architecture` | 文档施工 | `0fb6ba0` | `20019d7` | 同步四分支联合底座状态与三环境自验矩阵 | 已随合并进入 `exp/verified-map-integration` | 随集成候选举报审阅 |
| `exp/verified-map-integration` | 主控 | 联合分支（未入 `main`） | `20019d7` | 四分支联合集成、`VerifiedMapCore` 三支柱实时稀疏体素统一、DeepSeek 实时导航闭环与全链路实测 | `compileall` PASS；22 套核心单测 `155/155`、回归 `91/94`（0 fail）；5-bag 提速 `30.5×`、`live_run_v5` 行人零碰撞及 `run_12_deepseek` 实时闭环 `30.487 m` 零碰撞 | 审阅后合入 `main`（并可按需补跑修复后 `LongRangeNavigator` 纯规则百米跑及 ESDF/动态轨迹预测扩展） |
| `refactor/slam-frontend-and-surface-core` | DSH Web + Astra | `3f4555a`（父提交 `5e841c5`；基于 `feat/slam-unified-reversible-map @ 5e841c5`，Stage 0 已提交） | `20019d7` | `unified_map_core` 独立 C++17 化（去 ROS 依赖）+ `LIVMapper`/`vio`/`voxel_map` 三个神文件按职责拆分 + `SurfacePipelineHook` 预留契约 | **`gpt-6.3-astra` 签认 `APPROVE`（P0=0, P1=0）**：`unified_map_core` 独立 CMake/CTest `1/1`、`verify_rank` 静态/共享双库 `0` 退出；`live_frontend_core` + `live_frontend_ros` 重建与最小下游消费者通过；`M3DGR_Dynamic01` 当时的单轨回放（Stage 1 同输入双轨对照另见下行） `ATE_3D_RMSE 142.725 mm`（vs `5e841c5` `143.544 mm`）；`test_architecture_guards.py` 7/7、`tests/regression` 94 条（3 USD skip, 0 fail） | 下游分支 `exp/unified-surface-observation`（Stage 1 挂载真实表面观测与 `SurfaceId`）；默认未挂钩路径行为与 `5e841c5` 等价，合并仍由用户执行；**Stage 1 已通过 `gpt-6.3-astra` 第 4 轮签认（`APPROVE`, `P0=0, P1=0`）及 `deepseek-flash` 防臃肿巡检并干净提交（见 [REPORT.md](../../experiments/unified-surface-observation/REPORT.md)）** |
| `exp/unified-surface-observation` | DSH + 主控 | 基于 `3f4555a` 已干净提交（复盘日 `2026-12-14`；`gpt-6.3-astra` 签认 `APPROVE`、`P0=0, P1=0`） | `20019d7`（分叉自 `3f4555a`） | 统一表面观测挂钩 + 多槽位（0..7）`SurfaceId` + `UnifiedSurfaceLedger` + UMCOBS01 v2 因果观测流 + 四路 `HeldOutPredictionEvaluator` | **第 4 轮终审 `APPROVE`（`P0=0, P1=0`）+ `deepseek-flash` 巡检 `PASS`（`VIOLATIONS=0`）+ 全仓门禁通过**：`unified_map_core` CTest `2/2`、`live_frontend_core` CTest `1/1`（13 场景）、Python `38/38 OK`。轨迹 ATE（mm）：hook=1 `142.325 / 143.600`、hook=0 `142.302 / 143.544`、Stage 0 `142.270 / 143.432`；hook=1 vs hook=0 同戳差 LIO max `29.386 mm`/RMSE `3.011 mm`、VIO max `23.381 mm`/RMSE `4.130 mm`。四路 `E_prediction_joint`：online `2.0841 / 2.3568`、ref `6.2717 / 6.6404`；观测流 1,748/1,747、`persistent_surface_id_pct=100.0%`、16,795,469 点、40,776 patch、80,886 射线（3,062 自由射线）、退役事件 983、退役视觉点 1,084；详见 [REPORT.md](../../experiments/unified-surface-observation/REPORT.md) | 已解锁下游分支构建：可直接从本分支 `HEAD` 分叉第二阶段 4 条并行实验分支（尚未创建，见下文）；合并/推送由用户执行 |
| `exp/joint-surface-estimation` | DSH + 主控，Codex 复审 | 基于 `7e4bc58` 的工作树，第一轮终审通过，未提交，复盘日 `2026-12-15` | `20019d7`（分叉自 `7e4bc58`） | 同一观测下比较串行更新、唯一先验联合估计与七帧可撤销滑窗，检验弱向补强、零速约束与按原始表面编号撤销 | `unified_map_core`、`verified_map/joint_estimation_eval.py`、`scripts/eval_joint_surface_estimation.py`、[复验报告](../../experiments/joint-surface-estimation/REPORT.md)和数据卷 `runs/joint-surface-estimation/` 下两份 JSON、15 条 TUM。CTest 4/4，Python 专项 13/13 | 供定位建图团队评估后续在线接入。由用户决定集成到 `main` 或归档，实测边界见报告 |
| `backup/b1-b3-b4-overaudited-20261205` | 待确认 | `36b83ef`（**未合入**） | `5fc48a7` | 回滚前未决 WIP 快照 | 提前 `main` 17 提交；`#218`、`crashed_inv_gt` 备份 | **禁止直接合并或清理**；7 天 TTL（**2026-12-12** 已到期）待用户按规则转 tag 或回收 |
| `feat/agent-streaming-monitor` / `feat/static-memory-streaming` | 待确认 | `815c81d` / `e46b718`（各领先 `main` 1） | — | 早期 B2 / Phase 5 Base 遗留文档同步提交 | 仅余 1 条纯文档提交未入 `main`，代码内容已被统一底座覆盖 | 核清后按规则退役 |
| **已完整并入 `main @ 20019d7` 的 30 条本地指针** | — | `ahead_of_main=0` | 自身 | 含 `refactor/orthogonal-core-and-perf @ 20019d7`、7 大源分支、12-10 工具/软门链及 `docs/sync-20261207-status-and-baselines @ d9e1e64` | `git branch --merged main`（排除 `main`）共 30 条（均已是本地 `main @ 20019d7` 祖先） | 经用户按清单核准后统一清理分支指针与对应闲置 worktree |
| `arena/memory-retrieval-openvocab` / `e9617ac` / `4759890` | Arena | `eb46c0e` / `e9617ac` / `4759890`（**外部候选**） | — | 开放词汇检索 / Mesh 重投影 / 动态重激活 | 均未合入 `main` | 先经 **Astra P1 审查与手术**后择优摘取（`830aac1`/`6bd2dc7` 需先修退化，`4ca4aae` 保持 `EXPERIMENTAL-HOLD`） |

**备份 TTL 登记**：`backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` 与记忆集成在 `5fc48a7` 分叉（backup 独有 17、integration 独有 3），owner 待确认，恢复用途为 `#218` 未提交修复回滚点，登记日 2026-12-05，到期日 **2026-12-12**。到期仍有唯一材料时，须先转附注 tag 或登记延期原因与新日期，再由用户决定清理；本单不删除该分支。

### 第二阶段并行分支解锁入口（2026-12-14 登记；Stage 1 已签认巡检并提交解锁，4 条并行分支待创建）

设计文档第 3 轮（[unified-surface-dialogue.md](../design/unified-surface-dialogue.md)）建议在完成公共基础后，同时开预测投影、距离自适应、多视角重访、高斯重建四个工作树。`exp/unified-surface-observation` 已通过 `gpt-6.3-astra` 第 4 轮 `VERDICT: APPROVE`（`P0=0, P1=0`）、`deepseek-flash` 注释/防臃肿巡检及全仓门禁并在本分支基于 `3f4555a` 干净提交，可直接从本分支 `HEAD` 分叉以下 4 条并行实验分支（当前现场 `git branch -a --list` 均为空，**尚未创建、尚未验收**）。建支时按「新分支登记模板」登记实际 SHA、owner、验收产物与复盘日，实验产物输出 `experiments/<topic>/REPORT.md`（≤300 行）。设计文档另规划了 `exp/multimodal-surface-motion`。`exp/joint-surface-estimation` 已于 2026-12-15 在下节登记。

| 计划分支 | 分叉点 / 依赖 | 研究问题 | 验收指标（设计文档第 3 轮） |
| --- | --- | --- | --- |
| `exp/multisensor-reprojection` | `exp/unified-surface-observation` `HEAD`（基于 `3f4555a` 的 Stage 1 干净提交） | 地图能否直接预测下一帧多传感器观测（激光测距、深度图、纹理 Patch、法向、可见性与遮挡、预测不确定性），并比较传统点面近邻匹配与地图预测匹配 | 深度预测误差；图像重投影误差及 ZNCC；遮挡判断准确率；预测覆盖率 / 有效表面关联率；单帧预测计算时间 |
| `exp/range-adaptive-surfaces` | `exp/unified-surface-observation` `HEAD`（基于 `3f4555a` 的 Stage 1 干净提交） | 不同距离与入射角下地图应具有怎样的空间分辨率（近距高分辨率、远距低密度大支撑、同体素多表面分解、按几何不确定性合并/细分、纹理辅助边界判断） | 自适应空间分辨率与几何精度脱离固定体素尺寸；点面距离（此前 `exp/adaptive-voxel-surfaces` 将 Dynamic01 后续观测平均绝对点面距离由 `17.61 mm` 降至 `14.35 mm`）；多表面/自由空间证据稳定性与空间索引耗时 |
| `exp/multiview-surface-refinement` | `exp/unified-surface-observation` `HEAD`（基于 `3f4555a` 的 Stage 1 干净提交） | 每次重访已有表面能否重新优化其几何与外观（联合 LiDAR 几何与视觉光度残差；A/B/C/D 四组对照，第一阶段固定位姿，后续开放局部位姿优化） | 重访 `1 / 2 / 3 / 5 / 10` 次后的表面质量（点面精度、完整度、光度/重投影误差）；联合优化对照收益与耗时 |
| `exp/gaussian-surface-reconstruction` | `exp/unified-surface-observation` `HEAD`（基于 `3f4555a` 的 Stage 1 干净提交） | 现有地图能否通过很少的附加优化接近高斯重建：由局部几何分布初始化各向异性高斯表面、视觉 Patch 提供外观，对比 `0/1/5/20` 次局部优化与外部 2DGS | 几何精度与完整度；留出视角 PSNR、SSIM；重访后渲染质量；每次增量更新时间；内存与显存占用；语义分割投影一致性 |

### 第三阶段实验分支（2026-12-15 登记，`exp/joint-surface-estimation` 第一轮终审通过，未提交）

设计文档第 3 轮规划的 `exp/joint-surface-estimation` 已在本工作树基于 Stage 1 干净提交 `7e4bc58` 落地（`main` 仍为 `20019d7`，merge-base `20019d7`，未提交、未合并）。研究问题：统一观测下如何联合 LiDAR 点面、视觉光度与 IMU 先验，并在长走廊真实退化、动态表面迟到标签与静止/匀速歧义下比较 A 串行 IEKF 半途写图、B 从原始唯一先验联合迭代并单次原子提交、C 七帧 `RetractableLag` 可撤销滑窗。验收产物为 `unified_map_core` 新算子与评测工具、`verified_map/joint_estimation_eval.py` + `scripts/eval_joint_surface_estimation.py`、C++/Python 单测与 [REPORT.md](../../experiments/joint-surface-estimation/REPORT.md)；实测指标 JSON 归档于 `$PROJECT_DATA_ROOT/embodied-navigation/runs/joint-surface-estimation/metrics.json`（`official_scorable=true`，15 条 TUM 轨迹与 SHA 清单）。

| 分支 | 分叉点 / 依赖 | 研究问题 | 验收指标（实测结果） |
| --- | --- | --- | --- |
| `exp/joint-surface-estimation` | 基于 Stage 1 `7e4bc58`（`main` merge-base `20019d7`，工作树整改未提交） | 带表面静态概率 $q_j$ 的 A/B/C 三组状态估计；真实走廊退化诊断（`H_candidate` vs `H_selected`、`SelectionCoverageDeficit`/`TrueGeometricDegeneracy` 与预算扩充恢复）；`J_V D U_w` 弱向视觉选点与半途写图分裂/原子提交/可撤销平滑对照；精确 64-bit `SurfaceId` 历史动态因子撤销；0.5 m/s 匀速 ZUPT 误触发与真静止零漂抑制 | 中心差分最大误差 `6.03e-8`（白化 IMU）。`Corridor02` 873 个平面，良态/覆盖不足/几何退化为 `51/6/143`，扩充恢复 `30/36`。`Dynamic01` 全流 A/B/C 末端/中心原始 ATE 为 `147.44/147.46/144.24/143.84 mm`，C 撤销 8 次、56 个激光因子、0 个视觉因子。B 实际提交 1,049 批，47 个共享点的分裂为零。前端系走廊消融 A/B 弱向/梯度/随机为 `201.54/186.67/204.84/190.10 mm`。匀速误触发 `0/120`，静止漂移 `400.00 → 0.53 mm`。两序列均使用伪 IMU |

## 当前收口任务（统一底座入 `main` 后的在线闭环与 Arena 摘取队列）

| 状态 | 任务 | 角色 | 对应模块 / 分支 | 验收标准 |
| --- | --- | --- | --- | --- |
| `[x]` | 统一底座快进 `main @ 03189e4` | 用户 | `feat/unified-main-base` → `main` | `03189e4` 已快进入 `main`，成为最新固定底座 |
| `[x]` | **工具契约、P0 OVON `0.9m`、`soft_confirm` 首轮试验与大文件拆分** | Swarm + DSH Web + `gpt-6.2-astra` | `feat/soft-confirmation-stop-gate @ 8310573 / 0914143` | 完成 32 路 R1–R9（`dcbb2c6`）、24 路 `soft_confirm` 首轮 6 臂对比（`8310573`）与 `<= 105 KB` 模块化拆分（`0914143`，1,476 单测 1:1 守恒） |
| `[x]` | 退役 Habitat 停前门禁、完成两轮真实 EGL 并快进并入 `main @ 20019d7` | 主控 + 用户 | `refactor/orthogonal-core-and-perf` → `main @ 20019d7` | Round 2 4 臂 EGL（`rc=0, CRASH=0, TE=0, pre_stop_gate_rejects=0`）`129/129` `finish_task` 全放行、`559` 条前置 `reminders`；`2e44f0b` 与 `20019d7` 已快进入本地 `main` |
| `[x]` | **四分支并行实现、双 Python/PyTorch/C++ 自验与跨分支契约联调** | 并行施工 | `feat/verified-map-core @ 2893b73`、`feat/degeneracy-adaptive-slam @ 9a4b8e3`、`feat/map-derived-planning @ 1624f95`、`feat/layout-topology-agent-tools @ 2a54997` | 共同祖先 `main @ 20019d7`，172 文件零重叠；各自通过双 Python 编译、5/5 架构守卫、全量零新增失败、C++ `libfast_livo2_core.so` 实编、ROS 2 撤销重放、HM3D `00770` 无越权冒烟与跨分支真模块联调 |
| `[x]` | **四分支合并进 `exp/verified-map-integration @ 4fe5ae7`、真实数据全链路验证与 3 项联调修复** | 主控 + 3 并行 `self` | `exp/verified-map-integration @ 4fe5ae7` | 完成 1,916-KF V4、M3DGR `Dynamic02→Dynamic01` 独立外参严口径打分、5 条真实 ROS bag、HM3D 5 栋 + 3D 重建及 ROS 2 SCAN 冒烟；修复增量投影 `3.296s → 0.108s`、`VerifiedMapSliceProvider`+`0.25s` 离散时钟及 `ros_smoke.py`（留存 HM3D `160°` 宽视场里程计漂移诚实边界） |
| `[ ]` | **四分支联合审阅、顺序合入 `main` 与兼容兜底收敛** | 用户 + Codex | 四条联合特性分支 → `main` | 按 `verified-map-core → degeneracy-adaptive-slam → map-derived-planning → layout-topology-agent-tools`（含 `4fe5ae7` 修复）完成只读审阅与合并集成，并收敛分支 2 `evaluate_tum_against_gt` 1 处 `legacy_unversioned` 兜底 |
| `[x]` | **Wave 3 + 退化调度 / `VerifiedMapCore` 真实 bag 基准复测（1,916-KF V4 + 5 真实 bag）** | 主控 | `localization_mapping/{backend,verified_map}/` | 已用 `eval_slam_backend.py` 与 5 条真实 bag（含新下载 `Dynamic02` 与退化 `Corridor02`）实测，Online/Final 精度与增量提交延迟详见 `$PROJECT_DATA_ROOT/embodied-navigation/runs/20261213-verified-map-e2e-validation/REPORT.md` |
| `[x]` | **Stage 1：统一表面观测挂钩、`SurfaceId` 账本与四路留出预测评测收口（复盘日 `2026-12-14`，第 4 轮终审 `APPROVE` 与巡检通过）** | DSH + 主控 | `exp/unified-surface-observation`（基于 `3f4555a` 已干净提交） | Wave 3 代码整改与 `M3DGR_Dynamic01` 复跑已完成；`gpt-6.3-astra` 第 4 轮签认 `APPROVE`（`P0=0, P1=0`），`deepseek-flash` 注释/防臃肿巡检 `PASS`（`VIOLATIONS=0`），`unified_map_core` CTest `2/2`、`live_frontend_core` CTest `1/1`（13 场景）、Python `38/38 OK` 与全仓门禁通过，报告见 [REPORT.md](../../experiments/unified-surface-observation/REPORT.md) |
| `[~]` | **Stage 3 联合表面估计 `exp/joint-surface-estimation`（2026-12-15 第一轮终审通过，待用户处置）** | DSH + 主控，Codex 复审 | `unified_map_core/`、`verified_map/joint_estimation_eval.py`、`scripts/eval_joint_surface_estimation.py`、`tests/unit/test_joint_surface_estimation.py` | 基于 `7e4bc58` 修复 B 试算初值、真实原子写图和几何准入、C 表面与视觉点标识、评分完整性。`official_scorable=true`，独立复算 474 项，CTest 4/4，架构守护 7/7，联合评测 6/6，回归 91 通过、3 跳过。系统 Python 缺 `torch` 的 3 项错误在张量环境复跑通过。未提交、未推送，见[第一轮复验](../../experiments/joint-surface-estimation/REPORT.md) |
| `[ ]` | **第二阶段 4 条并行分支建支与实现（Stage 1 已解锁，尚未创建）** | 待指派 / 用户 + DSH + Lead | `exp/multisensor-reprojection`、`exp/range-adaptive-surfaces`、`exp/multiview-surface-refinement`、`exp/gaussian-surface-reconstruction`（可直接从 `exp/unified-surface-observation` `HEAD` 分叉） | 逐条执行下方 4 条分支子项；建支时按「新分支登记模板」登记实际 SHA、owner、验收产物与复盘日；当前现场 4 条分支均不存在，未创建、未验收（研究问题与验收指标见上节解锁入口表） |
| `[ ]` | **第二阶段分支 1：`exp/multisensor-reprojection` 多传感器联合预测观测（尚未创建）** | 待指派 / DSH + Lead | 可直接从 `exp/unified-surface-observation` `HEAD` 分叉（尚未创建） | 研究地图能否直接预测下一帧激光测距、深度图、纹理 Patch、法向、可见性与遮挡及预测不确定性，并对比传统点面近邻匹配与地图预测匹配；验收：深度预测误差、图像重投影误差及 ZNCC、遮挡判断准确率、预测覆盖率 / 有效表面关联率、单帧预测计算时间 |
| `[ ]` | **第二阶段分支 2：`exp/range-adaptive-surfaces` 距离自适应表面几何表示（尚未创建）** | 待指派 / DSH + Lead | 可直接从 `exp/unified-surface-observation` `HEAD` 分叉（尚未创建） | 研究不同距离/入射角下的自适应空间分辨率、同体素多表面分解、基于实际射线覆盖的空闲证据与按几何不确定性合并/细分；验收：自适应分辨率与点面距离/几何精度（参考既有 `17.61 mm → 14.35 mm`）、多表面/自由空间证据稳定性与空间索引耗时 |
| `[ ]` | **第二阶段分支 3：`exp/multiview-surface-refinement` 多视角重访与联合地图优化（尚未创建）** | 待指派 / DSH + Lead | 可直接从 `exp/unified-surface-observation` `HEAD` 分叉（尚未创建） | 研究重访能否持续提高表面几何/外观质量与联合优化收益（A/B/C/D 对照，固定位姿先行，后续开放局部位姿优化）；验收：重访 `1 / 2 / 3 / 5 / 10` 次后的表面质量（点面精度、完整度、光度/重投影误差）与耗时 |
| `[ ]` | **第二阶段分支 4：`exp/gaussian-surface-reconstruction` 高斯表面重建与语义融合（尚未创建）** | 待指派 / DSH + Lead | 可直接从 `exp/unified-surface-observation` `HEAD` 分叉（尚未创建） | 研究由现有几何初始化各向异性高斯表面并在 `0/1/5/20` 次局部优化后对比外部 2DGS；验收：几何精度与完整度、留出视角 PSNR/SSIM、重访后渲染质量、每次增量更新时间、内存与显存占用、语义分割投影一致性 |
| `[ ]` | 隔离逐臂视觉缓存开关与 HM3D 宽视场/双相机解耦里程计对照 | 主控 / DSH | `agent/adapters/scene_vision_cache.py` + `rgbd_odometry.py` | 固定 GOAT/OVON 清单对比缓存开/关；解耦 `90°` 窄视场里程计与近距地面 `DepthSweep`，实现 HM3D 多房间跨门闭环 |
| `[ ]` | **Habitat 24 路稳态未见建筑 2×2 去特权消融扩样（`SuperNav` / `CGFM-Nav` 对标）** | DSH + Astra | `agent/` + `habitat_unprivileged.py` + `scripts/run_shared_scene_ablation_pool.py` | 向旧 CLI 开放 `executor_kind` 参数；分别登记**去重未见建筑数**、**集数**（目标 `GOAT 36+ ep`、`OVON 120+ 集`）与**子任务数**，完成 2×2 消融与纯传感器执行器跨建筑掉点对比 |
| `[x]` | **Isaac Sim 真实动态行人全链路物理闭环与 V4 启动器端到端实跑** | 主控 | `scripts/run_dynanav_native_exploration.sh` + `capture/pedestrian.py` + `capture_go2_rgbd.py` + `backend/node.py` + `pct_scan_worker.py` | `exp/verified-map-integration` `live_run_v5`（90s `DURATION_SIM_S=90`，`0/0` 退出，`18,000` 步 / `899` RTX 扫描 / `500` RGB）：Go2 零真值实测点云选点后实跑 `net_xy=3.0503 m` / `path_xy=5.7723 m`（`scan_connected=True`, `68/68` SCAN 重规划，动态行人 `31.29 m` 横穿最近 `0.3827 m` 且零碰撞，动态 SLAM 剪枝 `27` 点 / 逐出 `4` 体素）；报告见 `$PROJECT_DATA_ROOT/embodied-navigation/runs/20261213-isaac-dynamic-pedestrian-closed-loop/REPORT.md`（诚实边界：`lio_deskewed_map` 不雕自由空间，`VerifiedMapCore` 492 表面维持 `candidate`，在线晋升 `verified` 需补接定时原始 `"lidar"` 射线入 `RawScanSpool`） |
| `[x]` | **`VerifiedMapCore` 三支柱实时稀疏体素统一 & `DeepSeek` 实机自主导航闭环（`run_12_deepseek`）** | 主控 | `verified_map/{storage,types,evidence,projection,spatial_index}.py`、`backend/{node,map_core_bridge}.py`、`planner_map_bridge.py`、`pct_scan_worker.py`、`long_range_navigator.py`、`agent/adapters/dynanav_live_agent.py`、`scripts/run_dynanav_{deepseek_agent,long_range_nav}.py` | 完成 `async_pack` 单包写入（`465.8 → 132.3 ms/kf`、`640 → 3` 文件）、标量射线+惰性索引、稀疏体素直供 `PCT`/`SCAN`/`LongRangeNavigator`/`DynaNavLiveAgent`，并在 `run_11` 定位并修复 `write_voxel_block` 空域塌缩（`548 → 31,725`）与 `publish_planner_slice` 高频撤销后，于 `run_12_deepseek`（`360s`，`exit 0/0/0`）完成 DeepSeek (`deepseek_official:deepseek-flash`) `24/24` 轮实时视觉+统一地图导航：`0` 重试、`93.06%` KV-cache、真值 **`30.487 m`**、零墙/家具碰撞、`blocks.pack` `162.39 MB`（`blocks/` `0` 散文件）、`107 KF / 9 loops / 18 BA`、ATE `0.2016 m`；报告见 `$PROJECT_DATA_ROOT/embodied-navigation/runs/20261213-isaac-100m-realtime-nav/REPORT.md` |
| `[ ]` | **补跑修复后纯规则百米对照 & 地图派生 2.5D ESDF 软势场 + 地图约束轨迹预测** | 主控 | `planner_map_bridge.py`、`planning/dynamic_clearance.py`、`agent/adapters/dynanav_live_agent.py` | 复用 Card A+B 修复补跑 `run_dynanav_long_range_nav.py` 纯规则 `>=100 m` 对照；在 `VerifiedMapCore` 上派生 2.5D 局部 ESDF 软势场与 CV/CTRA 地图裁剪短期预测并接入动态行人让行避障 |
| `[ ]` | **优先级摘取：外部 Arena 优胜臂（先过 Astra P1 审查/手术）** | `gpt-6.2-astra` + DSH | `eb46c0e`、`e9617ac`、`4759890` | 先经 Astra P1 审查与手术，再评估摘取 `eb46c0e`（开放词汇增强）、`e9617ac`（145 物体 RMSE `0.1085 m`）与 `4759890`（`static_recovery_rate 0.8003`） |
| `[ ]` | 本体联合 EKF 在线接线与公平对照 | 主控 + Codex | `localization_mapping/proprio_observer/` | 冻结 6D/9D/12D-OU 与松耦合对照；在线接入 FAST-LIVO2/Isaac，报告轨迹、盲区、协方差与延迟 |
| `[ ]` | 离线重建资产质量与 Isaac USD 导入验收 | 主控 + DSH | `semantic_mapping/offline_recon_assets/` | 保持离线旁路；已验证 HM3D `00801` 133 实体与 COLMAP 4,000 点导出，补齐 Chamfer/watertight IoU 与 Isaac USD 导入验收 |
| `[~]` | 未决记忆备份回收与已并入本地分支清理 | 用户 | `backup/b1-b3-b4-overaudited-20261205 @ 36b83ef` + 30 merged refs | **2026-12-12 到期**：对 `backup` 转 tag/回收；核清后由用户撤除 `git branch --merged main`（排除 `main`）共 **30** 条已入本地 `main @ 20019d7` 的指针及对应闲置 worktree |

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
| 固定集成基线 | `main @ 20019d7`（已含原 `feat/unified-main-base` 与 `refactor/orthogonal-core-and-perf @ 20019d7`；Py3.9 `540/540`；Py3.12 `compileall` exit 0、`guards 5/5`、`unit 1,437/1,447` 7 skip + 3 缺 `torch` 错、`reg 57/60` 3 skip；PyTorch 2.7 `28/29` 1 skip；详表见[测试入口](../../tests/README.md)） |
| 联合集成分支（`merge-base = 20019d7`） | `exp/verified-map-integration @ 4fe5ae7`（已无冲突合并 `2893b73` + `9a4b8e3` + `1624f95` + `2a54997` + `0fb6ba0`，并包含 `ffbb044` 与 `4fe5ae7` 联调修复：Py3.12 守卫 `5/5`、回归 `91/94`、单元 `1,613/1,623`、ROS 2 SCAN 正常/紧急 PASS、5-bag 30.5× 提速，尚未并入 `main`） |
| 统一表面观测（Stage 0/1 与第二阶段入口） | Stage 0：`refactor/slam-frontend-and-surface-core @ 3f4555a`（父提交 `5e841c5`，`main` merge-base `20019d7`，`gpt-6.3-astra` `APPROVE`）；Stage 1：`exp/unified-surface-observation` 工作树基于 `3f4555a`（HEAD=`3f4555a`，整改改动待提交，无新 commit SHA）。第 4 轮复核 Wave 3 归档，同输入 ATE（LIO / VIO，mm）为 Stage 0 `142.270 / 143.432`、`hook=0` `142.302 / 143.544`、`hook=1` `142.325 / 143.600`。默认四臂 `E_prediction_joint` 为在线 `2.0841 / 2.3568`、参考 `6.2717 / 6.6404`，`persistent_surface_id_pct=100.0%`。第二阶段四分支待巡检与干净提交后创建。详见 [REPORT.md](../../experiments/unified-surface-observation/REPORT.md) |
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
