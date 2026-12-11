# 全栈外部论文标杆与内部基线总表（BASELINES）

> 2026-12-11。固定集成基线为 `main @ 03189e4`。待审候选 `refactor/orthogonal-core-and-perf @ 2e44f0b` 从 `feat/soft-confirmation-stop-gate @ 774eb76` 继续开发。
>
> 本文件作为 `main` 的常驻一等公民文档，统一维护 **2025–2026 外部顶会/预印本标杆** 与 **我方 L1–L7 内部最新实测水位**，并显式标出所有**评测口径差异与禁混比红线**。早期专题调研与 ADR 设计文档（`docs/plan/research/`、`docs/plan/adr/0001–0006`）均已随本轮合龙并入统一底座。

---

## 2026-12-11 两轮 EGL 对照

两轮均配置 `workers=32, scenes=4, --max-llm-concurrency 24`，跑在真实 Habitat EGL 开发子集，GOAT 每臂 3 栋、6 集、45 个子任务，OVON 每臂 5 栋、20 集。四相机 360° 环视配合特权 NavMesh 跟随，`comparable_to_unprivileged_leaderboard=false`。

第一轮 `536b12d` 使用四阶段重构后的软门，6 臂，18,966 秒，退出码 0、崩溃 0。各对应臂相对 12-10（`24 workers / 3 scenes`）观测到 GOAT 每轮工具耗时分别为 `r09_gate` 9.93 → 2.98 秒（-70.0%）、`r18_gate` 9.52 → 3.15 秒（-66.9%）、`r18_nogate` 10.45 → 3.78 秒（-63.8%）、`no_carryover` 5.08 → 2.82 秒（-44.4%），四臂降幅区间为 **44.4%–70.0%**（重构的独立净贡献留待同配置对照）。6,000 字符载荷截断导致 23 次确认令牌丢失，`unbound_target_instance` 在 `00877/ep5` 引发级联失败，六臂合计观测 210 个超时空轮。随后 `5a2426f`、`721dde9` 修正载荷和拒绝策略，`2e44f0b` 按用户裁决移除导航停前门禁。

第二轮 `2e44f0b` 使用纯提醒，4 臂，耗时 16,506 秒，退出码 0，崩溃、传输终止与停前拒绝均为 0。129 次 `finish_task` 全部放行，**486 份工具回执共送达 559 条前置提醒**，观测 18 个空轮（两轮同时改变了代码、结束策略、实验臂组成与外部负载条件）。`r18` 有 1 个子任务以 `zero_motion_deadlock` 结束。

| 实验臂 | 子任务 | 0.25 米 SR / SPL / OSR | 1.0 米 SR / SPL / OSR | 轮次 / 提示 token | 每轮工具 / LLM 秒数 | KV 命中 / 空轮 |
| --- | ---: | --- | --- | --- | --- | --- |
| `goat__advisory_tree_graph_r09` | 45/45 | 60.00% / 0.2879 / 84.4% | 82.22% / 0.3517 / 84.4% | 464 / 69.33M | 3.92 / 62.23 | 90.3% / 10 |
| `goat__advisory_tree_graph_r18` | 45/45 | 46.67% / 0.2241 / 77.8% | 77.78% / 0.4012 / 82.2% | 590 / 86.80M | 3.52 / 59.82 | 90.4% / 2 |
| `ovon__advisory_r09__legacy` | 20/20 | 50.00% / 0.2209 / 65.0% | 60.00% / 0.2781 / 65.0% | 294 / 12.47M | 6.52 / 63.24 | 87.0% / 3 |
| `ovon__advisory_r09__tree_graph` | 20/20 | 50.00% / 0.2685 / 60.0% | 55.00% / 0.2982 / 60.0% | 239 / 7.61M | 6.63 / 56.39 | 84.3% / 3 |

1.8 米 SR / SPL 在 GOAT `r09` 为 84.44% / 0.3520，在 OVON `legacy` 为 65.00% / 0.3149。GOAT 分模态成功率按 0.25 / 1.0 米排列，`r09` 的描述、图像、物体题分别为 43%/64%、59%/88%、79%/93%，`r18` 分别为 29%/57%、47%/88%、64%/86%。两臂备路占比分别为 13.6%、9.8%。

相对 12-10，GOAT `r09` 从 652 轮、101.18M 提示 token 降至 464 轮、69.33M（降 28.8%、31.5%）。两臂每轮工具耗时分别降 60.5%、63.0%。OVON 树图臂提示 token 从 14.63M 降至 7.61M（降 48.0%），0.25 米 SPL 达该臂历次对照最高的 0.2685。

GOAT 两臂的 `vp@0.25m` 成功率从 12-10 软门的 68.89% / 75.56% 降至纯提醒的 60.00% / 46.67%。在 1.0 米成功而在 0.25 米失败的子任务各有 10 / 14 条，其中曾进入 0.25 米的有 10 / 12 条，最终停在 0.267–0.466 米。纯提醒下，`r09` 在两个半径的成功率、0.25 米 SPL、轮次与提示 token 上占优，1.0 米 SPL 则是 `r18` 较高（0.4012 对 0.3517）。

> `advisory` 仅限 Habitat 导航结束钩子（`AdvisoryFinishHook` / `ObjectNavFinishVerifier`）恒返回 `allowed=True`（零 GT `semantic_sensor` 读取）；同文件 `ReportFinishVerifier` 仍保留报告摘要校验，4D 动态防碰撞门 `loop_clearance_gate.py` 完整保留。
>
> 优先用 12-04/05 真实 bag 基准回归拆分后的 `FactorGraph`，分别比较同输入的在线轨迹和最终优化结果，再推进通用 2.5D/布局与房间拓扑空间理解升级。拆分后尚未复跑真包。V4 新启动器的 Isaac GUI 端到端冒烟、`Dynamic01` 独立外参标定与 Isaac 动态闭环、本体 EKF 在线接线、4D 行人及物体搬移物理闭环均待验证。非特权执行器扩样与跨未见建筑评测亦待按去重建筑数、集数及子任务数分别核验。

原始收据在 `$PROJECT_DATA_ROOT/embodied-navigation/runs/` 下的 `20261211-post-4wave-soft32/`、`20261211-advisory-no-gate-4arm/`。每轮的 `pipeline_*_done.json` 记录 SHA 和退出码，`ablation_scorecard.md` 列各臂得分，`arms/*/episodes/` 可逐题核对最终与最近测地距离。

## 1. 基线对照硬原则

1. **控制变量**：全栈 7 层锁定内部基线；优化任意单层时，其余 6 层严格固定版本、配置与冻结输入清单。
2. **口径先于分数**：所有外部论文数字必须同时标注 **arXiv/会议年份、数据集与样本量、相机视野、执行器是否特权、官方成功阈值**；口径不一致的数据**严禁放进同一张优劣排名表**，仅允许标注为“水位参考”。
3. **证据分层**：严格区分 **物理/仿真闭环实测**、**同输入离线重算** 与 **小样本抽样诊断**；禁止用离线终图 ATE 推算末端 `±10 mm` 停靠合格率，禁止把带 `privileged_navmesh_follower` 的抽样分数直接写进无特权官方榜单。

---

## 2. 本机硬件与算力红线

- **本地主机**：单卡 `RTX 5070 Ti`（`16 GB VRAM`，空载可用约 `14.3 GB`）+ `62 GB RAM`。
  - **离线串行**（不开 Isaac Sim）：可串行复用显存（视觉分割/嵌入 `3–5 GB` → 2DGS/TSDF `4–8 GB` → 离线补全 `6–8 GB`）。
  - **在线并发**（同时开 Isaac Sim 6.0 RTX）：仿真占 `6–10 GB`，剩余 `4–8 GB` 仅够轻量在线分割、检索与局部配准；重型 3D 生成必须异步离线。
- **数据根**：所有原始录包、点云、逐集 JSON、重放束统一放在 `$PROJECT_DATA_ROOT/embodied-navigation/runs/`，仓库内仅留实验定义与不超过 `300` 行的 `REPORT.md`。

---

## 3. 外部标杆论文 vs 我方最新实测总览（截至 2026-12-11）

### 3.1 Agent 决策、工具与开放词汇导航（L7 — GOAT-Bench / HM3D-OVON / ObjectNav）

#### A. GOAT-Bench（`HM3D val_unseen`，官方主口径 `vp_geo_0_25m`，全量 `360 eps / 2,669 subtasks`）

| 方法 / 来源 | 类型与年份 | 数据集与样本 | 视野 / 执行器 | 官方 SR (`0.25 m`) | 官方 SPL (`0.25 m`) | 核心特征与对标结论 |
|---|---|---|---|---:|---:|---|
| **Modular GOAT** | GOAT-Bench 原论文基线 | `val_unseen` 全量 | 单前视 / 无特权离散 | `24.9%` | `17.2%` | 传统 2D 模块化基线 |
| **SenseAct-NN Skill Chain** | GOAT-Bench RL 基线 | `val_unseen` 全量 | 单前视 / 无特权离散 | `29.5%` | `11.3%` | 端到端 RL + 隐式记忆 |
| **3D-Mem** | CVPR 2025 (`arXiv:2411.17735`) | `val_unseen`（全量/子集口径略有差异） | 单前视 / 无特权 | `37.1%–42.6%` | `20.3%–22.8%` | 关键帧快照 + 前沿快照喂给 VLM |
| **MTU3D** | ICCV 2025 | `val_unseen` | 单前视 / 无特权 | `47.2%` | `27.7%` | 在线 3D 查询表征 + 主动感知 |
| **UniGoal** | CVPR 2025 | `val_unseen` | 单前视 / 无特权 | `54.5%` | `25.1%` | 统一多模态场景图零样本导航 |
| **CGFM-Nav** | 2026-08 (`arXiv:2608.29114`) | `val_unseen` 36 ep / 278 子任务 | 场景图 + 零样本 | `63.0%` | `39.6%` | **我方 GOAT 直接对标标杆** |
| *我方 `tree_graph__surround4`*<br>（`a1f888e`，EGL） | *层次树图记忆 + VLM*（**水位参考，不可直接入榜**） | *6 ep / 45 子任务抽样* | ***4 相机 360° + 特权 NavMesh*** | *`66.7%`* | *`50.4%`* | `image 82.4% / object 71.4%` 极强，但 **`description` 仅 `42.9%`** |
| *我方 `tree_graph__front`*<br>（`3a14185` 已入统一底座，EGL） | *M1–M4 检索修复 + 树图*（**水位参考**） | *6 ep / 45 子任务抽样* | ***单前视 90° + 特权 NavMesh*** | *`64.4%`* | *`36.3%`* | 相对 `a1f888e` `front`（`55.6% / 25.6%`）大涨 **`+8.9 pp` / `+41.5% SPL`**，`description` 翻倍 **`33.3% → 66.7%`** |
| *我方 `tree_graph__surround4`*<br>（`3a14185` 已入统一底座，`ds41` 纯 GPU EGL） | *M1–M4 修复 + 树图（过夜 10 臂基线）*（**水位参考**） | *6 ep / 45 子任务抽样* | ***4 相机 360° + 特权 NavMesh*** | *`68.89%`* | *`38.82%`* | **`vp@1.0m 91.11%`**、`false_stops=4`（已并入统一底座） |
| *我方 `step-5 surround4`*<br>（`ed5196c` 已入统一底座，`step-5` 纯 GPU EGL） | *M1–M4 + `step-5`（过夜 10 臂实测）*（**水位参考**） | *6 ep / 45 子任务抽样* | ***4 相机 360° + 特权 NavMesh*** | *`48.89%`* | *`34.20%`* | 同条件纯 GPU EGL 耗时 `7h31m`、路径 `501.7m`、`description 28.6%`，**明显落后 `ds41`**（早先 `Mesa` 抽样为 `62.2% / 45.4%`） |
| *我方 `arena/memory-retrieval-openvocab`*<br>（`eb46c0e` **外部候选**，`ds41` 纯 GPU EGL） | *记忆检索与开放词汇增强*（**水位参考，待 Astra P1 审查**） | *6 ep / 45 子任务抽样* | ***4 相机 360° + 特权 NavMesh*** | ***`73.33%`*** (`33/45`) | ***`45.65%`*** | **2026-12-08 新纪录**：`OSR 82.22%`（`object 85.7%`、`description 57.1%`、`image 76.5%`）；**头号优先摘取**（需先过 Astra P1 审查） |
| *我方 `arena/agent-reachability-feedback` / `tool-result-budget`*<br>（`830aac1` / `6bd2dc7` **外部候选**，纯 GPU EGL） | *可达性反馈 / 工具预算消融*（**水位参考**） | *6 ep / 45 子任务抽样* | ***4 相机 360° + 特权 NavMesh*** | *`51.11%` / `57.78%`* | — | 真实 EGL 实证了 Astra P1 警告：虽路径更短但 `0.25m` SR 明显回落；**需先做 Astra P1 手术** |
| *我方 `bounded_gate2` 硬停门基线*<br>（`main @ 03189e4`，`12-08` 20 路纯 GPU EGL） | *无限/有限停门（修复前，双网关同模）*（**水位参考**） | *6 ep / 45 子任务抽样* | ***4 相机 360° + 特权 NavMesh*** | *`68.89%`* | *`42.13%`* | `vp@1.0m 80.00%`、`OSR 84.4%`、`TE=3` |
| *我方 `strict` 硬凭据门（`dcbb2c6`，`12-10` 32 路 EGL）*<br>`goat__v2_tree_graph_r18` / `bounded_gate2_r18` / `no_carryover` | *9 轮 Astra 严苛硬凭据门反例*（**水位参考**） | *6 ep / 45 子任务抽样* | ***4 相机 360° + 特权 NavMesh*** | *`22.22%` / `20.00%` / `44.44%`* | *`7.47%` / `8.48%` / `19.68%`* | `OSR` 仍达 **`80.0%` / `73.3%` / `73.3%`**，`image` SR 跌至 `6%–12%`、`150–175M` tokens，实证硬凭据门对真实参考图/描述过杀 |
| *我方 `soft_confirm` 多观测软门禁（12-10 历史快照，`8310573`，已于 `2e44f0b` 退场）*<br>`goat__soft_tree_graph_r18_gate` / `r09_gate` / `r18_nogate` / `no_carryover` | *多观测证据包 + 二次确认软门禁（12-10 最高分快照；Astra 判 `BLOCK`，已于 12-11 `2e44f0b` 移除）* | *3 栋 6 ep / 45 子任务抽样* | ***4 相机 360° + 特权 NavMesh*** | *`75.56%` (`34/45`) / `68.89%` / `55.56%` / `53.33%`* | *`42.55%` / `31.84%` / `31.60%` / `15.11%`* | `vp@1.0m 91.11%` / `OSR 86.7%`、`TE=0`；`r18_nogate` 实测仍走 `soft_confirm` 且 `8310573` 含 P1-1..P1-5，已随 `2e44f0b` 停前门禁彻底退场 |
| ***我方 `advisory` 纯提醒无门禁基线（`2e44f0b`，12-11 现行候选）***<br>`goat__advisory_tree_graph_r09` / `r18` | ***Wave 0–3 + 纯提醒 `advisories.py` + `AdvisoryFinishHook`***（**现行水位参考，不可直接入榜**） | *3 栋 6 ep / 45 子任务抽样* | ***4 相机 360° + 特权 NavMesh*** | **`60.00%` / `46.67%`** | **`28.79%` / `22.41%`** | **`vp@1.0m 82.22% / 77.78%`（SPL `0.3517 / 0.4012`）**、`TE=0`、`pre_stop_gate_rejects=0`；`r09` 胜在 SR、`0.25m SPL`、turns (`464`) 与 tokens (`69.33M`)，`r18` 胜在 `1.0m SPL` |

#### B. HM3D-OVON（`val_unseen`，官方主口径 `vp_geo_1_0m`）

| 方法 / 来源 | 类型与年份 | 数据集与样本 | 视野 / 执行器 | 官方 SR (`1.0 m`) | 官方 SPL (`1.0 m`) | 严格 `0.25 m` SR / 备注 |
|---|---|---|---|---:|---:|---|
| **VLFM** | ICRA 2024 | `val_unseen` 全量 | 单前视 / 无特权离散 | `~35.2%` | `~19.6%` | VLM 语义价值图 + 前沿经典基线 |
| **DAgRL / DAgRL+OD** | OVON 原论文学习基线 | `val_unseen` 全量 | 单前视 / 无特权 | `~37.1%` | `~19.8%` | 模仿/强化学习基线 |
| **Uni-NaVid** | VLM 导航 | `val_unseen` 全量 | 单前视 / 无特权 | `~39.5%` | `~19.8%` | VLM 端到端导航 |
| **MTU3D** | ICCV 2025 | `val_unseen` 全量 | 单前视 / 无特权 | `~40.8%` | `~12.1%` | 3D 主动感知 |
| **OVSegDT** | 开放词汇分割决策树 | `val_unseen` | 单前视 / 无特权 | `~47.5%` | — | 开放词汇分割 + 决策树 |
| **HarnessVLN** | 2026-09 (`arXiv:2609.15195`) | `HM3D-OVON` / `HM3D-v2` | 模块化状态机 + STOP 核验 | `59.3%` | — | HM3D-v2 ObjectNav 报 `76.0%`；固化“提议→校验→执行→STOP 核验” |
| **SuperNav** | ZJU3DV, 2026-10 (`arXiv:2610.12126`) | **OVON 120 题子集** | **360° 视野 + Geo 执行器** | **`73.33%`** | **`41.05%`** | **`0.25 m` SR `68.33%`**；切学习执行器后 SPL 降为 `14.43%`；**我方 OVON 直接对标标杆** |
| *我方 `tree_graph__surround4`*<br>（`a1f888e`，EGL） | *层次树图记忆 + VLM*（**水位参考**） | *20 eps 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`60.0%`* | *`29.3%`* | **`0.25 m` SR `50.0%` / SPL `22.6%`**；距 `SuperNav` 差 `-13.3 pp`（1m）/ `-18.3 pp`（0.25m） |
| *我方 `tree_graph__surround4`*<br>（`3a14185` 已入统一底座，`ds41` 纯 GPU EGL） | *M1–M4 修复（过夜 10 臂基线）*（**水位参考**） | *20 eps 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`55.0%`* | *`30.42%`* | **`0.25 m` SR `40.0%` / SPL `20.7%`**（同提交 EGL 显著高于 Mesa 的 `30.0% / 10.9%`） |
| *我方 `arena/memory-retrieval-openvocab`*<br>（`eb46c0e` **外部候选**，`ds41` 纯 GPU EGL） | *记忆检索与开放词汇增强*（**水位参考，待 Astra P1 审查**） | *20 eps 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`55.0%`* | *`30.80%`* | 路径 `135.5 m`、耗时 `42m`；叠加 `--stop-radius-m 1.8 → 0.9` 后待重测 |
| *我方 `tree_graph__surround4 + --pre-stop-sensor-gate`*<br>（`3a14185`，EGL） | *叠加 S1 停前门控消融*（**水位参考**） | *20 eps 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`50.0%`* | *`18.8%`* | **`0 m` 秒停清零**，但 83 次拒停拖累效率；待调优拒停阈值 |
| *我方 `step-5 surround4`*<br>（`ed5196c` 已入统一底座，EGL，无思考默认档） | *M1–M4 + `step-5`*（**水位参考**） | *20 eps 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`55.0%`* | *`28.4%`* | **`false_stops=5`、`0 m` 失败为 `0`**；较 `SuperNav`（120 题）仍差 `-18.3 pp`（1m） |
| *我方 `r09 bounded_gate2` 对比链（纯 GPU EGL，`r=0.9m`）*<br>12-08 (`03189e4`) → 12-10 (`dcbb2c6` 32 路) | *停门未修崩盘 → 9 轮契约修复恢复*（**水位参考**） | *20 eps 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`30.0%` → **`50.0%`*** | *`7.08%` → **`21.96%`*** | `0.25m` `10.0% → 40.0%`（SPL `0.0155 → 0.1516`），Token `152.31M → 35.67M`（`-76.6%`） |
| *我方 `soft_confirm` 多观测软门禁（12-10 历史快照，`8310573`，已于 `2e44f0b` 退场）*<br>`ovon__soft_r09__legacy_gate` / `tree_graph_gate` | *`r=0.9m` 多观测证据包二次确认（12-10 历史快照；Astra 判 `BLOCK`，已于 12-11 `2e44f0b` 移除）* | *5 栋 20 ep 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`65.0%` / `60.0%`* | *`30.02%` / `30.05%`* | `0.25m` SR `50.0% / 45.0%`（SPL `0.2593 / 0.2412`）、`TE=0`、Token `9.05M / 14.63M`，已随 `2e44f0b` 退场 |
| ***我方 `advisory` 纯提醒无门禁基线（`2e44f0b`，12-11 现行候选）***<br>`ovon__advisory_r09__legacy` / `tree_graph` | ***`r=0.9m` + Wave 0–3 + 纯提醒无门禁***（**现行水位参考**） | *5 栋 20 ep 抽样* | ***4 相机 360° + 特权 NavMesh*** | **`60.0%` / `55.0%`** | **`27.81%` / `29.82%`** | **`0.25m` SR 均 `50.0%`（SPL `0.2209 / 0.2685`，树图臂历次最高 `0.25m` 指标）**、`TE=0`、Token **`12.47M` / `7.61M`**（树图臂较 12-10 `14.63M` 降 `48.0%`），待按去重未见建筑数、集数（目标对标 `SuperNav` 120 集）与子任务数分别扩样并做非特权复测 |

*(注：2026-12-08 过夜 10 臂（`$PROJECT_DATA_ROOT/embodied-navigation/runs/20261208-ablation-5way/`）、2026-12-10 32 路 8 臂（`runs/20261210-tool-contracts-32way/`）及 2026-12-10 24 路软门禁 6 臂（`runs/20261210-soft-confirm-24way/`）全部 `rc=0` 落盘；早先 `formal_v2_precise` 8 臂汇总位于 `runs/20261205-b1-b3-b4-ablation/formal_v2_precise/all_8_arms_summary.json`。同期关注论文另含 `ASENA` (`arXiv:2609.39207`)、`AgenticNav` (`arXiv:2606.10577`)、`EvoNav` (`arXiv:2611.22321`)、`NaVILA`、`TIC-VLA`。)*

---

### 3.2 空间记忆、4D 场景图与离线重建（L4，均已并入统一底座，Arena 摘取单列）

| 外部标杆 | 年份 / 来源 | 核心机制与评测焦点 | 我方对应实现与状态 | 核心验收指标与差距 |
|---|---|---|---|---|
| **SuperMap** | RSS 2026 (`arXiv:2608.22896`, `superxslam/SuperMap`) | 高频几何 SLAM + 异步开放词汇感知 + 3D 实例重激活与存在/标签置信度更新的**活体 4D 场景图** | 原 `feat/4d-memory-and-embodied-loop @ d334324` **已并入统一底座**（`FourDMemoryBridge`、`FourDObjectTracker`、`LoopClearanceGate`、`EventDrivenTaskArbiter`、`FourDEmbodiedLoop`） | 已过离线 smoke 与 CPU 单测；**尚缺真实动态行人/目标搬移的 Isaac 联机物理闭环**与动态重访存在率指标 |
| **Hydra++** | IROS 2026 | 层次化 3D 动态场景图 | 原 `a1f888e` + `3a14185` **已并入统一底座**（`HybridSceneStore` + `TreeGraphRetriever` + M1–M4 修复 + `49b0f5b` 校验修复） | 已入库 CPU/EGL 验证；外部候选 `arena/memory-retrieval-openvocab @ eb46c0e` 将 GOAT EGL 推至 **`73.33% / SPL 0.4565`**，待 Astra P1 审查后摘取 |
| **3D-Mem** / **MTU3D** | CVPR / ICCV 2025 | 关键帧代表图快照 / 在线 3D 视觉查询 | `3a14185` 检索与停前门控修复**已并入统一底座** | `front` `description` 翻倍至 `66.7%`（`64.4%`）；`surround4` `ds41` EGL 达 `68.89%`（`vp@1.0m 91.11%`） |
| **2DGS + TSDF / GS-2M** | 2025–2026 | 离线物体几何补全与材质重打光 | 原 `exp/recon-3d-mesh-assets @ 4febc3d` **已并入统一底座**（`offline_recon_assets/`：Hunyuan3D 补全 + 7-DoF 对齐 + Chamfer/IoU + COLMAP/PBR） | **保持离线旁路**；外部 Arena `arena/mesh-anchor-reprojection @ e9617ac` 实测 145 物体 RMSE **`0.6057 → 0.1085 m`**（`>0.5m` **`68 → 0`**），待 Astra P1 手术后摘取 |

---

### 3.3 SLAM 定位建图与动态/本体增强（L2 / L3 / L6，均已并入统一底座）

以下为已并入统一底座的 `exp/slam-baselines-benchmark @ 2b3718f` **同输入多算法统一横评**（Umeyama SE(3) ATE，单位 `mm`；**严格区分 Causal Online 与 Global Final**）：

| 数据集 | 场景特性 | Causal Online 最强外部基线 | Global Final 最强外部基线 | 我方当前实测水位 | 核心差距与学术红线 |
|---|---|---|---|---|---|
| **`Isaac_TwoFloor_Explore`**（`174.12 m / 1805 s`）<br>& **V4 长轨实测** | 两层大厅 + 楼梯 + 窄走廊 | `glim_odom` **`47.6 mm`**（Z `26.4`）<br>`fast_lio2` `79.7 mm`<br>`ig_lio` `118.7 mm` | `glim_global` **`47.2 mm`**（重访 RMSE `33.7`） | 旧 `dynanav_backend_online` `87.2 mm`；**V4 Planar BA + C++ 加速**（`46b52a9` **已并入统一底座**）在 Isaac `343.72 m / 2,460 KF` 实测达 Online **`2.68 cm`** / Final **`2.02 cm`**（Astra `AUDIT_GO`） | 同序列 `174 m` 在线与新启动器壳尚余 **1 次端到端 Isaac GUI 冒烟**；非同输入长轨指标不直接混表排名 |
| **`M3DGR_Dynamic01`**（`72.22 m`） | 室内强动态行人 | `ig_lio` **`142.4 mm`**<br>`glim_odom` `184.7 mm`<br>`fast_lio2` `384.6 mm` | `glim_global` **`160.2 mm`** | 原 `5555d55`（**已并入统一底座**）：仅因果动态滤除臂 Final UME **`174.1 mm`**（距 `glim_global 160.2 mm` 仅差 `8.7%`）；完整三层 Final **`301.5 mm`** | **红线**：`Dynamic01` 约 `178°` 外参当前来自测试段极分解，**发表前必须由独立标定段冻结标定并复跑**；外部 `arena/slam-dynamic-reactivation @ 4759890` 实测 `static_recovery_rate 0.0569 → 0.8003`、`false_clear_rate 0.0000`（待 Astra P1 手术后摘取）；`4ca4aae` 保持 `EXPERIMENTAL-HOLD` |
| **`M3DGR_Dynamic03`**（`223.84 m`） | 室外动态广场车流（纯位置 RTK GT，无姿态） | `ig_lio` **`169.1 mm`**<br>`kiss_icp` `200.1 mm`<br>`glim_odom` `387.0 mm` | `glim_global` **`190.9 mm`** | 动态 3 层 Final **`1560.8 mm`**（较纯前端 `4616.7 mm` ↓66.2%） | **红线**：GT 四元数恒为单位占位，1m/5m 仅为**世界系位置增量误差**，姿态类指标标 `N/A`；`OpenVINS` 在 Isaac 出现 127 m 尺度发散已标 `diverged` |
| **室外斜坡 `R3LIVE`**（`hku_campus_02` / `park_00` / `park_01`） | 209–350 m 室外坡道 | — | 外部参考：`Voxel-SLAM` / `HBA` / `MAD-BA` | V4 室外预设（`46b52a9` 已入底座）：`campus_02` `52.9 mm`、`park_01` Z `1.2 mm` | 室内平地先验须显式切换室外预设；长远需统一重力/支撑面解耦 BA |
| **末端 `±10 mm` 工业停靠** | 产线工位复现性 | 最强外部基线重访 RMSE 仍为 `29.4–115.8 mm`（P95 `52.9–325.2 mm`） | — | 尚未做工位实测台架 | **红线**：全局轨迹 ATE / 重访 RMSE **不可换算**为卷尺停靠合格率；`±10 mm` 必须脱离全局建图，切工位固定物理基准局部精定位并独立实测 |

*(本体 6D/9D/12D-OU 联合 EKF `proprio_observer/` 已自 `b494469` 并入统一底座，对标纯 IMU 预积分 / FK / `AirIO` / `Legolas`，待与 FAST-LIVO2 / Isaac 联机验收；L2 几何动态滤除外部参考 `DUFOMap` / `Dynablox`。)*

---

## 4. 评测口径差异与禁止混比红线清单

| 维度 | 常见陷阱 | 仓库强制红线 |
|---|---|---|
| **Habitat 执行器** | 直接把 `privileged_navmesh_follower` 分数与无特权榜单（`UniGoal / MTU3D / VLFM`）横向对比 | 所有产物与报告必须输出 `academic_protocol.comparable_to_unprivileged_leaderboard = false`；真正打榜前必须切换非特权局部规划 + 离散动作 |
| **Habitat 视野与入库** | `surround4` + `strict_match=True` 同时改了 VLM 视野与四向记忆入库 | 未跑 2×2 解耦（`front/mosaic2x2` vs `surround4/mosaic2x2`）前，仅报告“端到端 4 视角系统增益”，不宣称为“纯记忆入库增益” |
| **Habitat 内部诊断门** | 用 `dual_gate_1_8m`（`surface_points_mem=()` 退回物体重心距）替代官方 `vp_geo` 排序 | 必须标注 `diagnostic_only=true` 与 `surface_distance_source=center_fallback`；严禁据其反驳官方 SR |
| **Habitat 提示停靠半径错配** | 启动脚本给 OVON（官方 `1.0 m`）传入 `--stop-radius-m 1.8`，直接诱导 VLM 在 `1.5–1.7 m` 喊停（`00824:ep_3199` 实证）且令多题停在 `0.29–0.39 m` 擦出 `0.25 m` 线 | **强制待修 P0**：OVON 下轮必须改为 `--stop-radius-m 0.9`（并在 CLI/profile 侧按 `parity_profile` 自动约束上限，禁止把 `1.8 m` 误透传进 VLM 停靠提示词） |
| **SLAM 轨迹类型与外参** | 把 `glim_global` / 离线 BA Final 与因果 Online 混表；用测试 GT 拟合外参 | Online 与 Final 严格分表、组内排名；`Dynamic01` 外参未独立标定复跑前不得作为发表主结论 |
| **样本量与渲染器** | 把 6/20 题抽样写成全量 `val_unseen`；忽略软件渲染差异 | 报告必须显式列出场景数、episode 数、子任务数及渲染器（EGL vs Mesa `llvmpipe`） |

---

## 5. 12-10 历史计划（已由 `2e44f0b` 退场替代；现行优先队列与实测见页首）

> **退场说明**：本节保留 `2026-12-10` 的原始规划记录；其中“先修 `soft_confirmation.py` / `runner.py` / `verifiers.py` P1-1..P1-5”已随 `2026-12-11` `refactor/orthogonal-core-and-perf @ 2e44f0b` 彻底退役停前门禁而不再执行。当前重心已切回真实 SLAM 基准回归 + 通用 2.5D/布局与房间拓扑空间理解升级。

1. **OVON 对标 `SuperNav`（当前开发抽样 `60.0%–65.0% / 0.30`，待修 P1 并扩样与去特权）**：
   - `--stop-radius-m 0.9`、`soft_confirm` 与工具契约将 5 栋 20 集同题抽样从 `30.0% / 0.0708` 升至 **`60.0%–65.0% SR / 0.3002–0.3005 SPL`**（`TE=0`，Token `9.05M / 14.63M` 较 12-08 `152.31M` 降 `90.4%–94.1%`，较 12-10 `35.67M` 降 `59.0%–74.6%`）；在短单目标 20 集上 `legacy_gate`（65%）仍略高过 `tree_graph_gate`（60%）；
   - **`gpt-6.2-astra` 已判 `8310573` 为 `BLOCK`**：下一步必须先修 `soft_confirmation.py` / `runner.py` / `verifiers.py` 的 **P1-1..P1-5** 并重跑受影响臂，通过 Astra 复审后，再用 **24 路 3 共享场景** 扩至与 `SuperNav` 同口径的 `120` 题**全新未见建筑**清单并实测非特权执行器掉点（注：此处 `120` 指 OVON 集数，后续扩样须分别统计去重未见建筑数、集数与子任务数）。
2. **GOAT 对标 `CGFM-Nav`（当前开发抽样 `75.56% / 0.4255`，须纠偏 `r18_nogate` 并修 P1）**：
   - `goat__soft_tree_graph_r18_gate @ 8310573` 在 3 栋 6 ep / 45 子任务开发集取得 `vp@0.25m` **`75.56%` (`34/45`) / `SPL 0.4255`**（`vp@1.0m 91.11%`），相比同轮 `r18_nogate`（`25/45 = 55.56%`）高 `+20.00 pp`，相比 `no_carryover`（`24/45 = 53.33%`）高 **`+22.22 pp`**；
   - **必须诚实撤回旧“软门 vs 无门贡献 +20.00 pp”归因并守住红线**：实查轨迹确认 `r18_nogate` 仍处于 `stop_gate_mode="soft_confirm"` 且触发 `42` 次 `modality_visual_check`（仅关闭了 `pre_stop_sensor_gate` 表面检测检查），加之 `8310573` 存在 `confirm=true` 无令牌绕过与 `object_id=None` 死结等 5 项 P1 缺陷；当前数字仅保留为 `8310573` 开发集历史实测（`3 栋 / 6 ep / 45 子任务`、`360°` + `privileged_navmesh_follower`），**不可合并进 `main` 也不可宣称超越 `CGFM-Nav` (`63.0%`)**。须先修毕 P1-1..P1-5 重测，再扩跑 `36 ep` 未见建筑与非特权对照。
3. **4D 记忆对标 `SuperMap` & SLAM 对标 `GLIM / IG-LIO`**：
   - 完成 V4 新启动器壳 **1 次完整端到端 Isaac GUI 冒烟**；
   - 完成 `Dynamic01` 独立外参标定复跑，并在 Astra P1 手术后摘取 `arena/mesh-anchor-reprojection @ e9617ac`（RMSE `0.6057 → 0.1085 m`）与 `arena/slam-dynamic-reactivation @ 4759890`（`static_recovery_rate 0.0569 → 0.8003`）；
   - 跑通 4D 活体场景图与具身闭环的真实动态行人/物体搬移 Isaac 物理闭环，补齐 4D 重访存在率指标。
