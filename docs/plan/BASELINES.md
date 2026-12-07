# 全栈外部论文标杆与内部基线总表（BASELINES）

> 盘点日期：`2026-12-07` · 固定集成基线：`main @ 16864a6`（代码底座锚点 `2144e5f`） · 相关入口：[README.md](../../README.md) · [AGENTS.md](../../AGENTS.md) · [ROADMAP.md](ROADMAP.md) · [TASKS.md](TASKS.md)
>
> 本文件作为 `main` 的常驻一等公民文档，统一维护 **2025–2026 外部顶会/预印本标杆** 与 **我方 L1–L7 内部最新实测水位**，并显式标出所有**评测口径差异与禁混比红线**。更早期的专题查重与 Trade-Off 草稿目前仍留在活跃分支 `feat/b1-b3-b4-memory-integration`（`docs/plan/research/`、`docs/plan/adr/0005-*`）。

---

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

## 3. 外部标杆论文 vs 我方最新实测总览（2026-12-07）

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
| *我方 `tree_graph__surround4`*<br>（`feat/b1-b3-b4-memory-integration @ a1f888e`，EGL） | *层次树图记忆 + VLM*（**水位参考，不可直接入榜**） | *6 ep / 45 子任务抽样* | ***4 相机 360° + 特权 NavMesh*** | *`66.7%`* | *`50.4%`* | `image 82.4% / object 71.4%` 极强，但 **`description` 仅 `42.9%`**；需扩到同 36 ep 并去特权 |
| *我方 `tree_graph__front`*<br>（`feat/b1-b3-b4-memory-integration @ a1f888e`，EGL） | *同上*（**水位参考**） | *6 ep / 45 子任务抽样* | ***单前视 90° + 特权 NavMesh*** | *`55.6%`* | *`25.6%`* | 相对 `legacy__front` (`53.3% / 35.8%`) SPL 掉点：87% 来自链式 0 位移边界级联 + `types.py` 整词匹配回退 `53.4%` |
| *我方 `tree_graph__front`*<br>（`fix/memory-retrieval-and-stop-gate @ 3a14185`，EGL） | *M1–M4 检索修复 + 树图*（**水位参考，不可直接入榜**） | *6 ep / 45 子任务抽样* | ***单前视 90° + 特权 NavMesh*** | *`64.4%`* | *`36.3%`* | 相对 `a1f888e`（`55.6% / 25.6%`）大涨 **`+8.9 pp` / `+41.5% SPL`**，`description` 翻倍 **`33.3% → 66.7%`**，误停 **`18 → 8`** |
| *我方 `step-5 surround4`*<br>（`exp/step5-habitat-nav @ ed5196c`，Mesa，无思考默认档） | *M1–M4 + `step-5`*（**水位参考，Mesa 渲染**） | *6 ep / 45 子任务抽样* | ***4 相机 360° + 特权 NavMesh*** | *`62.2%`* | *`45.4%`* | `description 66.7%`、`object 73.3% / SPL 57.9%`、`image 50.0%`；待补同条件 NVIDIA EGL 对照并扩样去特权 |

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
| *我方 `tree_graph__surround4`*<br>（`a1f888e`，EGL） | *层次树图记忆 + VLM*（**水位参考**） | *20 eps 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`60.0%`* | *`29.3%`* | **`0.25 m` SR `50.0%` / SPL `22.6%`**（翻倍于 `legacy__surround4` `25.0%`）；距 `SuperNav` 差 `-13.3 pp`（1m）/ `-18.3 pp`（0.25m） |
| *我方 `legacy__surround4`*<br>（`a1f888e`，EGL） | *传统单层记忆*（**水位参考**） | *20 eps 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`55.0%`* | *`28.7%`* | `0.25 m` SR `25.0%` / SPL `13.2%` |
| *我方 `legacy__front`* / *`tree_graph__front`*<br>（`a1f888e`，Mesa `llvmpipe`） | *单前视对照*（**水位参考**） | *20 eps 抽样* | ***单前视 90° + 特权 NavMesh*** | *`55.0%` / `45.0%`* | *`19.9%` / `12.8%`* | `0.25 m` `40.0% / 35.0%`；印证单前视下树图稀疏 + 整词匹配回退（`50.4%–72.9%`）拖累效率 |
| *我方 `tree_graph__surround4`*<br>（`fix/memory-retrieval-and-stop-gate @ 3a14185`，EGL） | *M1–M4 修复（纯 GPU EGL）*（**水位参考**） | *20 eps 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`55.0%`* | *`30.4%`* | **`0.25 m` SR `40.0%` / SPL `20.7%`**（同提交 EGL 显著高于 Mesa 的 `30.0% / 10.9%`） |
| *我方 `tree_graph__surround4 + --pre-stop-sensor-gate`*<br>（`fix/memory-retrieval-and-stop-gate @ 3a14185`，EGL） | *叠加 S1 停前门控消融*（**水位参考**） | *20 eps 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`50.0%`* | *`18.8%`* | **`0 m` 秒停清零**，但 83 次拒停拖累效率；待调优拒停阈值 |
| *我方 `step-5 surround4`*<br>（`exp/step5-habitat-nav @ ed5196c`，EGL，无思考默认档） | *M1–M4 + `step-5`*（**水位参考**） | *20 eps 抽样* | ***4 相机 360° + 特权 NavMesh*** | *`55.0%`* | *`28.4%`* | **`false_stops=5` 全场最低、`0 m` 失败为 `0`**；较 `SuperNav`（120 题）仍差 `-18.3 pp`（1m），待思考档位消融与扩样 |

*(注：本轮 `formal_v2_precise` 8 臂完整原始汇总位于数据卷 `$PROJECT_DATA_ROOT/embodied-navigation/runs/20261205-b1-b3-b4-ablation/formal_v2_precise/all_8_arms_summary.json`，全 8 臂 `0` 传输故障。同期关注论文另含 `ASENA` (`arXiv:2609.39207`)、`AgenticNav` (`arXiv:2606.10577`)、`EvoNav` (`arXiv:2611.22321`)、`NaVILA`、`TIC-VLA`。)*

---

### 3.2 空间记忆、4D 场景图与离线重建（L4）

| 外部标杆 | 年份 / 来源 | 核心机制与评测焦点 | 我方对应分支与现状 | 核心验收指标与差距 |
|---|---|---|---|---|
| **SuperMap** | RSS 2026 (`arXiv:2608.22896`, `superxslam/SuperMap`) | 高频几何 SLAM + 异步开放词汇感知 + 3D 实例重激活与存在/标签置信度更新的**活体 4D 场景图** | `feat/4d-memory-and-embodied-loop @ d334324`（含 `FourDMemoryBridge`、`LoopClearanceGate`、4D 停前校验） | 已过离线 smoke 与 1,123 CPU 单测；**尚缺真实动态行人/目标搬移的 Isaac 联机物理闭环**与动态重访存在率指标 |
| **Hydra++** | IROS 2026 | 层次化 3D 动态场景图 | `feat/b1-b3-b4-memory-integration @ a1f888e`（B3 `HybridSceneStore` + B4 `TreeGraphRetriever`） | B3/B4 与 B7/B8 尚未代码级合龙（`b1 ↔ 4D` 存在 8 个接口冲突文件）；`a1f888e` 开放词汇检索回退率高（OVON `72.9%`），`3a14185` 已修复 M1–M4 检索与 S1 停前门控 |
| **3D-Mem** / **MTU3D** | CVPR / ICCV 2025 | 关键帧代表图快照 / 在线 3D 视觉查询 | `feat/b1-b3-b4-memory-integration @ a1f888e` → `fix/memory-retrieval-and-stop-gate @ 3a14185` | GOAT `image (82.4%)` 受益明显；`a1f888e` 下自由文本 `description` 退化明显（`surround4 42.9%` / `front 33.3%`），`3a14185` 将 `front` `description` 翻倍至 **`66.7%`**（总 SR `64.4%`） |
| **2DGS + TSDF / GS-2M** | 2025–2026 | 离线物体几何补全与材质重打光 | `exp/recon-3d-mesh-assets @ 4febc3d`（Hunyuan3D 补全 + 7-DoF 对齐 + Chamfer/IoU） | 保持离线旁路实验，待对接 Isaac USD 资产导入与遮挡剔除闭环评测 |

---

### 3.3 SLAM 定位建图与动态/本体增强（L2 / L3 / L6）

以下为 `exp/slam-baselines-benchmark @ 2b3718f`（已过学术口径审查与 670 单测）的**同输入多算法统一横评**（Umeyama SE(3) ATE，单位 `mm`；**严格区分 Causal Online 与 Global Final**）：

| 数据集 | 场景特性 | Causal Online 最强外部基线 | Global Final 最强外部基线 | 我方当前实测水位 | 核心差距与学术红线 |
|---|---|---|---|---|---|
| **`Isaac_TwoFloor_Explore`**（`174.12 m / 1805 s`） | 两层大厅 + 楼梯 + 窄走廊 | `glim_odom` **`47.6 mm`**（Z `26.4`）<br>`fast_lio2` `79.7 mm`<br>`ig_lio` `118.7 mm` | `glim_global` **`47.2 mm`**（重访 RMSE `33.7`） | `dynanav_backend_online`（旧 Stage 1 `stabilized`）`87.2 mm`；`fast_livo2_frontend` `419.5 mm` | 静态跨两层 V4 定向 Planar BA 在历史序列 `D4_twofloor`（`284 m`）达 Online `46.0 mm` / Final UME `13.4 mm`（非同一输入序列，仅作历史参考）；`feat/v4-planar-ba-launcher-wiring @ 46b52a9` 已过 ROS2 60-KF smoke 与 D4 离线等价，**待完整 Isaac 在线闭环** |
| **`M3DGR_Dynamic01`**（`72.22 m`） | 室内强动态行人 | `ig_lio` **`142.4 mm`**<br>`glim_odom` `184.7 mm`<br>`fast_lio2` `384.6 mm` | `glim_global` **`160.2 mm`** | B6（`exp/slam-dynamic-and-generalize @ 5555d55`）：仅因果动态滤除臂 Final UME **`174.1 mm`**（距 `glim_global 160.2 mm` 仅差 `8.7%`）；完整三层 Final **`301.5 mm`**（较纯前端 `2457.6 mm` ↓87.7%，但历史几何与约束不一致导致较仅动态滤除恶化） | **红线**：`Dynamic01` 约 `178°` 外参当前来自测试段极分解，**发表前必须由独立标定段冻结标定并复跑**；单扫描前端动态鲁棒性仍落后 `GLIM / IG-LIO` |
| **`M3DGR_Dynamic03`**（`223.84 m`） | 室外动态广场车流（纯位置 RTK GT，无姿态） | `ig_lio` **`169.1 mm`**<br>`kiss_icp` `200.1 mm`<br>`glim_odom` `387.0 mm` | `glim_global` **`190.9 mm`** | B6 动态 3 层 Final **`1560.8 mm`**（较纯前端 `4616.7 mm` ↓66.2%） | **红线**：GT 四元数恒为单位占位，1m/5m 仅为**世界系位置增量误差**（非 SE(3) 机体 RPE），姿态类指标标 `N/A`；`OpenVINS` 在 Isaac 出现 127 m 尺度发散已标 `diverged` |
| **室外斜坡 `R3LIVE`**（`hku_campus_02` / `park_00` / `park_01`） | 209–350 m 室外坡道 | — | 外部参考：`Voxel-SLAM` / `HBA` / `MAD-BA` | V4 室外预设（tag `archive/20261126-slam-v4-oriented-planar-ba-outdoor`）：`campus_02` `52.9 mm`、`park_01` Z `1.2 mm` | 室内平地先验须显式切换室外预设；长远需统一重力/支撑面解耦 BA |
| **末端 `±10 mm` 工业停靠** | 产线工位复现性 | 最强外部基线重访 RMSE 仍为 `29.4–115.8 mm`（P95 `52.9–325.2 mm`） | — | 尚未做工位实测台架 | **红线**：全局轨迹 ATE / 重访 RMSE **不可换算**为卷尺停靠合格率；`±10 mm` 必须脱离全局建图，在工位前 `1–3 m` 切工位固定物理基准局部精定位并独立实测 |

*(本体联合 EKF 在 `exp/proprio-joint-ekf-tight-coupling @ b494469` 独立推进，对标纯 IMU 预积分 / FK / `AirIO` / `Legolas`，待与 B6 / FAST-LIVO2 联机验收；L2 几何动态滤除外部参考 `DUFOMap` / `Dynablox`。)*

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

## 5. 下一阶段“对齐外部标杆”的最小验证清单

1. **OVON 对标 `SuperNav`（缩小 `-13.3 pp / -18.3 pp` 差距）**：
   - **P0 必改（已登记 `TASKS.md`）**：把 OVON 运行半径从 `--stop-radius-m 1.8` 修正为 **`0.9 m`**（代码侧按 `parity_profile` 校验防再复发），并在提示词/停前核验中显式区分 **独立块毯（area rug）vs 满铺地毯地板**、**独立中岛（freestanding island）vs 靠墙橱柜**，以及楼梯口停靠防踏出 NavMesh（实证 7 道全员 0/7 死题中可直救 3–4 题）；
   - `3a14185` 已验证 `--pre-stop-sensor-gate` 可将 `0 m` 秒停清零（但 83 次无限拒停拖累效率至 `50.0% / 18.8%`），`step-5 @ ed5196c`（EGL）已将 `false_stops` 压至 `5` 且 `0 m` 失败为 `0`（`55.0% / 28.4%`）；下一步将拒停改为“触发换视角主动感知 + 有界退出”；
   - 验证有效后扩至与 `SuperNav` 同口径的 `120` 题 360° 冻结清单，并单独测试非特权离散执行器掉点。
2. **GOAT 对标 `CGFM-Nav`（夯实 `68.9%` 纯 EGL 新高并补齐 `description` 与去特权）**：
   - `3a14185` 在纯 GPU EGL 下已将单前视 `front` 推至 `64.4% / 36.3%`（`description` `33.3% → 66.7%`），四视角 `surround4` 推至 **`68.89%`（`vp@1.0m` `91.11%`，`dual@1.8m` `77.78%`）**；`step-5 @ ed5196c` 纯 EGL `surround4` 正在实测；
   - 扩至与 `CGFM-Nav` 同口径的 `36 ep` 冻结清单，并切换非特权局部规划复验。
3. **4D 记忆对标 `SuperMap` & SLAM 对标 `GLIM / IG-LIO`**：
   - 完成 `feat/v4-planar-ba-launcher-wiring @ 46b52a9` 的完整 Isaac 在线闭环；
   - 完成 `Dynamic01` 独立外参标定复跑；评估前端吸纳局部子图 VGICP/GICP 改善动态鲁棒性；
   - 跑通 `feat/4d-memory-and-embodied-loop @ d334324` 的真实动态行人/物体搬移 Isaac 物理闭环，补齐 4D 重访存在率指标。
