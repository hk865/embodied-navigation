# Wave 2C 实验报告：DALIO 退化护栏、子空间止损与定向补全

- 分支：`exp/slam-degeneracy-guard-and-selection`（基于 `feat/slam-midterm-map-bridge @ 2e4e5f9`）
- 评测脚本：[eval_local_degeneracy.py](eval_local_degeneracy.py)（纯标准库流式读取未压缩 ROSBAG V2.0 Livox `CustomMsg` + `scipy.spatial.cKDTree` 局部平面拟合）
- C++17 补丁：`third_party/fast_livo2/patches/0014-degeneracy-subspace-guard.patch`（默认关闭，不原地修改 `fast_livo2_core/`）

## 1. 核心实现摘要

1. **`degeneracy_guard.py`**：
   - `DegeneracyGuardConfig`：白化尺度 `D = diag(1/L0, 1/L0, 1/L0, 1, 1, 1)`（旋转前 3 维、平移后 3 维，`L0=2.0m`），`batch_size=64`、`lambda_early_stop=180.0`、`lambda_degenerate=45.0`、`lambda_recover=65.0`（滞回防抖）。
   - `dalio_incremental_select`：按批累加白化信息阵；`lambda_min(H_selected) >= lambda_early_stop` 时早停省算力；未达标则吃满 100% 全部有效候选点；同步对照 `H_candidate` 精确区分 `is_budget_starved` 与真实几何退化 `is_degenerate`。
   - `project_observable_subspace_update`：良态帧原样直通（零扰动）；退化帧在白化坐标下通过 `P_f = V_f V_f^T` 投影测量信息阵与梯度，先验信息阵保持完整，解算 `dx = -solve(prior_info + H_proj, g_proj)`。
   - `score_and_select_visual_patches`：完整弱方向灵敏度 `s_j = || R_{V,j}^{-1/2} J_{V,j} D U_w ||_F^2`，拒绝低于 `min_patch_quality` 的白墙低质量 Patch（全差允许空集），支持 `spatial_dedup_radius_m` 空间去重与双档预算（`16` / `48`）。
   - `fuse_proprio_velocity_fallback`：仅当激光退化且 `visual_weak_gain < proprio_dual_degeneracy_gain_min` 时，将本体速度先验投影并融合至剩余不可观平移子空间，零扰动覆盖已可观轴。
   - `FineStructureProtector`：用 13 方向半球法向直方图识别占比 `< scarce_normal_ratio_max` 或沿弱轴敏感的门框/拐角/柱体细结构面元，并在进入退化走廊时自动钉住最后一帧良态关键帧，可直接联动 `query_covisible_keyframes(..., pinned_frame_ids=...)`。
2. **C++17 补丁 `0014-degeneracy-subspace-guard.patch`**：
   - 新增纯 C++17 零外部依赖头文件 `include/fast_livo2_core/backend/degeneracy_subspace_guard.hpp`（内置确定性 6x6 对称 Jacobi 特征分解、`DalioBatchSelector`、`solve_6x6` 与 `project_observable_subspace`）。
   - 已在 `fast_livo2_source.py` 注册；临时目录 `stage_fast_livo2_source` 暂存应用通过，vendor 源树零修改。
   - C++ 与 Python 数值一致性单测在 `g++ -std=c++17 -O2 -Wall -Wextra` 下通过（特征值、`H_proj`、`g_proj`、`dx` 全量一致，误差 `< 1e-5`）。
   - *开发过程实测捕获并修复 1 处静默数值缺陷*：C++ 批累加循环内误调用 `symmetrize_6x6` 导致后续批次增量减半，被 C++↔Python 一致性单测当场拦截并改为对称双写修正。

## 2. 本机真实退化数据离线评测

### 2.1 数据来源与口径说明

- 全部使用未压缩 ROSBAG V2.0 真实 Livox 扫描，通过 CLI 参数传入（不含本机绝对路径）：
  - `degenerate_seq_00.bag`（`/livox/lidar`，`livox_ros_driver/CustomMsg`，室外退化序列，0–85s）
  - `$PROJECT_DATA_ROOT/SLAM/M3DGR/Corridor02.bag`（`/livox/mid360/lidar`，`livox_ros_driver2/CustomMsg`，长廊退化序列，0–290s 及 60–115s 核心退化窗）
  - `$PROJECT_DATA_ROOT/SLAM/M3DGR/Dynamic03.bag`（`/livox/mid360/lidar`，`livox_ros_driver2/CustomMsg`，非退化对照）
- 每帧取 `0.5–12.0 m` 内最多 `1,200` 个点，用 `k=15` 近邻 PCA 拟合局部法向（邻域半径 `<= 0.45 m`、`eig[1] > 1e-5`、`eig[0]/eig[1] < 0.12`），构建 6-DOF 点到面雅可比 `[(p x n)^T, n^T]`，统一使用 `variance=0.15`（对应等效观测标准差代理）与固定预算对照 `fixed_budget=128`。
- `full_deg` 以同帧全量候选 `H_candidate` 最小特征值 `< 45.0` 作为退化参考代理；`weak_drift_suppression` 通过向弱平移轴注入 `-5.0` 虚假扰动梯度，度量 `1 - |u_w^T dx_proj| / |u_w^T dx_raw|`。

### 2.2 评测结果汇总

| 序列 / 窗口 | 采样 | 帧数 | 均有效点 | 全量 `λ_min` 中位 (p10) | 退化/良态帧 | Fixed 选点比 | Fixed 误报率 | DALIO 召回 | DALIO 误报率 | DALIO 良态早停率 | DALIO 良态/退化选点比 | 弱轴漂移抑制 | 细结构保护比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `degenerate_seq_00` (0–85s) | `stride=10` | 40 | 888.9 | 8.92 (2.29) | 40 / 0 | 14.40% | — | **100.0%** | — | — | — / **100.0%** | **99.91%** | 7.17% |
| `Corridor02` 核心廊窗 (60–115s) | `stride=10` | 40 | 976.5 | 31.10 (23.61) | 39 / 1 | 13.11% | 100.0% | **100.0%** | 100.0%* | 0.0% | 100.0% / **100.0%** | **100.00%** | 2.85% |
| `Corridor02` 起点大厅 (0–40s) | `stride=10` | 40 | 829.2 | 538.93 (324.61) | 0 / 40 | 15.44% | 5.0% | — | **0.0%** | **97.5%** | **41.94%** / — | — | — |
| `Corridor02` 全程 (0–290s) | `stride=60` | 49 | 898.4 | 216.06 (24.96) | 17 / 32 | 14.25% | **31.25%** | **100.0%** | **0.0%** | **81.25%** | **54.63%** / **100.0%** | **100.00%** | 3.55% |
| `Dynamic03` 起点 (0–40s) | `stride=10` | 40 | 774.4 | 155.67 (64.11) | 0 / 40 | 16.53% | **85.0%** | — | **0.0%** | 42.5% | 92.71% / — | — | — |
| `Dynamic03` 全程 (0–290s) | `stride=60` | 48 | 590.1 | 128.70 (53.90) | 3 / 45 | 21.69% | **75.56%** | **100.0%** | 2.22%* | 24.44% | 96.60% / **100.0%** | **98.58%** | 6.22% |

> `*` `Corridor02` 廊窗与 `Dynamic03` 全程各有 1 帧全量 `λ_min` 刚越过 `45.0` 但尚未超过恢复阈值 `65.0`，滞回状态机按设计保持退化防抖，并非预算饥饿或误检；`dalio_starved_frames` 在全部 6 组运行中均为 `0`。

### 2.3 关键结论

1. **彻底消除固定预算砍点造成的虚假退化误报**：在 `Dynamic03` 上，固定 `128` 点截断将 **75.56%–85.0%** 的良态帧误打成退化；在 `Corridor02` 全程上误报率达 **31.25%**。DALIO 通过批累加 + 吃满退化候选将无滞回良态帧误报率压至 **0.0%**。
2. **良态早停省算力、退化零砍点**：在 `Corridor02` 起点大厅与全程良态帧上，DALIO 分别在 **97.5%** 与 **81.25%** 的帧上提前停止，仅消费 **41.94%** 与 **54.63%** 候选点；所有退化帧均消费 **100.0%** 有效候选点并达到 **100.0%** 召回。
3. **子空间投影大幅抑制弱轴滑移**：对全部检测出的真实退化扫描注入弱平移轴干扰时，投影更新将沿弱轴漂移抑制 **98.58%–100.00%**。

## 3. 局限与后续集成建议

1. **几何代理 vs 完整闭环回放**：本次真实 bag 评测基于未去畸变的单帧 KDTree 局部平面几何代理与统一 `variance=0.15`，尚未将 `degeneracy_subspace_guard.hpp` 接入 FAST-LIVO2 原生 `LIVMapper` 进行完整端到端轨迹 ATE/RPE 复跑。
2. **视觉与本体联调待端到端验证**：视觉 Patch 弱方向灵敏度、白墙空集拒收、双退化本体速度先验兜底已在合成场景单测验证，下一步需在 `Corridor02` 与 `degenerate_seq_02` 的原生视觉-惯导-激光回放中标定实际像素方差 `R_V` 与 `lambda_degenerate / lambda_recover / proprio_dual_degeneracy_gain_min`。
3. **阈值标定依赖前端残差权重**：接入真实滤波器后，`variance` 应与前端实测激光面噪声和 Huber 鲁棒权重同量纲，并按传感器线束密度复核 `lambda_early_stop`。
4. **单帧法向保护未做时序平滑**：`FineStructureProtector` 的 13 方向直方图适合单窗识别门框/柱体稀缺面，后续可叠加跨关键帧生存计数以防止动态边缘噪声被误保护。
